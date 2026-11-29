"""Document + chunk read APIs. Needs `docker compose up postgres` + migrations.

Documents and chunks are inserted directly, to test the read APIs on exact data.
"""

import asyncio
import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from rag_workbench.api.main import app
from rag_workbench.config import settings
from rag_workbench.db.models import (
    Chunk,
    Document,
    DocumentLoader,
    EmbeddingModel,
    KBEmbedderConfig,
    KBLoaderConfig,
    KBVectorDBConfig,
    KnowledgeBase,
    VectorDatabase,
)
from rag_workbench.db.session import SessionLocal, engine

from .conftest import POSTGRES_UP

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not POSTGRES_UP, reason="postgres not running"),
]

PREFIX = "pytestdoc_"
PASSWORD = "s3cret-pass"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # startup syncs the catalog used below
        yield c
    url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url) as conn:  # cascades to KBs, documents, chunks
        conn.execute("DELETE FROM users WHERE username LIKE %s", (PREFIX + "%",))


def make_user(client) -> dict:
    tag = uuid.uuid4().hex[:8]
    body = {"username": f"{PREFIX}{tag}", "email": f"{PREFIX}{tag}@example.com",
            "password": PASSWORD, "date_of_birth": "1995-05-17"}
    user_id = client.post("/auth/signup", json=body).json()["user_id"]
    token = client.post("/auth/login", data={"username": body["username"], "password": PASSWORD}).json()["access_token"]
    return {"id": uuid.UUID(user_id), "headers": {"Authorization": f"Bearer {token}"}}


def seed(user_id: uuid.UUID, kb_name: str, docs: dict[str, list[tuple[int, str]]],
         status: str = "indexed") -> dict:
    """Create a KB with documents; docs = {filename: [(page, chunk text), ...]}."""

    async def run():
        async with SessionLocal() as db:
            catalog = {
                model: await db.scalar(select(model).where(model.key == key))
                for model, key in [(EmbeddingModel, "bge-small"), (VectorDatabase, "qdrant"),
                                   (DocumentLoader, "pymupdf")]
            }
            kb = KnowledgeBase(
                user_id=user_id, name=f"{kb_name}-{uuid.uuid4().hex[:6]}",
                embedder_config=KBEmbedderConfig(embedding_model=catalog[EmbeddingModel]),
                vectordb_config=KBVectorDBConfig(vector_database=catalog[VectorDatabase],
                                                 collection_name=f"kb_{uuid.uuid4().hex}"),
                loader_config=KBLoaderConfig(document_loader=catalog[DocumentLoader]),
            )
            db.add(kb)
            await db.flush()
            ids = {"kb_id": kb.kb_id}
            for filename, chunks in docs.items():
                doc = Document(
                    kb_id=kb.kb_id, uploaded_by=user_id, filename=filename, file_type="pdf",
                    file_size=1234, file_hash=uuid.uuid4().hex, storage_path=f"kb/x/{filename}",
                    status=status, chunk_count=len(chunks),
                    ingest_config={"loader": "pymupdf", "splitter": "recursive",
                                   "chunk_size": 800, "chunk_overlap": 80, "embedder": "bge-small"},
                )
                db.add(doc)
                await db.flush()
                db.add_all([
                    Chunk(kb_id=kb.kb_id, document_id=doc.document_id, chunk_index=i, page_number=page,
                            text=text, char_count=len(text), start_char=i * 10, end_char=i * 10 + len(text),
                            chunk_metadata={"source": filename})
                    for i, (page, text) in enumerate(chunks)
                ])
                ids[filename] = doc.document_id
            await db.commit()
        await engine.dispose()
        return ids

    return asyncio.run(run())


@pytest.fixture(scope="module")
def data(client):
    alice, bob = make_user(client), make_user(client)
    alice_hr = seed(alice["id"], "HR", {
        "leave.pdf": [(1, "Employees get 20 days of leave."), (1, "of leave. Unused days carry over."), (2, "Sick leave is separate.")],
        "travel.pdf": [(1, "Book travel 2 weeks ahead.")],
    })
    alice_manuals = seed(alice["id"], "Manuals", {"pump.pdf": []}, status="failed")
    bob_kb = seed(bob["id"], "Bob", {"secret.pdf": [(1, "Bob's private text.")]})
    return {"alice": alice, "bob": bob, "alice_hr": alice_hr, "alice_manuals": alice_manuals, "bob_kb": bob_kb}


# ---------- documents ----------


def test_list_shows_only_my_uploads(client, data):
    body = client.get("/documents", headers=data["alice"]["headers"]).json()
    assert body["total"] == 3
    assert {d["filename"] for d in body["items"]} == {"leave.pdf", "travel.pdf", "pump.pdf"}
    assert "secret.pdf" not in {d["filename"] for d in body["items"]}

    bob = client.get("/documents", headers=data["bob"]["headers"]).json()
    assert [d["filename"] for d in bob["items"]] == ["secret.pdf"]


def test_list_filters_and_paging(client, data):
    headers = data["alice"]["headers"]
    by_kb = client.get("/documents", headers=headers, params={"kb_id": str(data["alice_hr"]["kb_id"])}).json()
    assert {d["filename"] for d in by_kb["items"]} == {"leave.pdf", "travel.pdf"}
    assert by_kb["items"][0]["kb_name"].startswith("HR-")

    failed = client.get("/documents", headers=headers, params={"status": "failed"}).json()
    assert [d["filename"] for d in failed["items"]] == ["pump.pdf"]

    page = client.get("/documents", headers=headers, params={"limit": 2, "offset": 0}).json()
    assert (len(page["items"]), page["total"], page["limit"]) == (2, 3, 2)

    assert client.get("/documents", headers=headers, params={"status": "bogus"}).status_code == 422


def test_detail_shows_how_it_was_chunked(client, data):
    doc_id = data["alice_hr"]["leave.pdf"]
    body = client.get(f"/documents/{doc_id}", headers=data["alice"]["headers"]).json()
    assert body["filename"] == "leave.pdf"
    assert body["chunk_count"] == 3
    assert body["ingest_config"]["chunk_size"] == 800
    assert body["error"] is None


def test_someone_elses_document_is_not_found(client, data):
    bob_doc = data["bob_kb"]["secret.pdf"]
    headers = data["alice"]["headers"]
    for path in (f"/documents/{bob_doc}", f"/documents/{bob_doc}/chunks", f"/documents/{bob_doc}/chunks/0"):
        response = client.get(path, headers=headers)
        assert response.status_code == 404, path
        assert response.json()["detail"] == "Document not found"
    assert client.get(f"/documents/{uuid.uuid4()}", headers=headers).status_code == 404


def test_requires_login(client, data):
    assert client.get("/documents").status_code == 401
    assert client.get(f"/documents/{data['alice_hr']['leave.pdf']}/chunks").status_code == 401


# ---------- chunks ----------


def test_chunks_in_order_with_exact_text(client, data):
    doc_id = data["alice_hr"]["leave.pdf"]
    body = client.get(f"/documents/{doc_id}/chunks", headers=data["alice"]["headers"]).json()
    assert body["total"] == 3
    assert [c["chunk_index"] for c in body["items"]] == [0, 1, 2]
    first = body["items"][0]
    assert first["text"] == "Employees get 20 days of leave."
    assert first["page_number"] == 1
    assert first["char_count"] == len(first["text"])
    assert first["metadata"] == {"source": "leave.pdf"}


def test_chunks_page_filter_and_paging(client, data):
    doc_id = data["alice_hr"]["leave.pdf"]
    headers = data["alice"]["headers"]
    page2 = client.get(f"/documents/{doc_id}/chunks", headers=headers, params={"page_number": 2}).json()
    assert [c["text"] for c in page2["items"]] == ["Sick leave is separate."]

    second = client.get(f"/documents/{doc_id}/chunks", headers=headers, params={"limit": 1, "offset": 1}).json()
    assert [c["chunk_index"] for c in second["items"]] == [1]
    assert second["total"] == 3


def test_document_without_chunks(client, data):
    doc_id = data["alice_manuals"]["pump.pdf"]
    body = client.get(f"/documents/{doc_id}/chunks", headers=data["alice"]["headers"]).json()
    assert (body["items"], body["total"]) == ([], 0)


def test_single_chunk_with_neighbours(client, data):
    doc_id = data["alice_hr"]["leave.pdf"]
    headers = data["alice"]["headers"]

    middle = client.get(f"/documents/{doc_id}/chunks/1", headers=headers).json()
    assert (middle["previous_index"], middle["next_index"]) == (0, 2)
    assert middle["text"] == "of leave. Unused days carry over."  # overlap with chunk 0 is visible

    first = client.get(f"/documents/{doc_id}/chunks/0", headers=headers).json()
    last = client.get(f"/documents/{doc_id}/chunks/2", headers=headers).json()
    assert first["previous_index"] is None and last["next_index"] is None

    missing = client.get(f"/documents/{doc_id}/chunks/99", headers=headers)
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Chunk 99 not found"
