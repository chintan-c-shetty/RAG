"""KB API end to end: create -> upload -> sync -> chunks in Postgres + Qdrant -> delete.

Needs `docker compose up postgres qdrant minio` + migrations. Sync uses a fake
8-d embedder (registered as "pytest-fake") so no model is downloaded.
"""

import asyncio
import time
import uuid

import httpx
import psycopg
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import delete

from rag_workbench import storage
from rag_workbench.api.main import app
from rag_workbench.config import settings
from rag_workbench.core import register
from rag_workbench.core.registry import _REGISTRY
from rag_workbench.db.models import EmbeddingModel
from rag_workbench.db.session import SessionLocal, engine
from rag_workbench.services.catalog import sync_catalog

from .conftest import MINIO_UP, POSTGRES_UP, QDRANT_UP, FakeEmbedder

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not (POSTGRES_UP and QDRANT_UP and MINIO_UP), reason="postgres, qdrant and minio must run"),
]

PREFIX = "pytestkb_"
PASSWORD = "s3cret-pass"
FAKE = "pytest-fake"


# ---------- fixtures ----------


@pytest.fixture(scope="module")
def client():
    @register("embedder", FAKE)
    class PytestFakeEmbedder(FakeEmbedder):
        """Fake 8-d embedder for tests."""

        display_name = "Pytest fake"
        provider = "test"
        model_name = "test/fake"

    with TestClient(app) as c:  # startup syncs the catalog, including the fake embedder
        yield c

    url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url) as conn:  # cascades to KBs, documents, chunks
        conn.execute("DELETE FROM users WHERE username LIKE %s", (PREFIX + "%",))
    _REGISTRY["embedder"].pop(FAKE, None)

    async def drop_fake():
        async with SessionLocal() as db:
            await db.execute(delete(EmbeddingModel).where(EmbeddingModel.key == FAKE))
            await db.commit()
            await sync_catalog(db)
        await engine.dispose()

    asyncio.run(drop_fake())


def make_user(client) -> dict:
    tag = uuid.uuid4().hex[:8]
    body = {"username": f"{PREFIX}{tag}", "email": f"{PREFIX}{tag}@example.com",
            "password": PASSWORD, "date_of_birth": "1995-05-17"}
    assert client.post("/auth/signup", json=body).status_code == 201
    token = client.post("/auth/login", data={"username": body["username"], "password": PASSWORD}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def alice(client):
    return make_user(client)


@pytest.fixture(scope="module")
def bob(client):
    return make_user(client)


def kb_body(name=None, embedder=FAKE, splitter=("recursive", {"chunk_size": 120, "chunk_overlap": 20}), **extra):
    body = {
        "name": name or f"KB {uuid.uuid4().hex[:6]}",
        "embedder": {"key": embedder},
        "splitter": {"key": splitter[0], "config": splitter[1]},
        "loader": {"key": "pymupdf"},
        "vector_db": {"key": "qdrant"},
    }
    return body | extra


def create_kb(client, headers, **kwargs) -> dict:
    response = client.post("/kbs", json=kb_body(**kwargs), headers=headers)
    assert response.status_code == 201, response.text
    return response.json()


def make_pdf(*pages: str) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    return doc.tobytes()


def upload(client, headers, kb_id, content: bytes, filename="doc.pdf"):
    return client.post(f"/kbs/{kb_id}/documents", headers=headers,
                       files={"file": (filename, content, "application/pdf")})


def wait_for_sync(client, headers, kb_id, timeout=60) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(f"/kbs/{kb_id}/sync", headers=headers).json()
        if status["status"] != "processing":
            return status
        time.sleep(0.2)
    raise AssertionError("sync did not finish")


def qdrant_count(collection: str) -> int:
    client = QdrantClient(url=settings.qdrant_url)
    if not client.collection_exists(collection):
        return -1
    return client.count(collection_name=collection, exact=True).count


LEAVE = ("Employees get twenty days of paid leave every year. Unused days carry over to the next "
         "year, up to ten days. Sick leave is separate and needs a doctor's note after three days.")
TRAVEL = "Book travel two weeks ahead. Economy class for flights under six hours."


# ---------- create ----------


def test_create_kb_stores_choices_with_defaults(client, alice):
    kb = create_kb(client, alice, name="HR Policies", splitter=("recursive", {"chunk_size": 500}))
    assert kb["status"] == "draft" and kb["editable"] is True
    assert kb["splitter"] == {"key": "recursive", "display_name": "Recursive (characters)",
                              "config": {"chunk_size": 500, "chunk_overlap": 80}}  # overlap default filled in
    assert kb["loader"]["config"] == {"extract_tables": None}
    assert kb["vector_db"] == {"key": "qdrant", "display_name": "Qdrant", "config": {}}
    assert kb["collection_name"] == f"kb_{uuid.UUID(kb['kb_id']).hex}"
    assert kb["documents"] == {"uploaded": 0, "processing": 0, "indexed": 0, "failed": 0, "total": 0}

    assert client.get(f"/kbs/{kb['kb_id']}", headers=alice).json()["name"] == "HR Policies"
    assert kb["kb_id"] in [k["kb_id"] for k in client.get("/kbs", headers=alice).json()]


def _errors(response) -> list[tuple]:
    assert response.status_code == 422, response.text
    return [(tuple(e["loc"]), e["msg"]) for e in response.json()["detail"]]


def test_create_rejects_unknown_components_and_lists_options(client, alice):
    errors = _errors(client.post("/kbs", headers=alice, json=kb_body(embedder="nope")))
    [(loc, msg)] = errors
    assert loc == ("embedder", "key")
    assert "Choose one of: bge-small, mpnet" in msg


@pytest.mark.parametrize("embedder, splitter, loc, text", [
    ("mpnet", ("token", {"chunk_size": 500, "chunk_overlap": 10}), ("splitter", "config", "chunk_size"), "at most 382 tokens"),
    ("bge-small", ("recursive", {"chunk_size": 3000, "chunk_overlap": 10}), ("splitter", "config", "chunk_size"), "at most 1530 characters"),
    ("bge-small", ("recursive", {"chunk_size": 400, "chunk_overlap": 300}), ("splitter", "config", "chunk_overlap"), "at most 50%"),
    (FAKE, ("token", {}), ("splitter", "key"), "needs an embedder with a known tokenizer"),
    ("bge-small", ("recursive", {"chunk_size": 10}), ("splitter", "config", "chunk_size"), "greater than or equal to 50"),
    ("bge-small", ("recursive", {"size": 100}), ("splitter", "config", "size"), "Extra inputs"),
])
def test_create_rejects_invalid_chunking(client, alice, embedder, splitter, loc, text):
    errors = _errors(client.post("/kbs", headers=alice, json=kb_body(embedder=embedder, splitter=splitter)))
    assert any(l == loc and text in m for l, m in errors), errors


def test_create_rejects_server_settings_from_users(client, alice):
    body = kb_body()
    body["vector_db"]["config"] = {"url": "http://evil.example"}
    body["embedder"] = {"key": "bge-small", "config": {"device": "cuda"}}
    locs = {l for l, _ in _errors(client.post("/kbs", headers=alice, json=body))}
    assert {("vector_db", "config", "url"), ("embedder", "config", "device")} <= locs


def test_kb_names_unique_per_user_ignoring_case(client, alice, bob):
    create_kb(client, alice, name="Finance")
    response = client.post("/kbs", headers=alice, json=kb_body(name="  FINANCE "))
    assert response.status_code == 409
    create_kb(client, bob, name="Finance")  # another user: fine


def test_someone_elses_kb_is_not_found(client, alice, bob):
    kb = create_kb(client, alice)
    for method, path in [("get", ""), ("patch", ""), ("delete", ""), ("get", "/sync"), ("post", "/sync")]:
        kwargs = {"json": {"name": "x"}} if method == "patch" else {}
        response = getattr(client, method)(f"/kbs/{kb['kb_id']}{path}", headers=bob, **kwargs)
        assert response.status_code == 404, (method, path)
    assert upload(client, bob, kb["kb_id"], make_pdf("x")).status_code == 404


# ---------- edit ----------


def test_draft_settings_can_change_and_are_rechecked(client, alice):
    kb = create_kb(client, alice, embedder="bge-small", splitter=("recursive", {"chunk_size": 1500, "chunk_overlap": 100}))

    # mpnet reads fewer tokens: the current chunk_size no longer fits
    [(loc, msg)] = _errors(client.patch(f"/kbs/{kb['kb_id']}", headers=alice, json={"embedder": {"key": "mpnet"}}))
    assert loc == ("splitter", "config", "chunk_size") and "Send new splitter settings" in msg

    response = client.patch(f"/kbs/{kb['kb_id']}", headers=alice, json={
        "embedder": {"key": "mpnet"}, "splitter": {"key": "recursive", "config": {"chunk_size": 1000}},
    })
    assert response.status_code == 200
    assert (response.json()["embedder"]["key"], response.json()["splitter"]["config"]["chunk_size"]) == ("mpnet", 1000)


# ---------- upload ----------


def test_upload_checks_type_and_content(client, alice):
    kb = create_kb(client, alice)
    assert upload(client, alice, kb["kb_id"], b"hello", "notes.txt").status_code == 415
    fake_pdf = upload(client, alice, kb["kb_id"], b"MZ not really a pdf", "evil.pdf")
    assert fake_pdf.status_code == 415 and "not a valid .pdf" in fake_pdf.json()["detail"]
    assert upload(client, alice, kb["kb_id"], b"", "empty.pdf").status_code == 415


def test_upload_stores_file_and_flags_same_content_in_same_kb_only(client, alice):
    kb, other = create_kb(client, alice), create_kb(client, alice)
    content = make_pdf(LEAVE)

    first = upload(client, alice, kb["kb_id"], content, "leave.pdf")
    assert first.status_code == 201, first.text
    doc = first.json()
    assert (doc["status"], doc["filename"], doc["chunk_count"]) == ("uploaded", "leave.pdf", 0)
    assert storage.file_exists(f"kb/{kb['kb_id']}/{doc['document_id']}/leave.pdf")

    duplicate = upload(client, alice, kb["kb_id"], content, "renamed.pdf")  # same content, other name
    assert duplicate.status_code == 409
    detail = duplicate.json()["detail"]
    assert detail["existing_document"]["document_id"] == doc["document_id"]
    assert detail["existing_document"]["filename"] == "leave.pdf"
    assert "already in the knowledge base as 'leave.pdf'" in detail["message"]

    assert upload(client, alice, other["kb_id"], content, "leave.pdf").status_code == 201   # other KB: fine
    assert upload(client, alice, kb["kb_id"], make_pdf(TRAVEL), "leave.pdf").status_code == 201  # same name: fine

    link = client.get(f"/documents/{doc['document_id']}/link", headers=alice).json()
    assert httpx.get(link["url"]).content == content


# ---------- sync ----------


def test_sync_needs_documents(client, alice):
    kb = create_kb(client, alice)
    response = client.post(f"/kbs/{kb['kb_id']}/sync", headers=alice)
    assert response.status_code == 409 and "Nothing to sync" in response.json()["detail"]
    assert client.get(f"/kbs/{kb['kb_id']}", headers=alice).json()["status"] == "draft"


def test_sync_end_to_end(client, alice):
    kb = create_kb(client, alice)
    kb_id, collection = kb["kb_id"], kb["collection_name"]
    leave = upload(client, alice, kb_id, make_pdf(LEAVE, TRAVEL), "policies.pdf").json()
    blank = upload(client, alice, kb_id, make_pdf(""), "scan.pdf").json()  # no text layer

    started = client.post(f"/kbs/{kb_id}/sync", headers=alice)
    assert started.status_code == 202
    assert client.post(f"/kbs/{kb_id}/sync", headers=alice).status_code in (409, 202)  # 409 if still running

    done = wait_for_sync(client, alice, kb_id)
    assert done["status"] == "ready" and done["sync_error"] is None
    assert done["last_synced_at"] is not None and done["current_document"] is None
    assert (done["documents"]["indexed"], done["documents"]["failed"]) == (1, 1)

    # the readable PDF: chunks in Postgres, same ids and count in Qdrant
    detail = client.get(f"/documents/{leave['document_id']}", headers=alice).json()
    assert detail["status"] == "indexed" and detail["chunk_count"] >= 3  # 120-char chunks
    assert detail["ingest_config"]["splitter"] == {"key": "recursive", "config": {"chunk_size": 120, "chunk_overlap": 20}}
    assert detail["ingest_config"]["vector_db"]["collection_name"] == collection

    chunks = client.get(f"/documents/{leave['document_id']}/chunks", headers=alice, params={"limit": 200}).json()["items"]
    assert len(chunks) == detail["chunk_count"] == qdrant_count(collection)
    assert {c["page_number"] for c in chunks} == {1, 2}
    assert all(len(c["text"]) <= 120 for c in chunks)
    first = chunks[0]
    assert first["metadata"]["filename"] == "policies.pdf" and first["metadata"]["chunk_index"] == 0
    assert first["start_char"] == 0 and first["end_char"] == len(first["text"])
    point = QdrantClient(url=settings.qdrant_url).retrieve(collection, [first["chunk_id"]], with_payload=True)
    assert point and point[0].payload["page_content"] == first["text"]  # Postgres id == Qdrant point id

    # the blank PDF failed with a reason, and did not stop the sync
    failed = client.get(f"/documents/{blank['document_id']}", headers=alice).json()
    assert failed["status"] == "failed" and "No text found" in failed["error"]

    # settings are locked now; renaming still works
    locked = client.patch(f"/kbs/{kb_id}", headers=alice, json={"splitter": {"key": "recursive"}})
    assert locked.status_code == 409 and "locked" in locked.json()["detail"]
    assert client.patch(f"/kbs/{kb_id}", headers=alice, json={"name": "Renamed"}).status_code == 200
    assert client.get(f"/kbs/{kb_id}", headers=alice).json()["editable"] is False


def test_documents_uploaded_after_a_sync_wait_for_the_next(client, alice):
    kb = create_kb(client, alice)
    upload(client, alice, kb["kb_id"], make_pdf(LEAVE), "a.pdf")
    client.post(f"/kbs/{kb['kb_id']}/sync", headers=alice)
    wait_for_sync(client, alice, kb["kb_id"])

    upload(client, alice, kb["kb_id"], make_pdf(TRAVEL), "b.pdf")
    waiting = client.get(f"/kbs/{kb['kb_id']}/sync", headers=alice).json()
    assert (waiting["status"], waiting["documents"]["uploaded"], waiting["documents"]["indexed"]) == ("ready", 1, 1)

    client.post(f"/kbs/{kb['kb_id']}/sync", headers=alice)
    assert wait_for_sync(client, alice, kb["kb_id"])["documents"]["indexed"] == 2


# ---------- delete ----------


def test_delete_document_removes_vectors_file_and_allows_reupload(client, alice):
    kb = create_kb(client, alice)
    content = make_pdf(LEAVE)
    doc = upload(client, alice, kb["kb_id"], content, "leave.pdf").json()
    keep = upload(client, alice, kb["kb_id"], make_pdf(TRAVEL), "travel.pdf").json()
    client.post(f"/kbs/{kb['kb_id']}/sync", headers=alice)
    wait_for_sync(client, alice, kb["kb_id"])
    before = qdrant_count(kb["collection_name"])
    kept_chunks = client.get(f"/documents/{keep['document_id']}", headers=alice).json()["chunk_count"]

    assert client.delete(f"/documents/{doc['document_id']}", headers=alice).status_code == 204
    assert client.get(f"/documents/{doc['document_id']}", headers=alice).status_code == 404
    assert qdrant_count(kb["collection_name"]) == kept_chunks < before
    assert not storage.file_exists(f"kb/{kb['kb_id']}/{doc['document_id']}/leave.pdf")
    assert client.delete(f"/documents/{doc['document_id']}", headers=alice).status_code == 404

    assert upload(client, alice, kb["kb_id"], content, "leave.pdf").status_code == 201  # the user's choice


def test_delete_kb_removes_everything(client, alice):
    kb = create_kb(client, alice)
    upload(client, alice, kb["kb_id"], make_pdf(LEAVE), "leave.pdf")
    client.post(f"/kbs/{kb['kb_id']}/sync", headers=alice)
    wait_for_sync(client, alice, kb["kb_id"])
    assert qdrant_count(kb["collection_name"]) > 0

    assert client.delete(f"/kbs/{kb['kb_id']}", headers=alice).status_code == 204
    assert client.get(f"/kbs/{kb['kb_id']}", headers=alice).status_code == 404
    assert qdrant_count(kb["collection_name"]) == -1  # collection gone
    assert storage.list_keys(storage.kb_prefix(kb["kb_id"])) == []


def test_restart_during_sync_is_recovered(client, alice):
    from rag_workbench.services.ingestion import recover_interrupted_syncs

    kb = create_kb(client, alice)
    doc = upload(client, alice, kb["kb_id"], make_pdf(LEAVE), "leave.pdf").json()
    url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url) as conn:  # simulate a crash mid-sync
        conn.execute("UPDATE knowledge_bases SET status='processing' WHERE kb_id=%s", (kb["kb_id"],))
        conn.execute("UPDATE kb_documents SET status='processing' WHERE document_id=%s", (doc["document_id"],))

    async def recover():
        async with SessionLocal() as db:
            return await recover_interrupted_syncs(db)

    assert client.portal.call(recover) >= 1
    status = client.get(f"/kbs/{kb['kb_id']}/sync", headers=alice).json()
    assert status["status"] == "failed" and "interrupted" in status["sync_error"]
    assert status["documents"]["uploaded"] == 1


def test_sync_with_semantic_splitter(client, alice):
    kb = create_kb(client, alice, splitter=("semantic", {"chunk_size": 150, "min_chunk_size": 20}))
    assert kb["splitter"]["config"] == {"breakpoint_percentile": 95, "buffer_size": 1, "min_chunk_size": 20, "chunk_size": 150}
    doc = upload(client, alice, kb["kb_id"], make_pdf(LEAVE + " " + TRAVEL), "mixed.pdf").json()
    client.post(f"/kbs/{kb['kb_id']}/sync", headers=alice)
    assert wait_for_sync(client, alice, kb["kb_id"])["documents"]["indexed"] == 1

    chunks = client.get(f"/documents/{doc['document_id']}/chunks", headers=alice).json()["items"]
    assert chunks and all(len(c["text"]) <= 150 for c in chunks)
    assert qdrant_count(kb["collection_name"]) == len(chunks)


def test_semantic_settings_are_checked(client, alice):
    errors = _errors(client.post("/kbs", headers=alice, json=kb_body(
        embedder="mpnet", splitter=("semantic", {"chunk_size": 2000}))))
    assert any(l == ("splitter", "config", "chunk_size") and "at most 1146" in m for l, m in errors)
