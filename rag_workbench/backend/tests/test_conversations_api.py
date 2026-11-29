"""Conversations end to end: KB -> sync -> ask -> follow-up -> reopen -> delete.

Needs postgres, qdrant, minio and redis. A fake embedder and a fake LLM keep
it fast and independent of Ollama.
"""

import asyncio
import re
import time
import uuid

import psycopg
import pymupdf
import pytest
import redis
from fastapi.testclient import TestClient
from sqlalchemy import delete

from rag_workbench.api.main import app
from rag_workbench.config import settings
from rag_workbench.core import register
from rag_workbench.core.registry import _REGISTRY
from rag_workbench.db.models import EmbeddingModel
from rag_workbench.db.session import SessionLocal, engine
from rag_workbench.services import retrieval
from rag_workbench.services.catalog import sync_catalog

from .conftest import MINIO_UP, POSTGRES_UP, QDRANT_UP, FakeEmbedder


def _redis_up():
    try:
        return redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1).ping()
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not (POSTGRES_UP and QDRANT_UP and MINIO_UP and _redis_up()),
                       reason="postgres, qdrant, minio and redis must run"),
]

PREFIX = "pytestchat_"
FAKE = "pytest-fake-chat"
EVERYTHING = {"min_score": 0}  # the fake embedder's scores are arbitrary


class FakeLLM:
    """Multi-query -> 3 fixed queries; follow-up -> '<question> (about: <previous question>)'."""

    def __init__(self):
        self.fail = False

    def generate(self, prompt, system=None):
        if self.fail:
            raise RuntimeError("llm is down")
        if "different search queries" in prompt:
            return "1. first variant\n2. second variant\n3. third variant"
        if "Follow-up question:" in prompt:
            previous = re.findall(r"^User: (.*)$", prompt, flags=re.M)[-1]
            question = prompt.split("Follow-up question:")[1].strip().splitlines()[0]
            return f"{question} (about: {previous})"
        return "Twenty days of leave [1]."


@pytest.fixture(scope="module")
def llm():
    return FakeLLM()


@pytest.fixture(autouse=True)
def use_fake_llm(llm, monkeypatch):
    llm.fail = False
    monkeypatch.setattr(retrieval, "get_llm", lambda: llm)


@pytest.fixture(scope="module")
def client():
    @register("embedder", FAKE)
    class ChatFakeEmbedder(FakeEmbedder):
        """Fake 8-d embedder for conversation tests."""

        display_name = "Pytest fake (chat)"
        provider = "test"
        model_name = "test/fake-chat"

    with TestClient(app) as c:
        yield c

    url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url) as conn:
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
            "password": "s3cret-pass", "date_of_birth": "1995-05-17"}
    client.post("/auth/signup", json=body)
    token = client.post("/auth/login", data={"username": body["username"], "password": "s3cret-pass"}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def make_pdf(*pages: str) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    return doc.tobytes()


def make_kb(client, headers, sync=True) -> dict:
    kb = client.post("/kbs", headers=headers, json={
        "name": f"KB {uuid.uuid4().hex[:6]}", "embedder": {"key": FAKE},
        "splitter": {"key": "recursive", "config": {"chunk_size": 100, "chunk_overlap": 10}},
        "loader": {"key": "pymupdf"}, "vector_db": {"key": "qdrant"},
    }).json()
    if sync:
        pdf = make_pdf("Employees get twenty days of paid leave every year. Unused days carry over up to ten days.",
                       "Sick leave needs a doctor's note after three days. Travel is booked two weeks ahead.")
        doc = client.post(f"/kbs/{kb['kb_id']}/documents", headers=headers,
                          files={"file": ("policies.pdf", pdf, "application/pdf")}).json()
        kb["document_id"] = doc["document_id"]
        client.post(f"/kbs/{kb['kb_id']}/sync", headers=headers)
        while client.get(f"/kbs/{kb['kb_id']}/sync", headers=headers).json()["status"] == "processing":
            time.sleep(0.1)
    return kb


@pytest.fixture(scope="module")
def alice(client):
    return make_user(client)


@pytest.fixture(scope="module")
def kb(client, alice):
    return make_kb(client, alice)


def start(client, headers, kb_id, **body):
    response = client.post("/conversations", headers=headers, json={"kb_id": kb_id, **body})
    assert response.status_code == 201, response.text
    return response.json()


def ask(client, headers, conversation_id, question, **settings_):
    return client.post(f"/conversations/{conversation_id}/messages", headers=headers,
                       json={"question": question, "settings": EVERYTHING | settings_})


# ---------- starting ----------


def test_conversation_needs_an_indexed_kb_of_your_own(client, alice):
    empty = make_kb(client, alice, sync=False)
    response = client.post("/conversations", headers=alice, json={"kb_id": empty["kb_id"]})
    assert response.status_code == 409 and "no indexed documents" in response.json()["detail"]

    bob = make_user(client)
    assert client.post("/conversations", headers=bob, json={"kb_id": empty["kb_id"]}).status_code == 404


def test_new_conversation_is_empty_and_tied_to_its_kb(client, alice, kb):
    conversation = start(client, alice, kb["kb_id"])
    assert conversation["kb_id"] == kb["kb_id"] and conversation["kb_name"] == kb["name"]
    assert (conversation["title"], conversation["message_count"], conversation["messages"]) == ("New conversation", 0, [])


# ---------- asking ----------


def test_answer_with_top_citations_queries_and_links(client, alice, kb):
    conversation = start(client, alice, kb["kb_id"])
    response = ask(client, alice, conversation["conversation_id"], "How many leave days do I get?")
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["question"]["role"] == "user" and body["question"]["content"] == "How many leave days do I get?"
    answer = body["answer"]
    assert answer["role"] == "assistant" and answer["content"] == "Twenty days of leave [1]."
    assert answer["queries"] == ["How many leave days do I get?", "first variant", "second variant"]  # 2 extra (default)
    assert answer["model"] == settings.llm_model and answer["latency_ms"] >= 0

    citations = answer["citations"]
    assert 1 <= len(citations) <= 5
    assert [c["rank"] for c in citations] == list(range(1, len(citations) + 1))
    for c in citations:
        assert c["filename"] == "policies.pdf" and c["page_number"] in (1, 2)
        assert c["url"].endswith(f"#page={c['page_number']}") and "X-Amz-Signature" in c["url"]
        assert c["url_expires_in"] == settings.presigned_url_minutes * 60
        assert set(c["found_by"]) <= {0, 1, 2} and 0 <= c["score"] <= 1
        assert c["document_id"] == kb["document_id"]


def test_messages_are_saved_and_title_comes_from_first_question(client, alice, kb):
    conversation = start(client, alice, kb["kb_id"])
    cid = conversation["conversation_id"]
    ask(client, alice, cid, "How many leave days do I get?")
    ask(client, alice, cid, "Who approves it?")

    reopened = client.get(f"/conversations/{cid}", headers=alice).json()
    assert reopened["title"] == "How many leave days do I get?"
    assert reopened["message_count"] == 4
    assert [m["role"] for m in reopened["messages"]] == ["user", "assistant", "user", "assistant"]
    assert reopened["messages"][1]["citations"][0]["url"]  # fresh link on reopen


def test_follow_up_is_rewritten_with_recent_turns(client, alice, kb):
    cid = start(client, alice, kb["kb_id"])["conversation_id"]
    first = ask(client, alice, cid, "How many leave days do I get?").json()
    assert first["answer"]["question"] == "How many leave days do I get?"  # no history: unchanged

    follow_up = ask(client, alice, cid, "and sick leave?").json()["answer"]
    assert follow_up["question"] == "and sick leave? (about: How many leave days do I get?)"
    assert follow_up["queries"][0] == follow_up["question"]


def test_reopened_conversation_reloads_turns_from_postgres(client, alice, kb):
    cid = start(client, alice, kb["kb_id"])["conversation_id"]
    ask(client, alice, cid, "How many leave days do I get?")
    redis.Redis.from_url(settings.redis_url).delete(f"rag:conversation:{cid}:turns")  # cache lost

    follow_up = ask(client, alice, cid, "does it carry over?").json()["answer"]
    assert follow_up["question"] == "does it carry over? (about: How many leave days do I get?)"
    assert redis.Redis.from_url(settings.redis_url).llen(f"rag:conversation:{cid}:turns") == 2  # refilled + appended


def test_nothing_relevant_means_not_found_and_no_citations(client, alice, kb):
    cid = start(client, alice, kb["kb_id"])["conversation_id"]
    answer = ask(client, alice, cid, "What is the capital of France?", min_score=1.0).json()["answer"]
    assert answer["content"] == "I couldn't find this in the documents."
    assert answer["citations"] == []


def test_failure_saves_nothing(client, alice, kb, llm):
    cid = start(client, alice, kb["kb_id"])["conversation_id"]
    ask(client, alice, cid, "How many leave days do I get?")
    llm.fail = True
    response = ask(client, alice, cid, "and sick leave?")
    assert response.status_code == 503 and "Nothing was saved" in response.json()["detail"]
    assert client.get(f"/conversations/{cid}", headers=alice).json()["message_count"] == 2


def test_settings_are_validated(client, alice, kb):
    cid = start(client, alice, kb["kb_id"])["conversation_id"]
    assert ask(client, alice, cid, "q", query_transform="hyde").status_code == 422
    assert ask(client, alice, cid, "q", top_n=50).status_code == 422
    one = ask(client, alice, cid, "q", query_transform="none", top_n=1).json()["answer"]
    assert one["queries"] == ["q"] and len(one["citations"]) == 1


def test_citation_link_disappears_when_the_document_is_deleted(client, alice):
    kb = make_kb(client, alice)
    cid = start(client, alice, kb["kb_id"])["conversation_id"]
    ask(client, alice, cid, "How many leave days do I get?")
    assert client.delete(f"/documents/{kb['document_id']}", headers=alice).status_code == 204

    answer = client.get(f"/conversations/{cid}", headers=alice).json()["messages"][1]
    assert answer["citations"] and all(c["url"] is None for c in answer["citations"])
    assert answer["citations"][0]["text"]  # the text is kept


# ---------- search, list, rename, delete ----------


def test_search_returns_queries_and_citations_without_an_answer(client, alice, kb):
    body = client.post(f"/kbs/{kb['kb_id']}/search", headers=alice,
                       json={"query": "leave days", "settings": EVERYTHING}).json()
    assert body["queries"][0] == "leave days" and len(body["queries"]) == 1 + settings.retrieval_extra_queries
    assert 1 <= len(body["citations"]) <= 5 and body["citations"][0]["url"]


def test_list_rename_delete_and_privacy(client, alice, kb):
    cid = start(client, alice, kb["kb_id"], title="Leave questions")["conversation_id"]
    listed = client.get("/conversations", headers=alice, params={"kb_id": kb["kb_id"]})
    assert cid in [c["conversation_id"] for c in listed.json()]
    assert int(listed.headers["X-Total-Count"]) >= 1

    renamed = client.patch(f"/conversations/{cid}", headers=alice, json={"title": "HR"}).json()
    assert renamed["title"] == "HR"

    bob = make_user(client)
    for method in ("get", "delete"):
        assert getattr(client, method)(f"/conversations/{cid}", headers=bob).status_code == 404
    assert client.post(f"/conversations/{cid}/messages", headers=bob, json={"question": "hi"}).status_code == 404

    assert client.delete(f"/conversations/{cid}", headers=alice).status_code == 204
    assert client.get(f"/conversations/{cid}", headers=alice).status_code == 404


def test_deleting_the_kb_deletes_its_conversations(client, alice):
    kb = make_kb(client, alice)
    cid = start(client, alice, kb["kb_id"])["conversation_id"]
    assert client.delete(f"/kbs/{kb['kb_id']}", headers=alice).status_code == 204
    assert client.get(f"/conversations/{cid}", headers=alice).status_code == 404
