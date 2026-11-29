"""Vector store contract checks. Needs `docker compose up qdrant`."""

import uuid

import pytest
from langchain_core.documents import Document

from rag_workbench.core import build

from .conftest import QDRANT_UP

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not QDRANT_UP, reason="qdrant not running"),
]


@pytest.fixture
def store(fake_embedder):
    s = build(
        "vectorstore",
        "qdrant",
        embedder=fake_embedder,
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
    )
    yield s
    s.delete_collection()


def _doc(text: str, document_id: str, page: int = 0) -> Document:
    return Document(page_content=text, metadata={"document_id": document_id, "page": page, "source": "a.pdf"})


def test_add_search_get_count(store):
    docs = [_doc("alpha", "d1"), _doc("beta", "d1", 1), _doc("gamma", "d2")]
    store.add_documents(docs, ["c1", "c2", "c3"])
    assert store.count() == 3

    [(top, score)] = store.search_with_scores("beta", k=1)
    assert top.page_content == "beta"
    assert score == pytest.approx(1.0, abs=1e-4)  # identical vector -> cosine similarity 1
    assert top.metadata["document_id"] == "d1"

    assert {d.page_content for d in store.get_by_ids(["c1", "c3", "missing"])} == {"alpha", "gamma"}


def test_upsert_overwrites_same_id(store):
    store.add_documents([_doc("old", "d1")], ["c1"])
    store.add_documents([_doc("new", "d1")], ["c1"])
    assert store.count() == 1
    assert store.get_by_ids(["c1"])[0].page_content == "new"


def test_delete_by_document_and_ids(store):
    store.add_documents([_doc("a", "d1"), _doc("b", "d1"), _doc("c", "d2")], ["c1", "c2", "c3"])
    store.delete_by_document("d1")
    assert store.count() == 1
    store.delete_by_ids(["c3"])
    assert store.count() == 0


def test_length_mismatch_rejected(store):
    with pytest.raises(ValueError):
        store.add_documents([_doc("a", "d1")], [])


def test_delete_all_needs_confirm(store):
    with pytest.raises(ValueError):
        store.delete_all_collections()
