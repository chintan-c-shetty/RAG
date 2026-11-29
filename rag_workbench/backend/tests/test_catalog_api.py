"""Catalog (suggestion) API tests. Needs `docker compose up postgres` + migrations."""

import asyncio

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from rag_workbench.api.main import app
from rag_workbench.core import register
from rag_workbench.db.models import EmbeddingModel
from rag_workbench.db.session import SessionLocal, engine
from rag_workbench.embedders.huggingface import HuggingFaceEmbedder
from rag_workbench.services.catalog import sync_catalog

from .conftest import POSTGRES_UP

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not POSTGRES_UP, reason="postgres not running"),
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # startup runs sync_catalog
        yield c


def test_list_embedders_default_first(client):
    body = client.get("/catalog/embedders").json()
    assert [e["key"] for e in body] == ["bge-small", "mpnet", "qwen3-embedding"]
    bge = body[0]
    assert bge == {
        "key": "bge-small",
        "display_name": "BGE Small (English)",
        "description": bge["description"],
        "is_default": True,
        "provider": "huggingface",
        "model_name": "BAAI/bge-small-en-v1.5",
        "dimension": 384,
        "max_tokens": 512,
    }
    assert "config_schema" not in bge  # list stays small; details carry the schema
    assert [e["is_default"] for e in body] == [True, False, False]


def test_embedder_detail_has_only_user_settings(client):
    body = client.get("/catalog/embedders/qwen3-embedding").json()
    assert body["provider"] == "ollama"
    assert (body["dimension"], body["max_tokens"]) == (1024, 8192)
    assert set(body["config_schema"]) == {"keep_alive"}


def test_vector_databases_qdrant_only_with_nothing_to_set(client):
    [qdrant] = client.get("/catalog/vector-databases").json()
    assert (qdrant["key"], qdrant["is_default"]) == ("qdrant", True)
    assert client.get("/catalog/vector-databases/qdrant").json()["config_schema"] == {}  # URL/key stay server-side


def test_loaders_and_file_type_filter(client):
    assert [x["key"] for x in client.get("/catalog/loaders").json()] == ["pymupdf", "pypdf"]
    assert [x["key"] for x in client.get("/catalog/loaders", params={"file_type": "PDF"}).json()] == ["pymupdf", "pypdf"]
    assert client.get("/catalog/loaders", params={"file_type": "docx"}).json() == []
    assert client.get("/catalog/loaders/pymupdf").json()["file_types"] == ["pdf"]
    assert "password" not in client.get("/catalog/loaders/pypdf").json()["config_schema"]


def test_splitters(client):
    body = client.get("/catalog/splitters").json()
    assert [(x["key"], x["unit"], x["is_default"]) for x in body] == [
        ("recursive", "characters", True), ("semantic", "characters", False), ("token", "tokens", False)
    ]
    general = client.get("/catalog/splitters/recursive").json()
    assert general["embedder"] is None
    assert general["config_schema"]["chunk_size"]["default"] == 800


@pytest.mark.parametrize("splitter, embedder, max_size", [
    ("token", "bge-small", 510),          # 512 - 2 special tokens
    ("token", "mpnet", 382),
    ("recursive", "bge-small", 1530),     # 510 tokens x 3 chars
    ("recursive", "mpnet", 1146),
    ("recursive", "qwen3-embedding", 10000),  # capped by the splitter's own maximum
    ("semantic", "mpnet", 1146),
])
def test_splitter_limits_follow_the_embedder(client, splitter, embedder, max_size):
    body = client.get(f"/catalog/splitters/{splitter}", params={"embedder": embedder}).json()
    size, overlap = body["config_schema"]["chunk_size"], body["config_schema"].get("chunk_overlap")
    assert body["embedder"] == embedder
    assert size["maximum"] == max_size
    assert size["default"] <= size["maximum"]
    if overlap is not None:  # semantic has no overlap
        assert overlap["maximum"] == max_size // 2


def test_splitter_limits_unknown_embedder_404(client):
    assert client.get("/catalog/splitters/token", params={"embedder": "nope"}).status_code == 404


@pytest.mark.parametrize("path", [
    "/catalog/embedders/nope", "/catalog/vector-databases/chroma",
    "/catalog/loaders/nope", "/catalog/splitters/nope",
])
def test_unknown_key_404(client, path):
    response = client.get(path)
    assert response.status_code == 404
    assert "Unknown" in response.json()["detail"]


def test_catalog_is_public(client):
    assert client.get("/catalog/embedders").status_code == 200  # no Authorization header


def test_new_component_appears_and_removed_one_is_hidden(client, clean_registry):
    """Adding a class = new suggestion after sync; deleting it = hidden, not deleted."""
    from rag_workbench.core import registry

    @register("embedder", "pytest-embedder")
    class PytestEmbedder(HuggingFaceEmbedder):
        """Temporary test model."""

        display_name = "Pytest"
        model_name = "test/model"
        dim = 8
        max_tokens = 128

    async def sync():
        async with SessionLocal() as db:
            await sync_catalog(db)
        await engine.dispose()

    async def cleanup():
        async with SessionLocal() as db:
            await db.execute(delete(EmbeddingModel).where(EmbeddingModel.key == "pytest-embedder"))
            await db.commit()
        await engine.dispose()

    try:
        asyncio.run(sync())
        assert "pytest-embedder" in [e["key"] for e in client.get("/catalog/embedders").json()]

        del registry._REGISTRY["embedder"]["pytest-embedder"]
        asyncio.run(sync())
        assert "pytest-embedder" not in [e["key"] for e in client.get("/catalog/embedders").json()]
        assert client.get("/catalog/embedders/pytest-embedder").status_code == 404
    finally:
        asyncio.run(cleanup())


def test_sync_is_idempotent():
    async def run():
        async with SessionLocal() as db:
            await sync_catalog(db)
            await sync_catalog(db)
            keys = (await db.scalars(select(EmbeddingModel.key).where(EmbeddingModel.is_active))).all()
        await engine.dispose()
        return sorted(keys)

    assert asyncio.run(run()) == ["bge-small", "mpnet", "qwen3-embedding"]
