import copy
import hashlib

import httpx
import pytest

from rag_workbench.components import load_builtins
from rag_workbench.config import settings
from rag_workbench.core import registry
from rag_workbench.embedders.base import BaseEmbedder

load_builtins()


@pytest.fixture
def clean_registry():
    """Let a test register dummy components without leaking them to other tests."""
    saved = copy.deepcopy(registry._REGISTRY)
    yield
    registry._REGISTRY.clear()
    registry._REGISTRY.update(saved)


class FakeEmbedder(BaseEmbedder):
    """Deterministic 8-d embedder: no model download, same text -> same vector."""

    dim = 8

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255 + 0.01 for b in digest[: self.dim]]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


def _up(check) -> bool:
    try:
        check()
        return True
    except Exception:
        return False


def _qdrant_ready():
    httpx.get(f"{settings.qdrant_url}/readyz", timeout=1.0).raise_for_status()


def _postgres_ready():
    import psycopg

    url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
    psycopg.connect(url, connect_timeout=1).close()


QDRANT_UP = _up(_qdrant_ready)
POSTGRES_UP = _up(_postgres_ready)


def _minio_ready():
    from rag_workbench import storage

    storage.ensure_bucket()


MINIO_UP = _up(_minio_ready)
