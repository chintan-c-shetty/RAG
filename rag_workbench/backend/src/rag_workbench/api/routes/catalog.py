"""Suggestion APIs: the components a user can pick when creating a KB.

Public (no login): they list what the backend supports, not user data.
Each detail lists the settings the user may change with their allowed range,
so the form only offers valid values. Splitter limits depend on the embedder:
GET /catalog/splitters/token?embedder=bge-small.
"""

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from ...core.registry import get
from ...db.models import DocumentLoader, EmbeddingModel, Splitter, VectorDatabase
from ...schemas.catalog import (
    ComponentDetail,
    ComponentSummary,
    EmbedderDetail,
    EmbedderSummary,
    LoaderDetail,
    LoaderSummary,
    SplitterDetail,
    SplitterSummary,
)
from ...services.kb_rules import splitter_schema
from ..deps import DB

router = APIRouter(prefix="/catalog", tags=["catalog"])


async def _list(db, table, *conditions):
    # Default option first, then alphabetical.
    query = select(table).where(table.is_active, *conditions).order_by(table.is_default.desc(), table.key)
    return (await db.scalars(query)).all()


async def _get(db, table, key: str, label: str):
    row = await db.scalar(select(table).where(table.key == key, table.is_active))
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"Unknown {label} '{key}'")
    return row


# ---------- embedders ----------


@router.get("/embedders", response_model=list[EmbedderSummary])
async def list_embedders(db: DB):
    """Embedding models you can choose for a KB."""
    return await _list(db, EmbeddingModel)


@router.get("/embedders/{key}", response_model=EmbedderDetail)
async def get_embedder(key: str, db: DB):
    """One embedding model and the settings it accepts."""
    return await _get(db, EmbeddingModel, key, "embedder")


# ---------- vector databases ----------


@router.get("/vector-databases", response_model=list[ComponentSummary])
async def list_vector_databases(db: DB):
    """Vector databases you can choose for a KB."""
    return await _list(db, VectorDatabase)


@router.get("/vector-databases/{key}", response_model=ComponentDetail)
async def get_vector_database(key: str, db: DB):
    """One vector database and the settings it accepts."""
    return await _get(db, VectorDatabase, key, "vector database")


# ---------- loaders ----------


@router.get("/loaders", response_model=list[LoaderSummary])
async def list_loaders(
    db: DB,
    file_type: str | None = Query(None, description="Only loaders for this file type, e.g. 'pdf'."),
):
    """Document loaders you can choose for a KB."""
    conditions = [DocumentLoader.file_types.contains([file_type.lower()])] if file_type else []
    return await _list(db, DocumentLoader, *conditions)


@router.get("/loaders/{key}", response_model=LoaderDetail)
async def get_loader(key: str, db: DB):
    """One loader and the settings it accepts."""
    return await _get(db, DocumentLoader, key, "loader")


# ---------- splitters ----------


def _splitter_view(row: Splitter, embedder_key: str | None = None) -> dict:
    cls = get("splitter", row.key)
    embedder_cls = get("embedder", embedder_key) if embedder_key else None
    return {
        "key": row.key,
        "display_name": row.display_name,
        "description": row.description,
        "is_default": row.is_default,
        "unit": cls.unit,
        "config_schema": splitter_schema(cls, embedder_cls),
        "embedder": embedder_key,
    }


@router.get("/splitters", response_model=list[SplitterSummary])
async def list_splitters(db: DB):
    """Chunking strategies you can choose for a KB."""
    return [_splitter_view(row) for row in await _list(db, Splitter)]


@router.get("/splitters/{key}", response_model=SplitterDetail)
async def get_splitter(
    key: str,
    db: DB,
    embedder: str | None = Query(
        None, description="Embedder key; narrows chunk_size/chunk_overlap to what that model can read."
    ),
):
    """One chunking strategy and its settings (chunk size, overlap) with allowed ranges."""
    row = await _get(db, Splitter, key, "splitter")
    if embedder is not None:
        await _get(db, EmbeddingModel, embedder, "embedder")  # 404 for an unknown embedder
    return _splitter_view(row, embedder)
