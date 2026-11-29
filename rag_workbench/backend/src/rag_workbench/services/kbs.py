"""Knowledge base business logic: create, edit, read, delete.

Creating a KB only stores the user's choices (one embedder, splitter, loader
and vector DB, each with validated settings). Nothing is processed until a
sync is started (services/ingestion.py).
"""

import asyncio
import logging
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from .. import storage
from ..core.registry import RegistryError, get
from ..db.models import (
    DOCUMENT_STATUSES,
    Document,
    DocumentLoader,
    EmbeddingModel,
    KBEmbedderConfig,
    KBLoaderConfig,
    KBSplitterConfig,
    KBVectorDBConfig,
    KnowledgeBase,
    Splitter,
    User,
    VectorDatabase,
)
from ..schemas.kb import ComponentChoice, KBCreate, KBUpdate
from .kb_rules import KBRuleError, check_splitter_fits_embedder, validate_config

log = logging.getLogger(__name__)

# request field -> (registry kind, catalog table, catalog id column on the config row)
COMPONENTS = {
    "embedder": ("embedder", EmbeddingModel, "embedding_model"),
    "splitter": ("splitter", Splitter, "splitter"),
    "loader": ("loader", DocumentLoader, "document_loader"),
    "vector_db": ("vectorstore", VectorDatabase, "vector_database"),
}
# request field -> KB relationship holding that choice
CONFIG_ATTR = {
    "embedder": "embedder_config",
    "splitter": "splitter_config",
    "loader": "loader_config",
    "vector_db": "vectordb_config",
}
CONFIG_CLASS = {
    "embedder": KBEmbedderConfig,
    "splitter": KBSplitterConfig,
    "loader": KBLoaderConfig,
    "vector_db": KBVectorDBConfig,
}


class KBNotFoundError(Exception):
    pass


class KBNameTakenError(Exception):
    pass


class KBLockedError(Exception):
    """Settings can't change once a sync has started."""


class KBBusyError(Exception):
    """The KB is syncing; try again when it is done."""


def collection_name_for(kb_id: uuid.UUID) -> str:
    """Qdrant collection of a KB. Based on the id, so renaming a KB changes nothing."""
    return f"kb_{kb_id.hex}"


# ---------- loading ----------


def _with_configs(query):
    return query.options(
        selectinload(KnowledgeBase.embedder_config).selectinload(KBEmbedderConfig.embedding_model),
        selectinload(KnowledgeBase.splitter_config).selectinload(KBSplitterConfig.splitter),
        selectinload(KnowledgeBase.loader_config).selectinload(KBLoaderConfig.document_loader),
        selectinload(KnowledgeBase.vectordb_config).selectinload(KBVectorDBConfig.vector_database),
    )


async def get_kb(db: AsyncSession, user: User, kb_id: uuid.UUID, *, for_update: bool = False) -> KnowledgeBase:
    """One of the user's KBs with its configs loaded.

    Args:
        for_update: Lock the row until commit, so status checks can't race a sync start.
    Raises:
        KBNotFoundError: Missing, or owned by someone else (same answer for both).
    """
    query = _with_configs(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id, KnowledgeBase.user_id == user.user_id))
    if for_update:
        query = query.with_for_update(of=KnowledgeBase)
    kb = await db.scalar(query.execution_options(populate_existing=True))
    if kb is None:
        raise KBNotFoundError()
    return kb


async def list_kbs(db: AsyncSession, user: User) -> list[KnowledgeBase]:
    query = _with_configs(select(KnowledgeBase).where(KnowledgeBase.user_id == user.user_id))
    return list(await db.scalars(query.order_by(KnowledgeBase.created_at.desc())))


async def document_counts(db: AsyncSession, kb_ids: list[uuid.UUID]) -> dict[uuid.UUID, dict[str, int]]:
    """{kb_id: {"uploaded": n, "processing": n, "indexed": n, "failed": n, "total": n}}."""
    counts = {kb_id: {s: 0 for s in DOCUMENT_STATUSES} | {"total": 0} for kb_id in kb_ids}
    if not kb_ids:
        return counts
    rows = await db.execute(
        select(Document.kb_id, Document.status, func.count())
        .where(Document.kb_id.in_(kb_ids))
        .group_by(Document.kb_id, Document.status)
    )
    for kb_id, status, n in rows.all():
        counts[kb_id][status] = n
        counts[kb_id]["total"] += n
    return counts


def to_dict(kb: KnowledgeBase, counts: dict[str, int]) -> dict[str, Any]:
    """KB + its choices, ready for KBRead."""

    def chosen(config_row, catalog_row):
        return {"key": catalog_row.key, "display_name": catalog_row.display_name, "config": config_row.config}

    return {
        "kb_id": kb.kb_id,
        "name": kb.name,
        "description": kb.description,
        "status": kb.status,
        "editable": kb.is_editable,
        "embedder": chosen(kb.embedder_config, kb.embedder_config.embedding_model),
        "splitter": chosen(kb.splitter_config, kb.splitter_config.splitter),
        "loader": chosen(kb.loader_config, kb.loader_config.document_loader),
        "vector_db": chosen(kb.vectordb_config, kb.vectordb_config.vector_database),
        "collection_name": kb.vectordb_config.collection_name,
        "documents": counts,
        "sync_error": kb.sync_error,
        "sync_started_at": kb.sync_started_at,
        "last_synced_at": kb.last_synced_at,
        "created_at": kb.created_at,
        "updated_at": kb.updated_at,
    }


# ---------- validation ----------


async def _resolve(db: AsyncSession, field: str, choice: ComponentChoice) -> tuple[Any, type, dict]:
    """Catalog row, component class and validated settings for one choice.

    Raises:
        KBRuleError: Unknown/retired key, or invalid settings.
    """
    kind, table, _ = COMPONENTS[field]
    row = await db.scalar(select(table).where(table.key == choice.key.strip().lower(), table.is_active))
    try:
        cls = get(kind, row.key) if row is not None else None
    except RegistryError:
        cls = None
    if cls is None:
        options = (await db.scalars(select(table.key).where(table.is_active).order_by(table.key))).all()
        raise KBRuleError([{
            "loc": [field, "key"],
            "msg": f"Unknown {field} '{choice.key}'. Choose one of: {', '.join(options)}.",
        }])
    return row, cls, validate_config(cls, choice.config, field)


async def _resolve_all(db: AsyncSession, choices: dict[str, ComponentChoice]) -> dict[str, tuple]:
    """Resolve every given choice, collecting all errors before raising."""
    resolved, errors = {}, []
    for field, choice in choices.items():
        try:
            resolved[field] = await _resolve(db, field, choice)
        except KBRuleError as exc:
            errors.extend(exc.errors)
    if errors:
        raise KBRuleError(errors)
    return resolved


async def _name_taken(db: AsyncSession, user: User, name: str, exclude: uuid.UUID | None = None) -> bool:
    query = select(KnowledgeBase.kb_id).where(
        KnowledgeBase.user_id == user.user_id, func.lower(KnowledgeBase.name) == name.lower()
    )
    if exclude is not None:
        query = query.where(KnowledgeBase.kb_id != exclude)
    return await db.scalar(query) is not None


async def _commit_or_name_taken(db: AsyncSession) -> None:
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        if "uq_kb_user_name_ci" in str(exc.orig):
            raise KBNameTakenError() from exc
        raise


# ---------- create / update ----------


async def create_kb(db: AsyncSession, user: User, data: KBCreate) -> KnowledgeBase:
    """Validate every choice and store the KB in 'draft' (one transaction).

    Raises:
        KBRuleError: Unknown component, invalid settings, or chunk too big for the embedder.
        KBNameTakenError: The user already has a KB with this name (any case).
    """
    choices = {field: getattr(data, field) for field in COMPONENTS}
    resolved = await _resolve_all(db, choices)
    (_, embedder_cls, _), (_, splitter_cls, splitter_cfg) = resolved["embedder"], resolved["splitter"]
    check_splitter_fits_embedder(splitter_cls, splitter_cfg, embedder_cls)

    if await _name_taken(db, user, data.name):
        raise KBNameTakenError()

    kb_id = uuid.uuid4()
    kb = KnowledgeBase(kb_id=kb_id, user_id=user.user_id, name=data.name, description=data.description, status="draft")
    for field, (row, _, config) in resolved.items():
        _, _, catalog_attr = COMPONENTS[field]
        extra = {"collection_name": collection_name_for(kb_id)} if field == "vector_db" else {}
        setattr(kb, CONFIG_ATTR[field], CONFIG_CLASS[field](**{catalog_attr: row, "config": config}, **extra))
    db.add(kb)
    await _commit_or_name_taken(db)
    return await get_kb(db, user, kb_id)


async def update_kb(db: AsyncSession, user: User, kb_id: uuid.UUID, data: KBUpdate) -> KnowledgeBase:
    """Rename / re-describe any time; change components only while in 'draft'.

    Raises:
        KBNotFoundError, KBNameTakenError, KBRuleError,
        KBLockedError: Components sent after the first sync started.
    """
    kb = await get_kb(db, user, kb_id, for_update=True)

    if data.changes_components:
        if not kb.is_editable:
            raise KBLockedError()
        given = {f: getattr(data, f) for f in COMPONENTS if getattr(data, f) is not None}
        resolved = await _resolve_all(db, given)

        # The splitter must fit the (possibly new) embedder, even if only one of them changed.
        embedder_cls = resolved["embedder"][1] if "embedder" in resolved else get("embedder", kb.embedder_config.embedding_model.key)
        if "splitter" in resolved:
            splitter_cls, splitter_cfg = resolved["splitter"][1], resolved["splitter"][2]
        else:
            splitter_cls, splitter_cfg = get("splitter", kb.splitter_config.splitter.key), kb.splitter_config.config
        try:
            check_splitter_fits_embedder(splitter_cls, splitter_cfg, embedder_cls)
        except KBRuleError as exc:
            if "splitter" not in resolved:
                for err in exc.errors:
                    err["msg"] += " Send new splitter settings together with the new embedder."
            raise

        for field, (row, _, config) in resolved.items():
            config_row = getattr(kb, CONFIG_ATTR[field])
            setattr(config_row, COMPONENTS[field][2], row)
            config_row.config = config

    if data.name is not None and data.name != kb.name:
        if await _name_taken(db, user, data.name, exclude=kb.kb_id):
            raise KBNameTakenError()
        kb.name = data.name
    if data.description is not None:
        kb.description = data.description

    await _commit_or_name_taken(db)
    return await get_kb(db, user, kb_id)


# ---------- delete ----------


async def delete_kb(db: AsyncSession, user: User, kb_id: uuid.UUID) -> None:
    """Delete the KB with its vectors, files, documents and chunks.

    Vectors and files go first: if that fails nothing is deleted from Postgres,
    and deleting again finishes the job (both steps are safe to repeat).

    Raises:
        KBNotFoundError, KBBusyError: A sync is running.
    """
    kb = await get_kb(db, user, kb_id, for_update=True)
    if kb.status == "processing":
        raise KBBusyError()

    store_cls = get("vectorstore", kb.vectordb_config.vector_database.key)
    await asyncio.to_thread(store_cls.remove_collection, kb.vectordb_config.collection_name)
    await asyncio.to_thread(storage.delete_prefix, storage.kb_prefix(kb.kb_id))

    await db.delete(kb)
    await db.commit()
