"""Sync (= "initiate"): turn a KB's uploaded files into searchable chunks.

    POST /kbs/{id}/sync  -> start_sync(): KB becomes 'processing', returns at once
                            run_sync() then works in the background:
        for each waiting document, one at a time, oldest first:
            download from MinIO (temp file) -> loader -> splitter
            -> embed + store in the KB's collection -> save chunks in Postgres
        KB becomes 'ready' (or 'failed' if the sync itself broke)
    GET /kbs/{id}/sync   -> sync_status(): progress, polled by the client

Rules:
- One sync per KB at a time (the status change is done under a row lock).
- Documents uploaded while a sync runs are picked up by that same sync,
  after the current document.
- A document that fails is marked 'failed' with the reason; the sync goes on.
  The next sync retries it.
- Chunk ids are derived from (document_id, chunk_index), so re-processing a
  document overwrites its vectors instead of duplicating them.

Today this runs inside the API process (asyncio task + worker threads). A real
task queue can replace run_sync() later without changing the API.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from .. import storage
from ..core.registry import build, get
from ..db.models import Chunk, Document, KnowledgeBase, User
from ..db.session import SessionLocal
from .kbs import KBNotFoundError, _with_configs, document_counts, get_kb

log = logging.getLogger(__name__)

# Statuses a sync picks up: new files, and files that failed last time (retry).
PENDING = ("uploaded", "failed")
# Namespace for chunk ids: uuid5(namespace, "<document_id>:<chunk_index>").
CHUNK_NAMESPACE = uuid.UUID("6f1c3b52-9d5e-4c1a-8f37-2b7d4e9a0c11")

# Running sync tasks; holding a reference stops them being garbage-collected.
_tasks: set[asyncio.Task] = set()


class SyncRunningError(Exception):
    pass


class NothingToSyncError(Exception):
    pass


class IngestError(Exception):
    """A single document could not be processed (message is shown to the user)."""


# ---------- start / status ----------


async def start_sync(db: AsyncSession, user: User, kb_id: uuid.UUID) -> None:
    """Mark the KB 'processing' and start the background sync.

    Raises:
        KBNotFoundError,
        SyncRunningError: A sync is already running for this KB.
        NothingToSyncError: No uploaded (or failed) documents to process.
    """
    kb = await get_kb(db, user, kb_id, for_update=True)  # lock: no double start
    if kb.status == "processing":
        raise SyncRunningError()
    pending = await db.scalar(
        select(func.count()).where(Document.kb_id == kb_id, Document.status.in_(PENDING))
    )
    if not pending:
        raise NothingToSyncError()

    kb.status = "processing"
    kb.sync_error = None
    kb.sync_started_at = func.now()
    await db.commit()

    task = asyncio.create_task(run_sync(kb_id), name=f"sync-{kb_id}")
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def sync_status(db: AsyncSession, user: User, kb_id: uuid.UUID) -> dict[str, Any]:
    kb = await get_kb(db, user, kb_id)
    counts = (await document_counts(db, [kb_id]))[kb_id]
    current = (await db.execute(
        select(Document.document_id, Document.filename)
        .where(Document.kb_id == kb_id, Document.status == "processing")
        .limit(1)
    )).first()
    return {
        "kb_id": kb.kb_id,
        "status": kb.status,
        "documents": counts,
        "current_document": {"document_id": current[0], "filename": current[1]} if current else None,
        "sync_error": kb.sync_error,
        "sync_started_at": kb.sync_started_at,
        "last_synced_at": kb.last_synced_at,
    }


async def recover_interrupted_syncs(db: AsyncSession) -> int:
    """At startup: a KB left 'processing' means the server stopped mid-sync.

    Its half-done document goes back to 'uploaded' and the KB to 'failed', so
    the user can simply sync again. Returns how many KBs were reset.
    """
    stuck = (await db.scalars(select(KnowledgeBase.kb_id).where(KnowledgeBase.status == "processing"))).all()
    if stuck:
        await db.execute(
            update(Document).where(Document.kb_id.in_(stuck), Document.status == "processing").values(status="uploaded")
        )
        await db.execute(
            update(KnowledgeBase).where(KnowledgeBase.kb_id.in_(stuck)).values(
                status="failed", sync_error="The sync was interrupted (server restart). Start the sync again."
            )
        )
        await db.commit()
    return len(stuck)


# ---------- the background sync ----------


@dataclass
class Plan:
    """Everything a sync needs, as plain values (no DB objects cross threads)."""

    kb_id: uuid.UUID
    embedder: tuple[str, dict]
    splitter: tuple[str, dict]
    loader: tuple[str, dict]
    vector_db: tuple[str, dict]
    collection_name: str
    snapshot: dict[str, Any] = field(default_factory=dict)  # saved as each document's ingest_config


@dataclass
class Pipeline:
    embedder: Any
    splitter: Any
    store: Any
    tokenizer: Any = None  # set for the token splitter, to fill token_count


async def load_plan(db: AsyncSession, kb_id: uuid.UUID) -> Plan:
    kb = await db.scalar(_with_configs(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id)))
    if kb is None:
        raise KBNotFoundError()

    embedder = (kb.embedder_config.embedding_model.key, dict(kb.embedder_config.config))
    splitter = (kb.splitter_config.splitter.key, dict(kb.splitter_config.config))
    loader = (kb.loader_config.document_loader.key, dict(kb.loader_config.config))
    vector_db = (kb.vectordb_config.vector_database.key, dict(kb.vectordb_config.config))
    collection = kb.vectordb_config.collection_name
    return Plan(
        kb_id=kb_id, embedder=embedder, splitter=splitter, loader=loader, vector_db=vector_db,
        collection_name=collection,
        snapshot={
            "embedder": {"key": embedder[0], "model_name": kb.embedder_config.embedding_model.model_name,
                         "config": embedder[1]},
            "splitter": {"key": splitter[0], "config": splitter[1]},
            "loader": {"key": loader[0], "config": loader[1]},
            "vector_db": {"key": vector_db[0], "collection_name": collection},
        },
    )


def _build_pipeline(plan: Plan) -> Pipeline:
    """Build the components once per sync (loading a model is slow). Runs in a thread."""
    embedder = build("embedder", {"name": plan.embedder[0], "params": plan.embedder[1]})
    splitter_cls = get("splitter", plan.splitter[0])
    available = {"tokenizer_name": type(embedder).tokenizer, "embedder": embedder}
    extra = {need: available[need] for need in splitter_cls.needs}
    splitter = build("splitter", {"name": plan.splitter[0], "params": plan.splitter[1]}, **extra)
    store = build(
        "vectorstore", {"name": plan.vector_db[0], "params": plan.vector_db[1]},
        embedder=embedder, collection_name=plan.collection_name,
    )
    return Pipeline(embedder=embedder, splitter=splitter, store=store, tokenizer=getattr(splitter, "tokenizer", None))


def _ingest_file(plan: Plan, pipeline: Pipeline, document_id: uuid.UUID, filename: str, key: str) -> list[dict]:
    """Load, split, embed and store one file. Runs in a thread. Returns the chunk rows."""
    with storage.download_to_temp(key) as path:
        loader = build("loader", {"name": plan.loader[0], "params": plan.loader[1]}, file_path=str(path))
        pages = loader.load()

    # Replace loader metadata (temp path, PDF producer, ...) with what we need.
    for page in pages:
        page.metadata = {
            "document_id": str(document_id),
            "kb_id": str(plan.kb_id),
            "filename": filename,
            "page_number": int(page.metadata.get("page", 0)) + 1,  # loaders count from 0
        }

    pieces = [p for p in pipeline.splitter.split_documents(pages) if p.page_content.strip()]
    if not pieces:
        raise IngestError("No text found in the file (is it a scanned PDF without a text layer?).")

    rows, ids = [], []
    for index, piece in enumerate(pieces):
        chunk_id = uuid.uuid5(CHUNK_NAMESPACE, f"{document_id}:{index}")
        start = piece.metadata.pop("start_index", -1)
        piece.metadata.update(chunk_index=index, chunk_id=str(chunk_id))
        text = piece.page_content
        rows.append({
            "chunk_id": chunk_id,
            "chunk_index": index,
            "page_number": piece.metadata["page_number"],
            "text": text,
            "char_count": len(text),
            "token_count": len(pipeline.tokenizer.tokenize(text)) if pipeline.tokenizer else None,
            "start_char": start if start >= 0 else None,
            "end_char": start + len(text) if start >= 0 else None,
            "chunk_metadata": dict(piece.metadata),
        })
        ids.append(str(chunk_id))

    pipeline.store.delete_by_document(str(document_id))  # leftovers from an earlier failed try
    pipeline.store.add_documents(pieces, ids)
    return rows


async def _save_chunks(plan: Plan, document_id: uuid.UUID, rows: list[dict]) -> None:
    async with SessionLocal() as db:
        await db.execute(delete(Chunk).where(Chunk.document_id == document_id))
        db.add_all(Chunk(kb_id=plan.kb_id, document_id=document_id, **row) for row in rows)
        await db.execute(
            update(Document).where(Document.document_id == document_id).values(
                status="indexed", error=None, chunk_count=len(rows),
                ingest_config=plan.snapshot, indexed_at=func.now(),
            )
        )
        await db.commit()


async def _set_document(document_id: uuid.UUID, **values) -> None:
    async with SessionLocal() as db:
        await db.execute(update(Document).where(Document.document_id == document_id).values(**values))
        await db.commit()


async def _next_document(kb_id: uuid.UUID, skip: set[uuid.UUID]) -> tuple[uuid.UUID, str, str] | None:
    """Claim the oldest waiting document (marks it 'processing')."""
    async with SessionLocal() as db:
        query = (
            select(Document)
            .where(Document.kb_id == kb_id, Document.status.in_(PENDING))
            .order_by(Document.created_at, Document.document_id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if skip:
            query = query.where(Document.document_id.not_in(skip))
        document = await db.scalar(query)
        if document is None:
            return None
        document.status = "processing"
        document.error = None
        claimed = (document.document_id, document.filename, document.storage_path)
        await db.commit()
        return claimed


async def _finish_kb(kb_id: uuid.UUID, **values) -> None:
    async with SessionLocal() as db:
        await db.execute(update(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id).values(**values))
        await db.commit()


def _short(exc: Exception) -> str:
    text = str(exc) or type(exc).__name__
    return text if len(text) <= 1000 else text[:997] + "..."


async def run_sync(kb_id: uuid.UUID) -> None:
    """Process every waiting document of the KB, one after another."""
    current: uuid.UUID | None = None
    try:
        async with SessionLocal() as db:
            plan = await load_plan(db, kb_id)
        pipeline = await asyncio.to_thread(_build_pipeline, plan)

        tried: set[uuid.UUID] = set()  # each document at most once per sync
        while (claimed := await _next_document(kb_id, tried)) is not None:
            current, filename, key = claimed
            tried.add(current)
            try:
                rows = await asyncio.to_thread(_ingest_file, plan, pipeline, current, filename, key)
                await _save_chunks(plan, current, rows)
                log.info("sync %s: indexed %s (%d chunks)", kb_id, filename, len(rows))
            except Exception as exc:
                log.exception("sync %s: %s failed", kb_id, filename)
                try:
                    await asyncio.to_thread(pipeline.store.delete_by_document, str(current))
                except Exception:
                    log.exception("sync %s: could not clean vectors of %s", kb_id, filename)
                await _set_document(current, status="failed", error=_short(exc), chunk_count=0)
            current = None

        await _finish_kb(kb_id, status="ready", sync_error=None, last_synced_at=func.now())
    except Exception as exc:
        # The sync itself broke (model failed to load, Qdrant down, ...).
        log.exception("sync %s stopped", kb_id)
        if current is not None:
            await _set_document(current, status="uploaded")  # retried by the next sync
        await _finish_kb(kb_id, status="failed", sync_error=_short(exc))
