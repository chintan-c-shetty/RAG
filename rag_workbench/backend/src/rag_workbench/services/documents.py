"""A user's documents: upload, read, delete, and their chunks.

Ownership comes from the KB: a document belongs to whoever owns its KB. A
foreign id behaves exactly like a missing one.

Duplicates: within one KB a file's content (sha256) must be unique. KBs are
independent, so the same file may be in several KBs. Filenames may repeat.
"""

import asyncio
import hashlib
import uuid
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .. import storage
from ..config import settings
from ..core.registry import get as get_component
from ..db.models import Chunk, Document, KnowledgeBase, User
from .kbs import get_kb

# File signatures checked on upload, so a renamed .exe is not stored as a PDF.
MAGIC_BYTES = {"pdf": b"%PDF-"}
CONTENT_TYPES = {"pdf": "application/pdf"}


class DuplicateDocumentError(Exception):
    """The same content is already in this KB."""

    def __init__(self, existing: Document):
        super().__init__("This file is already in the knowledge base")
        self.existing = existing


class UnsupportedFileError(Exception):
    pass


class FileTooLargeError(Exception):
    pass


class DocumentBusyError(Exception):
    """The document is being processed by a sync right now."""


def to_dict(document: Document, kb_name: str) -> dict:
    """Document columns plus its KB's name, ready for the response schemas."""
    columns = {c.name: getattr(document, c.name) for c in Document.__table__.columns}
    return {**columns, "kb_name": kb_name}


def _my_documents(user: User):
    return (
        select(Document, KnowledgeBase.name)
        .join(KnowledgeBase, KnowledgeBase.kb_id == Document.kb_id)
        .where(KnowledgeBase.user_id == user.user_id)
    )


async def list_documents(
    db: AsyncSession,
    user: User,
    *,
    kb_id: uuid.UUID | None = None,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict], int]:
    """The user's uploads, newest first, plus the total matching count."""
    query = _my_documents(user)
    if kb_id is not None:
        query = query.where(Document.kb_id == kb_id)
    if status is not None:
        query = query.where(Document.status == status)

    total = await db.scalar(select(func.count()).select_from(query.subquery()))
    rows = await db.execute(
        query.order_by(Document.created_at.desc(), Document.document_id).limit(limit).offset(offset)
    )
    return [to_dict(doc, kb_name) for doc, kb_name in rows.all()], total or 0


async def get_document(db: AsyncSession, user: User, document_id: uuid.UUID) -> dict | None:
    """One of the user's uploads, or None if missing or not theirs."""
    row = (await db.execute(_my_documents(user).where(Document.document_id == document_id))).first()
    return to_dict(*row) if row else None


async def list_chunks(
    db: AsyncSession,
    document_id: uuid.UUID,
    *,
    page_number: int | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Chunk], int]:
    """Chunks of a document (ownership already checked), in reading order."""
    query = select(Chunk).where(Chunk.document_id == document_id)
    if page_number is not None:
        query = query.where(Chunk.page_number == page_number)

    total = await db.scalar(select(func.count()).select_from(query.subquery()))
    chunks = await db.scalars(query.order_by(Chunk.chunk_index).limit(limit).offset(offset))
    return list(chunks), total or 0


async def get_chunk(
    db: AsyncSession, document_id: uuid.UUID, chunk_index: int
) -> tuple[Chunk, int | None, int | None] | None:
    """A chunk plus the indexes of its neighbours, or None if out of range."""
    chunk = await db.scalar(
        select(Chunk).where(Chunk.document_id == document_id, Chunk.chunk_index == chunk_index)
    )
    if chunk is None:
        return None
    same_document = Chunk.document_id == document_id
    previous_index = await db.scalar(
        select(func.max(Chunk.chunk_index)).where(same_document, Chunk.chunk_index < chunk_index)
    )
    next_index = await db.scalar(
        select(func.min(Chunk.chunk_index)).where(same_document, Chunk.chunk_index > chunk_index)
    )
    return chunk, previous_index, next_index


# ---------- upload ----------


def _hash_and_size(data: BinaryIO, max_bytes: int) -> tuple[str, int, bytes]:
    """sha256, size and first bytes of a file object; stops early when too large."""
    digest, size, head = hashlib.sha256(), 0, b""
    data.seek(0)
    while block := data.read(1024 * 1024):
        if not head:
            head = block[:16]
        size += len(block)
        if size > max_bytes:
            raise FileTooLargeError()
        digest.update(block)
    data.seek(0)
    return digest.hexdigest(), size, head


async def upload_document(
    db: AsyncSession, user: User, kb_id: uuid.UUID, filename: str, data: BinaryIO
) -> dict:
    """Store a file in MinIO and register it in the KB as 'uploaded'.

    It is processed by the next sync (or by the running one, after its current file).

    Raises:
        KBNotFoundError,
        UnsupportedFileError: Type not readable by the KB's loader, or content doesn't match it.
        FileTooLargeError: Bigger than settings.max_upload_mb.
        DuplicateDocumentError: Same content already in this KB.
    """
    user_id = user.user_id
    kb = await get_kb(db, user, kb_id)
    file_types = list(kb.loader_config.document_loader.file_types)
    # Plain values only from here: a rollback below expires ORM objects.

    filename = Path(filename or "").name.strip()
    file_type = Path(filename).suffix.lower().lstrip(".")
    if not filename or file_type not in file_types:
        allowed = ", ".join(f".{t}" for t in file_types)
        raise UnsupportedFileError(f"This knowledge base accepts {allowed} files only.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    file_hash, size, head = await asyncio.to_thread(_hash_and_size, data, max_bytes)
    if size == 0:
        raise UnsupportedFileError("The file is empty.")
    magic = MAGIC_BYTES.get(file_type)
    if magic and not head.startswith(magic):
        raise UnsupportedFileError(f"The file is not a valid .{file_type} file.")

    existing = await db.scalar(select(Document).where(Document.kb_id == kb_id, Document.file_hash == file_hash))
    if existing is not None:
        raise DuplicateDocumentError(existing)

    document_id = uuid.uuid4()
    key = storage.document_key(kb_id, document_id, filename)
    document = Document(
        document_id=document_id, kb_id=kb_id, uploaded_by=user_id, filename=filename,
        file_type=file_type, file_size=size, file_hash=file_hash, storage_path=key, status="uploaded",
    )
    db.add(document)
    try:
        await db.flush()  # claims the hash; a parallel upload of the same file fails here
    except IntegrityError as exc:
        await db.rollback()
        if "uq_document_kb_hash" in str(exc.orig):
            existing = await db.scalar(select(Document).where(Document.kb_id == kb_id, Document.file_hash == file_hash))
            raise DuplicateDocumentError(existing) from exc
        raise

    try:
        await asyncio.to_thread(storage.upload_stream, data, key, size, CONTENT_TYPES.get(file_type, "application/octet-stream"))
        await db.commit()
    except Exception:
        await db.rollback()
        await asyncio.to_thread(storage.delete_file, key)  # no orphan file if the row wasn't saved
        raise
    return await get_document(db, user, document_id)


# ---------- delete ----------


async def delete_document(db: AsyncSession, user: User, document_id: uuid.UUID) -> bool:
    """Delete a document: its vectors, its file, then its row (chunks cascade).

    Vectors and file go first and are safe to repeat, so if anything fails the
    user can simply delete again.

    Returns:
        False if the document doesn't exist or isn't the user's.
    Raises:
        DocumentBusyError: It is being processed right now.
    """
    row = (await db.execute(
        _my_documents(user).where(Document.document_id == document_id).with_for_update(of=Document)
    )).first()
    if row is None:
        return False
    document = row[0]
    if document.status == "processing":
        raise DocumentBusyError()

    kb = await get_kb(db, user, document.kb_id)
    store_cls = get_component("vectorstore", kb.vectordb_config.vector_database.key)
    await asyncio.to_thread(store_cls.remove_document, kb.vectordb_config.collection_name, str(document_id))
    await asyncio.to_thread(storage.delete_file, document.storage_path)

    await db.delete(document)
    await db.commit()
    return True


async def document_link(db: AsyncSession, user: User, document_id: uuid.UUID) -> dict | None:
    """A temporary link to the original file (for citations), or None if not found."""
    document = await get_document(db, user, document_id)
    if document is None:
        return None
    minutes = settings.presigned_url_minutes
    url = storage.presigned_url(document["storage_path"], minutes=minutes)
    return {"url": url, "expires_in": minutes * 60}
