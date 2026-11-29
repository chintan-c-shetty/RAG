"""The logged-in user's documents and their chunks. Upload is POST /kbs/{kb_id}/documents."""

import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response, status

from ...schemas.document import (
    ChunkDetail,
    ChunkPage,
    ChunkRead,
    DocumentDetail,
    DocumentPage,
    DocumentSummary,
)
from ...schemas.kb import DocumentLink
from ...services import documents as document_service
from ...storage import StorageError
from ..deps import DB, CurrentUser

router = APIRouter(prefix="/documents", tags=["documents"])

Limit = Query(50, ge=1, le=200)
Offset = Query(0, ge=0)


async def _my_document(db, user, document_id: uuid.UUID) -> dict:
    document = await document_service.get_document(db, user, document_id)
    if document is None:  # missing and "not yours" look the same
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Document not found")
    return document


@router.get("", response_model=DocumentPage)
async def list_my_documents(
    user: CurrentUser,
    db: DB,
    kb_id: uuid.UUID | None = Query(None, description="Only documents in this KB."),
    status_: Literal["uploaded", "processing", "indexed", "failed"] | None = Query(None, alias="status"),
    limit: int = Limit,
    offset: int = Offset,
):
    """Documents in **your** knowledge bases, newest first."""
    documents, total = await document_service.list_documents(
        db, user, kb_id=kb_id, status=status_, limit=limit, offset=offset
    )
    items = [DocumentSummary.model_validate(d) for d in documents]
    return DocumentPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/{document_id}", response_model=DocumentDetail)
async def get_my_document(document_id: uuid.UUID, user: CurrentUser, db: DB):
    """One of your documents, including how it was chunked (`ingest_config`)."""
    return DocumentDetail.model_validate(await _my_document(db, user, document_id))


@router.get("/{document_id}/chunks", response_model=ChunkPage)
async def list_document_chunks(
    document_id: uuid.UUID,
    user: CurrentUser,
    db: DB,
    page_number: int | None = Query(None, ge=0, description="Only chunks from this PDF page."),
    limit: int = Limit,
    offset: int = Offset,
):
    """The document's chunks in reading order, with their exact text."""
    await _my_document(db, user, document_id)
    chunks, total = await document_service.list_chunks(
        db, document_id, page_number=page_number, limit=limit, offset=offset
    )
    return ChunkPage(
        document_id=document_id,
        items=[ChunkRead.model_validate(c) for c in chunks],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}/chunks/{chunk_index}", response_model=ChunkDetail)
async def get_document_chunk(document_id: uuid.UUID, chunk_index: int, user: CurrentUser, db: DB):
    """One chunk, plus the previous/next index to step through (and see the overlap)."""
    await _my_document(db, user, document_id)
    found = await document_service.get_chunk(db, document_id, chunk_index)
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"Chunk {chunk_index} not found")
    chunk, previous_index, next_index = found
    return ChunkDetail.model_validate(
        {
            **ChunkRead.model_validate(chunk).model_dump(),
            "document_id": document_id,
            "previous_index": previous_index,
            "next_index": next_index,
        }
    )


@router.get("/{document_id}/link", response_model=DocumentLink)
async def get_document_link(document_id: uuid.UUID, user: CurrentUser, db: DB):
    """A temporary link to the original file (use it for citations). It expires."""
    link = await document_service.document_link(db, user, document_id)
    if link is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Document not found")
    return link


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: uuid.UUID, user: CurrentUser, db: DB):
    """Delete a document with its file, chunks and vectors.

    Not allowed while it is being processed by a sync.
    """
    try:
        deleted = await document_service.delete_document(db, user, document_id)
    except document_service.DocumentBusyError:
        raise HTTPException(
            status.HTTP_409_CONFLICT, detail="This document is being processed; delete it when the sync is done."
        ) from None
    except StorageError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=f"File storage error: {exc}. Try again.") from None
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Document not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
