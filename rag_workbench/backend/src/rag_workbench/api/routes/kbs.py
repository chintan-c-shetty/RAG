"""Knowledge bases: create (store choices), edit, upload files, sync (process them).

Typical flow:
    GET  /catalog/...                 pick embedder, splitter, loader, vector DB
    POST /kbs                         store the choices          -> status "draft"
    POST /kbs/{id}/documents          upload PDFs (stored in MinIO, not processed yet)
    POST /kbs/{id}/sync               start processing           -> "processing"
    GET  /kbs/{id}/sync               poll progress every few seconds -> "ready"
    POST /kbs/{id}/search             retrieval only (conversations: /conversations)
"""

import uuid

from fastapi import APIRouter, File, HTTPException, Response, UploadFile, status

from ...schemas.conversation import SearchRequest, SearchResponse
from ...schemas.document import DocumentDetail
from ...schemas.kb import KBCreate, KBRead, KBUpdate, SyncStatus
from ...services import conversations as conversation_service
from ...services import documents as document_service
from ...services import ingestion
from ...services import kbs as kb_service
from ...services.kb_rules import KBRuleError
from ...storage import StorageError
from ..deps import DB, CurrentUser

router = APIRouter(prefix="/kbs", tags=["knowledge bases"])

_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Knowledge base not found")
_NAME_TAKEN = HTTPException(status.HTTP_409_CONFLICT, detail="You already have a knowledge base with this name")


def _rule_error(exc: KBRuleError) -> HTTPException:
    # Same shape as FastAPI's own validation errors, so clients handle both alike.
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=exc.errors)


async def _read(db, kb) -> dict:
    counts = (await kb_service.document_counts(db, [kb.kb_id]))[kb.kb_id]
    return kb_service.to_dict(kb, counts)


# ---------- KB ----------


@router.post("", response_model=KBRead, status_code=status.HTTP_201_CREATED)
async def create_kb(data: KBCreate, user: CurrentUser, db: DB):
    """Store a new KB's choices. Nothing is processed until you start a sync.

    Every setting is checked against the catalog's limits, including whether
    the chunk size fits the chosen embedder.
    """
    try:
        kb = await kb_service.create_kb(db, user, data)
    except KBRuleError as exc:
        raise _rule_error(exc) from None
    except kb_service.KBNameTakenError:
        raise _NAME_TAKEN from None
    return await _read(db, kb)


@router.get("", response_model=list[KBRead])
async def list_kbs(user: CurrentUser, db: DB):
    """Your knowledge bases, newest first."""
    kbs = await kb_service.list_kbs(db, user)
    counts = await kb_service.document_counts(db, [kb.kb_id for kb in kbs])
    return [kb_service.to_dict(kb, counts[kb.kb_id]) for kb in kbs]


@router.get("/{kb_id}", response_model=KBRead)
async def get_kb(kb_id: uuid.UUID, user: CurrentUser, db: DB):
    try:
        return await _read(db, await kb_service.get_kb(db, user, kb_id))
    except kb_service.KBNotFoundError:
        raise _NOT_FOUND from None


@router.patch("/{kb_id}", response_model=KBRead)
async def update_kb(kb_id: uuid.UUID, data: KBUpdate, user: CurrentUser, db: DB):
    """Rename or re-describe at any time. Change embedder/splitter/loader/vector DB
    only while the KB is a draft (before its first sync)."""
    try:
        kb = await kb_service.update_kb(db, user, kb_id, data)
    except kb_service.KBNotFoundError:
        raise _NOT_FOUND from None
    except kb_service.KBLockedError:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail="Settings are locked: this knowledge base has already started syncing. "
                   "Create a new knowledge base to use different settings.",
        ) from None
    except KBRuleError as exc:
        raise _rule_error(exc) from None
    except kb_service.KBNameTakenError:
        raise _NAME_TAKEN from None
    return await _read(db, kb)


@router.delete("/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_kb(kb_id: uuid.UUID, user: CurrentUser, db: DB):
    """Delete the KB with all its files, chunks and vectors. Not allowed while syncing."""
    try:
        await kb_service.delete_kb(db, user, kb_id)
    except kb_service.KBNotFoundError:
        raise _NOT_FOUND from None
    except kb_service.KBBusyError:
        raise HTTPException(status.HTTP_409_CONFLICT, detail="A sync is running; delete it when the sync is done.") from None
    except StorageError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=f"File storage error: {exc}. Try again.") from None
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------- documents ----------


@router.post(
    "/{kb_id}/documents",
    response_model=DocumentDetail,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"description": "The same file (same content) is already in this KB."}},
)
async def upload_document(kb_id: uuid.UUID, user: CurrentUser, db: DB, file: UploadFile = File(...)):
    """Upload a file. It is stored now and processed by the next sync
    (or by the running sync, after its current file).

    The same content can't be in one KB twice: you get **409** with the file
    that already has it. Delete that one first (DELETE /documents/{id}) to upload again.
    """
    try:
        document = await document_service.upload_document(db, user, kb_id, file.filename, file.file)
    except kb_service.KBNotFoundError:
        raise _NOT_FOUND from None
    except document_service.UnsupportedFileError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)) from None
    except document_service.FileTooLargeError:
        from ...config import settings

        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=f"Files can be at most {settings.max_upload_mb} MB."
        ) from None
    except document_service.DuplicateDocumentError as exc:
        existing = exc.existing
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail={
                "message": f"This file is already in the knowledge base as '{existing.filename}'. "
                           "Delete that document first if you want to upload it again.",
                "existing_document": {
                    "document_id": str(existing.document_id),
                    "filename": existing.filename,
                    "status": existing.status,
                    "uploaded_at": existing.created_at.isoformat(),
                },
            },
        ) from None
    except StorageError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=f"File storage error: {exc}. Try again.") from None
    return DocumentDetail.model_validate(document)


# ---------- sync ----------


@router.post("/{kb_id}/sync", response_model=SyncStatus, status_code=status.HTTP_202_ACCEPTED)
async def start_sync(kb_id: uuid.UUID, user: CurrentUser, db: DB):
    """Start processing the KB's waiting documents (chunk, embed, store), one at a time.

    Returns at once (202). Poll GET /kbs/{kb_id}/sync to follow progress.
    After the first sync the KB's settings are locked.
    """
    try:
        await ingestion.start_sync(db, user, kb_id)
    except kb_service.KBNotFoundError:
        raise _NOT_FOUND from None
    except ingestion.SyncRunningError:
        raise HTTPException(status.HTTP_409_CONFLICT, detail="A sync is already running for this knowledge base.") from None
    except ingestion.NothingToSyncError:
        raise HTTPException(
            status.HTTP_409_CONFLICT, detail="Nothing to sync: upload a document first (or all documents are indexed)."
        ) from None
    return await ingestion.sync_status(db, user, kb_id)


@router.get("/{kb_id}/sync", response_model=SyncStatus)
async def sync_status(kb_id: uuid.UUID, user: CurrentUser, db: DB):
    """Progress of the KB's sync: status, document counts, file being processed."""
    try:
        return await ingestion.sync_status(db, user, kb_id)
    except kb_service.KBNotFoundError:
        raise _NOT_FOUND from None


# ---------- search ----------


@router.post("/{kb_id}/search", response_model=SearchResponse)
async def search(kb_id: uuid.UUID, data: SearchRequest, user: CurrentUser, db: DB):
    """Retrieval only, no answer: the search queries and the top chunks with
    confidence scores and links. Same pipeline as a conversation question."""
    try:
        return await conversation_service.search(db, user, kb_id, data.query, data.settings)
    except kb_service.KBNotFoundError:
        raise _NOT_FOUND from None
    except conversation_service.InvalidSettingsError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from None
    except conversation_service.AnswerFailedError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=f"Search failed ({exc}). Try again.") from None
