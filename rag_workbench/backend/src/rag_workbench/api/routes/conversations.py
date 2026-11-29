"""Conversations: choose a KB, ask questions, get answers with top-5 citations.

    POST /conversations                  {kb_id}       start (KB fixed for the conversation)
    POST /conversations/{id}/messages    {question}    answer + citations + queries
    GET  /conversations/{id}                           reopen: every message, fresh links
"""

import uuid

from fastapi import APIRouter, HTTPException, Query, Response, status

from ...schemas.conversation import (
    AskRequest,
    AskResponse,
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    ConversationUpdate,
)
from ...services import conversations as service
from ...services.kbs import KBNotFoundError
from ..deps import DB, CurrentUser

router = APIRouter(prefix="/conversations", tags=["conversations"])

_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Conversation not found")


@router.post("", response_model=ConversationDetail, status_code=status.HTTP_201_CREATED)
async def create_conversation(data: ConversationCreate, user: CurrentUser, db: DB):
    """Start a conversation with one of your KBs. It needs at least one indexed document."""
    try:
        conversation = await service.create_conversation(db, user, data.kb_id, data.title)
    except KBNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Knowledge base not found") from None
    except service.KBNotSearchableError:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail="This knowledge base has no indexed documents yet. Upload a document and run a sync first.",
        ) from None
    return await service.get_conversation(db, user, conversation.conversation_id)


@router.get("", response_model=list[ConversationSummary])
async def list_conversations(
    user: CurrentUser,
    db: DB,
    response: Response,
    kb_id: uuid.UUID | None = Query(None, description="Only conversations with this KB."),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Your conversations, most recently active first. Total count in the X-Total-Count header."""
    items, total = await service.list_conversations(db, user, kb_id, limit, offset)
    response.headers["X-Total-Count"] = str(total)
    return items


@router.get("/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(conversation_id: uuid.UUID, user: CurrentUser, db: DB):
    """Reopen a conversation: every message in order; answers carry their citations with fresh links."""
    try:
        return await service.get_conversation(db, user, conversation_id)
    except service.ConversationNotFoundError:
        raise _NOT_FOUND from None


@router.patch("/{conversation_id}", response_model=ConversationSummary)
async def rename_conversation(conversation_id: uuid.UUID, data: ConversationUpdate, user: CurrentUser, db: DB):
    try:
        return await service.rename_conversation(db, user, conversation_id, data.title)
    except service.ConversationNotFoundError:
        raise _NOT_FOUND from None


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conversation_id: uuid.UUID, user: CurrentUser, db: DB):
    try:
        await service.delete_conversation(db, user, conversation_id)
    except service.ConversationNotFoundError:
        raise _NOT_FOUND from None
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{conversation_id}/messages", response_model=AskResponse)
async def ask(conversation_id: uuid.UUID, data: AskRequest, user: CurrentUser, db: DB):
    """Ask a question. Follow-ups ("and sick leave?") are understood from recent turns.

    Returns the answer (citing sources as [1]..[5]), the top citations ranked by
    re-ranking with a confidence score and a link that opens the PDF at the page,
    and the search queries that were used. Both messages are saved.
    """
    try:
        return await service.ask(db, user, conversation_id, data.question, data.settings)
    except service.ConversationNotFoundError:
        raise _NOT_FOUND from None
    except service.InvalidSettingsError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from None
    except service.AnswerFailedError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Could not answer right now ({exc}). Nothing was saved; please try again.",
        ) from None
