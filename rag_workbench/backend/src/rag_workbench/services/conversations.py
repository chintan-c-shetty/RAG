"""Conversations: pick a KB, ask questions, keep every message in Postgres.

Asking (one question):
    1. recent turns from the cache (Redis); on a miss (conversation reopened,
       cache expired or restarted) they are reloaded from the messages table
    2. follow-up -> standalone question; multi-query search; RRF; top 5
    3. answer from the top 5 with [n] citations ("not found" if none qualify)
    4. save the question and the answer together; add the turn to the cache

Nothing is saved if answering fails, so a conversation never ends with an
unanswered question.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import asdict
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .. import storage
from ..config import settings
from ..core.registry import available
from ..db.models import Conversation, Document, KnowledgeBase, Message, User
from ..schemas.conversation import DEFAULT_TITLE, RetrievalSettings, default_title
from . import retrieval
from .ingestion import load_plan
from .kbs import get_kb
from .memory import Turn, get_memory

log = logging.getLogger(__name__)


class ConversationNotFoundError(Exception):
    pass


class KBNotSearchableError(Exception):
    """The KB has no indexed documents yet."""


class InvalidSettingsError(ValueError):
    pass


class AnswerFailedError(Exception):
    """The LLM, embedder or vector database failed while answering."""


# ---------- helpers ----------


def options_from(overrides: RetrievalSettings) -> retrieval.RetrievalOptions:
    """Server defaults + the request's overrides, with names checked against the registry."""
    options = retrieval.RetrievalOptions()
    for name, value in overrides.model_dump(exclude_none=True).items():
        setattr(options, name, value)
    if options.query_transform not in available("query_transform"):
        raise InvalidSettingsError(
            f"Unknown query_transform '{options.query_transform}'. Choose one of: {', '.join(available('query_transform'))}."
        )
    return options


async def _indexed_documents(db: AsyncSession, kb_id: uuid.UUID) -> int:
    return await db.scalar(select(func.count()).where(Document.kb_id == kb_id, Document.status == "indexed")) or 0


async def citation_links(db: AsyncSession, citations: list[dict]) -> list[dict]:
    """Add a fresh link per citation: opens the PDF at the cited page.

    Links are made now (they expire), from the document's current file; a
    deleted document gets url None.
    """
    ids = {c["document_id"] for c in citations if c.get("document_id")}
    paths = {}
    if ids:
        rows = await db.execute(
            select(Document.document_id, Document.storage_path).where(Document.document_id.in_([uuid.UUID(i) for i in ids]))
        )
        paths = {str(doc_id): path for doc_id, path in rows.all()}
    minutes = settings.presigned_url_minutes
    out = []
    for c in citations:
        path = paths.get(str(c.get("document_id")))
        url = None
        if path:
            url = storage.presigned_url(path, minutes=minutes)
            if c.get("page_number"):
                url += f"#page={c['page_number']}"  # PDF viewers open at this page
        out.append({**c, "url": url, "url_expires_in": minutes * 60 if url else None})
    return out


async def _message_view(db: AsyncSession, message: Message) -> dict[str, Any]:
    view = {
        "message_id": message.message_id,
        "role": message.role,
        "content": message.content,
        "created_at": message.created_at,
    }
    details = message.details or {}
    if message.role == "assistant":
        view.update(
            question=details.get("question"),
            queries=details.get("queries", []),
            citations=await citation_links(db, details.get("citations", [])),
            model=details.get("model"),
            latency_ms=details.get("latency_ms"),
        )
    return view


# ---------- CRUD ----------


async def create_conversation(db: AsyncSession, user: User, kb_id: uuid.UUID, title: str | None) -> Conversation:
    """Raises KBNotFoundError, KBNotSearchableError."""
    kb = await get_kb(db, user, kb_id)
    if not await _indexed_documents(db, kb.kb_id):
        raise KBNotSearchableError()
    conversation = Conversation(user_id=user.user_id, kb_id=kb.kb_id, title=title or DEFAULT_TITLE)
    db.add(conversation)
    await db.commit()
    return conversation


async def _get(db: AsyncSession, user: User, conversation_id: uuid.UUID) -> tuple[Conversation, str]:
    row = (await db.execute(
        select(Conversation, KnowledgeBase.name)
        .join(KnowledgeBase, KnowledgeBase.kb_id == Conversation.kb_id)
        .where(Conversation.conversation_id == conversation_id, Conversation.user_id == user.user_id)
    )).first()
    if row is None:
        raise ConversationNotFoundError()
    return row[0], row[1]


async def _summary(db: AsyncSession, conversation: Conversation, kb_name: str) -> dict[str, Any]:
    count = await db.scalar(select(func.count()).where(Message.conversation_id == conversation.conversation_id))
    return {
        "conversation_id": conversation.conversation_id,
        "kb_id": conversation.kb_id,
        "kb_name": kb_name,
        "title": conversation.title,
        "message_count": count or 0,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
    }


async def list_conversations(
    db: AsyncSession, user: User, kb_id: uuid.UUID | None, limit: int, offset: int
) -> tuple[list[dict], int]:
    counts = (
        select(Message.conversation_id, func.count().label("n")).group_by(Message.conversation_id).subquery()
    )
    query = (
        select(Conversation, KnowledgeBase.name, func.coalesce(counts.c.n, 0))
        .join(KnowledgeBase, KnowledgeBase.kb_id == Conversation.kb_id)
        .outerjoin(counts, counts.c.conversation_id == Conversation.conversation_id)
        .where(Conversation.user_id == user.user_id)
    )
    if kb_id is not None:
        query = query.where(Conversation.kb_id == kb_id)
    total = await db.scalar(select(func.count()).select_from(query.subquery()))
    rows = await db.execute(query.order_by(Conversation.updated_at.desc()).limit(limit).offset(offset))
    items = [
        {
            "conversation_id": c.conversation_id, "kb_id": c.kb_id, "kb_name": name, "title": c.title,
            "message_count": n, "created_at": c.created_at, "updated_at": c.updated_at,
        }
        for c, name, n in rows.all()
    ]
    return items, total or 0


async def get_conversation(db: AsyncSession, user: User, conversation_id: uuid.UUID) -> dict[str, Any]:
    """The conversation with every message, answers with fresh citation links."""
    conversation, kb_name = await _get(db, user, conversation_id)
    messages = (await db.scalars(
        select(Message).where(Message.conversation_id == conversation_id).order_by(Message.created_at)
    )).all()
    return {
        **await _summary(db, conversation, kb_name),
        "messages": [await _message_view(db, m) for m in messages],
    }


async def rename_conversation(db: AsyncSession, user: User, conversation_id: uuid.UUID, title: str) -> dict:
    conversation, kb_name = await _get(db, user, conversation_id)
    conversation.title = title
    await db.commit()
    await db.refresh(conversation)
    return await _summary(db, conversation, kb_name)


async def delete_conversation(db: AsyncSession, user: User, conversation_id: uuid.UUID) -> None:
    conversation, _ = await _get(db, user, conversation_id)
    await db.delete(conversation)
    await db.commit()
    try:
        await get_memory().clear(conversation_id)
    except Exception:
        log.warning("could not clear cache for conversation %s", conversation_id)


# ---------- recent turns (cache, reloaded from Postgres on a miss) ----------


async def _turns_from_db(db: AsyncSession, conversation_id: uuid.UUID, limit: int) -> list[Turn]:
    """The last `limit` question/answer pairs, oldest first."""
    recent = (await db.scalars(
        select(Message).where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc()).limit(limit * 2)
    )).all()
    turns, question = [], None
    for message in reversed(recent):
        if message.role == "user":
            question = message.content
        elif question is not None:
            turns.append(Turn(question=question, answer=message.content))
            question = None
    return turns[-limit:]


async def recent_turns(db: AsyncSession, conversation_id: uuid.UUID) -> list[Turn]:
    """From Redis; on a miss reload from Postgres and refill Redis.

    If Redis is down, Postgres alone is used, so answering still works.
    """
    memory = None
    try:
        memory = get_memory()
        turns = await memory.get(conversation_id)
        if turns is not None:
            return turns
    except Exception:
        log.warning("conversation cache unavailable; reading recent turns from Postgres")
        memory = None
    turns = await _turns_from_db(db, conversation_id, settings.chat_history_turns)
    if memory is not None:
        try:
            await memory.set(conversation_id, turns)
        except Exception:
            log.warning("could not refill the conversation cache")
    return turns


# ---------- search and ask ----------


async def search(db: AsyncSession, user: User, kb_id: uuid.UUID, query: str, overrides: RetrievalSettings) -> dict:
    """Retrieval only (no answer): queries + top citations with links."""
    kb = await get_kb(db, user, kb_id)
    options = options_from(overrides)
    plan = await load_plan(db, kb.kb_id)
    await db.commit()  # end the read transaction before slow work
    try:
        result = await asyncio.to_thread(retrieval.retrieve, plan, query, options)
    except Exception as exc:
        raise AnswerFailedError(str(exc)) from exc
    citations = [retrieval.citation(i, h) for i, h in enumerate(result.hits, start=1)]
    return {"queries": result.queries, "citations": await citation_links(db, citations)}


async def ask(
    db: AsyncSession, user: User, conversation_id: uuid.UUID, question: str, overrides: RetrievalSettings
) -> dict[str, Any]:
    """Answer one question in a conversation and store both messages.

    Raises:
        ConversationNotFoundError, InvalidSettingsError,
        AnswerFailedError: A model or service failed; nothing was saved.
    """
    conversation, _ = await _get(db, user, conversation_id)
    options = options_from(overrides)
    kb_id, is_first = conversation.kb_id, conversation.title == DEFAULT_TITLE
    turns = await recent_turns(db, conversation_id)
    plan = await load_plan(db, kb_id)
    await db.commit()  # end the read transaction before slow work

    started = time.perf_counter()
    try:
        standalone = await asyncio.to_thread(retrieval.condense_question, question, turns)
        result = await asyncio.to_thread(retrieval.retrieve, plan, standalone, options)
        answer = await asyncio.to_thread(retrieval.generate_answer, standalone, result.hits)
    except Exception as exc:
        log.exception("answering failed in conversation %s", conversation_id)
        raise AnswerFailedError(str(exc)) from exc
    latency_ms = int((time.perf_counter() - started) * 1000)

    citations = [retrieval.citation(i, h) for i, h in enumerate(result.hits, start=1)]
    user_message = Message(conversation_id=conversation_id, role="user", content=question)
    answer_message = Message(
        conversation_id=conversation_id, role="assistant", content=answer,
        details={
            "question": standalone,
            "queries": result.queries,
            "citations": citations,
            "model": settings.llm_model,
            "latency_ms": latency_ms,
            "settings": asdict(options),
        },
    )
    conversation, _ = await _get(db, user, conversation_id)
    if is_first and conversation.title == DEFAULT_TITLE:
        conversation.title = default_title(question)
    conversation.updated_at = func.now()
    db.add(user_message)
    await db.flush()  # question first, so it sorts before the answer
    db.add(answer_message)
    await db.commit()

    try:
        await get_memory().append(conversation_id, Turn(question=question, answer=answer))
    except Exception:
        log.warning("could not update the conversation cache")

    return {
        "conversation_id": conversation_id,
        "question": await _message_view(db, user_message),
        "answer": await _message_view(db, answer_message),
    }
