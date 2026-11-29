"""Conversations with a knowledge base, and their messages.

conversations: one chat; belongs to one user and one KB (chosen at the start).
messages:      one row per message, questions and answers alternating.
               `details` is filled for answers only:
                 {"queries": [...], "citations": [...], "model": "...",
                  "latency_ms": 1234, "settings": {...}}
               Citations keep document_id + page, not links: links expire, so
               a fresh one is made whenever the conversation is shown.
"""

import uuid

from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Index, String, Text, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from ..base import Base

MESSAGE_ROLES = ("user", "assistant")


class Conversation(Base):
    __tablename__ = "conversations"

    conversation_id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id         = Column(Uuid, ForeignKey("users.user_id", ondelete="CASCADE", name="fk_conversation_user"), nullable=False)
    kb_id           = Column(Uuid, ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE", name="fk_conversation_kb"), nullable=False, index=True)
    title           = Column(String(200), nullable=False)
    created_at      = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at      = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    kb       = relationship("KnowledgeBase")
    messages = relationship("Message", back_populates="conversation", order_by="Message.created_at",
                            cascade="all, delete-orphan", passive_deletes=True)

    __table_args__ = (
        Index("ix_conversations_user_updated", "user_id", "updated_at"),  # "my recent conversations"
    )


class Message(Base):
    __tablename__ = "messages"

    message_id      = Column(Uuid, primary_key=True, default=uuid.uuid4)
    conversation_id = Column(Uuid, ForeignKey("conversations.conversation_id", ondelete="CASCADE", name="fk_message_conversation"), nullable=False)
    role            = Column(String(20), nullable=False)
    content         = Column(Text, nullable=False)
    details         = Column(JSONB, nullable=True)
    created_at      = Column(DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp())

    conversation = relationship("Conversation", back_populates="messages")

    __table_args__ = (
        CheckConstraint(f"role IN {MESSAGE_ROLES}", name="ck_message_role"),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
    )
