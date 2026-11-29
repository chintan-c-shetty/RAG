"""A user's knowledge bases and the components + settings chosen for each.

Every KB has its own config rows, so KBs of the same user can differ freely.
`config` holds the values the user chose, validated against the component's
config_schema before saving (with every default filled in).

Lifecycle (`status`):
    draft      -> created; settings can still be changed; documents can be uploaded
    processing -> a sync is running (chunk + embed + store, one document at a time)
    ready      -> the last sync finished (some documents may have failed; see them)
    failed     -> the last sync stopped on an error (see sync_error); sync again
Settings are locked as soon as the first sync starts.
"""

import uuid

from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Index, String, Text, UniqueConstraint, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from ..base import Base

KB_STATUSES = ("draft", "processing", "ready", "failed")

# Parent side of a one-to-many/one-to-one: deleting the parent deletes the children.
_OWNS = {"cascade": "all, delete-orphan", "passive_deletes": True}


class KnowledgeBase(Base):
    __tablename__ = "knowledge_bases"

    kb_id       = Column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id     = Column(Uuid, ForeignKey("users.user_id", ondelete="CASCADE", name="fk_user_id"), nullable=False, index=True)
    name        = Column(String(200), nullable=False)
    description = Column(Text, nullable=False, default="")
    status      = Column(String(20), nullable=False, default="draft", server_default="draft")
    sync_error  = Column(Text, nullable=True)                       # why the last sync stopped
    sync_started_at = Column(DateTime(timezone=True), nullable=True)
    last_synced_at  = Column(DateTime(timezone=True), nullable=True)  # last sync that finished
    created_at  = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at  = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    user            = relationship("User", back_populates="knowledge_bases")
    embedder_config = relationship("KBEmbedderConfig", back_populates="kb", uselist=False, **_OWNS)
    vectordb_config = relationship("KBVectorDBConfig", back_populates="kb", uselist=False, **_OWNS)
    splitter_config = relationship("KBSplitterConfig", back_populates="kb", uselist=False, **_OWNS)
    loader_config   = relationship("KBLoaderConfig", back_populates="kb", uselist=False, **_OWNS)
    documents       = relationship("Document", back_populates="kb", **_OWNS)

    __table_args__ = (
        # "HR" and "hr" count as the same name for one user.
        Index("uq_kb_user_name_ci", "user_id", func.lower(name), unique=True),
        CheckConstraint(f"status IN {KB_STATUSES}", name="ck_kb_status"),
    )

    @property
    def is_editable(self) -> bool:
        """Settings can change only before the first sync."""
        return self.status == "draft"


class KBEmbedderConfig(Base):
    """The one embedding model a KB uses, with the user's settings."""

    __tablename__ = "kb_embedder_configs"

    kb_id              = Column(Uuid, ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE", name="fk_kb_id"), primary_key=True)
    embedding_model_id = Column(Uuid, ForeignKey("embedding_models.embedding_model_id", ondelete="RESTRICT", name="fk_embedding_model_id"), nullable=False, index=True)
    config             = Column(JSONB, nullable=False, default=dict)
    created_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    kb              = relationship("KnowledgeBase", back_populates="embedder_config")
    embedding_model = relationship("EmbeddingModel")


class KBVectorDBConfig(Base):
    """The one vector database a KB uses, with the user's settings."""

    __tablename__ = "kb_vectordb_configs"

    kb_id              = Column(Uuid, ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE", name="fk_kb_id"), primary_key=True)
    vector_database_id = Column(Uuid, ForeignKey("vector_databases.vector_database_id", ondelete="RESTRICT", name="fk_vector_database_id"), nullable=False, index=True)
    config             = Column(JSONB, nullable=False, default=dict)
    collection_name    = Column(String(200), nullable=False)
    created_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    kb              = relationship("KnowledgeBase", back_populates="vectordb_config")
    vector_database = relationship("VectorDatabase")

    __table_args__ = (UniqueConstraint("collection_name", name="uq_collection_name"),)


class KBSplitterConfig(Base):
    """How a KB chunks its documents (splitter + chunk size/overlap)."""

    __tablename__ = "kb_splitter_configs"

    kb_id       = Column(Uuid, ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE", name="fk_kb_id"), primary_key=True)
    splitter_id = Column(Uuid, ForeignKey("splitters.splitter_id", ondelete="RESTRICT", name="fk_splitter_id"), nullable=False, index=True)
    config      = Column(JSONB, nullable=False, default=dict)
    created_at  = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at  = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    kb       = relationship("KnowledgeBase", back_populates="splitter_config")
    splitter = relationship("Splitter")


class KBLoaderConfig(Base):
    """The one loader a KB uses to read its files (PDF only for now)."""

    __tablename__ = "kb_loader_configs"

    kb_loader_config_id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    kb_id               = Column(Uuid, ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE", name="fk_kb_id"), nullable=False)
    document_loader_id  = Column(Uuid, ForeignKey("document_loaders.document_loader_id", ondelete="RESTRICT", name="fk_document_loader_id"), nullable=False, index=True)
    config              = Column(JSONB, nullable=False, default=dict)
    created_at          = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at          = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    kb              = relationship("KnowledgeBase", back_populates="loader_config")
    document_loader = relationship("DocumentLoader")

    __table_args__ = (UniqueConstraint("kb_id", name="uq_kb_loader"),)  # one loader per KB
