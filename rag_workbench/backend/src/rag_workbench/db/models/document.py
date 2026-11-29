import uuid

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from ..base import Base

DOCUMENT_STATUSES = ("uploaded", "processing", "indexed", "failed")


class Document(Base):
    """A file uploaded to a KB; a sync moves it through the statuses.

    uploaded -> processing -> indexed   (or failed, with `error`)
    The file itself lives in MinIO at `storage_path` (see storage.py).
    Within one KB a file's content (file_hash) is unique; filenames may repeat.
    """

    __tablename__ = "kb_documents"

    document_id   = Column(Uuid, primary_key=True, default=uuid.uuid4)
    kb_id         = Column(Uuid, ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE", name="fk_kb_id"), nullable=False, index=True)
    uploaded_by   = Column(Uuid, ForeignKey("users.user_id", ondelete="CASCADE", name="fk_uploaded_by"), nullable=False, index=True)
    filename      = Column(String(500), nullable=False)
    file_type     = Column(String(20), nullable=False)    # "pdf"
    file_size     = Column(BigInteger, nullable=False)     # bytes
    file_hash     = Column(String(64), nullable=False)    # sha256, detects changed re-uploads
    storage_path  = Column(String(1000), nullable=False)  # MinIO object key
    status        = Column(String(20), nullable=False, default="uploaded")
    error         = Column(Text, nullable=True)
    # How this file was chunked and embedded (loader, splitter, chunk_size, ...).
    # A snapshot, because the KB's config may change later. Shown to the user,
    # so it must NOT contain secrets (passwords, API keys).
    ingest_config = Column(JSONB, nullable=True)
    chunk_count   = Column(Integer, nullable=False, default=0, server_default="0")
    indexed_at    = Column(DateTime(timezone=True), nullable=True)
    created_at    = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at    = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    kb       = relationship("KnowledgeBase", back_populates="documents")
    uploader = relationship("User")
    chunks   = relationship("Chunk", back_populates="document", order_by="Chunk.chunk_index",
                            cascade="all, delete-orphan", passive_deletes=True)

    __table_args__ = (
        UniqueConstraint("kb_id", "file_hash", name="uq_document_kb_hash"),  # same content twice in one KB: no
        UniqueConstraint("document_id", "kb_id", name="uq_document_id_kb"),  # target of kb_chunks' composite FK
        CheckConstraint(f"status IN {DOCUMENT_STATUSES}", name="ck_document_status"),
    )
