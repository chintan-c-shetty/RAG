import uuid

from sqlalchemy import Column, DateTime, ForeignKey, ForeignKeyConstraint, Integer, Text, UniqueConstraint, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from ..base import Base


class Chunk(Base):
    """One chunk of an uploaded document, exactly as it was embedded.

    chunk_id is also the point id in the vector database, so a row and its
    vector always match.
    """

    __tablename__ = "kb_chunks"

    chunk_id       = Column(Uuid, primary_key=True, default=uuid.uuid4)
    kb_id          = Column(Uuid, ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE", name="fk_kb_id"), nullable=False, index=True)
    document_id    = Column(Uuid, nullable=False, index=True)
    chunk_index    = Column(Integer, nullable=False)   # 0, 1, 2, ... within the document
    page_number    = Column(Integer, nullable=True)
    text           = Column(Text, nullable=False)      # exact text that was embedded
    char_count     = Column(Integer, nullable=False)
    token_count    = Column(Integer, nullable=True)
    start_char     = Column(Integer, nullable=True)    # offset within the page text
    end_char       = Column(Integer, nullable=True)
    # The DB column is "metadata"; that name is reserved on SQLAlchemy models,
    # so in Python it is chunk_metadata.
    chunk_metadata = Column("metadata", JSONB, nullable=False, default=dict)
    created_at     = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunk_document_index"),
        # (document_id, kb_id) together: a chunk's kb_id always equals its document's.
        ForeignKeyConstraint(
            ["document_id", "kb_id"], ["kb_documents.document_id", "kb_documents.kb_id"],
            ondelete="CASCADE", name="fk_chunk_document",
        ),
    )
