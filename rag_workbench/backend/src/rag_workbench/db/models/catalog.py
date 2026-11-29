"""Catalog: the components the backend supports, and the settings each accepts.

Rows are synced from the component classes at API startup (services/catalog.py),
so adding a component in code makes it appear here without a migration.

key            -> the name used in code and APIs, e.g. "bge-small"
config_schema  -> every setting a user may change, e.g.
                  {"batch_size": {"type": "integer", "default": 32, "minimum": 1}}
                  (server settings such as URLs and API keys are never listed)
is_default     -> pre-selected in the KB creation form (one per table)
is_active      -> False when the component was removed from code
"""

import uuid

from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text, UniqueConstraint, Uuid, false, func, true
from sqlalchemy.dialects.postgresql import ARRAY, JSONB  # postgres ARRAY supports .contains()

from ..base import Base


class EmbeddingModel(Base):
    __tablename__ = "embedding_models"

    embedding_model_id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    key                = Column(String(100), nullable=False)
    display_name       = Column(String(200), nullable=False)
    description        = Column(Text, nullable=False, default="")
    provider           = Column(String(50), nullable=False)   # "huggingface", "ollama"
    model_name         = Column(String(200), nullable=False)
    dimension          = Column(Integer, nullable=False)
    max_tokens         = Column(Integer, nullable=True)       # longest input the model reads
    tokenizer          = Column(String(200), nullable=True)   # HF tokenizer id, for the token splitter
    config_schema      = Column(JSONB, nullable=False, default=dict)
    is_default         = Column(Boolean, nullable=False, default=False, server_default=false())
    is_active          = Column(Boolean, nullable=False, default=True, server_default=true())
    created_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (UniqueConstraint("key", name="uq_embedding_model_key"),)


class VectorDatabase(Base):
    __tablename__ = "vector_databases"

    vector_database_id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    key                = Column(String(100), nullable=False)
    display_name       = Column(String(200), nullable=False)
    description        = Column(Text, nullable=False, default="")
    config_schema      = Column(JSONB, nullable=False, default=dict)
    is_default         = Column(Boolean, nullable=False, default=False, server_default=false())
    is_active          = Column(Boolean, nullable=False, default=True, server_default=true())
    created_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (UniqueConstraint("key", name="uq_vector_database_key"),)


class DocumentLoader(Base):
    __tablename__ = "document_loaders"

    document_loader_id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    key                = Column(String(100), nullable=False)
    display_name       = Column(String(200), nullable=False)
    description        = Column(Text, nullable=False, default="")
    file_types         = Column(ARRAY(String(20)), nullable=False)  # ["pdf"]
    config_schema      = Column(JSONB, nullable=False, default=dict)
    is_default         = Column(Boolean, nullable=False, default=False, server_default=false())
    is_active          = Column(Boolean, nullable=False, default=True, server_default=true())
    created_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at         = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (UniqueConstraint("key", name="uq_document_loader_key"),)


class Splitter(Base):
    __tablename__ = "splitters"

    splitter_id   = Column(Uuid, primary_key=True, default=uuid.uuid4)
    key           = Column(String(100), nullable=False)
    display_name  = Column(String(200), nullable=False)
    description   = Column(Text, nullable=False, default="")
    config_schema = Column(JSONB, nullable=False, default=dict)
    is_default    = Column(Boolean, nullable=False, default=False, server_default=false())
    is_active     = Column(Boolean, nullable=False, default=True, server_default=true())
    created_at    = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at    = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (UniqueConstraint("key", name="uq_splitter_key"),)
