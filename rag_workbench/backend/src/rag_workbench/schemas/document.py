import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: uuid.UUID
    kb_id: uuid.UUID
    kb_name: str
    filename: str
    file_type: str
    file_size: int = Field(description="Bytes.")
    status: str = Field(description="uploaded | processing | indexed | failed")
    chunk_count: int
    created_at: datetime = Field(description="When it was uploaded.")
    indexed_at: datetime | None


class DocumentDetail(DocumentSummary):
    file_hash: str = Field(description="sha256 of the file content; unique within a KB.")
    ingest_config: dict[str, Any] | None = Field(
        description="How this file was chunked and embedded (loader, splitter, chunk_size, ...)."
    )
    error: str | None = Field(description="Why ingestion failed, if status is 'failed'.")
    updated_at: datetime


class DocumentPage(BaseModel):
    items: list[DocumentSummary]
    total: int
    limit: int
    offset: int


class ChunkRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    chunk_id: uuid.UUID = Field(description="Same id as the point in the vector database.")
    chunk_index: int
    page_number: int | None
    text: str = Field(description="Exact text that was embedded.")
    char_count: int
    token_count: int | None
    start_char: int | None
    end_char: int | None
    metadata: dict[str, Any] = Field(validation_alias="chunk_metadata")


class ChunkPage(BaseModel):
    document_id: uuid.UUID
    items: list[ChunkRead]
    total: int
    limit: int
    offset: int


class ChunkDetail(ChunkRead):
    document_id: uuid.UUID
    previous_index: int | None = Field(description="Index of the chunk before this one, if any.")
    next_index: int | None = Field(description="Index of the chunk after this one, if any.")
