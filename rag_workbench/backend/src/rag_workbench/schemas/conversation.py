import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class RetrievalSettings(BaseModel):
    """Optional per-request overrides; anything left out uses the server defaults."""

    model_config = ConfigDict(extra="forbid")

    query_transform: str | None = Field(None, description="'multi_query' (default) or 'none'.")
    extra_queries: int | None = Field(None, ge=0, le=5, description="Queries generated besides the question.")
    k_per_query: int | None = Field(None, ge=1, le=20, description="Chunks fetched for each query.")
    top_n: int | None = Field(None, ge=1, le=10, description="Citations returned after re-ranking.")
    min_score: float | None = Field(None, ge=0, le=1, description="Chunks below this similarity are not used.")


class Citation(BaseModel):
    rank: int = Field(description="1 = best. The answer cites it as [rank].")
    score: float = Field(description="Confidence: best cosine similarity (0-1) over all queries.")
    found_by: list[int] = Field(description="Indexes into `queries` that found this chunk (0 = the question).")
    filename: str | None
    page_number: int | None
    text: str = Field(description="Exact chunk text.")
    url: str | None = Field(description="Temporary link that opens the PDF at this page. Null if the document was deleted.")
    url_expires_in: int | None = Field(description="Seconds until `url` stops working.")
    document_id: uuid.UUID | None
    chunk_id: str
    chunk_index: int | None


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Question
    settings: RetrievalSettings = Field(default_factory=RetrievalSettings)


class SearchResponse(BaseModel):
    queries: list[str] = Field(description="queries[0] is your query; the rest were generated.")
    citations: list[Citation]


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kb_id: uuid.UUID = Field(description="The knowledge base this conversation asks. Fixed for the conversation.")
    title: Title | None = Field(None, description="Defaults to the first question.")


class ConversationUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Title


class ConversationSummary(BaseModel):
    conversation_id: uuid.UUID
    kb_id: uuid.UUID
    kb_name: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class MessageRead(BaseModel):
    message_id: uuid.UUID
    role: str = Field(description="user | assistant")
    content: str
    created_at: datetime
    # answers only
    question: str | None = Field(None, description="Standalone question that was searched (follow-ups are rewritten).")
    queries: list[str] | None = None
    citations: list[Citation] | None = None
    model: str | None = None
    latency_ms: int | None = None


class ConversationDetail(ConversationSummary):
    messages: list[MessageRead]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Question
    settings: RetrievalSettings = Field(default_factory=RetrievalSettings)


class AskResponse(BaseModel):
    conversation_id: uuid.UUID
    question: MessageRead
    answer: MessageRead


def default_title(question: str) -> str:
    question = " ".join(question.split())
    return question if len(question) <= 80 else question[:77] + "..."


DEFAULT_TITLE = "New conversation"
