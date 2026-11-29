from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass
class Hit:
    """One chunk found by retrieval.

    Attributes:
        chunk_id: Same id in Postgres (kb_chunks) and the vector database.
        text: Exact chunk text.
        score: Best cosine similarity (0-1) over all queries that found it;
            shown to users as the confidence.
        metadata: document_id, filename, page_number, chunk_index, ...
        found_by: Index of every query that found it (0 = the user's question).
        rank_score: The reranker's own score (e.g. RRF); only meaningful for ordering.
    """

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    found_by: list[int] = field(default_factory=list)
    rank_score: float = 0.0


class BaseQueryTransform(ABC):
    """Turn one question into the list of queries to search with.

    The first query must always be the question itself, so the user's own
    wording is never lost. Registered with @register("query_transform", name).
    """

    name: str = "base"
    needs_llm: ClassVar[bool] = False

    @abstractmethod
    def transform(self, question: str, count: int) -> list[str]:
        """Return [question, extra query 1, ...] with at most `count` extra queries."""
        ...


class BaseReranker(ABC):
    """Merge the per-query result lists into one ranked list.

    Registered with @register("reranker", name).
    """

    name: str = "base"

    @abstractmethod
    def rerank(self, question: str, results: list[list[Hit]], top_n: int) -> list[Hit]:
        """Args:
            question: The (standalone) question, for rerankers that read text.
            results: One list per query, best first (results[i] came from query i).
            top_n: How many hits to return.
        Returns:
            Unique hits, best first, each with found_by and rank_score filled in.
        """
        ...
