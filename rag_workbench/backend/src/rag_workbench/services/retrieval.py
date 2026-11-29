"""Retrieval + answer generation for one KB.

    question --(follow-up? rewrite with recent turns)--> standalone question
             --query_transform (multi_query)--> [q0 = question, q1, q2, q3]
             --vector search, k per query--> one ranked list per query
             --reranker (rrf)--> unique chunks, best first
             --drop score < min_score, keep top_n--> citations
             --LLM with numbered sources--> answer citing [1]..[n]

Every step is a registered component chosen by name (settings or request),
so adding "hyde" or a cross-encoder reranker needs no change here.
All functions here are synchronous and slow (models, network): call them
with asyncio.to_thread from async code.
"""

import json
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from ..config import settings
from ..core.registry import build, get
from ..retrieval import Hit
from ..retrieval.prompts import ANSWER_SYSTEM, ANSWER_USER, CONDENSE_QUESTION, NOT_FOUND
from .ingestion import Plan
from .memory import Turn


@dataclass
class RetrievalOptions:
    query_transform: str = field(default_factory=lambda: settings.retrieval_query_transform)
    reranker: str = field(default_factory=lambda: settings.retrieval_reranker)
    extra_queries: int = field(default_factory=lambda: settings.retrieval_extra_queries)
    k_per_query: int = field(default_factory=lambda: settings.retrieval_k_per_query)
    top_n: int = field(default_factory=lambda: settings.retrieval_top_n)
    min_score: float = field(default_factory=lambda: settings.retrieval_min_score)


@dataclass
class RetrievalResult:
    question: str            # the standalone question that was searched
    queries: list[str]       # queries[0] == question
    hits: list[Hit]          # best first, at most top_n, all >= min_score


# ---------- shared, slow-to-build components ----------

_embedders: dict[str, Any] = {}
_embedders_lock = threading.Lock()


def cached_embedder(key: str, config: dict) -> Any:
    """Load each (embedder, settings) once per process; models take seconds to load."""
    cache_key = f"{key}:{json.dumps(config, sort_keys=True)}"
    with _embedders_lock:
        if cache_key not in _embedders:
            _embedders[cache_key] = build("embedder", {"name": key, "params": config})
        return _embedders[cache_key]


@lru_cache
def get_llm() -> Any:
    return build(
        "llm", "ollama",
        model_name=settings.llm_model,
        base_url=settings.llm_url,
        num_ctx=settings.llm_num_ctx,
        num_predict=settings.llm_max_output_tokens,
        reasoning=settings.llm_reasoning or None,
        timeout=settings.llm_timeout,
    )


# ---------- steps ----------


def condense_question(question: str, turns: list[Turn], llm=None) -> str:
    """Rewrite a follow-up into a self-contained question using recent turns.

    Without history, or if the LLM fails or rambles, the question is used as-is.
    """
    if not turns:
        return question
    history = "\n".join(f"User: {t.question}\nAssistant: {t.answer}" for t in turns)
    try:
        rewritten = (llm or get_llm()).generate(CONDENSE_QUESTION.format(history=history, question=question)).strip()
    except Exception:
        return question
    rewritten = rewritten.strip('"').strip()
    if not rewritten or len(rewritten) > max(300, 4 * len(question)):
        return question
    return rewritten


def retrieve(plan: Plan, question: str, options: RetrievalOptions, llm=None) -> RetrievalResult:
    """Search the KB with every query, merge with the reranker, keep the best."""
    embedder = cached_embedder(*plan.embedder)
    store = build(
        "vectorstore", {"name": plan.vector_db[0], "params": plan.vector_db[1]},
        embedder=embedder, collection_name=plan.collection_name,
    )

    transform_cls = get("query_transform", options.query_transform)
    transform = build("query_transform", options.query_transform,
                      **({"llm": llm or get_llm()} if transform_cls.needs_llm else {}))
    queries = transform.transform(question, options.extra_queries)

    per_query = [
        [
            Hit(chunk_id=str(doc.metadata.get("chunk_id") or doc.id), text=doc.page_content,
                score=float(score), metadata=dict(doc.metadata))
            for doc, score in store.search_with_scores(query, k=options.k_per_query)
        ]
        for query in queries
    ]
    reranker = build("reranker", options.reranker)
    ranked = reranker.rerank(question, per_query, top_n=len({h.chunk_id for hits in per_query for h in hits}))
    hits = [h for h in ranked if h.score >= options.min_score][: options.top_n]
    return RetrievalResult(question=question, queries=queries, hits=hits)


def generate_answer(question: str, hits: list[Hit], llm=None) -> str:
    """Answer from the numbered hits only; a fixed reply when nothing was found."""
    if not hits:
        return NOT_FOUND
    sources = "\n\n".join(
        f"[{i}] ({h.metadata.get('filename', '?')}, page {h.metadata.get('page_number', '?')})\n{h.text}"
        for i, h in enumerate(hits, start=1)
    )
    answer = (llm or get_llm()).generate(
        ANSWER_USER.format(sources=sources, question=question),
        system=ANSWER_SYSTEM.format(not_found=NOT_FOUND),
    )
    return answer.strip() or NOT_FOUND


def citation(rank: int, hit: Hit) -> dict[str, Any]:
    """What is stored (and returned) for one cited chunk. No link: links expire."""
    m = hit.metadata
    return {
        "rank": rank,
        "score": round(hit.score, 4),
        "rank_score": round(hit.rank_score, 6),
        "found_by": sorted(hit.found_by),
        "chunk_id": hit.chunk_id,
        "document_id": m.get("document_id"),
        "filename": m.get("filename"),
        "page_number": m.get("page_number"),
        "chunk_index": m.get("chunk_index"),
        "text": hit.text,
    }
