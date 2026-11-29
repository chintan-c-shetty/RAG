from ..core.registry import register
from .base import BaseReranker, Hit


@register("reranker", "rrf")
class RRFReranker(BaseReranker):
    """Reciprocal Rank Fusion: chunks found by more queries, and ranked higher, win.

        rank_score(chunk) = sum over queries that found it of 1 / (k + rank)

    `k` (60, the usual value) stops a single first place from outweighing
    several good places. Needs no model, so it is fast.
    """

    def __init__(self, k: int = 60, **_):
        self.k = k

    def rerank(self, question: str, results: list[list[Hit]], top_n: int) -> list[Hit]:
        merged: dict[str, Hit] = {}
        for query_index, hits in enumerate(results):
            for rank, hit in enumerate(hits, start=1):
                best = merged.get(hit.chunk_id)
                if best is None:
                    best = merged[hit.chunk_id] = Hit(hit.chunk_id, hit.text, hit.score, dict(hit.metadata))
                best.score = max(best.score, hit.score)
                if query_index not in best.found_by:
                    best.found_by.append(query_index)
                best.rank_score += 1.0 / (self.k + rank)
        ranked = sorted(merged.values(), key=lambda h: (h.rank_score, h.score), reverse=True)
        return ranked[:top_n]
