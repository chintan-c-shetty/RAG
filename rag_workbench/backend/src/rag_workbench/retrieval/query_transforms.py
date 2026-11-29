import re

from ..core.registry import register
from .base import BaseQueryTransform
from .prompts import MULTI_QUERY

_NUMBERING = re.compile(r"^\s*(?:[-*•]|\d+[.)]|q\d+[:.)])\s*", re.IGNORECASE)


@register("query_transform", "none")
class NoTransform(BaseQueryTransform):
    """Search with the question only."""

    def __init__(self, **_):
        pass

    def transform(self, question: str, count: int) -> list[str]:
        return [question]


@register("query_transform", "multi_query")
class MultiQueryTransform(BaseQueryTransform):
    """Ask the LLM for differently worded queries; search with all of them.

    Different wordings find chunks that one phrasing would miss. If the LLM
    fails or returns nothing usable, only the question is used.
    """

    needs_llm = True

    def __init__(self, llm=None, **_):
        if llm is None:
            raise ValueError("multi_query needs an llm")
        self.llm = llm

    def transform(self, question: str, count: int) -> list[str]:
        queries = [question]
        if count <= 0:
            return queries
        try:
            reply = self.llm.generate(MULTI_QUERY.format(count=count, question=question))
        except Exception:
            return queries
        seen = {question.strip().lower()}
        for line in reply.splitlines():
            query = _NUMBERING.sub("", line).strip().strip('"').strip()
            if query and query.lower() not in seen:
                seen.add(query.lower())
                queries.append(query)
            if len(queries) == count + 1:
                break
        return queries
