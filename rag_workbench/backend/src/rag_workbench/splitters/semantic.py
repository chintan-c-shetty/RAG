"""Semantic splitter: cut where the topic changes, not every N characters.

How it works (per page):
    1. Split the text into sentences.
    2. Embed each sentence together with `buffer_size` neighbours on each side
       (a little context makes the comparison steadier).
    3. Distance between neighbours = 1 - cosine similarity. A distance above
       the `breakpoint_percentile` of all distances on the page = new topic.
    4. Merge chunks shorter than `min_chunk_size` into a neighbour.
    5. Any chunk longer than `chunk_size` is cut again by size (recursive
       rules), so every chunk fits the embedder.

Each chunk is an exact slice of the page text, and metadata["start_index"]
says where it starts, like the other splitters.

Basic on purpose (to improve later): sentences are found with a simple
regex (. ? ! or blank lines), and topics are not followed across pages.
"""

import re

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field, model_validator

from ..core.component_config import ComponentConfig
from ..core.registry import register
from .base import BaseSplitter

# End of a sentence (. ? ! followed by whitespace) or a paragraph break.
_SENTENCE_END = re.compile(r"(?<=[.?!])\s+|\n\s*\n")


class SemanticConfig(ComponentConfig):
    breakpoint_percentile: int = Field(
        95, ge=50, le=99,
        description="How big a topic change must be to start a new chunk. Higher = fewer, larger chunks.",
    )
    buffer_size: int = Field(
        1, ge=0, le=3, description="Neighbouring sentences on each side embedded with a sentence, for context."
    )
    min_chunk_size: int = Field(
        100, ge=0, le=2000, description="Chunks shorter than this many characters are merged into a neighbour."
    )
    chunk_size: int = Field(
        1000, ge=50, le=10000, description="Max characters per chunk; longer topics are cut again by size."
    )

    @model_validator(mode="after")
    def _min_below_max(self):
        if self.min_chunk_size >= self.chunk_size:
            raise ValueError("min_chunk_size must be smaller than chunk_size")
        return self


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of every non-empty sentence, in order."""
    spans, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    # Trim surrounding whitespace and drop empty pieces.
    trimmed = []
    for s, e in spans:
        piece = text[s:e]
        if piece.strip():
            lead = len(piece) - len(piece.lstrip())
            trail = len(piece) - len(piece.rstrip())
            trimmed.append((s + lead, e - trail))
    return trimmed


def _cosine_distances(vectors: list[list[float]]) -> np.ndarray:
    """1 - cosine similarity between each vector and the next."""
    m = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    m = m / np.where(norms == 0, 1, norms)
    return 1.0 - np.sum(m[:-1] * m[1:], axis=1)


@register("splitter", "semantic")
class SemanticSplitter(BaseSplitter):
    """Cut where the topic changes (uses the KB's embedder); long topics are cut again by size."""

    display_name = "Semantic (topic changes)"
    unit = "characters"
    needs = ("embedder",)
    Config = SemanticConfig

    def __init__(self, embedder=None, **config):
        if embedder is None:
            raise ValueError("the semantic splitter needs the KB's embedder")
        cfg = self.Config(**config)
        self.config = cfg
        self.embedder = embedder
        self.chunk_size = cfg.chunk_size
        self._by_size = RecursiveCharacterTextSplitter(
            chunk_size=cfg.chunk_size, chunk_overlap=0, add_start_index=True
        )

    # ---------- steps ----------

    def _topic_groups(self, text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Group sentences into (start, end) ranges, cutting at topic changes."""
        if len(spans) < 3:  # too few sentences to compare meaningfully
            return [(spans[0][0], spans[-1][1])]

        b = self.config.buffer_size
        windows = [
            text[spans[max(0, i - b)][0]: spans[min(len(spans) - 1, i + b)][1]] for i in range(len(spans))
        ]
        distances = _cosine_distances(self.embedder.embed_documents(windows))
        threshold = np.percentile(distances, self.config.breakpoint_percentile)

        groups, first = [], 0
        for i, distance in enumerate(distances):
            if distance > threshold:  # topic changes between sentence i and i+1
                groups.append((spans[first][0], spans[i][1]))
                first = i + 1
        groups.append((spans[first][0], spans[-1][1]))
        return groups

    def _merge_small(self, groups: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Merge groups shorter than min_chunk_size into the next one (or the previous, at the end)."""
        minimum, merged = self.config.min_chunk_size, []
        for start, end in groups:
            if merged and (merged[-1][1] - merged[-1][0]) < minimum and end - merged[-1][0] <= self.chunk_size:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        if len(merged) > 1 and (merged[-1][1] - merged[-1][0]) < minimum and merged[-1][1] - merged[-2][0] <= self.chunk_size:
            last = merged.pop()
            merged[-1] = (merged[-1][0], last[1])
        return merged

    def _split_with_offsets(self, text: str) -> list[tuple[str, int]]:
        """(chunk text, start offset in `text`) for one page."""
        spans = _sentence_spans(text)
        if not spans:
            return []
        pieces = []
        for start, end in self._merge_small(self._topic_groups(text, spans)):
            chunk = text[start:end]
            if len(chunk) <= self.chunk_size:
                pieces.append((chunk, start))
            else:  # one long topic: cut again by size
                for part in self._by_size.create_documents([chunk]):
                    pieces.append((part.page_content, start + part.metadata["start_index"]))
        return pieces

    # ---------- BaseSplitter ----------

    def split_text(self, text: str) -> list[str]:
        """Split a string at topic changes."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return [chunk for chunk, _ in self._split_with_offsets(text)]

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split pages at topic changes, keeping each page's metadata."""
        chunks = []
        for doc in documents:
            for text, start in self._split_with_offsets(doc.page_content):
                chunks.append(Document(page_content=text, metadata={**doc.metadata, "start_index": start}))
        return chunks
