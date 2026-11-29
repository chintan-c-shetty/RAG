"""Semantic splitter with a topic-aware fake embedder (no model needed)."""

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from rag_workbench.core import build, get
from rag_workbench.embedders.base import BaseEmbedder

TOPICS = {"cat": 0, "kitten": 0, "dog": 0, "pet": 0, "bank": 1, "loan": 1, "interest": 1, "money": 1,
          "rain": 2, "storm": 2, "weather": 2}


class TopicEmbedder(BaseEmbedder):
    """Vector = how many words of each topic the text has; same topic -> similar vectors."""

    def embed_documents(self, texts):
        vectors = []
        for text in texts:
            v = [0.0, 0.0, 0.0]
            for word in text.lower().replace(".", " ").split():
                if word in TOPICS:
                    v[TOPICS[word]] += 1
            vectors.append(v)
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


PETS = "My cat sleeps all day. The kitten plays with the dog. Every pet needs care. "
MONEY = "The bank raised interest. A loan costs money. Interest on a loan adds up. "
WEATHER = "Heavy rain is coming. A storm warning was issued. The weather turns cold."
TEXT = PETS + MONEY + WEATHER


def splitter(**config):
    params = {"buffer_size": 0, "min_chunk_size": 0, "breakpoint_percentile": 75} | config
    return build("splitter", {"name": "semantic", "params": params}, embedder=TopicEmbedder())


def test_cuts_where_the_topic_changes():
    assert splitter().split_text(TEXT) == [PETS.strip(), MONEY.strip(), WEATHER]


def test_chunks_are_exact_slices_with_start_index():
    page = Document(page_content=TEXT, metadata={"page_number": 3, "document_id": "d1"})
    chunks = splitter().split_documents([page])
    assert len(chunks) == 3
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        assert TEXT[start:start + len(chunk.page_content)] == chunk.page_content
        assert (chunk.metadata["page_number"], chunk.metadata["document_id"]) == (3, "d1")


def test_long_topic_is_cut_again_to_fit_chunk_size():
    long_pets = " ".join(["My cat sleeps all day."] * 30)  # ~690 chars, one topic
    chunks = splitter(chunk_size=200).split_text(long_pets + " " + MONEY)
    assert all(len(c) <= 200 for c in chunks)
    assert len(chunks) > 3
    assert not any("cat" in c and "bank" in c for c in chunks)  # topics still separated


def test_small_chunks_are_merged():
    chunks = splitter(min_chunk_size=120).split_text(TEXT)  # each topic is < 120 chars
    assert len(chunks) < 3
    assert "".join(chunks).replace(" ", "") == TEXT.replace(" ", "")  # no text lost


def test_short_or_empty_text():
    s = splitter()
    assert s.split_text("") == []
    assert s.split_text("   \n\n  ") == []
    assert s.split_text("Just one sentence.") == ["Just one sentence."]


def test_needs_an_embedder_and_valid_settings():
    with pytest.raises(ValueError, match="needs the KB's embedder"):
        build("splitter", "semantic")
    with pytest.raises(ValidationError, match="min_chunk_size must be smaller"):
        get("splitter", "semantic").Config(min_chunk_size=500, chunk_size=400)
    with pytest.raises(ValidationError):
        get("splitter", "semantic").Config(breakpoint_percentile=100)
