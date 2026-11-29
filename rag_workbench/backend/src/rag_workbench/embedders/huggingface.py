from pydantic import Field

from ..config import settings
from ..core.component_config import ComponentConfig
from ..core.registry import register
from .base import BaseEmbedder


class HuggingFaceConfig(ComponentConfig):
    # The device (cpu/cuda) is a server setting (RAG_EMBEDDING_DEVICE), not a user one.
    batch_size: int = Field(32, ge=1, le=512, description="Chunks embedded per batch.")
    normalize: bool = Field(True, description="Scale vectors to length 1 (recommended for cosine).")


class HuggingFaceEmbedder(BaseEmbedder):
    """Runs a sentence-transformers model locally (generic, not registered).

    Subclasses set `model_name`, `dim` and `max_tokens` and are registered, so
    every embedder key means exactly one model.
    """

    provider = "huggingface"
    Config = HuggingFaceConfig

    def __init__(self, **config):
        if not type(self).model_name:
            raise TypeError("HuggingFaceEmbedder subclasses must set model_name")
        cfg = self.Config(**config)
        # Imported here: pulls in torch, which is slow and not needed to list the catalog.
        from langchain_huggingface import HuggingFaceEmbeddings

        self.config = cfg
        self.embeddings = HuggingFaceEmbeddings(
            model_name=type(self).model_name,
            model_kwargs={"device": settings.embedding_device},
            encode_kwargs={"batch_size": cfg.batch_size, "normalize_embeddings": cfg.normalize},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with the loaded model."""
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a query with the loaded model."""
        return self.embeddings.embed_query(text)


@register("embedder", "bge-small")
class BgeSmallEmbedder(HuggingFaceEmbedder):
    """BAAI bge-small-en-v1.5: small and fast, runs on CPU. Good default."""

    display_name = "BGE Small (English)"
    model_name = "BAAI/bge-small-en-v1.5"
    tokenizer = "BAAI/bge-small-en-v1.5"
    dim = 384
    max_tokens = 512
    is_default = True


@register("embedder", "mpnet")
class MpnetEmbedder(HuggingFaceEmbedder):
    """all-mpnet-base-v2: larger local model, often better recall than bge-small."""

    display_name = "MPNet Base v2"
    model_name = "sentence-transformers/all-mpnet-base-v2"
    tokenizer = "sentence-transformers/all-mpnet-base-v2"
    dim = 768
    max_tokens = 384  # max_seq_length in the model's sentence_bert_config.json
