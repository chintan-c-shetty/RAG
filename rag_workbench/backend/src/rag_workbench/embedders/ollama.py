from pydantic import Field

from ..config import settings
from ..core.component_config import ComponentConfig
from ..core.registry import register
from .base import BaseEmbedder


class OllamaConfig(ComponentConfig):
    # The server URL is a server setting (RAG_OLLAMA_URL), not a user one.
    keep_alive: int = Field(
        300, ge=0, le=86400, description="Seconds the model stays loaded after a call."
    )


class OllamaEmbedder(BaseEmbedder):
    """Calls a model served by an Ollama server (generic, not registered).

    Subclasses set `model_name`, `dim` and `max_tokens` and are registered.
    """

    provider = "ollama"
    Config = OllamaConfig

    def __init__(self, **config):
        if not type(self).model_name:
            raise TypeError("OllamaEmbedder subclasses must set model_name")
        cfg = self.Config(**config)
        from langchain_ollama import OllamaEmbeddings

        self.config = cfg
        self.embeddings = OllamaEmbeddings(
            model=type(self).model_name,
            base_url=settings.ollama_url,
            keep_alive=cfg.keep_alive,
            # Ollama silently cuts input at num_ctx; make that match max_tokens.
            num_ctx=type(self).max_tokens,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks through Ollama."""
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a query through Ollama."""
        return self.embeddings.embed_query(text)


@register("embedder", "qwen3-embedding")
class Qwen3Embedder(OllamaEmbedder):
    """Qwen3-Embedding 0.6B via Ollama: multilingual, largest vectors of the three."""

    display_name = "Qwen3 Embedding 0.6B (Ollama)"
    model_name = "qwen3-embedding:0.6b"
    tokenizer = "Qwen/Qwen3-Embedding-0.6B"
    dim = 1024
    max_tokens = 8192  # the model accepts 32k; 8k keeps memory use reasonable
