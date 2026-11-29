from abc import abstractmethod
from typing import ClassVar

from langchain_core.embeddings import Embeddings

from ..core.component_config import ComponentConfig


class BaseEmbedder(Embeddings):
    """Contract that every embedder must follow.

    A registered embedder is one fixed model, so the embedder key saved on a
    KB fully identifies the vector space.

    Class attributes (read by the catalog without loading the model):
        display_name: Name shown to users.
        provider: Where it runs ("huggingface", "ollama", ...).
        model_name: Model id.
        dim: Vector size.
        max_tokens: Longest input the model reads; text beyond it is cut off.
            Chunk sizes are limited by this (see services/kb_rules.py).
        tokenizer: Hugging Face id of the model's tokenizer, used by the token
            splitter to count tokens exactly like the model does. None = unknown.
        is_default: Pre-selected in the KB creation form.
        Config: Settings the user may change (see core/component_config.py).
    """

    name: str = "base"
    display_name: ClassVar[str] = ""
    provider: ClassVar[str | None] = None
    model_name: ClassVar[str | None] = None
    dim: ClassVar[int | None] = None
    max_tokens: ClassVar[int | None] = None
    tokenizer: ClassVar[str | None] = None
    is_default: ClassVar[bool] = False
    Config: ClassVar[type[ComponentConfig]] = ComponentConfig

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many document chunks.

        Args:
            texts: Chunk texts to embed.
        Returns:
            One vector per text, in the same order.
        """
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query.

        Args:
            text: The user's question.
        Returns:
            One vector.
        """
        ...
