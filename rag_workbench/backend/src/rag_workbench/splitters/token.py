from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field

from ..core.registry import register
from .base import BaseSplitter, ChunkingConfig


class TokenConfig(ChunkingConfig):
    # No tokenizer setting: it always comes from the KB's embedder, so token
    # counts match what the model reads.
    chunk_size: int = Field(256, ge=16, le=8192, description="Max tokens per chunk.")
    chunk_overlap: int = Field(
        32, ge=0, le=4096, description="Tokens repeated between neighbouring chunks (< chunk_size)."
    )


@register("splitter", "token")
class TokenSplitter(BaseSplitter):
    """Same rules as recursive, but size measured in model tokens.

    Guarantees chunks fit the embedder's token limit. Built with the KB
    embedder's tokenizer: build("splitter", spec, tokenizer_name=embedder.tokenizer).
    """

    display_name = "Recursive (tokens)"
    unit = "tokens"
    needs = ("tokenizer_name",)
    Config = TokenConfig

    def __init__(self, tokenizer_name: str | None = None, **config):
        if not tokenizer_name:
            raise ValueError("the token splitter needs the embedder's tokenizer_name")
        cfg = self.Config(**config)
        from transformers import AutoTokenizer  # heavy; import only when used

        self.config = cfg
        self.tokenizer_name = tokenizer_name
        self.chunk_size = cfg.chunk_size
        self.chunk_overlap = cfg.chunk_overlap
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self.tokenizer,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            add_start_index=True,
        )

    def split_text(self, text):
        """Split a string by tokens."""
        if not text:
            return []
        return self.splitter.split_text(text)

    def split_documents(self, documents):
        """Split pages by tokens."""
        if not documents:
            return []
        return self.splitter.split_documents(documents)
