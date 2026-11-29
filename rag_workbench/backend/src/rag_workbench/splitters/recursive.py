from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field

from ..core.registry import register
from .base import BaseSplitter, ChunkingConfig


class RecursiveConfig(ChunkingConfig):
    chunk_size: int = Field(800, ge=50, le=10000, description="Max characters per chunk.")
    chunk_overlap: int = Field(
        80, ge=0, le=5000, description="Characters repeated between neighbouring chunks (< chunk_size)."
    )


@register("splitter", "recursive")
class RecursiveSplitter(BaseSplitter):
    """Split by paragraphs, then lines, then words; size in characters (default)."""

    display_name = "Recursive (characters)"
    is_default = True
    unit = "characters"
    Config = RecursiveConfig

    def __init__(self, **config):
        cfg = self.Config(**config)
        self.config = cfg
        self.chunk_size = cfg.chunk_size
        self.chunk_overlap = cfg.chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            add_start_index=True,  # metadata["start_index"] = where the chunk starts in the page
        )

    def split_text(self, text):
        """Split a string by characters."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self.splitter.split_text(text)

    def split_documents(self, documents):
        """Split pages by characters."""
        return self.splitter.split_documents(documents)
