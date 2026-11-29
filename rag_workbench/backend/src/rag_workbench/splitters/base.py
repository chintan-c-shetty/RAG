from abc import ABC, abstractmethod
from typing import ClassVar

from langchain_core.documents import Document
from pydantic import model_validator

from ..core.component_config import ComponentConfig


class ChunkingConfig(ComponentConfig):
    """Shared rule for splitter settings: overlap must be smaller than the chunk."""

    chunk_size: int
    chunk_overlap: int

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class BaseSplitter(ABC):
    """Contract that every splitter must follow.

    Subclasses wrap one splitting strategy and are registered with
    @register("splitter", "<name>"). Chunks keep the metadata of the page
    they came from.
    """

    name: str = "base"
    display_name: ClassVar[str] = ""
    is_default: ClassVar[bool] = False
    # "characters" or "tokens": what chunk_size counts (used for the limits).
    unit: ClassVar[str] = "characters"
    # What the splitter must be given at build time from the KB's embedder:
    # "tokenizer_name" (its tokenizer id) and/or "embedder" (the model itself).
    needs: ClassVar[tuple[str, ...]] = ()
    Config: ClassVar[type[ComponentConfig]] = ComponentConfig

    # ---------- must implement ----------

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split one plain string into chunks, in reading order."""
        ...

    @abstractmethod
    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split pages into chunks, keeping each page's metadata."""
        ...

    # ---------- shared (already works for every subclass) ----------
    # NOTE: copied from rag_app; ingestion will replace this id scheme.

    def split_with_ids(self, documents: list[Document]) -> tuple[list[Document], list[str]]:
        """Split pages and give every chunk a stable id "source:page:index".

        Raises:
            KeyError: If a page has no "source" or "page" metadata.
        """
        chunks = self.split_documents(documents)
        ids: list[str] = []
        previous_source = None
        previous_page = None
        chunk_index = 0

        for chunk in chunks:
            source = chunk.metadata["source"]
            page = chunk.metadata["page"]

            # Reset index when source or page changes.
            if (source, page) != (previous_source, previous_page):
                chunk_index = 0
                previous_source = source
                previous_page = page

            chunk_id = f"{source}:{page}:{chunk_index}"
            chunk.metadata["id"] = chunk_id
            ids.append(chunk_id)
            chunk_index += 1

        return chunks, ids
