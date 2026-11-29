from abc import ABC, abstractmethod
from typing import ClassVar

from langchain_core.documents import Document

from ..core.component_config import ComponentConfig

# Metadata key that links a chunk to its row in the `documents` table.
DOCUMENT_ID_KEY = "document_id"


class BaseVectorStore(ABC):
    """Contract that every vector store must follow.

    Subclasses wrap one vector database and are registered with
    @register("vectorstore", "<name>"). One instance works on one collection
    (= one index); server-level operations are also included.

    Scores returned by search_with_scores are cosine similarity scores
    (higher = more similar), whatever the backend stores internally.
    """

    name: str = "base"
    display_name: ClassVar[str] = ""
    provider: ClassVar[str | None] = None
    is_default: ClassVar[bool] = False
    Config: ClassVar[type[ComponentConfig]] = ComponentConfig

    # ---------- write ----------

    @abstractmethod
    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        """Store chunks; an existing id is overwritten, not duplicated.

        Args:
            documents: Chunks to embed and store.
            ids: One stable id per chunk, same order as documents.
        Raises:
            ValueError: If documents and ids have different lengths.
        """
        ...

    # ---------- read ----------

    @abstractmethod
    def search(self, query: str, k: int = 3) -> list[Document]:
        """Find the chunks most similar to a query, most similar first."""
        ...

    @abstractmethod
    def search_with_scores(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        """Same as search, plus the cosine similarity score, highest first."""
        ...

    @abstractmethod
    def get_by_ids(self, ids: list[str]) -> list[Document]:
        """Fetch stored chunks by id; missing ids are skipped."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Return the number of chunks in this collection."""
        ...

    # ---------- delete ----------

    @abstractmethod
    def delete_by_ids(self, ids: list[str]) -> None:
        """Delete selected chunks; unknown ids are ignored."""
        ...

    @abstractmethod
    def delete_by_document(self, document_id: str) -> None:
        """Delete every chunk whose metadata["document_id"] matches.

        Used when a document is re-uploaded or deleted.
        """
        ...

    @abstractmethod
    def delete_collection(self) -> None:
        """Delete this collection and all its chunks."""
        ...

    # ---------- without an embedder ----------
    # Deleting needs no embedding model, so these skip loading one.

    @classmethod
    @abstractmethod
    def remove_document(cls, collection_name: str, document_id: str) -> None:
        """Delete a document's chunks; a missing collection is not an error."""
        ...

    @classmethod
    @abstractmethod
    def remove_collection(cls, collection_name: str) -> None:
        """Delete a whole collection; a missing collection is not an error."""
        ...

    # ---------- server level ----------

    @abstractmethod
    def list_collections(self) -> list[str]:
        """Return the names of all collections on the server."""
        ...

    @abstractmethod
    def delete_all_collections(self, confirm: bool = False) -> list[str]:
        """Delete every collection on the server.

        Raises:
            ValueError: If confirm is not True.
        """
        ...
