import uuid

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from ..config import settings
from ..core.component_config import ComponentConfig
from ..core.registry import register
from .base import DOCUMENT_ID_KEY, BaseVectorStore

# LangChain nests metadata under "metadata" in the payload.
DOC_FILTER_KEY = f"metadata.{DOCUMENT_ID_KEY}"


class QdrantConfig(ComponentConfig):
    """Nothing for the user to set: we host Qdrant. URL, API key and timeout
    are server settings (RAG_QDRANT_URL, RAG_QDRANT_API_KEY, RAG_QDRANT_TIMEOUT)."""


def _client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=settings.qdrant_timeout)


@register("vectorstore", "qdrant")
class QdrantStore(BaseVectorStore):
    """Qdrant server: fast filtering, production-ready (default).

    How a chunk is stored (one chunk = one Qdrant "point"):
        id      -> UUID made from the chunk id (see _to_uuid)
        vector  -> embedder.embed_documents([chunk.page_content])[0]
        payload -> {"page_content": "...", "metadata": {"document_id": ..., "page": ..., ...}}

    Args:
        embedder: Any BaseEmbedder; its vector size fixes the collection size.
        collection_name: Qdrant collection to use (created if missing).
        **config: Settings from QdrantConfig (none today).
    Raises:
        QdrantVectorStoreError: If the collection exists but was built with a
            different vector size (i.e. a different embedding model).
    """

    display_name = "Qdrant"
    provider = "qdrant"
    is_default = True
    Config = QdrantConfig

    def __init__(self, embedder, collection_name: str, **config):
        cfg = self.Config(**config)
        from langchain_qdrant import QdrantVectorStore

        self.config = cfg
        self.collection_name = collection_name
        self.client = _client()

        # 1. Create the collection on first use, sized from the embedder.
        if not self.client.collection_exists(collection_name):
            vector_size = embedder.dim or len(embedder.embed_query("dimension probe"))
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,  # higher score = more similar
                ),
            )

        # 2. Index metadata.document_id so per-document deletes stay fast.
        payload_schema = self.client.get_collection(collection_name).payload_schema
        if DOC_FILTER_KEY not in payload_schema:
            self.client.create_payload_index(
                collection_name=collection_name,
                field_name=DOC_FILTER_KEY,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

        # 3. LangChain wrapper: embeds text and converts points <-> Documents.
        #    It also checks the collection's vector size matches the embedder.
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            embedding=embedder,
        )

    @staticmethod
    def _to_uuid(chunk_id: str) -> str:
        """Qdrant only accepts int/UUID ids.

        A UUID is used as-is, so a chunk's Postgres id and its point id are the
        same; any other text id is turned into a stable UUID.
        """
        try:
            return str(uuid.UUID(str(chunk_id)))
        except ValueError:
            return str(uuid.uuid5(uuid.NAMESPACE_URL, str(chunk_id)))

    # ---------- write ----------

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        if len(documents) != len(ids):
            raise ValueError(
                f"documents and ids must have the same length "
                f"(got {len(documents)} documents and {len(ids)} ids)"
            )
        if not documents:
            return
        self.store.add_documents(documents, ids=[self._to_uuid(i) for i in ids])

    # ---------- read ----------

    def search(self, query: str, k: int = 3) -> list[Document]:
        return self.store.similarity_search(query, k=k)

    def search_with_scores(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        return self.store.similarity_search_with_score(query, k=k)

    def get_by_ids(self, ids: list[str]) -> list[Document]:
        if not ids:
            return []
        return self.store.get_by_ids([self._to_uuid(i) for i in ids])

    def count(self) -> int:
        return self.client.count(collection_name=self.collection_name, exact=True).count

    # ---------- delete ----------

    def delete_by_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(points=[self._to_uuid(i) for i in ids]),
        )

    def delete_by_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key=DOC_FILTER_KEY,
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
        )

    def delete_collection(self) -> None:
        self.client.delete_collection(collection_name=self.collection_name)

    # ---------- without an embedder ----------

    @classmethod
    def remove_document(cls, collection_name: str, document_id: str) -> None:
        client = _client()
        if client.collection_exists(collection_name):
            client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key=DOC_FILTER_KEY, match=models.MatchValue(value=document_id))]
                    )
                ),
            )

    @classmethod
    def remove_collection(cls, collection_name: str) -> None:
        client = _client()
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name=collection_name)

    # ---------- server level ----------

    def list_collections(self) -> list[str]:
        return [c.name for c in self.client.get_collections().collections]

    def delete_all_collections(self, confirm: bool = False) -> list[str]:
        if confirm is not True:
            raise ValueError("Refusing to delete all collections: pass confirm=True.")
        names = self.list_collections()
        for name in names:
            self.client.delete_collection(collection_name=name)
        return names
