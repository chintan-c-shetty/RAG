"""Schema checks against the real Postgres. Needs `docker compose up postgres` + migrations.

Each test runs inside a transaction that is rolled back, so no data is left behind.
"""

import asyncio
import uuid
from datetime import date

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from rag_workbench.config import settings
from rag_workbench.db.models import (
    Chunk,
    Document,
    DocumentLoader,
    EmbeddingModel,
    KBEmbedderConfig,
    KBLoaderConfig,
    KBVectorDBConfig,
    KnowledgeBase,
    User,
    VectorDatabase,
)

from .conftest import POSTGRES_UP

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not POSTGRES_UP, reason="postgres not running"),
]


def run_in_rollback(test_body):
    """Run `test_body(session)` in a transaction that is always rolled back."""

    async def runner():
        engine = create_async_engine(settings.database_url)
        try:
            async with engine.connect() as conn:
                trans = await conn.begin()
                session = AsyncSession(bind=conn, join_transaction_mode="create_savepoint")
                try:
                    await test_body(session)
                finally:
                    await session.close()
                    await trans.rollback()
        finally:
            await engine.dispose()

    asyncio.run(runner())


def _tag() -> str:
    return uuid.uuid4().hex[:8]


async def _catalog(session):
    t = _tag()
    small = EmbeddingModel(key=f"small-{t}", display_name="Small", provider="huggingface",
                           model_name="m/small", dimension=384)
    big = EmbeddingModel(key=f"big-{t}", display_name="Big", provider="ollama",
                         model_name="m/big", dimension=1024)
    qdrant = VectorDatabase(key=f"qdrant-{t}", display_name="Qdrant",
                            config_schema={"url": {"type": "string", "required": True}})
    pdf = DocumentLoader(key=f"pdf-{t}", display_name="PDF", file_types=["pdf"])
    session.add_all([small, big, qdrant, pdf])
    await session.flush()
    return small, big, qdrant, pdf


def _user() -> User:
    t = _tag()
    return User(username=f"user_{t}", email=f"{t}@example.com", password_hash="x",
                date_of_birth=date(1995, 5, 17))


def _kb(user, name, embedder, embed_cfg, vectordb, loader) -> KnowledgeBase:
    return KnowledgeBase(
        user=user,
        name=name,
        embedder_config=KBEmbedderConfig(embedding_model=embedder, config=embed_cfg),
        vectordb_config=KBVectorDBConfig(vector_database=vectordb, collection_name=f"kb_{_tag()}",
                                         config={"url": "http://localhost:6343"}),
        loader_config=KBLoaderConfig(document_loader=loader, config={}),
    )


def test_user_with_two_differently_configured_kbs():
    async def body(session):
        small, big, qdrant, pdf = await _catalog(session)
        user = _user()
        session.add_all([
            _kb(user, "HR", small, {"batch_size": 16}, qdrant, pdf),
            _kb(user, "Manuals", big, {"batch_size": 64}, qdrant, pdf),
        ])
        await session.flush()
        session.expunge_all()

        rows = (await session.execute(
            select(KnowledgeBase.name, EmbeddingModel.key, KBEmbedderConfig.config)
            .select_from(KnowledgeBase)
            .join(KBEmbedderConfig, KBEmbedderConfig.kb_id == KnowledgeBase.kb_id)
            .join(EmbeddingModel, EmbeddingModel.embedding_model_id == KBEmbedderConfig.embedding_model_id)
            .where(KnowledgeBase.user_id == user.user_id)
            .order_by(KnowledgeBase.name)
        )).all()
        assert rows == [
            ("HR", small.key, {"batch_size": 16}),
            ("Manuals", big.key, {"batch_size": 64}),
        ]

    run_in_rollback(body)


def test_deleting_user_cascades_to_kbs_configs_and_documents():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        user = _user()
        kb = _kb(user, "HR", small, {}, qdrant, pdf)
        kb.documents = [Document(uploader=user, filename="a.pdf", file_type="pdf", file_size=10,
                                   file_hash="h", storage_path="kb/x/a.pdf")]
        session.add(kb)
        await session.flush()
        kb_id = kb.kb_id

        await session.delete(user)
        await session.flush()

        for model in (KnowledgeBase, KBEmbedderConfig, KBVectorDBConfig, KBLoaderConfig, Document):
            column = model.kb_id
            count = await session.scalar(select(func.count()).where(column == kb_id))
            assert count == 0, model.__tablename__
        # catalog rows are untouched
        assert await session.get(EmbeddingModel, small.embedding_model_id) is not None

    run_in_rollback(body)


def test_kb_name_unique_per_user_but_not_across_users():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        alice, bob = _user(), _user()
        session.add_all([_kb(alice, "HR", small, {}, qdrant, pdf), _kb(bob, "HR", small, {}, qdrant, pdf)])
        await session.flush()  # same name, different users: fine

        session.add(_kb(alice, "HR", small, {}, qdrant, pdf))
        with pytest.raises(IntegrityError):
            await session.flush()

    run_in_rollback(body)


def test_catalog_entry_in_use_cannot_be_deleted():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        session.add(_kb(_user(), "HR", small, {}, qdrant, pdf))
        await session.flush()

        await session.delete(small)
        with pytest.raises(IntegrityError):
            await session.flush()

    run_in_rollback(body)


def _document(kb) -> Document:
    return Document(kb=kb, uploader=kb.user, filename=f"{_tag()}.pdf", file_type="pdf",
                      file_size=10, file_hash=uuid.uuid4().hex, storage_path="kb/x.pdf")


def _chunk(doc, index, text) -> Chunk:
    return Chunk(kb_id=doc.kb_id, document_id=doc.document_id, chunk_index=index, page_number=1,
                   text=text, char_count=len(text), chunk_metadata={"source": doc.filename})


def test_chunks_keep_exact_text_in_order():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        kb = _kb(_user(), "HR", small, {}, qdrant, pdf)
        doc = _document(kb)
        doc.ingest_config = {"splitter": "recursive", "chunk_size": 800, "chunk_overlap": 80}
        session.add(kb)
        await session.flush()

        exact = "  Leave policy:\n\t20 days/year — ünïcode & spacing kept.  "
        session.add_all([_chunk(doc, 1, "second"), _chunk(doc, 0, exact)])
        await session.flush()
        session.expunge_all()

        loaded = await session.get(Document, doc.document_id)
        await session.refresh(loaded, ["chunks"])
        assert [c.chunk_index for c in loaded.chunks] == [0, 1]
        assert loaded.chunks[0].text == exact
        assert loaded.chunks[0].chunk_metadata == {"source": doc.filename}
        assert loaded.ingest_config["chunk_size"] == 800
        assert loaded.chunk_count == 0  # set by ingestion later

    run_in_rollback(body)


def test_chunk_index_unique_per_document():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        kb = _kb(_user(), "HR", small, {}, qdrant, pdf)
        doc_a, doc_b = _document(kb), _document(kb)
        session.add(kb)
        await session.flush()

        session.add_all([_chunk(doc_a, 0, "a"), _chunk(doc_b, 0, "b")])  # same index, other doc: fine
        await session.flush()

        session.add(_chunk(doc_a, 0, "dup"))
        with pytest.raises(IntegrityError):
            await session.flush()

    run_in_rollback(body)


def test_deleting_document_deletes_its_chunks_only():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        kb = _kb(_user(), "HR", small, {}, qdrant, pdf)
        keep, drop = _document(kb), _document(kb)
        session.add(kb)
        await session.flush()
        session.add_all([_chunk(keep, 0, "k"), _chunk(drop, 0, "d"), _chunk(drop, 1, "d2")])
        await session.flush()

        await session.delete(drop)
        await session.flush()

        remaining = (await session.scalars(select(Chunk.text).where(Chunk.kb_id == kb.kb_id))).all()
        assert remaining == ["k"]

    run_in_rollback(body)


def test_duplicate_username_and_email_rejected():
    async def body(session):
        first = _user()
        session.add(first)
        await session.flush()

        session.add(User(username=first.username, email="other@example.com",
                         password_hash="x", date_of_birth=date(2000, 1, 1)))
        with pytest.raises(IntegrityError):
            await session.flush()

    run_in_rollback(body)


# ---------- rules added in migration 0002 ----------


def test_kb_name_unique_ignoring_case():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        alice = _user()
        session.add(_kb(alice, "HR Policies", small, {}, qdrant, pdf))
        await session.flush()

        session.add(_kb(alice, "hr policies", small, {}, qdrant, pdf))
        with pytest.raises(IntegrityError, match="uq_kb_user_name_ci"):
            await session.flush()

    run_in_rollback(body)


def test_same_content_rejected_in_one_kb_but_fine_across_kbs_and_names_may_repeat():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        user = _user()
        hr, finance = _kb(user, "HR", small, {}, qdrant, pdf), _kb(user, "Finance", small, {}, qdrant, pdf)

        def doc(kb, name, file_hash):
            return Document(kb=kb, uploader=user, filename=name, file_type="pdf", file_size=1,
                            file_hash=file_hash, storage_path=f"kb/{name}")

        session.add_all([hr, finance])
        session.add_all([
            doc(hr, "a.pdf", "same"),
            doc(finance, "a.pdf", "same"),     # same file in another KB: fine
            doc(hr, "a.pdf", "different"),     # same name, other content: fine
        ])
        await session.flush()

        session.add(doc(hr, "copy.pdf", "same"))  # same content, same KB: rejected
        with pytest.raises(IntegrityError, match="uq_document_kb_hash"):
            await session.flush()

    run_in_rollback(body)


def test_chunk_kb_must_match_its_document():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        user = _user()
        hr, other = _kb(user, "HR", small, {}, qdrant, pdf), _kb(user, "Other", small, {}, qdrant, pdf)
        doc = _document(hr)
        session.add_all([hr, other])
        await session.flush()

        session.add(Chunk(kb_id=other.kb_id, document_id=doc.document_id, chunk_index=0,
                          text="x", char_count=1, chunk_metadata={}))
        with pytest.raises(IntegrityError, match="fk_chunk_document"):
            await session.flush()

    run_in_rollback(body)


def test_one_loader_per_kb():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        kb = _kb(_user(), "HR", small, {}, qdrant, pdf)
        session.add(kb)
        await session.flush()

        session.add(KBLoaderConfig(kb_id=kb.kb_id, document_loader=pdf, config={}))
        with pytest.raises(IntegrityError, match="uq_kb_loader"):
            await session.flush()

    run_in_rollback(body)


def test_kb_starts_as_draft_and_status_is_checked():
    async def body(session):
        small, _, qdrant, pdf = await _catalog(session)
        kb = _kb(_user(), "HR", small, {}, qdrant, pdf)
        session.add(kb)
        await session.flush()
        await session.refresh(kb)
        assert kb.status == "draft" and kb.is_editable

        kb.status = "bogus"
        with pytest.raises(IntegrityError, match="ck_kb_status"):
            await session.flush()

    run_in_rollback(body)
