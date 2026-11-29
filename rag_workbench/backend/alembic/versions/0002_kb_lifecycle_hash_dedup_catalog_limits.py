"""kb lifecycle, hash dedup, catalog limits

- catalog: embedder max_tokens + tokenizer; is_default on every catalog table
- knowledge_bases: status (draft/processing/ready/failed) + sync fields;
  names unique per user ignoring case
- kb_documents: duplicates detected by content (kb_id, file_hash), not filename
- kb_loader_configs: one loader per KB
- kb_chunks: (document_id, kb_id) must match a document, so kb_id can't drift

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-29 21:15:58.777147
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '0002'
down_revision: str | None = '0001'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CATALOG_TABLES = ('embedding_models', 'vector_databases', 'document_loaders', 'splitters')


def upgrade() -> None:
    # ---- catalog
    op.add_column('embedding_models', sa.Column('max_tokens', sa.Integer(), nullable=True))
    op.add_column('embedding_models', sa.Column('tokenizer', sa.String(length=200), nullable=True))
    for table in CATALOG_TABLES:
        op.add_column(table, sa.Column('is_default', sa.Boolean(), server_default=sa.text('false'), nullable=False))

    # ---- knowledge bases
    op.add_column('knowledge_bases', sa.Column('status', sa.String(length=20), server_default='draft', nullable=False))
    op.add_column('knowledge_bases', sa.Column('sync_error', sa.Text(), nullable=True))
    op.add_column('knowledge_bases', sa.Column('sync_started_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('knowledge_bases', sa.Column('last_synced_at', sa.DateTime(timezone=True), nullable=True))
    op.create_check_constraint(
        'ck_kb_status', 'knowledge_bases', "status IN ('draft', 'processing', 'ready', 'failed')"
    )
    op.drop_constraint('uq_kb_user_name', 'knowledge_bases', type_='unique')
    op.create_index('uq_kb_user_name_ci', 'knowledge_bases', ['user_id', sa.literal_column('lower(name)')], unique=True)

    # ---- one loader per KB (the unique constraint also serves as the kb_id index)
    op.drop_index('ix_kb_loader_configs_kb_id', table_name='kb_loader_configs')
    op.drop_constraint('uq_kb_loader', 'kb_loader_configs', type_='unique')
    op.create_unique_constraint('uq_kb_loader', 'kb_loader_configs', ['kb_id'])

    # ---- documents: same content twice in one KB is not allowed; names may repeat
    op.drop_constraint('uq_document_kb_filename', 'kb_documents', type_='unique')
    op.create_unique_constraint('uq_document_kb_hash', 'kb_documents', ['kb_id', 'file_hash'])

    # ---- chunks: (document_id, kb_id) must match the document's.
    # The unique constraint must exist before the FK that points at it.
    op.create_unique_constraint('uq_document_id_kb', 'kb_documents', ['document_id', 'kb_id'])
    op.drop_constraint('fk_document_id', 'kb_chunks', type_='foreignkey')
    op.create_foreign_key(
        'fk_chunk_document', 'kb_chunks', 'kb_documents',
        ['document_id', 'kb_id'], ['document_id', 'kb_id'], ondelete='CASCADE',
    )


def downgrade() -> None:
    op.drop_constraint('fk_chunk_document', 'kb_chunks', type_='foreignkey')
    op.create_foreign_key('fk_document_id', 'kb_chunks', 'kb_documents', ['document_id'], ['document_id'], ondelete='CASCADE')
    op.drop_constraint('uq_document_id_kb', 'kb_documents', type_='unique')

    op.drop_constraint('uq_document_kb_hash', 'kb_documents', type_='unique')
    op.create_unique_constraint('uq_document_kb_filename', 'kb_documents', ['kb_id', 'filename'])

    op.drop_constraint('uq_kb_loader', 'kb_loader_configs', type_='unique')
    op.create_unique_constraint('uq_kb_loader', 'kb_loader_configs', ['kb_id', 'document_loader_id'])
    op.create_index('ix_kb_loader_configs_kb_id', 'kb_loader_configs', ['kb_id'], unique=False)

    op.drop_index('uq_kb_user_name_ci', table_name='knowledge_bases')
    op.create_unique_constraint('uq_kb_user_name', 'knowledge_bases', ['user_id', 'name'])
    op.drop_constraint('ck_kb_status', 'knowledge_bases', type_='check')
    for column in ('last_synced_at', 'sync_started_at', 'sync_error', 'status'):
        op.drop_column('knowledge_bases', column)

    for table in CATALOG_TABLES:
        op.drop_column(table, 'is_default')
    op.drop_column('embedding_models', 'tokenizer')
    op.drop_column('embedding_models', 'max_tokens')
