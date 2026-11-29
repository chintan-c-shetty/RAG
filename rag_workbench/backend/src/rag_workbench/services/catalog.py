"""Keep the catalog tables in sync with the registered component classes.

Runs at API startup. The code is the source of truth: each registered class
becomes (or updates) one catalog row; rows whose class no longer exists are
marked inactive instead of deleted, because KBs may still reference them.
"""

import logging
from collections.abc import Callable
from typing import Any

from sqlalchemy import func, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.component_config import config_schema
from ..core.registry import available, get
from ..db.models import DocumentLoader, EmbeddingModel, Splitter, VectorDatabase

log = logging.getLogger(__name__)

# registry kind -> (catalog table, extra columns for that table)
CATALOG_TABLES: dict[str, tuple[type, Callable[[type], dict[str, Any]]]] = {
    "embedder": (
        EmbeddingModel,
        lambda cls: {
            "provider": cls.provider,
            "model_name": cls.model_name,
            "dimension": cls.dim,
            "max_tokens": cls.max_tokens,
            "tokenizer": cls.tokenizer,
        },
    ),
    "vectorstore": (VectorDatabase, lambda cls: {}),
    "loader": (DocumentLoader, lambda cls: {"file_types": list(cls.file_types)}),
    "splitter": (Splitter, lambda cls: {}),
}


def _summary(cls: type) -> str:
    lines = (cls.__doc__ or "").strip().splitlines()
    return lines[0] if lines else ""


def catalog_row(kind: str, key: str) -> dict[str, Any]:
    """Column values for one registered component."""
    cls = get(kind, key)
    _, extra = CATALOG_TABLES[kind]
    return {
        "key": key,
        "display_name": cls.display_name or key,
        "description": _summary(cls),
        "config_schema": config_schema(cls.Config),
        "is_default": bool(getattr(cls, "is_default", False)),
        "is_active": True,
        **extra(cls),
    }


async def sync_catalog(db: AsyncSession) -> dict[str, list[str]]:
    """Upsert every registered component; deactivate rows no longer in code.

    Returns:
        Active keys per kind, e.g. {"embedder": ["bge-small", ...], ...}.
    """
    synced: dict[str, list[str]] = {}
    for kind, (table, _) in CATALOG_TABLES.items():
        keys = available(kind)
        for key in keys:
            row = catalog_row(kind, key)
            stmt = insert(table).values(**row)  # primary key comes from the column default
            stmt = stmt.on_conflict_do_update(
                index_elements=["key"],
                set_={**{k: v for k, v in row.items() if k != "key"}, "updated_at": func.now()},
            )
            await db.execute(stmt)
        await db.execute(
            update(table).where(table.key.not_in(keys), table.is_active).values(is_active=False)
        )
        synced[kind] = keys
    await db.commit()
    log.info("catalog synced: %s", synced)
    return synced
