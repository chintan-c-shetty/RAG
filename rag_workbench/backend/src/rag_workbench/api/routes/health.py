import asyncio

import httpx
from fastapi import APIRouter
from sqlalchemy import text

from ... import storage
from ...config import settings
from ...db.session import engine

router = APIRouter(tags=["system"])


async def _check_postgres() -> None:
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))


async def _check_qdrant() -> None:
    async with httpx.AsyncClient(timeout=2.0) as client:
        (await client.get(f"{settings.qdrant_url}/readyz")).raise_for_status()


async def _check_minio() -> None:
    await asyncio.to_thread(storage.check)


async def _check_redis() -> None:
    from ...services.memory import get_memory

    await get_memory().ping()


@router.get("/health")
async def health() -> dict:
    """Report whether each backing service is reachable.

    Always 200 so the API itself counts as up; `status` is "degraded" when
    any service is down.
    """
    services = {}
    for name, check in (
        ("postgres", _check_postgres),
        ("qdrant", _check_qdrant),
        ("minio", _check_minio),
        ("redis", _check_redis),
    ):
        try:
            await check()
            services[name] = {"ok": True}
        except Exception as exc:
            services[name] = {"ok": False, "error": str(exc)[:200]}

    status = "ok" if all(s["ok"] for s in services.values()) else "degraded"
    return {"status": status, "services": services}
