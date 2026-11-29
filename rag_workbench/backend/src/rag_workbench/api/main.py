import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .. import __version__, storage
from ..components import load_builtins
from ..db.session import SessionLocal, engine
from ..services.catalog import sync_catalog
from ..services.ingestion import recover_interrupted_syncs
from .routes import auth, catalog, conversations, documents, health, kbs, users

log = logging.getLogger(__name__)

load_builtins()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Copy the registered components into the catalog tables.
    try:
        async with SessionLocal() as db:
            await sync_catalog(db)
            if reset := await recover_interrupted_syncs(db):
                log.warning("%d sync(s) were interrupted by a restart; marked failed", reset)
    except Exception:
        # Keep the API up (so /health can report the problem) if Postgres is down.
        log.exception("catalog sync failed; catalog APIs may be stale or empty")
    # Create the documents bucket on first start.
    try:
        await asyncio.to_thread(storage.ensure_bucket)
    except Exception:
        log.exception("MinIO bucket setup failed; uploads will not work until it is reachable")
    yield
    await engine.dispose()


app = FastAPI(title="RAG Workbench", version=__version__, lifespan=lifespan)
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(catalog.router)
app.include_router(kbs.router)
app.include_router(documents.router)
app.include_router(conversations.router)
