import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from src.config import Environment, settings
from src.database import engine
from src.gallery.config import gallery_settings
from src.gallery.constants import Category
from src.gallery.router import router as gallery_router
from src.health.router import router as health_router
from src.indexing.config import indexing_settings
from src.indexing.service import create_queue
from src.ml.config import ml_settings
from src.ml.runner import InferenceRunner
from src.ml.service import VisualSearchModels
from src.search.router import router as search_router
from src.storage.config import storage_settings
from src.storage.service import ObjectStorage
from src.vector_store.client import create_client, ensure_collection
from src.vector_store.config import qdrant_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Model loading takes seconds and blocks; keep it off the loop.
    app.state.models = await run_in_threadpool(VisualSearchModels, ml_settings)
    # A detector label without a gallery category (or vice versa) would make search
    # silently return nothing for that item, so refuse to start instead.
    if set(app.state.models.categories) != set(Category):
        raise RuntimeError(
            f"Detector labels {sorted(app.state.models.categories)} != "
            f"gallery categories {sorted(Category)}"
        )
    async with AsyncExitStack() as stack:
        app.state.inference_runner = InferenceRunner(max_workers=ml_settings.INFERENCE_WORKERS)
        stack.callback(app.state.inference_runner.shutdown)
        stack.push_async_callback(engine.dispose)

        app.state.qdrant = create_client(qdrant_settings)
        stack.push_async_callback(app.state.qdrant.close)
        await ensure_collection(app.state.qdrant, qdrant_settings.COLLECTION)

        app.state.storage = await stack.enter_async_context(ObjectStorage.connect(storage_settings))

        app.state.queue = await create_queue(indexing_settings)
        stack.push_async_callback(app.state.queue.aclose)
        yield


SHOW_DOCS_IN = {Environment.LOCAL, Environment.STAGING}

app_kwargs: dict = {"title": settings.APP_NAME, "version": settings.APP_VERSION}
if settings.ENVIRONMENT not in SHOW_DOCS_IN:
    app_kwargs["openapi_url"] = None

app = FastAPI(lifespan=lifespan, **app_kwargs)
app.include_router(health_router)
app.include_router(search_router)
# Adding images has no login yet, so it is off unless GALLERY_API_ENABLED=true.
if gallery_settings.API_ENABLED:
    app.include_router(gallery_router)
# Test page for uploads and search. Like the docs, never served in production.
if gallery_settings.API_ENABLED and settings.ENVIRONMENT in SHOW_DOCS_IN:
    app.mount("/ui", StaticFiles(directory=Path(__file__).parent / "web", html=True), name="ui")
