import asyncio
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

# Isolate every stateful dependency *before* anything imports src settings. Always
# overridden (not setdefault) so a variable in the shell can't point the suite at dev data.
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://app:app@localhost:5434/visual_search_test"
)
# Storage is the real bucket from .env. Tests only delete the files they create.
os.environ |= {
    "ENVIRONMENT": "testing",
    "GALLERY_API_ENABLED": "true",  # the suite adds images through the API
    "DATABASE_URL": TEST_DATABASE_URL,
    "QDRANT_COLLECTION": "products_test",
    "SEARCH_MIN_SCORE": "-1",  # tests see every match unless they set a minimum
    "STORAGE_ENDPOINT_URL": "",
    "STORAGE_PUBLIC_ENDPOINT_URL": "",
    "STORAGE_CDN_BASE_URL": "",
    "INDEXING_REDIS_URL": "redis://localhost:6379/1",
    "INDEXING_QUEUE_NAME": "arq:indexing:test",
    "INDEXING_RETRY_DELAY_SECONDS": "0",
}
import asyncpg  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config as AlembicConfig  # noqa: E402
from arq.worker import Worker  # noqa: E402
from httpx import ASGITransport, AsyncClient  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402

from src.database import SessionFactory  # noqa: E402
from src.gallery.models import GalleryImage  # noqa: E402
from src.indexing.config import indexing_settings  # noqa: E402
from src.indexing.service import redis_settings  # noqa: E402
from src.indexing.worker import WorkerSettings  # noqa: E402
from src.main import app  # noqa: E402
from src.vector_store.client import ensure_collection  # noqa: E402
from src.vector_store.config import qdrant_settings  # noqa: E402

FIXTURES = Path("tests/fixtures")


async def _create_database_if_missing(url: str) -> None:
    target = make_url(url)
    conn = await asyncpg.connect(
        user=target.username,
        password=target.password,
        host=target.host,
        port=target.port,
        database="postgres",
    )
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1", target.database
        )
        if not exists:
            await conn.execute(f'CREATE DATABASE "{target.database}"')
    finally:
        await conn.close()


@pytest.fixture(scope="session")
def database() -> None:
    """Fresh schema via the real migrations. Going down to base first also checks that
    every migration's downgrade works."""
    asyncio.run(_create_database_if_missing(TEST_DATABASE_URL))
    config = AlembicConfig("alembic.ini")
    config.set_main_option("sqlalchemy.url", TEST_DATABASE_URL)
    command.downgrade(config, "base")
    command.upgrade(config, "head")


@pytest.fixture(scope="session")
async def client(database: None) -> AsyncIterator[AsyncClient]:
    # ASGITransport doesn't run lifespan events, so enter it explicitly. Session scope
    # means the models load once for the whole run.
    async with app.router.lifespan_context(app):
        # Start every run with an empty collection and queue (both test-only).
        await app.state.qdrant.delete_collection(qdrant_settings.COLLECTION)
        await ensure_collection(app.state.qdrant, qdrant_settings.COLLECTION)
        await app.state.queue.flushdb()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac
        # Don't leave this run's files in the bucket.
        async with SessionFactory() as session:
            for key in await session.scalars(select(GalleryImage.storage_key)):
                await app.state.storage.delete(key)


@pytest.fixture(scope="session")
async def http() -> AsyncIterator[httpx.AsyncClient]:
    """Real network client, for talking to object storage like a browser would."""
    async with httpx.AsyncClient(timeout=30) as ac:
        yield ac


async def _run_worker() -> Worker:
    """Run the real Arq worker in-process until the queue is empty, reusing the app's
    already-loaded models and clients instead of loading them again."""
    worker = Worker(
        functions=WorkerSettings.functions,
        queue_name=indexing_settings.QUEUE_NAME,
        redis_settings=redis_settings(indexing_settings),
        burst=True,
        poll_delay=0.05,
        handle_signals=False,
        keep_result=0,
        ctx={
            "models": app.state.models,
            "runner": app.state.inference_runner,
            "qdrant": app.state.qdrant,
            "storage": app.state.storage,
        },
    )
    try:
        await worker.main()
    finally:
        await worker.close()
    return worker


@pytest.fixture(scope="session")
def run_worker(client: AsyncClient) -> Callable[[], Awaitable[Worker]]:
    return _run_worker


@pytest.fixture(scope="session")
async def gallery(client: AsyncClient, http: httpx.AsyncClient) -> dict[str, str]:
    """Add tests/fixtures/*.jpg (named <category>_<n>.jpg) through the real flow:
    create → presigned upload → complete → worker. Returns {file name: image id}."""
    ids: dict[str, str] = {}
    paths = await asyncio.to_thread(lambda: sorted(FIXTURES.glob("*.jpg")))
    for path in paths:
        data = await asyncio.to_thread(path.read_bytes)
        category = path.stem.split("_")[0]
        created = await client.post(
            "/gallery/images",
            json={"category": category, "content_type": "image/jpeg", "size_bytes": len(data)},
        )
        upload = created.json()["upload"]
        posted = await http.post(
            upload["url"], data=upload["fields"], files={"file": (path.name, data, "image/jpeg")}
        )
        assert posted.status_code == 204, posted.text
        ids[path.name] = created.json()["image"]["id"]
        completed = await client.post(f"/gallery/images/{ids[path.name]}/complete")
        assert completed.status_code == 202, completed.text
    await _run_worker()
    return ids
