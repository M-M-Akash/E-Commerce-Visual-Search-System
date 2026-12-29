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
    "DATABASE_URL": TEST_DATABASE_URL,
    "SEARCH_MIN_SCORE": "-1",  # tests see every match unless they set a minimum
    "STORAGE_ENDPOINT_URL": "",
    "STORAGE_PUBLIC_ENDPOINT_URL": "",
    "STORAGE_CDN_BASE_URL": "",
    "INDEXING_REDIS_URL": "redis://localhost:6379/1",
    "INDEXING_QUEUE_NAME": "arq:indexing:test",
    "INDEXING_RETRY_DELAY_SECONDS": "0",
    "ALERTS_SLACK_WEBHOOK_URL": "",  # never post to the real channel
    "AUTH_JWT_SECRET": "only-for-tests-only-for-tests-only-for-tests",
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

from src.alerts import service as alerts_service  # noqa: E402
from src.alerts.config import alerts_settings  # noqa: E402
from src.catalog.models import AnchorImage, PositiveImage  # noqa: E402
from src.database import SessionFactory  # noqa: E402
from src.encoders.service import get_live  # noqa: E402
from src.indexing.config import indexing_settings  # noqa: E402
from src.indexing.service import redis_settings  # noqa: E402
from src.indexing.worker import WorkerSettings  # noqa: E402
from src.main import app  # noqa: E402
from src.training.measure import Quality  # noqa: E402
from tests.helpers import add_photo, create_product, sign_up  # noqa: E402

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


async def _remove_old_rows(url: str) -> None:
    """The last run's. Some are only valid with vendors, so the downgrade would refuse them."""
    dsn = make_url(url).set(drivername="postgresql").render_as_string(hide_password=False)
    conn = await asyncpg.connect(dsn)
    try:
        if await conn.fetchval("SELECT to_regclass('vendor')"):
            await conn.execute("TRUNCATE vendor CASCADE")
        if await conn.fetchval("SELECT to_regclass('encoder_version')"):
            # An interrupted run may have left another version live.
            await conn.execute("DELETE FROM encoder_version WHERE id <> 1")
            await conn.execute("UPDATE encoder_version SET state = 'live'")
    finally:
        await conn.close()


@pytest.fixture(scope="session")
def database() -> None:
    """Fresh schema via the real migrations. Going down to base first also checks that
    every migration's downgrade works."""
    asyncio.run(_create_database_if_missing(TEST_DATABASE_URL))
    asyncio.run(_remove_old_rows(TEST_DATABASE_URL))
    config = AlembicConfig("alembic.ini")
    config.set_main_option("sqlalchemy.url", TEST_DATABASE_URL)
    command.downgrade(config, "base")
    command.upgrade(config, "head")


@pytest.fixture(scope="session")
async def client(database: None) -> AsyncIterator[AsyncClient]:
    """Logged in as a vendor."""
    # ASGITransport doesn't run lifespan events, so enter it explicitly. Session scope
    # means the models load once for the whole run.
    async with app.router.lifespan_context(app):
        # Start every run with an empty queue (test-only).
        await app.state.queue.flushdb()
        async with SessionFactory() as session:  # tonight's check is done; test_alerts redoes it
            await alerts_service.save_check(
                session,
                alerts_service.current_check_date(alerts_settings),
                await get_live(session),
                Quality(0, 0, None, [], {}),
                alerts_settings,
            )
            await session.commit()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            await sign_up(ac, "First Shop")
            yield ac
        # Don't leave this run's files in the bucket.
        async with SessionFactory() as session:
            for model in (PositiveImage, AnchorImage):
                for key in await session.scalars(select(model.storage_key)):
                    await app.state.storage.delete(key)


@pytest.fixture(scope="session")
async def visitor(client: AsyncClient) -> AsyncIterator[AsyncClient]:
    """Not logged in, like a buyer."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.fixture(scope="session")
async def other_vendor(client: AsyncClient) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        await sign_up(ac, "Second Shop")
        yield ac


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
async def positives(client: AsyncClient, http: httpx.AsyncClient) -> dict[str, dict]:
    """Add tests/fixtures/*.jpg (named <category>_<n>.jpg) through the real flow, one product
    each: create → presigned upload → complete → worker. Returns {file name: photo}."""
    photos: dict[str, dict] = {}
    paths = await asyncio.to_thread(lambda: sorted(FIXTURES.glob("*.jpg")))
    for path in paths:
        product = await create_product(client, path.stem.split("_")[0], name=path.stem)
        data = await asyncio.to_thread(path.read_bytes)
        photos[path.name] = await add_photo(client, http, product, "positive", data)
    await _run_worker()
    return photos


@pytest.fixture(scope="session")
def query_image() -> bytes:
    return Path("media/query_image1.png").read_bytes()
