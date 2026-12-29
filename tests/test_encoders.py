"""Putting an encoder version live while the store is in use, with the real worker."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from arq.worker import Worker
from httpx import AsyncClient
from sqlalchemy import delete, select, update

from src.catalog import service as catalog_service
from src.catalog.constants import PhotoStatus
from src.catalog.models import PositiveImage
from src.database import SessionFactory
from src.encoders import deploy, service
from src.encoders.constants import PUBLISHED_VERSION, Slot, VersionState
from src.encoders.exceptions import DeployError
from src.encoders.models import EncoderVersion
from src.indexing import tasks
from src.indexing.config import indexing_settings
from src.indexing.service import enqueue_prepare
from src.main import app
from src.ml.constants import EMBEDDING_DIM, SWIN_OUTPUT_DIM
from src.ml.encoder import LastLayer
from src.storage.service import ObjectNotFound
from tests.helpers import add_photo, create_product, search, unique

pytestmark = pytest.mark.integration

RunWorker = Callable[[], Awaitable[Worker]]
SHOE = Path("tests/fixtures/shoes_1.jpg").read_bytes()


def other_layer() -> LastLayer:
    """Its embeddings have nothing in common with those of the published layer."""
    random = np.random.default_rng(1)
    return LastLayer(
        weight=random.normal(size=(EMBEDDING_DIM, SWIN_OUTPUT_DIM)).astype(np.float32),
        bias=np.zeros(EMBEDDING_DIM, dtype=np.float32),
    )


async def start_version(**values) -> EncoderVersion:
    async with SessionFactory() as session:
        version = await service.prepare(session, other_layer(), label="trial", **values)
        await session.commit()
    await enqueue_prepare(app.state.queue, version.id)
    return version


async def live_id() -> int:
    async with SessionFactory() as session:
        return (await service.get_live(session)).id


async def missing(state: VersionState) -> int:
    async with SessionFactory() as session:
        version = await service.get_by_state(session, state)
        return await catalog_service.count_without_vector(session, version)


async def current_status() -> str:
    async with SessionFactory() as session:
        return await deploy.status(session)


async def assert_vectors_are_right(photo_id: int) -> None:
    """Both columns hold what the version named beside them makes of the photo."""
    async with SessionFactory() as session:
        photo = await session.get(PositiveImage, photo_id)
        data = await app.state.storage.download(photo.storage_key, 10**8)
        output, _, _ = app.state.models.photo_output(data)
        for version in (await service.lock_in_use(session)).values():
            vector, made_by = catalog_service.vector_columns(version)
            stored, version_id = (
                await session.execute(select(vector, made_by).where(PositiveImage.id == photo_id))
            ).one()
            layer = await service.load_layer(session, version, app.state.models.last_layer)
            assert version_id == version.id
            np.testing.assert_allclose(np.asarray(stored), layer.embed(output), atol=1e-3)


def matches(body: dict) -> list[list[tuple[int, float]]]:
    return [[(m["product_id"], m["score"]) for m in item["matches"]] for item in body["items"]]


@pytest.fixture(autouse=True)
async def back_to_the_published_version(
    client: AsyncClient, positives: dict[str, dict]
) -> AsyncIterator[None]:
    await app.state.queue.flushdb()
    yield
    async with SessionFactory() as session:
        await session.execute(
            update(PositiveImage).values(embedding_b=None, embedding_b_version=None)
        )
        await session.execute(delete(EncoderVersion).where(EncoderVersion.id != PUBLISHED_VERSION))
        await session.execute(update(EncoderVersion).values(state=VersionState.LIVE, error=None))
        await session.commit()
    await app.state.queue.flushdb()


async def test_goes_live_when_every_product_is_embedded_and_back(
    client: AsyncClient,
    run_worker: RunWorker,
    query_image: bytes,
    positives: dict[str, dict],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(indexing_settings, "PREPARE_BATCH_SIZE", 2)  # needs several jobs
    before = matches(await search(client, query_image, top_k=50))
    assert any(before)

    version = await start_version()
    assert matches(await search(client, query_image, top_k=50)) == before  # still the old one
    assert "0 of" in await current_status()

    await run_worker()

    assert await live_id() == version.id
    after = matches(await search(client, query_image, top_k=50))
    # The same products can be found, with the scores of the other encoder.
    assert [{p for p, _ in item} for item in after] == [{p for p, _ in item} for item in before]
    assert after != before
    for photo in positives.values():
        await assert_vectors_are_right(photo["id"])

    async with SessionFactory() as session:
        assert (await service.roll_back(session)).id == PUBLISHED_VERSION
        await session.commit()
    assert matches(await search(client, query_image, top_k=50)) == before
    async with SessionFactory() as session:  # and forward again
        assert (await service.roll_back(session)).id == version.id
        await session.commit()
    assert matches(await search(client, query_image, top_k=50)) == after


async def test_searches_during_the_switch_never_mix_versions(
    client: AsyncClient, run_worker: RunWorker, query_image: bytes
) -> None:
    """Every answer is entirely the old version's or entirely the new one's, per item."""
    before = matches(await search(client, query_image, top_k=50))
    await start_version()
    answers = []

    async def keep_searching(done: asyncio.Event) -> None:
        while not done.is_set():
            answers.append(matches(await search(client, query_image, top_k=50)))

    done = asyncio.Event()
    searching = asyncio.create_task(keep_searching(done))
    await run_worker()
    done.set()
    await searching
    after = matches(await search(client, query_image, top_k=50))
    assert after != before
    assert answers
    for answer in answers:
        for item, old, new in zip(answer, before, after, strict=True):
            assert item in (old, new)


async def test_changes_while_a_version_is_prepared(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    async def add(category: str) -> tuple[dict, dict]:
        product = await create_product(client, category)
        return product, await add_photo(client, http, product, "positive", unique(SHOE))

    deleted, _ = await add("bag")
    moved, moved_photo = await add("bag")
    await run_worker()
    await start_version()
    _, added_photo = await add("bag")
    assert (await client.delete(f"/products/{deleted['id']}")).status_code == 204
    resp = await client.patch(f"/products/{moved['id']}", json={"category": "hat"})
    assert resp.status_code == 200

    await run_worker()

    assert await missing(VersionState.LIVE) == await missing(VersionState.PREVIOUS) == 0
    assert await live_id() != PUBLISHED_VERSION
    # Added after the switch: both versions still get a vector.
    _, late_photo = await add("bag")
    await run_worker()
    for photo in (moved_photo, added_photo, late_photo):
        await assert_vectors_are_right(photo["id"])


async def test_a_photo_being_saved_is_never_missed(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    """While the worker saves a photo's vectors, a new version can neither start nor go live."""

    async def uploaded() -> dict:
        product = await create_product(client, "bag")
        photo = await add_photo(client, http, product, "positive", unique(SHOE))
        await app.state.queue.flushdb()  # saved by hand below
        async with SessionFactory() as session:
            await catalog_service.claim(session, photo["id"])
            await session.commit()
        return photo

    async def save_while(photo: dict, waiting: Awaitable) -> object:
        async with SessionFactory() as saving:
            versions = (await service.lock_in_use(saving)).values()
            task = asyncio.ensure_future(waiting)
            await asyncio.sleep(2)
            assert not task.done()
            vector = np.ones(EMBEDDING_DIM)
            await catalog_service.update_processing(
                saving,
                photo["id"],
                status=PhotoStatus.INDEXED,
                **catalog_service.vector_values(dict.fromkeys(versions, vector)),
            )
            await saving.commit()
        return await task

    # Saved for the old version only, but before the new one exists: it will be embedded again.
    version = await save_while(await uploaded(), start_version())
    assert await missing(VersionState.PREPARING) > 0

    # Saved for both. The worker has done everything else by then, and waits to switch.
    photo = await uploaded()
    await enqueue_prepare(app.state.queue, version.id)
    await save_while(photo, run_worker())
    assert await live_id() == version.id
    assert await missing(VersionState.LIVE) == await missing(VersionState.PREVIOUS) == 0


async def test_unreadable_photo_prevents_the_switch(
    client: AsyncClient,
    run_worker: RunWorker,
    positives: dict[str, dict],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = next(iter(positives.values()))
    download = app.state.storage.download

    async def fail_for_one(key: str, max_bytes: int) -> bytes:
        if key == broken["storage_key"]:
            raise ObjectNotFound(key)
        return await download(key, max_bytes)

    monkeypatch.setattr(app.state.storage, "download", fail_for_one)
    version = await start_version()
    await run_worker()
    assert await live_id() == PUBLISHED_VERSION
    status = await current_status()
    assert f"Product {broken['product_id']}: The uploaded file is missing" in status
    assert f"Missing products: {broken['product_id']}" in status

    # Once it can be read, the sweeper finishes the work, but not before some time has passed.
    monkeypatch.undo()
    ctx = {"redis": app.state.queue, "storage": app.state.storage}
    await tasks.sweep(ctx)
    await run_worker()
    assert await live_id() == PUBLISHED_VERSION
    async with SessionFactory() as session:
        await session.execute(
            update(EncoderVersion)
            .where(EncoderVersion.id == version.id)
            .values(updated_at=datetime.now(UTC) - timedelta(hours=1))
        )
        await session.commit()
    await tasks.sweep(ctx)
    await run_worker()
    assert await live_id() == version.id
    assert "Problem" not in await current_status()


async def test_cancel_during_a_batch(
    client: AsyncClient, run_worker: RunWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cancelled version must write nothing more: its column may belong to another one."""
    read = tasks._read

    async def cancel_then_read(ctx, photo):
        async with SessionFactory() as session:
            await service.cancel(session)
            await session.commit()
        return await read(ctx, photo)

    monkeypatch.setattr(tasks, "_read", cancel_then_read)
    version = await start_version()
    await run_worker()
    assert await live_id() == PUBLISHED_VERSION
    async with SessionFactory() as session:
        written = await session.scalars(
            select(PositiveImage.id).where(PositiveImage.embedding_b_version == version.id)
        )
        assert written.all() == []
        with pytest.raises(DeployError, match="No version"):
            await service.cancel(session)


async def test_own_minimum_score(
    client: AsyncClient, run_worker: RunWorker, query_image: bytes
) -> None:
    await start_version(min_score=0.999)  # the suite runs with no minimum
    assert any(matches(await search(client, query_image)))
    await run_worker()
    assert not any(matches(await search(client, query_image)))


async def test_the_next_version_takes_the_previous_ones_column(client: AsyncClient) -> None:
    async with SessionFactory() as session:
        with pytest.raises(DeployError, match="no previous"):
            await service.roll_back(session)
        second = await service.prepare(session, other_layer())
        with pytest.raises(DeployError, match="still being prepared"):
            await service.prepare(session, other_layer())
        assert not await service.switch_to_prepared(session, second.id)  # nothing embedded yet
        await session.execute(
            update(PositiveImage).values(
                embedding_b=PositiveImage.embedding_a, embedding_b_version=second.id
            )
        )
        assert await service.switch_to_prepared(session, second.id)

        third = await service.prepare(session, other_layer())
        assert (second.slot, third.slot) == (Slot.B, Slot.A)
        in_use = await service.lock_in_use(session)
        assert {s: v.id for s, v in in_use.items()} == {
            VersionState.LIVE: second.id,
            VersionState.PREPARING: third.id,
        }
        with pytest.raises(DeployError, match="previous one's place"):
            await service.roll_back(session)
        await session.rollback()


def test_rejects_a_layer_of_another_shape() -> None:
    small = LastLayer.__new__(LastLayer)
    with pytest.raises(ValueError, match="Not a last layer"):
        small.__init__(np.zeros((3, 4)), np.zeros(3))
    layer = other_layer()
    again = LastLayer.from_bytes(layer.to_bytes())
    assert np.array_equal(again.weight, layer.weight)
    assert np.array_equal(LastLayer.from_torch(layer.to_torch()).weight, layer.weight)
