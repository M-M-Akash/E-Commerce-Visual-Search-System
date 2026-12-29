"""Upload → complete → worker → searchable (positives) or stored (anchors), against real
Postgres, Redis and object storage, with the real Arq worker run in-process."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from arq.worker import Worker
from httpx import AsyncClient
from sqlalchemy import select, update

from src.catalog.config import catalog_settings
from src.catalog.constants import PhotoKind, PhotoStatus
from src.catalog.models import AnchorImage, PositiveImage
from src.catalog.service import PHOTO_MODELS
from src.database import SessionFactory
from src.indexing import worker
from src.indexing.constants import index_job_id
from src.indexing.tasks import sweep
from src.main import app
from tests.helpers import (
    add_photo,
    create_product,
    get_photo,
    photo_payload,
    photo_url,
    search,
    send_to_storage,
    start_photo,
    unique,
)

pytestmark = pytest.mark.integration

RunWorker = Callable[[], Awaitable[Worker]]
SHOE = Path("tests/fixtures/shoes_1.jpg").read_bytes()
WORN = Path("media/query_image6.png").read_bytes()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def my_id(client: AsyncClient) -> int:
    return (await client.get("/vendors/me")).json()["id"]


async def vectors(*photo_ids: int) -> list[np.ndarray]:
    """The stored embeddings of those of the photos that have one."""
    async with SessionFactory() as session:
        rows = await session.scalars(
            select(PositiveImage.embedding_a).where(
                PositiveImage.id.in_(photo_ids), PositiveImage.embedding_a.is_not(None)
            )
        )
        return [np.asarray(row) for row in rows]


async def found_products(client: AsyncClient, image: bytes) -> set[int]:
    body = await search(client, image, top_k=50)
    return {m["product_id"] for i in body["items"] for m in i["matches"]}


# --- Positives --------------------------------------------------------------------------


async def test_positive_is_indexed_and_searchable(
    client: AsyncClient,
    http: AsyncClient,
    run_worker: RunWorker,
    query_image: bytes,
    positives: dict[str, dict],
) -> None:
    shoe = unique(SHOE)
    product = await create_product(client, "shoes")
    created = await start_photo(client, product, "positive", shoe)
    photo = created["photo"]
    assert (photo["status"], photo["category"], photo["image_url"]) == ("pending", "shoes", None)
    assert photo["storage_key"] == f"positive/shoes/{await my_id(client)}/{sha(shoe)}.jpg"

    assert (await send_to_storage(http, created, shoe, "image/jpeg")).status_code == 204
    completed = (await client.post(photo_url(photo, "positive") + "/complete")).json()
    assert (completed["status"], completed["size_bytes"]) == ("pending", len(shoe))
    assert (await http.get(completed["image_url"])).content == shoe

    await run_worker()

    indexed = await get_photo(client, photo, "positive")
    assert (indexed["status"], indexed["attempts"], indexed["error"]) == ("indexed", 1, None)
    assert indexed["width"] and indexed["height"]
    resp = await client.post(photo_url(photo, "positive") + "/complete")
    assert resp.status_code == 409  # already done

    # The stored vector is the encoder's embedding of exactly this file.
    [vector] = await vectors(photo["id"])
    output, _, _ = app.state.models.photo_output(shoe)
    expected = app.state.models.last_layer.embed(output)
    cosine = vector @ expected / (np.linalg.norm(vector) * np.linalg.norm(expected))
    assert cosine > 0.999

    # The outfit photo's shoes match this product. (Plain product shots are a poor query:
    # the detector was trained on worn outfits and often misses isolated items.)
    body = await search(client, query_image, top_k=50)
    shoe_items = [i for i in body["items"] if i["category"] == "shoes"]
    assert shoe_items
    assert product["id"] in {m["product_id"] for i in shoe_items for m in i["matches"]}


async def test_corrupt_upload_fails_without_retry_and_can_be_retried(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    product = await create_product(client, "shoes")
    photo = await add_photo(client, http, product, "positive", unique(b"not a jpeg"))
    await run_worker()
    failed = await get_photo(client, photo, "positive")
    assert (failed["status"], failed["attempts"]) == ("failed", 1)  # no automatic retries
    assert "could not be read" in failed["error"]

    assert (await client.post(photo_url(photo, "positive") + "/complete")).status_code == 202
    await run_worker()
    assert (await get_photo(client, photo, "positive"))["attempts"] == 2


# --- Anchors ----------------------------------------------------------------------------


async def test_anchor_is_finished_once_uploaded(client: AsyncClient, http: AsyncClient) -> None:
    await app.state.queue.flushdb()
    product = await create_product(client, "bag")
    data = unique(WORN)
    anchor = await add_photo(client, http, product, "anchor", data, "image/png")
    assert anchor["storage_key"] == f"anchor/bag/{await my_id(client)}/{sha(data)}.png"
    assert anchor["size_bytes"] == len(data)
    assert (await http.get(anchor["image_url"])).content == data  # stored whole
    assert not {"status", "box", "error"} & anchor.keys()
    assert await app.state.queue.queued_jobs() == []
    assert (await client.post(photo_url(anchor, "anchor") + "/complete")).status_code == 409


def test_worker_jobs_and_no_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [f.name for f in worker.WorkerSettings.functions] == [
        "index_positive",
        "prepare_version",
        "check_quality",
    ]

    class Loaded(Exception):
        pass

    def load(_: object, *, load_detector: bool = True) -> None:
        raise Loaded(load_detector)

    monkeypatch.setattr(worker, "VisualSearchModels", load)
    with pytest.raises(Loaded) as loaded:
        asyncio.run(worker.startup({}))
    assert loaded.value.args == (False,)


# --- One pair per product, no duplicates ------------------------------------------------


@pytest.mark.parametrize("kind", list(PhotoKind))
async def test_one_photo_of_each_kind_and_each_file_once(
    client: AsyncClient, http: AsyncClient, kind: PhotoKind
) -> None:
    data = unique(SHOE)
    first = await create_product(client, "shoes", name="First")
    second = await create_product(client, "shoes", name="Second")
    photo = await add_photo(client, http, first, kind, data)

    async def refusal(product: dict, data: bytes) -> str:
        resp = await client.post(f"/products/{product['id']}/{kind}", json=photo_payload(data))
        assert resp.status_code == 409
        return resp.json()["detail"]

    assert "already has its" in await refusal(first, unique(SHOE))
    assert await refusal(second, data) == "This photo is already in 'First'"

    # Deleting makes room again, and adding the same file back must not lose it.
    assert (await client.delete(photo_url(photo, kind))).status_code == 204
    assert await app.state.storage.head(photo["storage_key"]) is None
    again = await add_photo(client, http, first, kind, data)
    assert again["id"] > photo["id"]  # ids are never reused
    assert again["storage_key"] == photo["storage_key"]
    assert await app.state.storage.head(again["storage_key"]) is not None


async def test_unfinished_upload_is_replaced(client: AsyncClient, http: AsyncClient) -> None:
    data = unique(SHOE)
    first = await create_product(client, "shoes")
    second = await create_product(client, "bag")
    created = await start_photo(client, first, "positive", data)
    await send_to_storage(http, created, data, "image/jpeg")  # but never completed

    # The same file for another product, then another file for that product.
    taken = (await start_photo(client, second, "positive", data))["photo"]
    assert (taken["product_id"], taken["category"]) == (second["id"], "bag")
    assert (await client.get(f"/products/{first['id']}")).json()["positive"] is None
    assert await app.state.storage.head(created["photo"]["storage_key"]) is None
    other = (await start_photo(client, second, "positive", unique(SHOE)))["photo"]
    assert (await get_photo(client, other, "positive"))["size_bytes"] is None


async def test_file_that_differs_from_its_hash_is_rejected(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    product = await create_product(client, "shoes")
    created = await start_photo(client, product, "positive", unique(SHOE))
    await send_to_storage(http, created, unique(SHOE), "image/jpeg")
    await client.post(photo_url(created["photo"], "positive") + "/complete")
    await run_worker()
    photo = await get_photo(client, created["photo"], "positive")
    assert photo["status"] == "failed"
    assert "not the one" in photo["error"]
    assert await vectors(photo["id"]) == []


# --- Upload rules -----------------------------------------------------------------------


async def test_complete_before_upload_is_409(client: AsyncClient) -> None:
    product = await create_product(client, "bag")
    created = await start_photo(client, product, "anchor", unique(b"x"))
    resp = await client.post(photo_url(created["photo"], "anchor") + "/complete")
    assert resp.status_code == 409
    assert "uploaded" in resp.json()["detail"]


@pytest.mark.parametrize("kind", list(PhotoKind))
async def test_storage_enforces_size_and_type(
    client: AsyncClient, http: AsyncClient, monkeypatch: pytest.MonkeyPatch, kind: PhotoKind
) -> None:
    product = await create_product(client, "shoes")
    monkeypatch.setattr(catalog_settings, "MAX_UPLOAD_BYTES", 1000)
    created = await start_photo(client, product, kind, unique(b"small"))
    assert (await send_to_storage(http, created, SHOE, "image/jpeg")).status_code == 400

    monkeypatch.undo()
    created = await start_photo(client, product, kind, unique(b"small"))
    created["upload"]["fields"]["Content-Type"] = "text/html"
    assert (await send_to_storage(http, created, b"<script>", "text/html")).status_code == 403


# --- Changing and deleting products -------------------------------------------------------


async def test_category_change_moves_everything(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker, query_image: bytes
) -> None:
    product = await create_product(client, "hat")
    files = {"positive": unique(SHOE), "anchor": unique(WORN)}
    old = {
        "positive": await add_photo(client, http, product, "positive", files["positive"]),
        "anchor": await add_photo(client, http, product, "anchor", files["anchor"], "image/png"),
    }
    await run_worker()
    [before] = await vectors(old["positive"]["id"])

    url = f"/products/{product['id']}"
    resp = await client.patch(url, json={"category": "shoes"})
    assert resp.status_code == 200, resp.text
    changed = resp.json()
    assert changed == (await client.get(url)).json() | {
        # Signed URLs differ from one answer to the next.
        kind: changed[kind]
        for kind in files
    }
    assert changed["category"] == "shoes"
    assert changed["positive"]["status"] == "indexed"  # searchable all along
    assert await app.state.queue.queued_jobs() == []  # and no work for the worker

    vendor_id = await my_id(client)
    for kind, extension in (("positive", "jpg"), ("anchor", "png")):
        new = changed[kind]
        assert new["category"] == "shoes"
        assert new["storage_key"] == f"{kind}/shoes/{vendor_id}/{sha(files[kind])}.{extension}"
        assert await app.state.storage.head(old[kind]["storage_key"]) is None
        assert (await http.get(new["image_url"])).content == files[kind]
    [after] = await vectors(old["positive"]["id"])
    assert np.array_equal(after, before)
    body = await search(client, query_image, top_k=50)
    found = {m["product_id"]: i["category"] for i in body["items"] for m in i["matches"]}
    assert found[product["id"]] == "shoes"


async def test_category_change_during_an_upload(client: AsyncClient, http: AsyncClient) -> None:
    product = await create_product(client, "top")
    data = unique(WORN)
    created = await start_photo(client, product, "anchor", data, "image/png")
    resp = await client.patch(f"/products/{product['id']}", json={"category": "bag"})
    assert resp.status_code == 200
    await send_to_storage(http, created, data, "image/png")  # still to the old folder
    done = (await client.post(photo_url(created["photo"], "anchor") + "/complete")).json()
    assert done["storage_key"] == f"anchor/bag/{await my_id(client)}/{sha(data)}.png"
    assert (await http.get(done["image_url"])).content == data
    assert await app.state.storage.head(created["photo"]["storage_key"]) is None


async def test_category_change_waits_for_running_job(
    client: AsyncClient, http: AsyncClient
) -> None:
    product = await create_product(client, "top")
    photo = await add_photo(client, http, product, "positive", unique(SHOE))
    async with SessionFactory() as session:
        await session.execute(
            update(PositiveImage)
            .where(PositiveImage.id == photo["id"])
            .values(status=PhotoStatus.PROCESSING)
        )
        await session.commit()
    resp = await client.patch(f"/products/{product['id']}", json={"category": "bag"})
    assert resp.status_code == 409
    detail = (await client.get(f"/products/{product['id']}")).json()
    assert detail["category"] == detail["positive"]["category"] == "top"


async def test_delete_product_removes_rows_vectors_and_files(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker, query_image: bytes
) -> None:
    product = await create_product(client, "shoes")
    positive = await add_photo(client, http, product, "positive", unique(SHOE))
    anchor = await add_photo(client, http, product, "anchor", unique(WORN), "image/png")
    await run_worker()
    assert len(await vectors(positive["id"])) == 1
    assert product["id"] in await found_products(client, query_image)

    assert (await client.delete(f"/products/{product['id']}")).status_code == 204
    assert (await client.get(f"/products/{product['id']}")).status_code == 404
    async with SessionFactory() as session:
        assert await session.get(PositiveImage, positive["id"]) is None
        assert await session.get(AnchorImage, anchor["id"]) is None
    assert product["id"] not in await found_products(client, query_image)
    for photo in (positive, anchor):
        assert await app.state.storage.head(photo["storage_key"]) is None


async def test_failed_file_delete_keeps_the_product(
    client: AsyncClient, http: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    product = await create_product(client, "bag")
    await add_photo(client, http, product, "anchor", unique(WORN), "image/png")

    async def broken(_: str) -> None:
        raise ConnectionError

    monkeypatch.setattr(app.state.storage, "delete", broken)
    with pytest.raises(ConnectionError):
        await client.delete(f"/products/{product['id']}")
    monkeypatch.undo()
    assert (await client.get(f"/products/{product['id']}")).json()["anchor"]
    assert (await client.delete(f"/products/{product['id']}")).status_code == 204


async def test_job_for_deleted_photo_is_skipped(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    product = await create_product(client, "shoes")
    photo = await add_photo(client, http, product, "positive", unique(SHOE))
    assert (await client.delete(photo_url(photo, "positive"))).status_code == 204
    await run_worker()  # the queued job finds no row and must do nothing
    assert await vectors(photo["id"]) == []
    assert await app.state.storage.head(photo["storage_key"]) is None


# --- Sweeper ----------------------------------------------------------------------------


async def test_sweeper_requeues_lost_jobs_and_drops_abandoned_uploads(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    async def positive() -> dict:
        product = await create_product(client, "bag")
        return await add_photo(client, http, product, "positive", unique(SHOE))

    stuck, never_queued = await positive(), await positive()
    await app.state.queue.flushdb()  # pretend both jobs were lost
    product = await create_product(client, "bag")
    long_ago = datetime.now(UTC) - timedelta(days=2)
    processing = {"status": PhotoStatus.PROCESSING, "attempts": 1, "updated_at": long_ago}
    changes = [
        (PositiveImage, stuck["id"], processing),
        (PositiveImage, never_queued["id"], {"updated_at": long_ago}),
    ]
    for kind, model in PHOTO_MODELS.items():
        abandoned = (await start_photo(client, product, kind, unique(b"x")))["photo"]
        changes.append((model, abandoned["id"], {"created_at": long_ago}))
    async with SessionFactory() as session:
        for model, photo_id, values in changes:
            await session.execute(update(model).where(model.id == photo_id).values(**values))
        await session.commit()

    result = await sweep({"redis": app.state.queue, "storage": app.state.storage})
    assert result["requeued"] >= 2
    assert result["abandoned"] >= 2
    for photo in (stuck, never_queued):
        assert await app.state.queue.exists(f"arq:job:{index_job_id(photo['id'])}")
    left = (await client.get(f"/products/{product['id']}")).json()
    assert (left["positive"], left["anchor"]) == (None, None)

    await run_worker()
    for photo in (stuck, never_queued):
        assert (await get_photo(client, photo, "positive"))["status"] == "indexed"
