"""Upload → complete → worker → searchable (positives) or boxed (anchors), against real
Postgres, Qdrant, Redis and object storage, with the real Arq worker run in-process."""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from arq.worker import Worker
from httpx import AsyncClient
from sqlalchemy import update

from src.catalog.config import catalog_settings
from src.catalog.constants import PhotoKind, PhotoStatus
from src.catalog.models import AnchorImage, PositiveImage
from src.catalog.service import PHOTO_MODELS
from src.database import SessionFactory
from src.indexing.constants import photo_job_id
from src.indexing.tasks import sweep
from src.main import app
from src.ml.service import VisualSearchModels
from src.vector_store.config import qdrant_settings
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
# A man in a tee with a tote bag, trousers cut off at the waist: top, bag and bottom, no hat.
OUTFIT = Path("media/query_image6.png").read_bytes()


async def points(*photo_ids: str) -> list:
    return await app.state.qdrant.retrieve(
        qdrant_settings.COLLECTION, ids=list(photo_ids), with_vectors=True, with_payload=True
    )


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
    created = await start_photo(client, product, "positives", shoe)
    photo = created["photo"]
    assert (photo["status"], photo["category"], photo["image_url"]) == ("pending", "shoes", None)
    assert photo["storage_key"] == f"positive/shoes/{photo['id']}.jpg"

    assert (await send_to_storage(http, created, shoe, "image/jpeg")).status_code == 204
    completed = (await client.post(photo_url(photo, "positives") + "/complete")).json()
    assert (completed["status"], completed["size_bytes"]) == ("pending", len(shoe))
    assert (await http.get(completed["image_url"])).content == shoe

    await run_worker()

    indexed = await get_photo(client, photo, "positives")
    assert (indexed["status"], indexed["attempts"], indexed["error"]) == ("indexed", 1, None)
    assert indexed["width"] and indexed["height"]
    resp = await client.post(photo_url(photo, "positives") + "/complete")
    assert resp.status_code == 409  # already done

    # The stored vector is the encoder's embedding of exactly this file.
    [point] = await points(photo["id"])
    assert point.payload == {"category": "shoes", "storage_key": photo["storage_key"]}
    expected, _, _ = app.state.models.embed_product_photo(shoe)
    assert float(np.dot(point.vector, expected)) > 0.999

    # The outfit photo's shoes match this product. (Plain product shots are a poor query:
    # the detector was trained on worn outfits and often misses isolated items.)
    body = await search(client, query_image, top_k=50)
    shoe_items = [i for i in body["items"] if i["category"] == "shoes"]
    assert shoe_items
    assert product["id"] in {m["product_id"] for i in shoe_items for m in i["matches"]}


async def test_product_with_two_positives_is_one_match(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker, query_image: bytes
) -> None:
    product = await create_product(client, "shoes")
    for _ in range(2):
        await add_photo(client, http, product, "positives", unique(SHOE))
    await run_worker()
    detail = (await client.get(f"/products/{product['id']}")).json()
    assert [p["status"] for p in detail["positives"]] == ["indexed", "indexed"]

    body = await search(client, query_image, top_k=50)
    for item in body["items"]:
        found = [m["product_id"] for m in item["matches"]]
        assert len(found) == len(set(found))
        assert item["category"] != "shoes" or product["id"] in found


async def test_corrupt_upload_fails_without_retry_and_can_be_retried(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    product = await create_product(client, "shoes")
    photo = await add_photo(client, http, product, "positives", unique(b"not a jpeg"))
    await run_worker()
    failed = await get_photo(client, photo, "positives")
    assert (failed["status"], failed["attempts"]) == ("failed", 1)  # no automatic retries
    assert "could not be read" in failed["error"]

    assert (await client.post(photo_url(photo, "positives") + "/complete")).status_code == 202
    await run_worker()
    assert (await get_photo(client, photo, "positives"))["attempts"] == 2


# --- Anchors ----------------------------------------------------------------------------


async def test_anchor_keeps_only_the_item_of_the_products_category(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    """One outfit photo, three products: the box follows the product's category."""
    photos = {}
    for category in ("bag", "top", "hat"):
        product = await create_product(client, category)
        photos[category] = await add_photo(client, http, product, "anchors", OUTFIT, "image/png")
    await run_worker()

    _, detections = app.state.models.decode_and_detect(OUTFIT)
    for category in ("bag", "top"):
        anchor = await get_photo(client, photos[category], "anchors")
        assert anchor["status"] == "ready"
        assert anchor["storage_key"] == f"anchor/{category}/{anchor['id']}.png"
        [expected] = [d.box for d in detections if d.category == category]
        assert list(anchor["box"].values()) == pytest.approx(expected, abs=0.01)
        assert (anchor["width"], anchor["height"]) == (1140, 1246)

    hat = await get_photo(client, photos["hat"], "anchors")
    assert (hat["status"], hat["box"]) == ("failed", None)
    assert hat["error"] == "No hat found in this photo"

    assert await points(*(p["id"] for p in photos.values())) == []  # never indexed


async def test_largest_item_of_the_category_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    from src.ml.service import Detection

    found = [
        Detection("bag", 0.9, (0, 0, 10, 10)),
        Detection("bag", 0.4, (0, 0, 50, 50)),
        Detection("top", 0.9, (0, 0, 99, 99)),
    ]
    models = VisualSearchModels.__new__(VisualSearchModels)  # no need to load anything
    image = Image.new("RGB", (100, 100))
    monkeypatch.setattr(models, "decode_and_detect", lambda _: (image, found))
    assert models.locate_item(b"", "bag") == ((0, 0, 50, 50), 100, 100)
    assert models.locate_item(b"", "hat") == (None, 100, 100)


# --- Duplicates -------------------------------------------------------------------------


async def test_duplicates(client: AsyncClient, http: AsyncClient) -> None:
    data = unique(SHOE)
    first = await create_product(client, "shoes", name="First")
    second = await create_product(client, "shoes", name="Second")

    async def status(product: dict, kind: str) -> tuple[int, str]:
        resp = await client.post(f"/products/{product['id']}/{kind}", json=photo_payload(data))
        return resp.status_code, resp.json().get("detail", "")

    # A positive belongs to one product only.
    await add_photo(client, http, first, "positives", data)
    for product in (first, second):
        assert await status(product, "positives") == (409, "This photo is already in 'First'")

    # An anchor may serve several products, but only once each.
    await add_photo(client, http, first, "anchors", data)
    assert (await status(first, "anchors"))[0] == 409
    await add_photo(client, http, second, "anchors", data)


async def test_unfinished_upload_does_not_block_the_same_file(client: AsyncClient) -> None:
    data = unique(SHOE)
    first = await create_product(client, "shoes")
    second = await create_product(client, "bag")
    abandoned = (await start_photo(client, first, "positives", data))["photo"]
    taken_over = (await start_photo(client, second, "positives", data))["photo"]
    assert taken_over["id"] == abandoned["id"]
    assert (taken_over["product_id"], taken_over["category"]) == (second["id"], "bag")
    assert taken_over["storage_key"].startswith("positive/bag/")


async def test_file_that_differs_from_its_hash_is_rejected(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    product = await create_product(client, "shoes")
    created = await start_photo(client, product, "positives", unique(SHOE))
    await send_to_storage(http, created, unique(SHOE), "image/jpeg")
    await client.post(photo_url(created["photo"], "positives") + "/complete")
    await run_worker()
    photo = await get_photo(client, created["photo"], "positives")
    assert photo["status"] == "failed"
    assert "not the one" in photo["error"]
    assert await points(photo["id"]) == []


# --- Upload rules -----------------------------------------------------------------------


async def test_complete_before_upload_is_409(client: AsyncClient) -> None:
    product = await create_product(client, "bag")
    created = await start_photo(client, product, "anchors", unique(b"x"))
    resp = await client.post(photo_url(created["photo"], "anchors") + "/complete")
    assert resp.status_code == 409
    assert "uploaded" in resp.json()["detail"]


async def test_storage_enforces_size_and_type(
    client: AsyncClient, http: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    product = await create_product(client, "shoes")
    monkeypatch.setattr(catalog_settings, "MAX_UPLOAD_BYTES", 1000)
    created = await start_photo(client, product, "positives", unique(b"small"))
    assert (await send_to_storage(http, created, SHOE, "image/jpeg")).status_code == 400

    monkeypatch.undo()
    created = await start_photo(client, product, "positives", unique(b"small"))
    created["upload"]["fields"]["Content-Type"] = "text/html"
    assert (await send_to_storage(http, created, b"<script>", "text/html")).status_code == 403


# --- Changing and deleting products -------------------------------------------------------


async def test_category_change_moves_everything(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    product = await create_product(client, "top")
    positive = await add_photo(client, http, product, "positives", unique(SHOE))
    anchor = await add_photo(client, http, product, "anchors", unique(OUTFIT), "image/png")
    await run_worker()
    top_box = (await get_photo(client, anchor, "anchors"))["box"]

    url = f"/products/{product['id']}"
    resp = await client.patch(url, json={"category": "bag"})
    assert (resp.status_code, resp.json()["category"]) == (200, "bag")
    waiting = await get_photo(client, anchor, "anchors")
    assert (waiting["status"], waiting["category"], waiting["box"]) == ("pending", "bag", None)
    await run_worker()

    detail = (await client.get(url)).json()
    [new_positive], [new_anchor] = detail["positives"], detail["anchors"]
    assert (new_positive["status"], new_anchor["status"]) == ("indexed", "ready")
    assert new_positive["storage_key"] == f"positive/bag/{positive['id']}.jpg"
    assert new_anchor["storage_key"] == f"anchor/bag/{anchor['id']}.png"
    assert new_anchor["box"]["x1"] < top_box["x1"]  # the tote hangs left of the tee
    assert new_anchor["box"] != top_box
    [point] = await points(positive["id"])
    assert point.payload == {"category": "bag", "storage_key": new_positive["storage_key"]}
    for old, new in ((positive, new_positive), (anchor, new_anchor)):
        assert await app.state.storage.head(old["storage_key"]) is None
        assert await app.state.storage.head(new["storage_key"]) is not None


async def test_category_change_waits_for_running_job(
    client: AsyncClient, http: AsyncClient
) -> None:
    product = await create_product(client, "top")
    photo = await add_photo(client, http, product, "positives", unique(SHOE))
    async with SessionFactory() as session:
        await session.execute(
            update(PositiveImage)
            .where(PositiveImage.id == UUID(photo["id"]))
            .values(status=PhotoStatus.PROCESSING)
        )
        await session.commit()
    resp = await client.patch(f"/products/{product['id']}", json={"category": "bag"})
    assert resp.status_code == 409
    detail = (await client.get(f"/products/{product['id']}")).json()
    assert detail["category"] == detail["positives"][0]["category"] == "top"


async def test_delete_product_removes_rows_vectors_and_files(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    product = await create_product(client, "bag")
    positive = await add_photo(client, http, product, "positives", unique(SHOE))
    anchor = await add_photo(client, http, product, "anchors", unique(OUTFIT), "image/png")
    await run_worker()
    assert len(await points(positive["id"])) == 1

    assert (await client.delete(f"/products/{product['id']}")).status_code == 204
    assert (await client.get(f"/products/{product['id']}")).status_code == 404
    async with SessionFactory() as session:
        assert await session.get(PositiveImage, UUID(positive["id"])) is None
        assert await session.get(AnchorImage, UUID(anchor["id"])) is None
    assert await points(positive["id"]) == []
    for photo in (positive, anchor):
        assert await app.state.storage.head(photo["storage_key"]) is None


async def test_job_for_deleted_photo_is_skipped(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    product = await create_product(client, "shoes")
    photo = await add_photo(client, http, product, "positives", unique(SHOE))
    assert (await client.delete(photo_url(photo, "positives"))).status_code == 204
    await run_worker()  # the queued job finds no row and must not create a point
    assert await points(photo["id"]) == []
    assert await app.state.storage.head(photo["storage_key"]) is None


# --- Sweeper ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", list(PhotoKind))
async def test_sweeper_requeues_lost_jobs_and_drops_abandoned_uploads(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker, kind: PhotoKind
) -> None:
    product = await create_product(client, "bag")
    stuck = await add_photo(client, http, product, kind, unique(OUTFIT), "image/png")
    never_queued = await add_photo(client, http, product, kind, unique(OUTFIT), "image/png")
    await app.state.queue.flushdb()  # pretend both jobs were lost
    abandoned = (await start_photo(client, product, kind, unique(b"x")))["photo"]

    model = PHOTO_MODELS[kind]
    long_ago = datetime.now(UTC) - timedelta(days=2)
    changes = {
        stuck["id"]: {"status": PhotoStatus.PROCESSING, "attempts": 1, "updated_at": long_ago},
        never_queued["id"]: {"updated_at": long_ago},
        abandoned["id"]: {"created_at": long_ago},
    }
    async with SessionFactory() as session:
        for photo_id, values in changes.items():
            await session.execute(update(model).where(model.id == UUID(photo_id)).values(**values))
        await session.commit()

    result = await sweep({"redis": app.state.queue, "storage": app.state.storage})
    assert result["requeued"] >= 2
    assert result["abandoned"] >= 1
    for photo in (stuck, never_queued):
        assert await app.state.queue.exists(f"arq:job:{photo_job_id(kind, photo['id'])}")

    await run_worker()
    detail = (await client.get(f"/products/{product['id']}")).json()[kind]
    assert {p["id"] for p in detail} == {stuck["id"], never_queued["id"]}
    assert {p["status"] for p in detail} <= {"indexed", "ready"}
