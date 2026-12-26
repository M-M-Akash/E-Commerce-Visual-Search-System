"""Upload → complete → worker → searchable, against real Postgres, Qdrant, Redis and
object storage, with the real Arq worker run in-process."""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from arq.worker import Worker
from httpx import AsyncClient
from sqlalchemy import update

from src.database import SessionFactory
from src.gallery.config import gallery_settings
from src.gallery.constants import ImageStatus
from src.gallery.models import GalleryImage
from src.indexing.constants import index_job_id
from src.indexing.tasks import sweep
from src.main import app
from src.ml.config import ml_settings
from src.vector_store.config import qdrant_settings
from tests.helpers import search

pytestmark = pytest.mark.integration

RunWorker = Callable[[], Awaitable[Worker]]
SHOE = Path("tests/fixtures/shoes_1.jpg")


@pytest.fixture(scope="session")
def shoe_bytes() -> bytes:
    return SHOE.read_bytes()


@pytest.fixture(scope="session")
def query_image() -> bytes:
    return Path("media/query_image1.png").read_bytes()


async def start_upload(
    client: AsyncClient, category: str, content_type: str, size_bytes: int = 1
) -> dict:
    payload = {"category": category, "content_type": content_type, "size_bytes": size_bytes}
    resp = await client.post("/gallery/images", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


async def upload_to_storage(http: AsyncClient, created: dict, data: bytes, content_type: str):
    upload = created["upload"]
    return await http.post(
        upload["url"], data=upload["fields"], files={"file": ("upload", data, content_type)}
    )


async def upload_and_complete(
    client: AsyncClient, http: AsyncClient, data: bytes, category: str = "shoes"
) -> dict:
    created = await start_upload(client, category, "image/jpeg")
    assert (await upload_to_storage(http, created, data, "image/jpeg")).status_code == 204
    resp = await client.post(f"/gallery/images/{created['image']['id']}/complete")
    assert resp.status_code == 202, resp.text
    return resp.json()


async def get_image(client: AsyncClient, image_id: str) -> dict:
    resp = await client.get(f"/gallery/images/{image_id}")
    assert resp.status_code == 200, resp.text
    return resp.json()


async def test_upload_is_indexed_and_searchable(
    client: AsyncClient,
    http: AsyncClient,
    run_worker: RunWorker,
    shoe_bytes: bytes,
    query_image: bytes,
    gallery: dict[str, str],
) -> None:
    created = await start_upload(client, "shoes", "image/jpeg")
    image = created["image"]
    assert image["status"] == "pending"
    assert image["image_url"] is None
    assert image["storage_key"] == f"shoes/{image['id']}.jpg"

    assert (await upload_to_storage(http, created, shoe_bytes, "image/jpeg")).status_code == 204
    completed = (await client.post(f"/gallery/images/{image['id']}/complete")).json()
    assert completed["status"] == "pending"
    assert completed["size_bytes"] == len(shoe_bytes)
    assert (await http.get(completed["image_url"])).content == shoe_bytes

    await run_worker()

    indexed = await get_image(client, image["id"])
    assert indexed["status"] == "indexed"
    assert indexed["attempts"] == 1
    assert indexed["error"] is None
    assert indexed["embedding_model"] == ml_settings.ENCODER_CHECKPOINT
    assert indexed["width"] and indexed["height"]

    # The stored vector is the encoder's embedding of exactly this file.
    (point,) = await app.state.qdrant.retrieve(
        qdrant_settings.COLLECTION, ids=[image["id"]], with_vectors=True, with_payload=True
    )
    assert point.payload == {"category": "shoes", "storage_key": image["storage_key"]}
    expected, _, _ = app.state.models.embed_gallery_image(shoe_bytes)
    assert float(np.dot(point.vector, expected)) > 0.999

    # The outfit photo's shoes already matched this product (score ~0.88), so the new
    # copy must now show up next to the original. (Plain product shots are a poor query:
    # the detector was trained on worn outfits and often misses isolated items.)
    body = await search(client, query_image, top_k=50)
    shoe_items = [i for i in body["items"] if i["category"] == "shoes"]
    assert shoe_items
    assert image["id"] in {m["image_id"] for i in shoe_items for m in i["matches"]}


async def test_complete_before_upload_is_409(client: AsyncClient) -> None:
    created = await start_upload(client, "bag", "image/png")
    resp = await client.post(f"/gallery/images/{created['image']['id']}/complete")
    assert resp.status_code == 409
    assert "uploaded" in resp.json()["detail"]


async def test_complete_indexed_image_is_409(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker, shoe_bytes: bytes
) -> None:
    image = await upload_and_complete(client, http, shoe_bytes)
    await run_worker()
    resp = await client.post(f"/gallery/images/{image['id']}/complete")
    assert resp.status_code == 409


async def test_create_rejects_unknown_category_and_type(client: AsyncClient) -> None:
    bad_category = {"category": "sock", "content_type": "image/jpeg", "size_bytes": 1}
    bad_type = {"category": "bag", "content_type": "image/gif", "size_bytes": 1}
    assert (await client.post("/gallery/images", json=bad_category)).status_code == 422
    assert (await client.post("/gallery/images", json=bad_type)).status_code == 422


async def test_storage_enforces_size_and_type(
    client: AsyncClient, http: AsyncClient, monkeypatch: pytest.MonkeyPatch, shoe_bytes: bytes
) -> None:
    monkeypatch.setattr(gallery_settings, "MAX_UPLOAD_BYTES", 1000)
    created = await start_upload(client, "shoes", "image/jpeg")
    assert (await upload_to_storage(http, created, shoe_bytes, "image/jpeg")).status_code == 400

    monkeypatch.undo()
    created = await start_upload(client, "shoes", "image/jpeg")
    forged = {**created, "upload": {**created["upload"]}}
    forged["upload"]["fields"] = {**created["upload"]["fields"], "Content-Type": "text/html"}
    resp = await upload_to_storage(http, forged, b"<script>", "text/html")
    assert resp.status_code == 403


async def test_corrupt_upload_fails_without_retry_and_can_be_retried(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker
) -> None:
    image = await upload_and_complete(client, http, b"definitely not a jpeg")
    await run_worker()

    failed = await get_image(client, image["id"])
    assert failed["status"] == "failed"
    assert failed["attempts"] == 1  # permanent error: no automatic retries
    assert "InvalidImage" in failed["error"]

    # A failed image can be re-queued explicitly.
    assert (await client.post(f"/gallery/images/{image['id']}/complete")).status_code == 202
    await run_worker()
    assert (await get_image(client, image["id"]))["attempts"] == 2


async def test_delete_removes_row_point_and_file(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker, shoe_bytes: bytes
) -> None:
    image = await upload_and_complete(client, http, shoe_bytes)
    await run_worker()

    assert (await client.delete(f"/gallery/images/{image['id']}")).status_code == 204
    assert (await client.get(f"/gallery/images/{image['id']}")).status_code == 404
    assert await app.state.qdrant.retrieve(qdrant_settings.COLLECTION, ids=[image["id"]]) == []
    assert await app.state.storage.head(image["storage_key"]) is None


async def test_job_for_deleted_image_is_skipped(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker, shoe_bytes: bytes
) -> None:
    image = await upload_and_complete(client, http, shoe_bytes)
    assert (await client.delete(f"/gallery/images/{image['id']}")).status_code == 204
    await run_worker()  # the queued job finds no row and must not create a point
    assert await app.state.qdrant.retrieve(qdrant_settings.COLLECTION, ids=[image["id"]]) == []


async def test_sweeper_requeues_stuck_and_drops_abandoned(
    client: AsyncClient, http: AsyncClient, run_worker: RunWorker, shoe_bytes: bytes
) -> None:
    stuck = await upload_and_complete(client, http, shoe_bytes)
    await app.state.queue.flushdb()  # pretend the worker died with the job
    abandoned = (await start_upload(client, "hat", "image/jpeg"))["image"]

    long_ago = datetime.now(UTC) - timedelta(days=2)
    async with SessionFactory() as session:
        await session.execute(
            update(GalleryImage)
            .where(GalleryImage.id == UUID(stuck["id"]))
            .values(status=ImageStatus.PROCESSING, attempts=1, updated_at=long_ago)
        )
        await session.execute(
            update(GalleryImage)
            .where(GalleryImage.id == UUID(abandoned["id"]))
            .values(created_at=long_ago)
        )
        await session.commit()

    result = await sweep({"redis": app.state.queue, "storage": app.state.storage})
    assert result["requeued"] >= 1
    assert result["abandoned"] >= 1
    assert await app.state.queue.exists(f"arq:job:{index_job_id(stuck['id'])}")
    assert (await client.get(f"/gallery/images/{abandoned['id']}")).status_code == 404

    await run_worker()
    assert (await get_image(client, stuck["id"]))["status"] == "indexed"


async def test_create_rejects_oversized_file_without_a_row(client: AsyncClient) -> None:
    before = (await client.get("/gallery/stats")).json()["total"]
    payload = {"category": "bag", "content_type": "image/jpeg"}

    too_big = payload | {"size_bytes": gallery_settings.MAX_UPLOAD_BYTES + 1}
    resp = await client.post("/gallery/images", json=too_big)
    assert resp.status_code == 413, resp.text
    assert "20 MB" in resp.json()["detail"]
    assert (await client.post("/gallery/images", json=payload)).status_code == 422  # no size
    empty = payload | {"size_bytes": 0}
    assert (await client.post("/gallery/images", json=empty)).status_code == 422

    assert (await client.get("/gallery/stats")).json()["total"] == before
