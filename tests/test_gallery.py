"""Gallery endpoints and the Postgres ↔ search contract, against real Postgres + Qdrant."""

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from src.database import SessionFactory
from src.gallery.constants import Category, ImageStatus
from src.gallery.models import GalleryImage
from tests.helpers import search

pytestmark = pytest.mark.integration


@pytest.fixture(scope="session")
def query_image() -> bytes:
    return Path("media/query_image1.png").read_bytes()


async def test_stats(client: AsyncClient, gallery: dict[str, str]) -> None:
    resp = await client.get("/gallery/stats")
    assert resp.status_code == 200
    body = resp.json()
    # Other test modules add images too, so the seeded fixtures are a lower bound.
    assert body["by_status"]["indexed"] >= len(gallery)
    assert body["total"] == sum(body["by_status"].values())
    assert set(body["by_category"]) <= set(Category)


async def test_list_filters_and_paginates(client: AsyncClient, gallery: dict[str, str]) -> None:
    resp = await client.get("/gallery/images", params={"category": "hat", "limit": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] >= 4
    assert len(body["items"]) == 2
    assert all(item["category"] == "hat" for item in body["items"])

    second = await client.get(
        "/gallery/images", params={"category": "hat", "limit": 2, "offset": 2}
    )
    first_ids = {i["id"] for i in body["items"]}
    assert first_ids.isdisjoint(i["id"] for i in second.json()["items"])


async def test_list_rejects_bad_filters(client: AsyncClient) -> None:
    assert (await client.get("/gallery/images", params={"category": "sock"})).status_code == 422
    assert (await client.get("/gallery/images", params={"limit": 10_000})).status_code == 422


async def test_get_image(client: AsyncClient, gallery: dict[str, str], http: AsyncClient) -> None:
    resp = await client.get(f"/gallery/images/{gallery['bag_1.jpg']}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "indexed"
    assert body["storage_key"] == f"bag/{body['id']}.jpg"  # one folder per category
    assert "X-Amz-Signature" in body["image_url"]
    assert (await http.get(body["image_url"])).status_code == 200
    assert body["width"] and body["height"] and body["size_bytes"]


async def test_get_unknown_image_is_404(client: AsyncClient) -> None:
    assert (await client.get(f"/gallery/images/{uuid4()}")).status_code == 404
    assert (await client.get("/gallery/images/not-a-uuid")).status_code == 422


async def test_category_check_constraint() -> None:
    async with SessionFactory() as session:
        session.add(GalleryImage(storage_key="x/y.jpg", category="sock"))
        with pytest.raises(IntegrityError):
            await session.commit()


async def test_search_only_returns_indexed_images(
    client: AsyncClient, gallery: dict[str, str], query_image: bytes
) -> None:
    before = await search(client, query_image, top_k=3)
    hidden = UUID(before["items"][0]["matches"][0]["image_id"])

    async with SessionFactory() as session:
        await session.execute(
            update(GalleryImage).where(GalleryImage.id == hidden).values(status=ImageStatus.FAILED)
        )
        await session.commit()
    try:
        after = await search(client, query_image, top_k=3)
        returned = {UUID(m["image_id"]) for i in after["items"] for m in i["matches"]}
        assert hidden not in returned
        # Overfetch keeps the list full even though a hit was filtered out.
        assert len(after["items"][0]["matches"]) == 3
    finally:
        async with SessionFactory() as session:
            await session.execute(
                update(GalleryImage)
                .where(GalleryImage.id == hidden)
                .values(status=ImageStatus.INDEXED)
            )
            await session.commit()
