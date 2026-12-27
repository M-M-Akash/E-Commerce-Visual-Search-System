"""Product endpoints and the Postgres ↔ search contract, against real services."""

from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from src.catalog.config import catalog_settings
from src.catalog.constants import PhotoStatus
from src.catalog.models import PositiveImage, Product
from src.database import SessionFactory
from tests.helpers import create_product, get_photo, photo_payload, search

pytestmark = pytest.mark.integration


async def test_list_filters_paginates_and_counts(
    client: AsyncClient, positives: dict[str, dict]
) -> None:
    first = (await client.get("/products", params={"category": "hat", "limit": 2})).json()
    assert first["total"] >= 4
    assert len(first["items"]) == 2
    assert all(p["category"] == "hat" for p in first["items"])
    second = (
        await client.get("/products", params={"category": "hat", "limit": 2, "offset": 2})
    ).json()
    assert {p["id"] for p in first["items"]}.isdisjoint(p["id"] for p in second["items"])

    everything = (await client.get("/products", params={"limit": 200})).json()["items"]
    [bag] = [p for p in everything if p["id"] == positives["bag_1.jpg"]["product_id"]]
    assert (bag["positives"], bag["anchors"], bag["waiting"], bag["failed"]) == (1, 0, 0, 0)
    assert "X-Amz-Signature" in bag["cover_url"]


async def test_get_product_with_photos(
    client: AsyncClient, positives: dict[str, dict], http: AsyncClient
) -> None:
    photo = await get_photo(client, positives["bag_1.jpg"], "positives")
    assert photo["status"] == "indexed"
    assert photo["storage_key"] == f"positive/bag/{photo['id']}.jpg"
    assert photo["box"] is None
    assert photo["width"] and photo["height"] and photo["size_bytes"]
    assert (await http.get(photo["image_url"])).status_code == 200


async def test_unknown_ids_are_404(client: AsyncClient, positives: dict[str, dict]) -> None:
    assert (await client.get(f"/products/{uuid4()}")).status_code == 404
    assert (await client.get("/products/not-a-uuid")).status_code == 422
    # A photo is only reachable through its own product and kind.
    bag, hat = positives["bag_1.jpg"], positives["hat_1.jpg"]
    for path in (
        f"{hat['product_id']}/positives/{bag['id']}",
        f"{bag['product_id']}/anchors/{bag['id']}",
    ):
        assert (await client.delete(f"/products/{path}")).status_code == 404
        assert (await client.post(f"/products/{path}/complete")).status_code == 404


async def test_rejects_bad_input_without_creating_rows(client: AsyncClient) -> None:
    before = (await client.get("/products")).json()["total"]
    for bad in (
        {"name": "Sock", "category": "sock"},
        {"name": "   ", "category": "bag"},
        {"category": "bag"},
    ):
        assert (await client.post("/products", json=bad)).status_code == 422
    assert (await client.get("/products")).json()["total"] == before

    product = await create_product(client, "bag", name="  Tote  ")
    assert product["name"] == "Tote"
    url = f"/products/{product['id']}/positives"
    for change in ({"content_type": "image/gif"}, {"size_bytes": 0}, {"sha256": "abc"}):
        resp = await client.post(url, json=photo_payload(b"x", **change))
        assert resp.status_code == 422, change
    too_big = photo_payload(b"x", size_bytes=catalog_settings.MAX_UPLOAD_BYTES + 1)
    resp = await client.post(url, json=too_big)
    assert resp.status_code == 413
    assert "20 MB" in resp.json()["detail"]
    assert (await client.get(f"/products/{product['id']}")).json()["positives"] == []


async def test_rename_touches_nothing_else(client: AsyncClient, positives: dict[str, dict]) -> None:
    photo = positives["top_4.jpg"]
    resp = await client.patch(f"/products/{photo['product_id']}", json={"name": "Blue tee"})
    assert (resp.status_code, resp.json()["name"]) == (200, "Blue tee")
    assert (await get_photo(client, photo, "positives"))["status"] == "indexed"


async def test_category_check_constraint(database: None) -> None:
    async with SessionFactory() as session:
        session.add(Product(name="x", category="sock"))
        with pytest.raises(IntegrityError):
            await session.commit()


async def test_search_only_returns_indexed_photos(
    client: AsyncClient, positives: dict[str, dict], query_image: bytes
) -> None:
    before = await search(client, query_image, top_k=3)
    hidden = UUID(before["items"][0]["matches"][0]["image_id"])

    async def set_status(status: PhotoStatus) -> None:
        async with SessionFactory() as session:
            await session.execute(
                update(PositiveImage).where(PositiveImage.id == hidden).values(status=status)
            )
            await session.commit()

    await set_status(PhotoStatus.FAILED)
    try:
        after = await search(client, query_image, top_k=3)
        returned = {UUID(m["image_id"]) for i in after["items"] for m in i["matches"]}
        assert hidden not in returned
        # Overfetch keeps the list full even though a hit was filtered out.
        assert len(after["items"][0]["matches"]) == 3
    finally:
        await set_status(PhotoStatus.INDEXED)
