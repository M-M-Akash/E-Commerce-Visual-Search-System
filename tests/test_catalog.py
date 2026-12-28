"""Product endpoints and the Postgres ↔ search contract, against real services."""

import hashlib
from pathlib import Path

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

BAG = Path("tests/fixtures/bag_1.jpg").read_bytes()


async def test_list_filters_and_paginates(client: AsyncClient, positives: dict[str, dict]) -> None:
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
    assert (bag["positive"]["status"], bag["anchor"]) == ("indexed", None)
    assert "X-Amz-Signature" in bag["positive"]["image_url"]
    ids = [p["id"] for p in everything]
    assert all(type(i) is int for i in ids)
    assert ids == sorted(ids, reverse=True)  # newest first


async def test_get_product_with_photos(
    client: AsyncClient, positives: dict[str, dict], http: AsyncClient
) -> None:
    vendor = (await client.get("/vendors/me")).json()
    photo = await get_photo(client, positives["bag_1.jpg"], "positive")
    assert photo["status"] == "indexed"
    assert photo["storage_key"] == (
        f"positive/bag/{vendor['id']}/{hashlib.sha256(BAG).hexdigest()}.jpg"
    )
    assert photo["width"] and photo["height"] and photo["size_bytes"]
    assert (await http.get(photo["image_url"])).content == BAG


async def test_unknown_ids_are_404(client: AsyncClient, positives: dict[str, dict]) -> None:
    assert (await client.get("/products/999999999")).status_code == 404
    for bad in ("not-a-number", "0", str(2**63)):  # the last doesn't fit in the column
        assert (await client.get(f"/products/{bad}")).status_code == 422
    # This product has a positive but no anchor.
    url = f"/products/{positives['bag_1.jpg']['product_id']}"
    assert (await client.delete(f"{url}/anchor")).status_code == 404
    assert (await client.post(f"{url}/anchor/complete")).status_code == 404
    assert (await client.delete(f"{url}/other")).status_code == 422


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
    for kind in ("positive", "anchor"):
        url = f"/products/{product['id']}/{kind}"
        for change in ({"content_type": "image/gif"}, {"size_bytes": 0}, {"sha256": "abc"}):
            resp = await client.post(url, json=photo_payload(b"x", **change))
            assert resp.status_code == 422, change
        too_big = photo_payload(b"x", size_bytes=catalog_settings.MAX_UPLOAD_BYTES + 1)
        resp = await client.post(url, json=too_big)
        assert resp.status_code == 413
        assert "20 MB" in resp.json()["detail"]
        assert (await client.get(f"/products/{product['id']}")).json()[kind] is None


async def test_rename_touches_nothing_else(client: AsyncClient, positives: dict[str, dict]) -> None:
    photo = positives["top_4.jpg"]
    resp = await client.patch(f"/products/{photo['product_id']}", json={"name": "Blue tee"})
    assert (resp.status_code, resp.json()["name"]) == (200, "Blue tee")
    assert (await get_photo(client, photo, "positive"))["status"] == "indexed"


async def test_category_check_constraint(database: None) -> None:
    async with SessionFactory() as session:
        session.add(Product(vendor_id=1, name="x", category="sock"))
        with pytest.raises(IntegrityError, match="product_category_check"):
            await session.commit()


async def test_search_only_returns_indexed_photos(
    client: AsyncClient, positives: dict[str, dict], query_image: bytes
) -> None:
    before = await search(client, query_image, top_k=3)
    hidden = before["items"][0]["matches"][0]["image_id"]

    async def set_status(status: PhotoStatus) -> None:
        async with SessionFactory() as session:
            await session.execute(
                update(PositiveImage).where(PositiveImage.id == hidden).values(status=status)
            )
            await session.commit()

    await set_status(PhotoStatus.FAILED)
    try:
        after = await search(client, query_image, top_k=3)
        returned = {m["image_id"] for i in after["items"] for m in i["matches"]}
        assert hidden not in returned
        # Overfetch keeps the list full even though a hit was filtered out.
        assert len(after["items"][0]["matches"]) == 3
    finally:
        await set_status(PhotoStatus.INDEXED)
