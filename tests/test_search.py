"""End-to-end tests against the real models and the Qdrant server.

Requires: docker compose up -d
"""

import io
from pathlib import Path

import pytest
from httpx import AsyncClient
from PIL import Image

from src.search.config import search_settings
from tests.helpers import search

pytestmark = pytest.mark.integration

QUERY_IMAGE = Path("media/query_image1.png")


@pytest.fixture(scope="session")
def query_image() -> bytes:
    return QUERY_IMAGE.read_bytes()


async def test_ready(client: AsyncClient) -> None:
    resp = await client.get("/health/ready")
    assert resp.status_code == 200, resp.text


async def test_categories(client: AsyncClient) -> None:
    resp = await client.get("/search/categories")
    assert resp.status_code == 200
    assert set(resp.json()["categories"]) == {
        "bag",
        "bottom",
        "dress",
        "hat",
        "outer",
        "shoes",
        "top",
    }


async def test_search_returns_same_category_matches(
    client: AsyncClient, gallery: dict[str, str], http: AsyncClient, query_image: bytes
) -> None:
    body = await search(client, query_image, top_k=3)
    assert body["items"], "expected at least one detected item"
    for item in body["items"]:
        assert 0 <= item["box"]["x1"] < item["box"]["x2"] <= body["image_width"]
        assert 0 < len(item["matches"]) <= 3
        scores = [m["score"] for m in item["matches"]]
        assert scores == sorted(scores, reverse=True)
        assert all(m["category"] == item["category"] for m in item["matches"])

    # The returned presigned URL is fetchable straight from object storage.
    image_resp = await http.get(body["items"][0]["matches"][0]["image_url"])
    assert image_resp.status_code == 200
    assert image_resp.headers["content-type"] == "image/jpeg"


async def test_rejects_non_image_content_type(client: AsyncClient) -> None:
    resp = await client.post("/search/stream", files={"image": ("a.txt", b"hello", "text/plain")})
    assert resp.status_code == 415


async def test_rejects_undecodable_image(client: AsyncClient) -> None:
    resp = await client.post(
        "/search/stream", files={"image": ("a.png", b"not a png", "image/png")}
    )
    assert resp.status_code == 422
    assert "decoded" in resp.json()["detail"]


async def test_rejects_oversized_upload(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, query_image: bytes
) -> None:
    monkeypatch.setattr(search_settings, "MAX_UPLOAD_BYTES", 1024)
    resp = await client.post(
        "/search/stream", files={"image": ("big.png", query_image, "image/png")}
    )
    assert resp.status_code == 413


async def test_top_k_is_bounded(client: AsyncClient, query_image: bytes) -> None:
    resp = await client.post(
        "/search/stream",
        params={"top_k": 500},
        files={"image": (QUERY_IMAGE.name, query_image, "image/png")},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize("size", [(1, 1), (300, 3), (60, 3000)])
async def test_odd_image_sizes_are_searched(client: AsyncClient, size: tuple[int, int]) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "PNG")
    body = await search(client, buffer.getvalue())
    assert (body["image_width"], body["image_height"]) == size


async def test_only_matches_above_the_minimum_score_are_returned(
    client: AsyncClient,
    gallery: dict[str, str],
    query_image: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scores_per_item() -> list[list[float]]:
        body = await search(client, query_image, top_k=50)
        return [[m["score"] for m in item["matches"]] for item in body["items"]]

    everything = await scores_per_item()  # the suite runs with no minimum
    assert any(score <= 0.3 for scores in everything for score in scores)

    monkeypatch.setattr(search_settings, "MIN_SCORE", 0.3)
    filtered = await scores_per_item()
    assert filtered == [[s for s in scores if s > 0.3] for scores in everything]
