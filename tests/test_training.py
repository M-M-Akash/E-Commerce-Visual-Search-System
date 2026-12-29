from collections.abc import AsyncIterator
from datetime import UTC, datetime
from itertools import combinations

import numpy as np
import pytest
from httpx import AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog.constants import Category, PhotoStatus
from src.catalog.models import AnchorImage, PositiveImage, Product
from src.database import SessionFactory
from src.encoders.constants import PUBLISHED_VERSION
from src.encoders.service import get_live
from src.ml.constants import EMBEDDING_DIM
from src.training import metrics, service, tracking
from src.training.evaluate import report
from src.vendors.models import Vendor


def test_ndcg_of_the_books_example() -> None:
    ranking = [0, 5, 1, 4, 2]
    assert metrics.dcg(ranking) == pytest.approx(6.151, abs=1e-3)
    assert metrics.dcg(sorted(ranking, reverse=True)) == pytest.approx(8.9543, abs=1e-3)
    assert metrics.ndcg(ranking, k=5) == pytest.approx(0.6869, abs=1e-4)


def test_ndcg_with_one_right_product() -> None:
    for position in range(1, 13):
        ranking = [int(p == position) for p in range(1, 13)]
        assert metrics.ndcg_at_position(position, k=10) == metrics.ndcg(ranking, k=10)
    assert metrics.ndcg([0, 0], k=10) == 0


def test_position_loses_ties() -> None:
    assert metrics.position_of(0.9, np.array([0.1, 0.5])) == 1
    assert metrics.position_of(0.4, np.array([0.1, 0.5, 0.4])) == 3
    assert metrics.position_of(0.4, np.array([])) == 1


def test_smaller_catalogue_is_the_average_over_every_choice() -> None:
    """Checked by listing all choices of 3 competitors out of 7."""
    for position in range(1, 9):
        expected = np.mean(
            [
                metrics.ndcg_at_position(1 + sum(rank < position for rank in chosen), k=3)
                for chosen in combinations([r for r in range(1, 9) if r != position], 3)
            ]
        )
        assert metrics.ndcg_in_smaller_catalogue(position, 8, size=4, k=3) == pytest.approx(
            expected
        )
    assert metrics.ndcg_in_smaller_catalogue(2, 50, 100, 10) == metrics.ndcg_at_position(2, 10)
    assert 0 < metrics.ndcg_in_smaller_catalogue(500, 100_000, 100, 10) <= 1


def test_random_ndcg() -> None:
    assert metrics.random_ndcg(1, k=10) == 1
    assert metrics.random_ndcg(2, k=10) == pytest.approx((1 + 0.6309) / 2, abs=1e-4)
    assert metrics.random_ndcg(1000, k=10) < 0.01


def item(
    product_id: int,
    vector: list[float],
    category: Category = Category.HAT,
    sha256: str | None = None,
    anchor: bool = True,
) -> service.CatalogueItem:
    return service.CatalogueItem(
        product_id=product_id,
        name=f"Item {product_id}",
        category=category,
        sha256=sha256 or str(product_id),
        embedding=np.array(vector),
        positive_key=f"positive/{product_id}",
        anchor_key=f"anchor/{product_id}" if anchor else None,
    )


def test_ranks_within_the_category_only() -> None:
    catalogue = [
        item(1, [1, 0]),
        item(2, [0, 1]),
        item(3, [0.8, 0.6], anchor=False),
        item(4, [0.6, 0.8], Category.BAG),
    ]
    results = service.rank_pairs(catalogue, {1: np.array([0.6, 0.8]), 2: np.array([0.0, 1.0])})
    assert [(r.item.product_id, r.position, r.products) for r in results] == [(1, 3, 3), (2, 1, 3)]

    summary = service.summarise_by_category(results, k=10, fixed_size=100)
    assert list(summary) == ["all", "hat"]
    assert summary["all"].ndcg == pytest.approx((0.5 + 1) / 2)
    assert summary["all"].right_first == 0.5
    text = report(catalogue, results, summary)
    assert "product 1 (hat, Item 1): position 3 of 3" in text
    assert "Not reliable yet: 2 measured pairs" in text


def test_same_photo_in_two_shops_is_not_a_mistake() -> None:
    catalogue = [item(1, [1, 0], sha256="same"), item(2, [1, 0], sha256="same"), item(3, [0, 1])]
    [result] = service.rank_pairs(catalogue, {1: np.array([1.0, 0.0])})
    assert (result.position, result.products) == (1, 2)


def test_measurable_needs_an_anchor_and_a_competitor() -> None:
    catalogue = [
        item(1, [1, 0]),
        item(2, [0, 1], anchor=False),
        item(3, [1, 0], Category.BAG),  # alone in its category
        item(4, [1, 0], Category.TOP, sha256="same"),  # its only competitor is itself
        item(5, [1, 0], Category.TOP, sha256="same"),
    ]
    assert [i.product_id for i in service.measurable(catalogue)] == [1]


def test_empty_store() -> None:
    assert service.measurable([]) == []
    assert service.rank_pairs([], {}) == []
    assert service.summarise_by_category([], k=10, fixed_size=100) == {}
    assert "Nothing to measure yet" in report([], [], {})


def test_charts_only_the_main_numbers() -> None:
    store, hats = service.Summary(5, 0.9, 0.95, 0.8, 0.5), service.Summary(2, 0.7, 0.7, 0.5, 0.8)
    assert service.chart_values({"all": store, "hat": hats}) == {
        "ndcg/all": 0.9,
        "ndcg_fixed_catalogue/all": 0.95,
        "pairs/all": 5,
        "ndcg/hat": 0.7,
    }


def test_mlflow_not_running() -> None:
    point = (datetime.now(UTC), {"ndcg/all": 1.0})
    assert tracking.record("http://127.0.0.1:9", [point]) == 0


@pytest.fixture
async def session(client: AsyncClient) -> AsyncIterator[AsyncSession]:
    async with SessionFactory() as session:
        yield session
        await session.rollback()


async def add_pair(
    session: AsyncSession, vendor: Vendor, *, status: PhotoStatus, anchor_size: int | None
) -> int:
    product = Product(vendor_id=vendor.id, name="Pair", category=Category.HAT)
    session.add(product)
    await session.flush()
    shared = {
        "product_id": product.id,
        "vendor_id": vendor.id,
        "category": Category.HAT,
        "sha256": str(product.id),
        "content_type": "image/jpeg",
    }
    session.add_all(
        [
            PositiveImage(
                **shared,
                storage_key=f"test-positive/{product.id}",
                status=status,
                embedding_a=np.eye(EMBEDDING_DIM)[0] if status == PhotoStatus.INDEXED else None,
                embedding_a_version=PUBLISHED_VERSION,
            ),
            AnchorImage(**shared, storage_key=f"test-anchor/{product.id}", size_bytes=anchor_size),
        ]
    )
    await session.flush()
    return product.id


@pytest.mark.integration
async def test_load_catalogue(session: AsyncSession) -> None:
    # Hide the other tests' products; undone by the rollback.
    await session.execute(delete(Product))
    vendor = Vendor(name="Pairs", email="pairs@training.test", password_hash="-")
    session.add(vendor)
    await session.flush()
    complete = await add_pair(session, vendor, status=PhotoStatus.INDEXED, anchor_size=10)
    unfinished = await add_pair(session, vendor, status=PhotoStatus.INDEXED, anchor_size=None)
    await add_pair(session, vendor, status=PhotoStatus.PENDING, anchor_size=10)

    catalogue = await service.load_catalogue(session, await get_live(session))

    assert [(i.product_id, i.anchor_key) for i in catalogue] == [
        (complete, f"test-anchor/{complete}"),
        (unfinished, None),
    ]
    assert catalogue[0].embedding.shape == (EMBEDDING_DIM,)
