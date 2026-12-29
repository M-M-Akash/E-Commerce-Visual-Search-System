"""The nearest-neighbour query itself, with made-up vectors. Every test rolls its rows back."""

from collections.abc import AsyncIterator

import numpy as np
import pytest
from httpx import AsyncClient
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog import service
from src.catalog.constants import Category, PhotoStatus
from src.catalog.models import PositiveImage, Product
from src.database import SessionFactory
from src.ml.constants import EMBEDDING_DIM
from src.vendors.models import Vendor

pytestmark = pytest.mark.integration

random = np.random.default_rng(0)


@pytest.fixture
async def session(client: AsyncClient) -> AsyncIterator[AsyncSession]:
    async with SessionFactory() as session:
        yield session
        await session.rollback()


async def add_rows(session: AsyncSession, category: Category, vectors: np.ndarray) -> set[int]:
    """Indexed positives holding these vectors. Returns their ids."""
    vendor = Vendor(name="Vectors", email=f"{category}@vectors.test", password_hash="-")
    session.add(vendor)
    await session.flush()
    products = [Product(vendor_id=vendor.id, name="v", category=category) for _ in vectors]
    session.add_all(products)
    await session.flush()
    photos = [
        PositiveImage(
            product_id=product.id,
            vendor_id=vendor.id,
            category=category,
            storage_key=f"test-vectors/{product.id}",
            sha256=str(product.id),
            content_type="image/jpeg",
            status=PhotoStatus.INDEXED,
            embedding=vector,
        )
        for product, vector in zip(products, vectors, strict=True)
    ]
    session.add_all(photos)
    await session.flush()
    return {photo.id for photo in photos}


async def test_same_order_and_scores_as_comparing_directly(session: AsyncSession) -> None:
    await add_rows(session, Category.HAT, random.normal(size=(30, EMBEDDING_DIM)))
    query = random.normal(size=EMBEDDING_DIM)

    stored = await session.execute(
        select(PositiveImage.id, PositiveImage.embedding).where(
            PositiveImage.category == Category.HAT, PositiveImage.status == PhotoStatus.INDEXED
        )
    )
    cosine = {}
    for photo_id, embedding in stored:
        vector = np.asarray(embedding, dtype=float)
        cosine[photo_id] = vector @ query / (np.linalg.norm(vector) * np.linalg.norm(query))
    expected = sorted(cosine, key=cosine.get, reverse=True)[:10]

    found = await service.find_similar(session, Category.HAT, query, 10)

    assert [photo.id for photo, _ in found] == expected
    assert [score for _, score in found] == pytest.approx([cosine[i] for i in expected], abs=1e-5)


async def test_rare_category_is_complete_through_the_index(session: AsyncSession) -> None:
    """An index scan meets 1000 closer shoes before the first hat."""
    query = np.ones(EMBEDDING_DIM)
    noise = random.normal(scale=0.1, size=(1000, EMBEDDING_DIM))
    await add_rows(session, Category.SHOES, query + noise)
    hats = await add_rows(session, Category.HAT, -query + noise[:10])
    # A small table is normally read in full. Leave the planner only the vector index.
    for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        await session.execute(text(f"SET LOCAL {setting} = off"))
    plan = await session.scalars(
        text(
            "EXPLAIN SELECT id FROM positive_image WHERE category = 'hat' AND status = 'indexed' "
            f"ORDER BY embedding <=> '{[1] * EMBEDDING_DIM}' LIMIT 50"
        )
    )
    assert "positive_image_embedding_idx" in "\n".join(plan)

    found = await service.find_similar(session, Category.HAT, query, 50)

    assert hats <= {photo.id for photo, _ in found}


async def test_indexed_needs_an_embedding(session: AsyncSession) -> None:
    [photo_id] = await add_rows(session, Category.BAG, random.normal(size=(1, EMBEDDING_DIM)))
    with pytest.raises(IntegrityError, match="indexed_has_embedding"):
        await session.execute(
            update(PositiveImage).where(PositiveImage.id == photo_id).values(embedding=None)
        )
