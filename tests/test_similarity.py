"""The nearest-neighbour query itself, with made-up vectors. Every test rolls its rows back."""

from collections.abc import AsyncIterator

import numpy as np
import pytest
from httpx import AsyncClient
from sqlalchemy import event, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog import service
from src.catalog.constants import Category, PhotoStatus
from src.catalog.models import PositiveImage, Product
from src.database import SessionFactory
from src.encoders.constants import PUBLISHED_VERSION
from src.encoders.service import get_live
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
            embedding_a=vector,
            embedding_a_version=PUBLISHED_VERSION,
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
        select(PositiveImage.id, PositiveImage.embedding_a).where(
            PositiveImage.category == Category.HAT, PositiveImage.status == PhotoStatus.INDEXED
        )
    )
    cosine = {}
    for photo_id, embedding in stored:
        vector = np.asarray(embedding, dtype=float)
        cosine[photo_id] = vector @ query / (np.linalg.norm(vector) * np.linalg.norm(query))
    expected = sorted(cosine, key=cosine.get, reverse=True)[:10]

    found = await service.find_similar(session, Category.HAT, query, 10, await get_live(session))

    assert [photo.id for photo, _ in found] == expected
    assert [score for _, score in found] == pytest.approx([cosine[i] for i in expected], abs=1e-5)


async def test_search_walks_the_categorys_own_index(session: AsyncSession) -> None:
    """1000 shoes are closer to the query than any hat. A search for hats must use the index
    of the hats, and return as many as asked for, also above `hnsw.ef_search` (40)."""
    query = np.ones(EMBEDDING_DIM)
    noise = random.normal(scale=0.1, size=(1000, EMBEDDING_DIM))
    await add_rows(session, Category.SHOES, query + noise)
    await add_rows(session, Category.HAT, -query + noise[:100])
    # A small table is normally read in full. Leave the planner only the vector indexes.
    for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        await session.execute(text(f"SET LOCAL {setting} = off"))
    sent = []
    connection = await session.connection()
    event.listen(
        connection.sync_connection,
        "before_cursor_execute",
        lambda conn, cursor, statement, parameters, *_: sent.append((statement, parameters)),
    )

    found = await service.find_similar(session, Category.HAT, query, 50, await get_live(session))

    assert len(found) == 50
    assert {photo.category for photo, _ in found} == {Category.HAT}
    statement, parameters = sent[-1]  # the query itself, as it went to Postgres
    plan = await connection.exec_driver_sql(f"EXPLAIN {statement}", parameters)
    assert "positive_image_embedding_a_hat_idx" in "\n".join(plan.scalars())


async def test_indexed_needs_an_embedding(session: AsyncSession) -> None:
    [photo_id] = await add_rows(session, Category.BAG, random.normal(size=(1, EMBEDDING_DIM)))
    with pytest.raises(IntegrityError, match="indexed_has_embedding"):
        await session.execute(
            update(PositiveImage).where(PositiveImage.id == photo_id).values(embedding_a=None)
        )
