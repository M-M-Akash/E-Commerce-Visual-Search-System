from collections.abc import AsyncIterator

import numpy as np
from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog import service as catalog_service
from src.catalog.constants import Category
from src.ml.runner import InferenceRunner
from src.ml.service import Detection, VisualSearchModels
from src.search.config import search_settings
from src.search.schemas import (
    BoundingBox,
    DetectedBox,
    DetectionsEvent,
    DoneEvent,
    Match,
    MatchesEvent,
)
from src.storage.service import ObjectStorage


def _to_box(detection: Detection) -> DetectedBox:
    x1, y1, x2, y2 = detection.box
    return DetectedBox(
        category=detection.category,
        score=round(detection.score, 4),
        box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
    )


async def _find_matches(
    embedding: np.ndarray,
    category: Category,
    top_k: int,
    *,
    session: AsyncSession,
    storage: ObjectStorage,
) -> list[Match]:
    """Matching products, best first."""
    found = await catalog_service.find_similar(session, category, embedding, top_k)
    return [
        Match(
            product_id=row.product_id,
            image_id=row.id,
            score=round(score, 4),
            category=row.category,
            image_url=await storage.public_url(row.storage_key),
            width=row.width,
            height=row.height,
        )
        for row, score in found
        if score > search_settings.MIN_SCORE
    ]


async def stream_matches(
    image: Image.Image,
    detections: list[Detection],
    top_k: int,
    *,
    models: VisualSearchModels,
    runner: InferenceRunner,
    session: AsyncSession,
    storage: ObjectStorage,
) -> AsyncIterator[str]:
    """Events as JSON lines. Items are embedded one at a time so the first products show
    early; on a CPU a batch takes about as long as its items one by one. Other searches get
    their turn on the inference pool in between, and a client that leaves stops the work."""

    def line(event: DetectionsEvent | MatchesEvent | DoneEvent) -> str:
        return event.model_dump_json() + "\n"

    yield line(
        DetectionsEvent(
            image_width=image.width,
            image_height=image.height,
            items=[_to_box(d) for d in detections],
        )
    )
    for index, detection in enumerate(detections):
        embeddings = await runner.run(models.embed_items, image, [detection])
        matches = await _find_matches(
            embeddings[0], detection.category, top_k, session=session, storage=storage
        )
        # Give the connection back to the pool while the next item waits for the CPU.
        await session.rollback()
        yield line(MatchesEvent(index=index, matches=matches))
    yield line(DoneEvent())
