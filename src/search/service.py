from collections.abc import AsyncIterator

import numpy as np
from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog import service as catalog_service
from src.catalog.constants import Category
from src.encoders import service as encoder_service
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
    swin_output: np.ndarray,
    category: Category,
    top_k: int,
    *,
    models: VisualSearchModels,
    session: AsyncSession,
    storage: ObjectStorage,
) -> list[Match]:
    """Matching products, best first."""
    # Read for every search, so a switch to another version takes effect at once. Its layer,
    # vectors and minimum score always go together.
    version = await encoder_service.get_live(session)
    layer = await encoder_service.load_layer(session, version, models.last_layer)
    found = await catalog_service.find_similar(
        session, category, layer.embed(swin_output), top_k, version
    )
    min_score = search_settings.MIN_SCORE if version.min_score is None else version.min_score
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
        if score > min_score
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
        [output] = await runner.run(models.item_outputs, image, [detection])
        matches = await _find_matches(
            output, detection.category, top_k, models=models, session=session, storage=storage
        )
        # Give the connection back to the pool while the next item waits for the CPU.
        await session.rollback()
        yield line(MatchesEvent(index=index, matches=matches))
    yield line(DoneEvent())
