from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field

from src.models import CustomModel


class BoundingBox(CustomModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Match(CustomModel):
    product_id: UUID
    image_id: UUID = Field(description="The product photo that matched best")
    score: float = Field(description="Cosine similarity, higher is closer")
    category: str
    image_url: str
    width: int | None = None
    height: int | None = None


class DetectedBox(CustomModel):
    category: str
    score: float = Field(description="Detector confidence")
    box: BoundingBox = Field(description="In pixels of the uploaded photo")


# --- POST /search/stream: one JSON object per line, in this order ------------------------


class DetectionsEvent(CustomModel):
    """Always first."""

    type: Literal["detections"] = "detections"
    image_width: int
    image_height: int
    items: list[DetectedBox]


class MatchesEvent(CustomModel):
    """One per detected item."""

    type: Literal["matches"] = "matches"
    index: int = Field(description="Position in the `items` of the detections event")
    matches: list[Match]


class DoneEvent(CustomModel):
    """Always last. A stream that ends without it failed partway."""

    type: Literal["done"] = "done"


SearchEvent = Annotated[DetectionsEvent | MatchesEvent | DoneEvent, Field(discriminator="type")]


class CategoriesResponse(CustomModel):
    categories: list[str]
