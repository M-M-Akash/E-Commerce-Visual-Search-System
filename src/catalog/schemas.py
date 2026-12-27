from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import ConfigDict, Field, StringConstraints

from src.catalog.constants import Category, PhotoContentType, PhotoStatus
from src.models import CustomModel

ProductName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class ProductCreate(CustomModel):
    name: ProductName = Field(description="One colour of one item, e.g. 'Canvas tote, cream'")
    category: Category


class ProductUpdate(CustomModel):
    name: ProductName | None = None
    category: Category | None = None


class ProductResponse(CustomModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    category: Category
    created_at: datetime
    updated_at: datetime


class PhotoBox(CustomModel):
    x1: float
    y1: float
    x2: float
    y2: float


class PhotoResponse(CustomModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    product_id: UUID
    category: Category
    storage_key: str
    status: PhotoStatus
    content_type: str
    size_bytes: int | None
    width: int | None
    height: int | None
    attempts: int
    error: str | None = Field(description="Why it failed")
    created_at: datetime
    updated_at: datetime
    box: PhotoBox | None = Field(
        default=None, description="Anchors only: the item, in pixels of the photo"
    )
    image_url: str | None = Field(
        default=None, description="Presigned or CDN URL; null until the file is uploaded"
    )


class ProductSummary(ProductResponse):
    positives: int = 0
    anchors: int = 0
    waiting: int = Field(default=0, description="Photos not finished yet")
    failed: int = 0
    cover_url: str | None = Field(default=None, description="The first positive")


class ProductPage(CustomModel):
    items: list[ProductSummary]
    total: int
    limit: int
    offset: int


class ProductDetail(ProductResponse):
    positives: list[PhotoResponse]
    anchors: list[PhotoResponse]


class PhotoCreate(CustomModel):
    content_type: PhotoContentType
    size_bytes: int = Field(ge=1, description="Size of the file about to be uploaded")
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="SHA-256 of the file's content, in hex"
    )


class UploadTarget(CustomModel):
    """POST a multipart form to `url`: every entry of `fields` first, then the file as
    the last field, named `file`. Storage enforces type, size and key."""

    method: str = "POST"
    url: str
    fields: dict[str, str]
    max_bytes: int
    expires_at: datetime


class PhotoCreateResponse(CustomModel):
    photo: PhotoResponse
    upload: UploadTarget
