from datetime import datetime
from typing import Annotated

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


class PhotoResponse(CustomModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    product_id: int
    category: Category
    storage_key: str
    content_type: str
    size_bytes: int | None = Field(description="Null until the file is uploaded")
    created_at: datetime
    updated_at: datetime
    image_url: str | None = Field(
        default=None, description="Presigned or CDN URL; null until the file is uploaded"
    )


class AnchorResponse(PhotoResponse):
    """Nothing processes an anchor: it is finished once its file is uploaded."""


class PositiveResponse(PhotoResponse):
    status: PhotoStatus
    width: int | None
    height: int | None
    attempts: int
    error: str | None = Field(description="Why it failed")


class ProductResponse(CustomModel):
    """The positive and the anchor are a training pair."""

    id: int
    name: str
    category: Category
    created_at: datetime
    updated_at: datetime
    positive: PositiveResponse | None = None
    anchor: AnchorResponse | None = None


class ProductPage(CustomModel):
    items: list[ProductResponse]
    total: int
    limit: int
    offset: int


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
    photo: PositiveResponse | AnchorResponse
    upload: UploadTarget
