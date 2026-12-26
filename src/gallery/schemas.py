from datetime import datetime
from uuid import UUID

from pydantic import ConfigDict, Field

from src.gallery.constants import Category, ImageContentType, ImageStatus
from src.models import CustomModel


class GalleryImageResponse(CustomModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    storage_key: str
    category: Category
    status: ImageStatus
    content_type: str | None
    size_bytes: int | None
    width: int | None
    height: int | None
    embedding_model: str | None
    attempts: int
    error: str | None
    created_at: datetime
    updated_at: datetime
    indexed_at: datetime | None
    image_url: str | None = Field(
        default=None, description="Presigned or CDN URL; null until the file is uploaded"
    )


class GalleryImagePage(CustomModel):
    items: list[GalleryImageResponse]
    total: int
    limit: int
    offset: int


class GalleryStats(CustomModel):
    total: int
    by_status: dict[ImageStatus, int]
    by_category: dict[Category, int]


class CreateImageRequest(CustomModel):
    category: Category = Field(description="Chosen by the uploader")
    content_type: ImageContentType
    size_bytes: int = Field(ge=1, description="Size of the file about to be uploaded")


class UploadTarget(CustomModel):
    """POST a multipart form to `url`: every entry of `fields` first, then the file as
    the last field, named `file`. Storage enforces type, size and key."""

    method: str = "POST"
    url: str
    fields: dict[str, str]
    max_bytes: int
    expires_at: datetime


class CreateImageResponse(CustomModel):
    image: GalleryImageResponse
    upload: UploadTarget
