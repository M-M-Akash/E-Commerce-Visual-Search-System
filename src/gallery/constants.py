from enum import StrEnum


class Category(StrEnum):
    """Gallery categories. Must stay equal to the detector's label set, because a query
    crop is only compared against gallery images of the category the detector assigned.
    Adding one needs a migration (the column has a CHECK constraint)."""

    BAG = "bag"
    BOTTOM = "bottom"
    DRESS = "dress"
    HAT = "hat"
    OUTER = "outer"
    SHOES = "shoes"
    TOP = "top"


class ImageStatus(StrEnum):
    """Lifecycle of a gallery image. Only INDEXED images are visible to search.

    pending → processing → indexed
                        ↘ failed  (retried by the worker until attempts run out)
    """

    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class ImageContentType(StrEnum):
    """Content types accepted for gallery uploads."""

    JPEG = "image/jpeg"
    PNG = "image/png"
    WEBP = "image/webp"


# File extension each content type is stored with.
IMAGE_EXTENSIONS: dict[str, str] = {
    ImageContentType.JPEG: "jpg",
    ImageContentType.PNG: "png",
    ImageContentType.WEBP: "webp",
}

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
