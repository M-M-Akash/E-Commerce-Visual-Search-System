from enum import StrEnum


class Category(StrEnum):
    """Product categories. Must stay equal to the detector's label set: a query crop is only
    compared with products of its category. Adding one needs a migration (the columns have
    CHECK constraints)."""

    BAG = "bag"
    BOTTOM = "bottom"
    DRESS = "dress"
    HAT = "hat"
    OUTER = "outer"
    SHOES = "shoes"
    TOP = "top"


class PhotoKind(StrEnum):
    """The two photos of a product, as named in URLs and as top-level folders in the bucket."""

    POSITIVE = "positive"  # clean product shot: embedded and shown in search
    ANCHOR = "anchor"  # the item as worn, cropped to it: only stored, for training


class PhotoStatus(StrEnum):
    """Of a positive. Anchors aren't processed, so they have none.

    pending → processing → indexed
                         ↘ failed  (retried by the worker until attempts run out)

    Only INDEXED positives are visible to search."""

    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class PhotoContentType(StrEnum):
    """Content types accepted for uploads."""

    JPEG = "image/jpeg"
    PNG = "image/png"
    WEBP = "image/webp"


# File extension each content type is stored with.
IMAGE_EXTENSIONS: dict[str, str] = {
    PhotoContentType.JPEG: "jpg",
    PhotoContentType.PNG: "png",
    PhotoContentType.WEBP: "webp",
}

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
