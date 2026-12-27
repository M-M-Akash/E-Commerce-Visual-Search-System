from enum import StrEnum


class Category(StrEnum):
    """Product categories. Must stay equal to the detector's label set: a query crop is only
    compared with products of its category, and an anchor is the detected item of its
    product's category. Adding one needs a migration (the columns have CHECK constraints)."""

    BAG = "bag"
    BOTTOM = "bottom"
    DRESS = "dress"
    HAT = "hat"
    OUTER = "outer"
    SHOES = "shoes"
    TOP = "top"


class PhotoKind(StrEnum):
    """The two kinds of product photo, as they appear in URLs."""

    POSITIVES = "positives"  # clean product shot: embedded and shown in search
    ANCHORS = "anchors"  # someone wearing it: only the item's box is stored, for training


class PhotoStatus(StrEnum):
    """pending → processing → indexed (positives) or ready (anchors)
                          ↘ failed  (retried by the worker until attempts run out)

    Only INDEXED positives are visible to search."""

    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    READY = "ready"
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
