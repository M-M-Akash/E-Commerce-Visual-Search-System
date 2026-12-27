from enum import StrEnum


class PayloadKey(StrEnum):
    """Fields stored on each Qdrant point. The point id is the positive_image UUID."""

    CATEGORY = "category"
    # Object key in image storage (local dir now, S3 later). Never a URL: URLs are
    # resolved at response time so the bucket/CDN can change without re-indexing.
    STORAGE_KEY = "storage_key"
