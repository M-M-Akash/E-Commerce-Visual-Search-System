from src.catalog.constants import PhotoKind

# Job name for each kind of photo.
PHOTO_TASKS = {PhotoKind.POSITIVES: "index_positive", PhotoKind.ANCHORS: "process_anchor"}


def photo_job_id(kind: PhotoKind, photo_id: object) -> str:
    """One queued job per photo: enqueueing again while one is pending is a no-op."""
    return f"{PHOTO_TASKS[kind]}:{photo_id}"
