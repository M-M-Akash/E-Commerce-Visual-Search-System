INDEX_POSITIVE_TASK = "index_positive"
PREPARE_VERSION_TASK = "prepare_version"


def index_job_id(photo_id: int) -> str:
    """One queued job per photo: enqueueing again while one is pending is a no-op."""
    return f"{INDEX_POSITIVE_TASK}:{photo_id}"
