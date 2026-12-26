INDEX_IMAGE_TASK = "index_image"


def index_job_id(image_id: object) -> str:
    """One queued job per image: enqueueing again while one is pending is a no-op."""
    return f"index:{image_id}"
