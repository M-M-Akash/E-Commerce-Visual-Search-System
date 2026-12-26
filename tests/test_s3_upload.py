"""Upload check against the REAL bucket configured in .env.

    uv run pytest -m s3 -v

Needs no database or models. Costs a few requests (2 PUT/POST, a few GET/HEAD) and
removes what it uploads. Objects go under the `_pytest/` prefix.
"""

from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from dotenv import dotenv_values

from src.storage.config import StorageConfig
from src.storage.service import ObjectStorage

pytestmark = pytest.mark.s3

IMAGE = Path("tests/fixtures/bag_1.jpg").read_bytes()
MAX_BYTES = len(IMAGE) + 1024


def _settings_from_env_file() -> StorageConfig:
    # Read .env directly: conftest points the environment at the test bucket,
    # and explicit arguments override environment variables.
    values = {
        key.removeprefix("STORAGE_"): value
        for key, value in dotenv_values(".env").items()
        if key.startswith("STORAGE_")
    }
    defaults = {"ENDPOINT_URL": None, "PUBLIC_ENDPOINT_URL": None, "CDN_BASE_URL": None}
    return StorageConfig(**(defaults | values))


@pytest.fixture
async def storage() -> AsyncIterator[ObjectStorage]:
    settings = _settings_from_env_file()
    async with ObjectStorage.connect(settings) as storage:
        yield storage


@pytest.fixture
async def key(storage: ObjectStorage) -> AsyncIterator[str]:
    key = f"_pytest/bag/{uuid4()}.jpg"
    try:
        yield key
    finally:
        await storage.delete(key)


async def test_presigned_upload_round_trip(storage: ObjectStorage, key: str) -> None:
    """The same path the API uses: presigned POST → head → presigned GET → delete."""
    assert await storage.head(key) is None  # needs s3:ListBucket, else AWS says 403

    upload = await storage.presigned_upload(key, "image/jpeg", MAX_BYTES)
    async with httpx.AsyncClient(timeout=60) as http:
        posted = await http.post(
            upload.url, data=upload.fields, files={"file": ("bag.jpg", IMAGE, "image/jpeg")}
        )
        assert posted.status_code == 204, posted.text

        info = await storage.head(key)
        assert info is not None
        assert (info.size_bytes, info.content_type) == (len(IMAGE), "image/jpeg")

        url = await storage.public_url(key)
        fetched = await http.get(url)
        assert fetched.status_code == 200, fetched.text
        assert fetched.content == IMAGE

    assert await storage.download(key, MAX_BYTES) == IMAGE  # what the worker does
    await storage.delete(key)
    assert await storage.head(key) is None


async def test_bucket_rejects_oversized_upload(storage: ObjectStorage, key: str) -> None:
    upload = await storage.presigned_upload(key, "image/jpeg", max_bytes=100)
    async with httpx.AsyncClient(timeout=60) as http:
        posted = await http.post(
            upload.url, data=upload.fields, files={"file": ("bag.jpg", IMAGE, "image/jpeg")}
        )
    assert posted.status_code == 400, posted.text
    assert await storage.head(key) is None
