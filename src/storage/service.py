"""S3-compatible object storage. Works with AWS S3 and compatible providers.

The API never streams image bytes: clients upload with a presigned POST and read with a
presigned GET (or a CDN URL). Only the indexing worker downloads objects.
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote

import aioboto3
from botocore.config import Config
from botocore.exceptions import ClientError

from src.storage.config import StorageConfig


@dataclass(frozen=True, slots=True)
class PresignedUpload:
    url: str
    fields: dict[str, str]
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class ObjectInfo:
    size_bytes: int
    content_type: str | None


class ObjectTooLarge(Exception):
    pass


class ObjectNotFound(Exception):
    pass


def _is_not_found(exc: ClientError) -> bool:
    return exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}


class ObjectStorage:
    def __init__(self, client: Any, public_client: Any, settings: StorageConfig) -> None:
        self._client = client  # for I/O from the API/worker
        self._public = public_client  # only signs URLs, with the host clients can reach
        self.settings = settings
        self.bucket = settings.BUCKET

    @classmethod
    @asynccontextmanager
    async def connect(cls, settings: StorageConfig) -> AsyncIterator["ObjectStorage"]:
        session = aioboto3.Session()
        common = {
            "region_name": settings.REGION,
            "aws_access_key_id": (
                settings.ACCESS_KEY_ID.get_secret_value() if settings.ACCESS_KEY_ID else None
            ),
            "aws_secret_access_key": (
                settings.SECRET_ACCESS_KEY.get_secret_value()
                if settings.SECRET_ACCESS_KEY
                else None
            ),
            "config": Config(
                signature_version="s3v4",
                # Custom endpoints usually need path style; AWS prefers bucket-as-hostname.
                s3={"addressing_style": "path" if settings.ENDPOINT_URL else "virtual"},
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        }
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(
                session.client("s3", endpoint_url=settings.ENDPOINT_URL, **common)
            )
            public_client = client
            if settings.PUBLIC_ENDPOINT_URL:
                public_client = await stack.enter_async_context(
                    session.client("s3", endpoint_url=settings.PUBLIC_ENDPOINT_URL, **common)
                )
            yield cls(client, public_client, settings)

    async def public_url(self, key: str) -> str:
        if self.settings.CDN_BASE_URL:
            return f"{self.settings.CDN_BASE_URL.rstrip('/')}/{quote(key)}"
        return await self._public.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=self.settings.GET_URL_EXPIRES_SECONDS,
        )

    async def presigned_upload(
        self, key: str, content_type: str, max_bytes: int
    ) -> PresignedUpload:
        """A browser-friendly presigned POST. Storage itself enforces the exact key,
        the content type and the size limit, so the API never handles the bytes."""
        expires_in = self.settings.UPLOAD_URL_EXPIRES_SECONDS
        post = await self._public.generate_presigned_post(
            self.bucket,
            key,
            Fields={"Content-Type": content_type},
            Conditions=[
                {"Content-Type": content_type},
                ["content-length-range", 1, max_bytes],
            ],
            ExpiresIn=expires_in,
        )
        return PresignedUpload(
            url=post["url"],
            fields=post["fields"],
            expires_at=datetime.now(UTC) + timedelta(seconds=expires_in),
        )

    async def head(self, key: str) -> ObjectInfo | None:
        try:
            response = await self._client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            if _is_not_found(exc):
                return None
            raise
        return ObjectInfo(
            size_bytes=response["ContentLength"], content_type=response.get("ContentType")
        )

    async def download(self, key: str, max_bytes: int) -> bytes:
        try:
            response = await self._client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            if _is_not_found(exc):
                raise ObjectNotFound(key) from exc
            raise
        if response["ContentLength"] > max_bytes:
            raise ObjectTooLarge(key)
        async with response["Body"] as body:
            return await body.read()

    async def upload(self, key: str, data: bytes, content_type: str) -> None:
        await self._client.put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )

    async def copy(self, source: str, target: str) -> None:
        try:
            await self._client.copy_object(
                Bucket=self.bucket, Key=target, CopySource={"Bucket": self.bucket, "Key": source}
            )
        except ClientError as exc:
            if _is_not_found(exc):
                raise ObjectNotFound(source) from exc
            raise

    async def delete(self, key: str) -> None:
        await self._client.delete_object(Bucket=self.bucket, Key=key)

    async def list_keys(self, prefix: str = "") -> set[str]:
        keys: set[str] = set()
        paginator = self._client.get_paginator("list_objects_v2")
        async for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys.update(obj["Key"] for obj in page.get("Contents", []))
        return keys
