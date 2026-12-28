import hashlib
import json
from typing import Any
from uuid import uuid4

from httpx import AsyncClient


async def search(
    client: AsyncClient, photo: bytes, content_type: str = "image/png", **params: int
) -> dict[str, Any]:
    """POST /search/stream and combine its lines into {image_width, image_height, items},
    each item with its matches. Fails unless the stream is complete and in order."""
    resp = await client.post(
        "/search/stream", params=params, files={"image": ("q", photo, content_type)}
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/x-ndjson")
    first, *matches, last = [json.loads(line) for line in resp.text.splitlines()]
    assert first.pop("type") == "detections"
    assert last == {"type": "done"}
    assert [(m["type"], m["index"]) for m in matches] == [
        ("matches", i) for i in range(len(first["items"]))
    ]
    for item, found in zip(first["items"], matches, strict=True):
        item["matches"] = found["matches"]
    return first


PASSWORD = "correct horse battery"


async def sign_up(client: AsyncClient, name: str) -> dict:
    """Creates a vendor and logs this client in. Returns the vendor."""
    email = f"{uuid4().hex}@example.com"
    vendor = {"name": name, "email": email, "password": PASSWORD}
    resp = await client.post("/vendors", json=vendor)
    assert resp.status_code == 201, resp.text
    login = await client.post("/vendors/token", data={"username": email, "password": PASSWORD})
    assert login.status_code == 200, login.text
    client.headers["Authorization"] = f"Bearer {login.json()['access_token']}"
    return resp.json()


def unique(data: bytes) -> bytes:
    """The same picture as a different file: decoders ignore bytes after the image, but the
    duplicate check does not."""
    return data + uuid4().bytes


async def create_product(client: AsyncClient, category: str, name: str = "Test") -> dict:
    resp = await client.post("/products", json={"name": name, "category": category})
    assert resp.status_code == 201, resp.text
    return resp.json()


def photo_payload(data: bytes, content_type: str = "image/jpeg", **changes: Any) -> dict:
    return {
        "content_type": content_type,
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    } | changes


async def start_photo(
    client: AsyncClient, product: dict, kind: str, data: bytes, content_type: str = "image/jpeg"
) -> dict:
    resp = await client.post(
        f"/products/{product['id']}/{kind}", json=photo_payload(data, content_type)
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


async def send_to_storage(http: AsyncClient, created: dict, data: bytes, content_type: str):
    upload = created["upload"]
    return await http.post(
        upload["url"], data=upload["fields"], files={"file": ("upload", data, content_type)}
    )


async def add_photo(
    client: AsyncClient,
    http: AsyncClient,
    product: dict,
    kind: str,
    data: bytes,
    content_type: str = "image/jpeg",
) -> dict:
    """Upload and complete. A positive's job is queued but not run."""
    created = await start_photo(client, product, kind, data, content_type)
    sent = await send_to_storage(http, created, data, content_type)
    assert sent.status_code == 204, sent.text
    resp = await client.post(photo_url(created["photo"], kind) + "/complete")
    assert resp.status_code == 202, resp.text
    return resp.json()


def photo_url(photo: dict, kind: str) -> str:
    return f"/products/{photo['product_id']}/{kind}"


async def get_photo(client: AsyncClient, photo: dict, kind: str) -> dict:
    """The photo as it is now. Fails if it no longer exists."""
    resp = await client.get(f"/products/{photo['product_id']}")
    assert resp.status_code == 200, resp.text
    found = resp.json()[kind]
    assert found and found["id"] == photo["id"]
    return found
