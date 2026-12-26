import json
from typing import Any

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
