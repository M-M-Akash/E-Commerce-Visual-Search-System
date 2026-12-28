"""Sign-up, login, and who may do what."""

from datetime import timedelta
from pathlib import Path

import jwt
import pytest
from fastapi.routing import APIRoute
from httpx import AsyncClient
from sqlalchemy import select

from src.catalog.models import AnchorImage, PositiveImage, Product
from src.database import SessionFactory
from src.main import app
from src.vector_store.config import qdrant_settings
from src.vendors import security, service
from src.vendors.config import auth_settings
from src.vendors.models import Vendor
from src.vendors.remove import remove_vendor
from tests.helpers import (
    PASSWORD,
    add_photo,
    create_product,
    get_photo,
    photo_payload,
    photo_url,
    search,
    sign_up,
    unique,
)

pytestmark = pytest.mark.integration

SHOE = Path("tests/fixtures/shoes_1.jpg").read_bytes()
# Everything else must refuse a caller who isn't logged in.
PUBLIC = {
    ("POST", "/search/stream"),
    ("GET", "/search/categories"),
    ("POST", "/vendors"),
    ("POST", "/vendors/token"),
}


def protected_calls() -> list[tuple[str, str]]:
    """Every documented endpoint except the public ones, with real values in its path."""
    calls = []
    for path, operations in app.openapi()["paths"].items():
        for method in map(str.upper, operations):
            if (method, path) not in PUBLIC and not path.startswith("/health"):
                url = path.replace("{product_id}", "1").replace("{kind}", "positive")
                assert "{" not in url, f"give {path} a value here"
                calls.append((method, url))
    return calls


def test_every_route_is_covered() -> None:
    assert len(protected_calls()) == 9  # 8 for products, and /vendors/me
    hidden = [r.path for r in app.routes if isinstance(r, APIRoute) and not r.include_in_schema]
    assert hidden == []


# --- Sign-up and login ------------------------------------------------------------------


async def test_sign_up_and_log_in(visitor: AsyncClient) -> None:
    vendor = {"name": " Kim's Shop ", "email": "Kim@Example.com", "password": PASSWORD}
    resp = await visitor.post("/vendors", json=vendor)
    assert resp.status_code == 201
    assert resp.json().keys() == {"id", "name", "email", "created_at"}  # nothing secret
    assert (resp.json()["name"], resp.json()["email"]) == ("Kim's Shop", "kim@example.com")

    again = await visitor.post("/vendors", json=vendor | {"email": "kim@example.COM"})
    assert (again.status_code, again.json()["detail"]) == (409, "This email is already registered")

    login = await visitor.post(
        "/vendors/token", data={"username": "KIM@example.com", "password": PASSWORD}
    )
    assert (login.status_code, login.json()["token_type"]) == (200, "bearer")
    token = {"Authorization": f"Bearer {login.json()['access_token']}"}
    assert (await visitor.get("/vendors/me", headers=token)).json() == resp.json()

    async with SessionFactory() as session:
        stored = await service.get_by_email(session, "kim@example.com")
        assert stored and stored.password_hash.startswith("$argon2id$")


async def test_wrong_logins_get_the_same_answer(visitor: AsyncClient) -> None:
    await visitor.post(
        "/vendors", json={"name": "Lee", "email": "lee@example.com", "password": PASSWORD}
    )
    answers = [
        await visitor.post("/vendors/token", data={"username": email, "password": password})
        for email, password in (("lee@example.com", "wrong"), ("nobody@example.com", PASSWORD))
    ]
    assert [a.status_code for a in answers] == [401, 401]
    assert answers[0].json() == answers[1].json() == {"detail": "Wrong email or password"}


@pytest.mark.parametrize(
    "bad",
    [{"email": "not-an-email"}, {"password": "short"}, {"password": "x" * 129}, {"name": " "}],
)
async def test_sign_up_rejects_bad_input(visitor: AsyncClient, bad: dict) -> None:
    vendor = {"name": "Shop", "email": "bad@example.com", "password": PASSWORD} | bad
    resp = await visitor.post("/vendors", json=vendor)
    assert resp.status_code == 422


# --- Who may do what --------------------------------------------------------------------


@pytest.mark.parametrize(("method", "url"), protected_calls())
async def test_needs_a_valid_login(
    client: AsyncClient, visitor: AsyncClient, method: str, url: str
) -> None:
    me = (await client.get("/vendors/me")).json()["id"]
    secret = auth_settings.JWT_SECRET.get_secret_value()
    good = security.create_access_token(me)
    header, _, signature = good.split(".")
    someone_else = security.create_access_token(me + 1).split(".")[1]
    bad_tokens = {
        "expired": security.create_access_token(me, timedelta(seconds=-1)),
        "altered": f"{header}.{someone_else}.{signature}",
        "wrong key": jwt.encode({"sub": str(me), "exp": 9e9}, "x" * 40, algorithm="HS256"),
        "unsigned": jwt.encode({"sub": str(me), "exp": 9e9}, None, algorithm="none"),
        "never expires": jwt.encode({"sub": str(me)}, secret, algorithm="HS256"),
        "not an id": jwt.encode({"sub": "admin", "exp": 9e9}, secret, algorithm="HS256"),
        "unknown vendor": security.create_access_token(999_999_999),
        "garbage": "abc",
    }
    resp = await visitor.request(method, url)
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"
    for name, token in bad_tokens.items():
        resp = await visitor.request(method, url, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401, name


async def test_buyers_search_without_a_login(
    visitor: AsyncClient, positives: dict[str, dict], query_image: bytes
) -> None:
    assert "Authorization" not in visitor.headers
    assert (await visitor.get("/search/categories")).status_code == 200
    body = await search(visitor, query_image)
    assert any(item["matches"] for item in body["items"])


async def test_vendors_only_reach_their_own_products(
    client: AsyncClient, other_vendor: AsyncClient, http: AsyncClient
) -> None:
    product = await create_product(client, "shoes", name="Mine")
    photo = await add_photo(client, http, product, "anchor", unique(SHOE))
    url = f"/products/{product['id']}"

    listed = (await other_vendor.get("/products", params={"limit": 200})).json()
    assert product["id"] not in [p["id"] for p in listed["items"]]
    calls = [
        ("GET", url, None),
        ("PATCH", url, {"name": "Stolen", "category": "bag"}),
        ("DELETE", url, None),
        ("POST", f"{url}/positive", photo_payload(b"x")),
        ("POST", f"{url}/anchor/complete", None),
        ("DELETE", f"{url}/anchor", None),
    ]
    for method, path, body in calls:
        resp = await other_vendor.request(method, path, json=body)
        assert (resp.status_code, resp.json()) == (404, {"detail": "Product not found"}), path

    unchanged = (await client.get(url)).json()
    assert (unchanged["name"], unchanged["category"]) == ("Mine", "shoes")
    assert unchanged["positive"] is None
    assert (await get_photo(client, photo, "anchor"))["storage_key"] == photo["storage_key"]


async def test_two_vendors_can_add_the_same_photo(
    client: AsyncClient, other_vendor: AsyncClient, http: AsyncClient
) -> None:
    data = unique(SHOE)
    mine = await create_product(client, "shoes")
    theirs = await create_product(other_vendor, "shoes")
    my_photo = await add_photo(client, http, mine, "anchor", data)
    their_photo = await add_photo(other_vendor, http, theirs, "anchor", data)
    assert my_photo["storage_key"] != their_photo["storage_key"]

    assert (await client.delete(photo_url(my_photo, "anchor"))).status_code == 204
    kept = await get_photo(other_vendor, their_photo, "anchor")
    assert (await http.get(kept["image_url"])).content == data


# --- Removing a vendor ------------------------------------------------------------------


async def test_remove_vendor_takes_everything_of_theirs_only(
    client: AsyncClient, http: AsyncClient, run_worker, positives: dict[str, dict]
) -> None:
    transport = client._transport
    async with AsyncClient(transport=transport, base_url="http://test") as spammer:
        vendor = await sign_up(spammer, "Spam")
        product = await create_product(spammer, "shoes")
        photos = [
            await add_photo(spammer, http, product, kind, unique(SHOE))
            for kind in ("positive", "anchor")
        ]
        await create_product(spammer, "bag")  # without photos
        await run_worker()
        others = (await client.get("/products")).json()["total"]

        async with SessionFactory() as session:
            row = await session.get(Vendor, vendor["id"])
            count = await remove_vendor(session, app.state.storage, app.state.qdrant, row)
        assert count == 2
        assert (await spammer.get("/products")).status_code == 401  # the token is dead too

    async with SessionFactory() as session:
        for model in (Product, PositiveImage, AnchorImage):
            rows = await session.scalars(select(model).where(model.vendor_id == vendor["id"]))
            assert rows.all() == []
    for photo in photos:
        assert await app.state.storage.head(photo["storage_key"]) is None
    ids = [photos[0]["id"], positives["bag_1.jpg"]["id"]]
    left = await app.state.qdrant.retrieve(qdrant_settings.COLLECTION, ids=ids)
    assert [point.id for point in left] == ids[1:]
    assert (await client.get("/products")).json()["total"] == others
