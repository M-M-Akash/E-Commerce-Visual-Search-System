"""The nightly check: when it runs, what it alerts about, and how alerts reach Slack."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from arq.worker import Worker
from httpx import AsyncClient
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.alerts import send_test, service
from src.alerts.config import AlertsConfig
from src.alerts.constants import AlertKind
from src.alerts.models import Alert, QualityMeasurement
from src.catalog.constants import Category
from src.database import SessionFactory
from src.encoders.constants import Slot, VersionState
from src.encoders.models import EncoderVersion
from src.encoders.service import get_live
from src.indexing import tasks
from src.main import app
from src.training import evaluate, measure
from src.training.config import training_settings
from src.training.service import CatalogueItem, rank_pairs
from tests.helpers import add_photo, create_product, unique

SHOE = Path("tests/fixtures/shoes_1.jpg").read_bytes()
SETTINGS = AlertsConfig(MIN_PAIRS=100, SLACK_WEBHOOK_URL="")
DAY = date(2020, 1, 1)


def quality(score: float | None = 0.9, *, pairs: int = 0, scored: int = 100) -> measure.Quality:
    return measure.Quality(pairs, scored, score, [12, 57], {"ndcg/all": score or 0.0})


# --- What is measured ---------------------------------------------------------------------


def item(product_id: int, vector: list[float]) -> CatalogueItem:
    return CatalogueItem(
        product_id, "Item", Category.HAT, str(product_id), np.array(vector), "p", "a"
    )


def test_measures_the_same_pairs_every_night_and_unseen_ones_first() -> None:
    catalogue = [item(i, [1, 0]) for i in range(1, 41)]
    trained_on = set(range(1, 21))
    chosen = [i.product_id for i in measure.choose(catalogue, trained_on, limit=30)]
    assert set(chosen[:20]) == set(range(21, 41))
    assert set(chosen[20:]) < trained_on
    assert chosen == [i.product_id for i in measure.choose(catalogue[::-1], trained_on, limit=30)]


def test_pairs_the_model_was_trained_on_do_not_count() -> None:
    catalogue = [item(1, [1, 0]), item(2, [0, 1])]
    # 1 comes first, 2 comes second.
    results = rank_pairs(catalogue, {1: np.array([1.0, 0.0]), 2: np.array([1.0, 0.0])})
    everything = measure.assess(catalogue, results, set(), training_settings)
    assert (everything.scored_pairs, everything.worst_products) == (2, [2])
    unseen = measure.assess(catalogue, results, {1}, training_settings)
    assert (unseen.pairs, unseen.scored_pairs) == (2, 1)
    assert unseen.score == pytest.approx(0.6309, abs=1e-4)
    none_left = measure.assess(catalogue, results, {1, 2}, training_settings)
    assert (none_left.scored_pairs, none_left.score) == (0, None)
    assert none_left.charts["pairs/all"] == 2


def test_the_night_changes_at_the_chosen_hour() -> None:
    settings = AlertsConfig(HOUR_UTC=1)
    before, after = datetime(2026, 5, 2, 0, 59, tzinfo=UTC), datetime(2026, 5, 2, 1, tzinfo=UTC)
    assert service.current_check_date(settings, before) == date(2026, 5, 1)
    assert service.current_check_date(settings, after) == date(2026, 5, 2)


# --- The two rules ------------------------------------------------------------------------


@pytest.fixture
async def session(client: AsyncClient) -> AsyncIterator[AsyncSession]:
    """Everything is undone at the end."""
    async with SessionFactory() as session:
        yield session
        await session.rollback()


async def nights(
    session: AsyncSession, version: EncoderVersion, *results: measure.Quality, start: int = 0
) -> list[list[AlertKind]]:
    """The alerts of each night."""
    found = []
    for i, result in enumerate(results, start=start):
        alerts = await service.save_check(
            session, DAY + timedelta(days=i), version, result, SETTINGS
        )
        found.append([alert.kind for alert in alerts])
    return found


@pytest.mark.integration
async def test_quality_alert_once_per_drop(session: AsyncSession) -> None:
    dropped = [AlertKind.QUALITY_DROPPED]
    scores = (0.94, 0.92, 0.91, 0.90, 0.89, 0.88, 0.95)
    found = await nights(session, await get_live(session), *map(quality, scores))
    assert found == [[], [], dropped, [], [], dropped, []]
    messages = (await session.scalars(select(Alert.message).order_by(Alert.id))).all()
    assert "from 0.940 to 0.910" in messages[0]
    assert "12, 57" in messages[0]
    assert "from 0.940 to 0.880" in messages[1]


@pytest.mark.integration
async def test_no_quality_alert_from_few_pairs(session: AsyncSession) -> None:
    live = await get_live(session)
    few = [quality(0.99, scored=99), quality(0.2, scored=99), quality(None, scored=0)]
    # The first reliable night is the one to compare with, not the lucky 0.99 before it.
    assert await nights(session, live, *few, quality(0.9), quality(0.88)) == [[]] * 5


@pytest.mark.integration
async def test_more_pairs_alert(session: AsyncSession) -> None:
    live = await get_live(session)
    more = [AlertKind.MORE_PAIRS]
    counts = (4, 99, 100, 101, 119, 120, 143, 144)
    found = await nights(session, live, *(quality(None, pairs=n, scored=0) for n in counts))
    assert found == [[], [], more, [], [], more, [], more]


@pytest.mark.integration
async def test_a_new_version_starts_its_own_comparison(session: AsyncSession) -> None:
    await nights(session, await get_live(session), quality(0.95, pairs=150))
    version = EncoderVersion(
        state=VersionState.RETIRED, slot=Slot.B, trained_on=list(range(1, 151))
    )
    session.add(version)
    await session.flush()
    found = await nights(
        session, version, quality(0.8, pairs=179), quality(0.8, pairs=180), start=1
    )
    assert found == [[], [AlertKind.MORE_PAIRS]]


@pytest.mark.integration
async def test_two_workers_save_one_check(session: AsyncSession) -> None:
    live = await get_live(session)
    assert len(await service.save_check(session, DAY, live, quality(pairs=100), SETTINGS)) == 1
    assert await service.save_check(session, DAY, live, quality(pairs=500), SETTINGS) is None
    assert await session.scalar(select(func.count()).select_from(Alert)) == 1


# --- Slack --------------------------------------------------------------------------------


class FakeSlack:
    def __init__(self) -> None:
        self.answer, self.received = "200 OK", []

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        length = int(head.split("content-length: ")[1].split("\r\n")[0])
        body = json.loads(await reader.readexactly(length))
        if self.answer.startswith("200"):
            self.received.append(body["text"])
        writer.write(f"HTTP/1.1 {self.answer}\r\ncontent-length: 2\r\n\r\nok".encode())
        await writer.drain()
        writer.close()


@pytest.fixture
async def slack() -> AsyncIterator[FakeSlack]:
    fake = FakeSlack()
    server = await asyncio.start_server(fake.handle, "127.0.0.1", 0)
    fake.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/services/top-secret"
    yield fake
    server.close()


@pytest.fixture
async def saved(client: AsyncClient) -> AsyncIterator[AsyncSession]:
    """For what must be committed: starts without checks and alerts, and removes them."""

    async def clear() -> None:
        async with SessionFactory() as session:
            await session.execute(delete(Alert))
            await session.execute(delete(QualityMeasurement))
            await session.commit()

    await clear()
    async with SessionFactory() as session:
        yield session
    await clear()
    await mark_checked()


async def mark_checked() -> None:
    """Keeps the check out of the other tests."""
    async with SessionFactory() as session:
        today = service.current_check_date(tasks.alerts_settings)
        await service.save_check(
            session, today, await get_live(session), quality(None, scored=0), SETTINGS
        )
        await session.commit()


async def add_alert(session: AsyncSession, message: str) -> None:
    version = await get_live(session)
    session.add(
        Alert(kind=AlertKind.MORE_PAIRS, encoder_version_id=version.id, value=1, message=message)
    )
    await session.commit()


async def unsent(session: AsyncSession) -> int:
    return await session.scalar(
        select(func.count()).select_from(Alert).where(Alert.sent_at.is_(None))
    )


@pytest.mark.integration
async def test_slack_failing_keeps_the_alerts(
    saved: AsyncSession, slack: FakeSlack, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    settings = AlertsConfig(SLACK_WEBHOOK_URL=slack.url)
    await add_alert(saved, "first")
    await add_alert(saved, "second")
    slack.answer = "500 Broken"
    assert await service.send_waiting(saved, settings) == 0
    unreachable = AlertsConfig(SLACK_WEBHOOK_URL="http://127.0.0.1:9/top-secret")
    assert await service.send_waiting(saved, unreachable) == 0
    not_a_url = AlertsConfig(SLACK_WEBHOOK_URL="top-secret")
    assert await service.send_waiting(saved, not_a_url) == 0
    assert await unsent(saved) == 2

    slack.answer = "200 OK"
    assert await service.send_waiting(saved, settings) == 2
    assert await service.send_waiting(saved, settings) == 0
    assert slack.received == ["first", "second"]
    assert "Slack answered 500" in caplog.text
    assert "top-secret" not in caplog.text + repr(settings)


@pytest.mark.integration
async def test_blank_url_sends_nothing_also_not_later(
    saved: AsyncSession, slack: FakeSlack
) -> None:
    await add_alert(saved, "old")
    assert AlertsConfig(SLACK_WEBHOOK_URL=" ").SLACK_WEBHOOK_URL is None
    assert await service.send_waiting(saved, SETTINGS) == 0
    assert await service.send_waiting(saved, AlertsConfig(SLACK_WEBHOOK_URL=slack.url)) == 0
    assert slack.received == []


async def test_send_test_command(
    slack: FakeSlack, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(send_test, "alerts_settings", AlertsConfig(SLACK_WEBHOOK_URL=slack.url))
    await send_test.main()
    assert len(slack.received) == 1
    slack.answer = "404 Not Found"
    with pytest.raises(SystemExit, match="Slack answered 404") as error:
        await send_test.main()
    assert "top-secret" not in str(error.value)
    monkeypatch.setattr(send_test, "alerts_settings", SETTINGS)
    with pytest.raises(SystemExit, match="is blank"):
        await send_test.main()


# --- The whole check, with the real worker -------------------------------------------------


@pytest.mark.integration
async def test_a_missed_check_is_made_up_once(
    client: AsyncClient,
    http: httpx.AsyncClient,
    run_worker: Callable[[], Awaitable[Worker]],
    saved: AsyncSession,
    slack: FakeSlack,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    products = []
    for _ in range(2):
        product = await create_product(client, "shoes")
        await add_photo(client, http, product, "positive", unique(SHOE))
        await add_photo(client, http, product, "anchor", unique(SHOE))
        products.append(product["id"])
    await run_worker()
    monkeypatch.setattr(
        tasks, "alerts_settings", AlertsConfig(MIN_PAIRS=2, SLACK_WEBHOOK_URL=slack.url)
    )
    ctx = {"redis": app.state.queue, "storage": app.state.storage}

    # As with two workers that start at the same time.
    await asyncio.gather(tasks.sweep(ctx), tasks.sweep(ctx))
    assert (await run_worker()).jobs_complete == 1
    await tasks.sweep(ctx)
    assert (await run_worker()).jobs_complete == 0

    [check] = (await saved.scalars(select(QualityMeasurement))).all()
    assert check.scored_pairs >= 2
    # The other shoe is the same picture, and ties lose, so at best second.
    assert 0 < check.score < 1
    assert check.charts["pairs/all"] == check.scored_pairs
    [message] = slack.received
    assert f"You have {check.pairs} pairs" in message
    assert message in caplog.text
    for product_id in products:
        assert (await client.delete(f"/products/{product_id}")).status_code == 204


@pytest.mark.integration
async def test_evaluate_copies_the_checks_into_mlflow_once(
    saved: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = await get_live(saved)
    await nights(saved, live, quality(0.9), quality(0.8), quality(0.7))
    await saved.commit()
    # MLflow is off, then stops halfway, then works.
    batches, accepts = [], iter((0, 2, 10, 10))

    def record(url: str, points: list) -> int:
        batches.append([values["ndcg/all"] for _, values in points])
        return min(next(accepts), len(points))

    monkeypatch.setattr(evaluate.tracking, "record", record)
    for _ in range(4):
        await evaluate.add_to_charts(saved, "http://mlflow", {"ndcg/all": 0.5})
    assert batches == [[0.9, 0.8, 0.7, 0.5], [0.9, 0.8, 0.7, 0.5], [0.7, 0.5], [0.5]]
