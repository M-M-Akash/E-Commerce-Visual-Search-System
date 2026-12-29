"""The nightly check of the live encoder version: when it is due, and what it alerts about."""

import logging
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.alerts import slack
from src.alerts.config import AlertsConfig
from src.alerts.constants import AlertKind
from src.alerts.exceptions import SlackError
from src.alerts.models import Alert, QualityMeasurement
from src.encoders.models import EncoderVersion
from src.training.measure import Quality

logger = logging.getLogger(__name__)

ROUNDING = 1e-9  # so that 0.94 - 0.91 counts as 0.03


def current_check_date(settings: AlertsConfig, now: datetime | None = None) -> date:
    """The night whose check should exist by now. Until HOUR_UTC that is still last night's."""
    return ((now or datetime.now(UTC)) - timedelta(hours=settings.HOUR_UTC)).date()


async def is_checked(session: AsyncSession, check_date: date) -> bool:
    found = await session.scalar(
        select(QualityMeasurement.id).where(QualityMeasurement.check_date == check_date)
    )
    return found is not None


async def save_check(
    session: AsyncSession,
    check_date: date,
    version: EncoderVersion,
    quality: Quality,
    settings: AlertsConfig,
) -> list[Alert] | None:
    """Returns the new alerts, not sent yet. None if another worker saved this night's check."""
    saved = await session.scalar(
        insert(QualityMeasurement)
        .values(
            check_date=check_date,
            encoder_version_id=version.id,
            pairs=quality.pairs,
            scored_pairs=quality.scored_pairs,
            score=quality.score,
            worst_products=quality.worst_products,
            charts=quality.charts,
        )
        .on_conflict_do_nothing(index_elements=[QualityMeasurement.check_date])
        .returning(QualityMeasurement.id)
    )
    if saved is None:
        return None
    found = [
        await _quality_dropped(session, version, quality, settings),
        await _more_pairs(session, version, quality, settings),
    ]
    alerts = [alert for alert in found if alert]
    session.add_all(alerts)
    await session.flush()
    return alerts


async def _last_value(session: AsyncSession, kind: AlertKind, version_id: int) -> float | None:
    """Of the last alert of this kind. Comparing with it keeps alerts from repeating."""
    return await session.scalar(
        select(Alert.value)
        .where(Alert.kind == kind, Alert.encoder_version_id == version_id)
        .order_by(Alert.id.desc())
        .limit(1)
    )


async def _quality_dropped(
    session: AsyncSession, version: EncoderVersion, quality: Quality, settings: AlertsConfig
) -> Alert | None:
    if quality.score is None or quality.scored_pairs < settings.MIN_PAIRS:
        return None
    first = await session.scalar(  # tonight's, if none before was reliable
        select(QualityMeasurement.score)
        .where(
            QualityMeasurement.encoder_version_id == version.id,
            QualityMeasurement.scored_pairs >= settings.MIN_PAIRS,
            QualityMeasurement.score.is_not(None),
        )
        .order_by(QualityMeasurement.check_date)
        .limit(1)
    )
    alerted = await _last_value(session, AlertKind.QUALITY_DROPPED, version.id)
    before = first if alerted is None else alerted
    if before - quality.score < settings.MAX_DROP - ROUNDING:
        return None
    worst = ", ".join(map(str, quality.worst_products))
    return Alert(
        kind=AlertKind.QUALITY_DROPPED,
        encoder_version_id=version.id,
        value=quality.score,
        message=(
            f"Search quality fell from {first:.3f} to {quality.score:.3f} "
            f"(nDCG, encoder version {version.id}, {quality.scored_pairs} pairs). "
            f"Worst products: {worst}. Check their photos, then consider a new training."
        ),
    )


async def _more_pairs(
    session: AsyncSession, version: EncoderVersion, quality: Quality, settings: AlertsConfig
) -> Alert | None:
    trained_on = len(version.trained_on)
    alerted = await _last_value(session, AlertKind.MORE_PAIRS, version.id)
    before = trained_on if alerted is None else alerted
    enough = max(settings.MIN_PAIRS, before * (1 + settings.MORE_PAIRS) - ROUNDING)
    if quality.pairs < enough:
        return None
    return Alert(
        kind=AlertKind.MORE_PAIRS,
        encoder_version_id=version.id,
        value=quality.pairs,
        message=(
            f"You have {quality.pairs} pairs, and the live encoder (version {version.id}) was "
            f"trained on {trained_on or 'none'} of your pairs. A new training may help."
        ),
    )


async def send_waiting(session: AsyncSession, settings: AlertsConfig) -> int:
    """Sends the alerts that Slack has not received yet, oldest first, and commits each one.
    Without a webhook URL they count as sent, so setting one later doesn't send old alerts."""
    sent = 0
    while alert := await session.scalar(
        select(Alert)
        .where(Alert.sent_at.is_(None))
        .order_by(Alert.id)
        .limit(1)
        .with_for_update(skip_locked=True)  # another worker is sending it
    ):
        if settings.SLACK_WEBHOOK_URL:
            try:
                await slack.send(settings.SLACK_WEBHOOK_URL, alert.message)
            except SlackError as exc:
                logger.warning("Alert %s not sent, will try again: %s", alert.id, exc)
                await session.rollback()
                break
            sent += 1
        alert.sent_at = datetime.now(UTC)
        await session.commit()
    return sent


async def not_in_mlflow(session: AsyncSession) -> Sequence[QualityMeasurement]:
    rows = await session.scalars(
        select(QualityMeasurement)
        .where(QualityMeasurement.in_mlflow.is_(False), QualityMeasurement.charts != {})
        .order_by(QualityMeasurement.check_date)
    )
    return rows.all()


async def mark_in_mlflow(session: AsyncSession, measurements: Sequence[QualityMeasurement]) -> None:
    await session.execute(
        update(QualityMeasurement)
        .where(QualityMeasurement.id.in_([m.id for m in measurements]))
        .values(in_mlflow=True)
    )
