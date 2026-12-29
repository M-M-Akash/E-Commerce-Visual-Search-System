"""Which encoder version search uses, and switching between versions.

Search, the worker and the switch agree through the rows of `encoder_version`: search reads the
live one for every query, and the worker locks those in use while it saves a photo's vectors.
"""

from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.encoders.constants import Slot, VersionState
from src.encoders.exceptions import DeployError
from src.encoders.models import EncoderVersion
from src.ml.encoder import LastLayer

# A version's layer never changes, so each process reads it once.
_layers: dict[int, LastLayer] = {}


async def get_live(session: AsyncSession) -> EncoderVersion:
    return (await session.scalars(_in_state(VersionState.LIVE))).one()


async def get_by_state(session: AsyncSession, state: VersionState) -> EncoderVersion | None:
    return await session.scalar(_in_state(state))


def _in_state(state: VersionState):
    # Never a copy from earlier in the session: another process may have switched.
    return (
        select(EncoderVersion)
        .where(EncoderVersion.state == state)
        .execution_options(populate_existing=True)
    )


async def lock_in_use(
    session: AsyncSession, *, for_change: bool = False
) -> dict[VersionState, EncoderVersion]:
    """The versions that need vectors, by state. Until the transaction ends nobody can switch;
    with `for_change` nobody can save vectors either."""
    rows = await session.scalars(
        select(EncoderVersion)
        .where(EncoderVersion.state != VersionState.RETIRED)
        .order_by(EncoderVersion.id)
        .with_for_update(read=not for_change)
        .execution_options(populate_existing=True)
    )
    return {version.state: version for version in rows}


async def load_fine_tuned(session: AsyncSession, version: EncoderVersion) -> LastLayer | None:
    """None for the published encoder, whose layer comes with the model files."""
    if version.id not in _layers:
        data = await session.scalar(
            select(EncoderVersion.layer).where(EncoderVersion.id == version.id)
        )
        if data is None:
            return None
        _layers[version.id] = LastLayer.from_bytes(data)
    return _layers[version.id]


async def load_layer(
    session: AsyncSession, version: EncoderVersion, published: LastLayer
) -> LastLayer:
    return await load_fine_tuned(session, version) or published


async def prepare(
    session: AsyncSession,
    layer: LastLayer,
    *,
    mlflow_run_id: str | None = None,
    label: str | None = None,
    trained_on: Sequence[int] = (),
    min_score: float | None = None,
) -> EncoderVersion:
    """A new version for the worker to embed the products with. It takes the column of the
    previous version, so going back to that one is no longer possible."""
    in_use = await lock_in_use(session, for_change=True)
    if VersionState.PREPARING in in_use:
        raise DeployError(
            f"Version {in_use[VersionState.PREPARING].id} is still being prepared. "
            "Wait for it, or cancel it."
        )
    if previous := in_use.get(VersionState.PREVIOUS):
        previous.state = VersionState.RETIRED
        await session.flush()
    live = in_use[VersionState.LIVE]
    version = EncoderVersion(
        state=VersionState.PREPARING,
        slot=Slot.B if live.slot == Slot.A else Slot.A,
        layer=layer.to_bytes(),
        mlflow_run_id=mlflow_run_id,
        label=label,
        trained_on=list(trained_on),
        min_score=min_score,
    )
    session.add(version)
    await session.flush()
    await session.refresh(version)
    return version


async def _put_live(session: AsyncSession, new: EncoderVersion, old: EncoderVersion) -> None:
    # One step at a time: there may never be two live rows, not even within the transaction.
    old.state = VersionState.RETIRED
    await session.flush()
    new.state, new.live_at, new.error = VersionState.LIVE, datetime.now(UTC), None
    await session.flush()
    old.state = VersionState.PREVIOUS
    await session.flush()


async def switch_to_prepared(session: AsyncSession, version_id: int) -> bool:
    """False if a product still misses its vector or the version was cancelled."""
    from src.catalog import service as catalog_service  # it needs this package's models

    in_use = await lock_in_use(session, for_change=True)
    version = in_use.get(VersionState.PREPARING)
    if version is None or version.id != version_id:
        return False
    if await catalog_service.count_without_vector(session, version):
        return False
    await _put_live(session, version, in_use[VersionState.LIVE])
    return True


async def roll_back(session: AsyncSession) -> EncoderVersion:
    """Swap the live and the previous version. Returns the one that is live now."""
    from src.catalog import service as catalog_service

    in_use = await lock_in_use(session, for_change=True)
    if VersionState.PREPARING in in_use:
        raise DeployError("A new version is being prepared in the previous one's place.")
    previous = in_use.get(VersionState.PREVIOUS)
    if previous is None:
        raise DeployError("There is no previous version to go back to.")
    if missing := await catalog_service.count_without_vector(session, previous):
        raise DeployError(f"{missing} products have no vector of version {previous.id}.")
    await _put_live(session, previous, in_use[VersionState.LIVE])
    return previous


async def cancel(session: AsyncSession) -> EncoderVersion:
    in_use = await lock_in_use(session, for_change=True)
    version = in_use.get(VersionState.PREPARING)
    if version is None:
        raise DeployError("No version is being prepared.")
    version.state = VersionState.RETIRED
    await session.flush()
    return version


async def note_progress(session: AsyncSession, version_id: int, error: str | None) -> None:
    """Shows `sweep` that the job is alive (`updated_at`)."""
    await session.execute(
        update(EncoderVersion)
        .where(EncoderVersion.id == version_id)
        .values(error=error, updated_at=func.now())
    )
