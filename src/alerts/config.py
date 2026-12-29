from typing import Annotated

from pydantic import BeforeValidator, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _blank_is_none(value: object) -> object:
    return (value.strip() or None) if isinstance(value, str) else value


class AlertsConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALERTS_", env_file=".env", extra="ignore")

    # Whoever has this URL can post to your channel. Blank: alerts only appear in the log.
    SLACK_WEBHOOK_URL: Annotated[SecretStr | None, BeforeValidator(_blank_is_none)] = None

    # The nightly check runs at the first `sweep` after this hour.
    HOUR_UTC: int = Field(default=1, ge=0, le=23)
    # With fewer pairs there are no alerts, because chance moves the score too much.
    MIN_PAIRS: int = Field(default=100, ge=1)
    MAX_DROP: float = Field(default=0.03, gt=0)
    MORE_PAIRS: float = Field(default=0.2, gt=0)  # 0.2: 20% more than the model was trained on
    # Uploads wait during the check, so it measures only this many pairs of a large store.
    MAX_MEASURED_PAIRS: int = Field(default=500, ge=1)


alerts_settings = AlertsConfig()
