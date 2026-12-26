from enum import StrEnum

from pydantic import Field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    LOCAL = "local"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"

    @property
    def is_debug(self) -> bool:
        return self in {Environment.LOCAL, Environment.TESTING, Environment.STAGING}


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ENVIRONMENT: Environment = Environment.LOCAL
    APP_NAME: str = "Visual Search API"
    APP_VERSION: str = "0.1.0"

    DATABASE_URL: PostgresDsn = PostgresDsn(
        "postgresql+asyncpg://app:app@localhost:5434/visual_search"
    )
    DATABASE_POOL_SIZE: int = Field(default=10, ge=1)
    DATABASE_MAX_OVERFLOW: int = Field(default=5, ge=0)


settings = Config()
