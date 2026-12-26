from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class QdrantConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QDRANT_", env_file=".env", extra="ignore")

    URL: str = "http://localhost:6333"
    API_KEY: SecretStr | None = None
    PREFER_GRPC: bool = False
    TIMEOUT_SECONDS: int = Field(default=10, ge=1)
    # Readers use this name. Point it at an alias in production so a re-embed can be
    # built in a new collection and swapped in atomically.
    COLLECTION: str = "products_v1"


qdrant_settings = QdrantConfig()
