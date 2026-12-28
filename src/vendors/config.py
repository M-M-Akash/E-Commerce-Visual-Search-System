from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AuthConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTH_", env_file=".env", extra="ignore")

    # Anyone who knows it can log in as any vendor. Changing it logs everyone out.
    JWT_SECRET: SecretStr = Field(min_length=32)
    JWT_ALG: str = "HS256"
    # There are no refresh tokens, so this is how long a vendor can work before logging in again.
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=480, ge=1)


auth_settings = AuthConfig()
