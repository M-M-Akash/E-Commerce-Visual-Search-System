from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TrainingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TRAINING_", env_file=".env", extra="ignore")

    MLFLOW_URL: str = "http://localhost:5000"
    # Positions after this one count as not found.
    NDCG_K: int = Field(default=10, ge=1)
    # A second score imagines every category has at most this many products, so that a growing
    # catalogue doesn't look like a worse encoder.
    FIXED_CATALOGUE_SIZE: int = Field(default=100, ge=2)
    # With fewer pairs, chance moves the score too much to act on it.
    MIN_RELIABLE_PAIRS: int = Field(default=100, ge=1)

    # Fine-tuning. The best values of a first trial; the command doesn't search for others,
    # because choosing them by test score would make the test unfair.
    LEARNING_RATE: float = Field(default=1e-4, gt=0)
    PASSES: int = Field(default=100, ge=1)
    TEMPERATURE: float = Field(default=0.07, gt=0)
    BATCH_SIZE: int = Field(default=512, ge=2)

    # With fewer pairs a training is labelled a trial, and tested in rounds.
    MIN_PAIRS: int = Field(default=500, ge=1)
    TRIAL_ROUNDS: int = Field(default=5, ge=2)
    TEST_SHARE: float = Field(default=0.2, gt=0, lt=1)  # never trained on, from MIN_PAIRS on
    MIN_CURVE_PAIRS: int = Field(default=100, ge=4)
    # A new model isn't better if a category with this many tested pairs loses more than this.
    MIN_CATEGORY_PAIRS: int = Field(default=20, ge=1)
    MAX_CATEGORY_DROP: float = Field(default=0.03, ge=0)


training_settings = TrainingConfig()
