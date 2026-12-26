from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MLConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ML_", env_file=".env", extra="ignore")

    DETECTOR_CHECKPOINT: str = "yainage90/fashion-object-detection"
    ENCODER_CHECKPOINT: str = "yainage90/fashion-image-feature-extractor"
    # Pin to a commit hash in production so a hub push can't silently change embeddings.
    DETECTOR_REVISION: str | None = None
    ENCODER_REVISION: str | None = None
    HF_OFFLINE: bool = False

    # Where the models run. "cpu" serves them with ONNX Runtime (about 30% faster than PyTorch
    # on CPU; needs `python -m src.ml.export` first). "cuda" serves them with PyTorch.
    DEVICE: Literal["cpu", "cuda"] = "cpu"
    ONNX_DIR: Path = Path("models")
    DETECTION_THRESHOLD: float = Field(default=0.3, ge=0.0, le=1.0)
    NMS_IOU_THRESHOLD: float = Field(default=0.7, gt=0.0, le=1.0)
    MAX_DETECTIONS: int = Field(default=10, ge=1)

    # Concurrent forward passes. Torch already parallelises one pass across cores,
    # so more workers than ~cores / TORCH_NUM_THREADS only adds contention.
    INFERENCE_WORKERS: int = Field(default=1, ge=1)
    TORCH_NUM_THREADS: int | None = Field(default=None, ge=1)

    # Decompression-bomb guard for decoded uploads.
    MAX_IMAGE_PIXELS: int = Field(default=40_000_000, ge=1)


ml_settings = MLConfig()
