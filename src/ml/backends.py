"""The two forward passes: ONNX Runtime on a CPU, PyTorch on a GPU.

Everything around them (preprocessing, NMS, cropping) lives in `service.py` and is shared,
so both backends give the same detections and embeddings.
"""

import json
from pathlib import Path
from typing import Protocol

import onnxruntime as ort
import torch
from transformers import AutoModelForObjectDetection

from src.ml.config import MLConfig
from src.ml.constants import DETECTOR_ONNX, ENCODER_ONNX, ONNX_SOURCE_FILE
from src.ml.encoder import ImageEncoder


class Backend(Protocol):
    def detect(
        self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (logits, pred_boxes) on the CPU."""
        ...

    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        """Returns L2-normalised embeddings on the CPU."""
        ...


def load_torch_detector(settings: MLConfig) -> torch.nn.Module:
    return AutoModelForObjectDetection.from_pretrained(
        settings.DETECTOR_CHECKPOINT,
        revision=settings.DETECTOR_REVISION,
        local_files_only=settings.HF_OFFLINE,
        # The checkpoint holds the fine-tuned backbone; skip ImageNet weights.
        use_pretrained_backbone=False,
    ).eval()


def load_torch_encoder(settings: MLConfig) -> torch.nn.Module:
    return ImageEncoder.from_hub(
        settings.ENCODER_CHECKPOINT,
        revision=settings.ENCODER_REVISION,
        local_files_only=settings.HF_OFFLINE,
    ).eval()


class TorchBackend:
    def __init__(self, settings: MLConfig, *, load_detector: bool) -> None:
        self.device = torch.device(settings.DEVICE)
        self.detector = load_torch_detector(settings).to(self.device) if load_detector else None
        self.encoder = load_torch_encoder(settings).to(self.device)

    def detect(
        self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            outputs = self.detector(
                pixel_values=pixel_values.to(self.device), pixel_mask=pixel_mask.to(self.device)
            )
        return outputs.logits.cpu(), outputs.pred_boxes.cpu()

    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.encoder(batch.to(self.device)).cpu()


def onnx_source(settings: MLConfig) -> dict[str, str | None]:
    """Which checkpoints the exported files came from. Stored next to them, so changing a
    checkpoint without exporting again is an error instead of silently using the old model."""
    return {
        "detector": settings.DETECTOR_CHECKPOINT,
        "detector_revision": settings.DETECTOR_REVISION,
        "encoder": settings.ENCODER_CHECKPOINT,
        "encoder_revision": settings.ENCODER_REVISION,
    }


class OnnxBackend:
    def __init__(self, settings: MLConfig, *, load_detector: bool) -> None:
        source_file = settings.ONNX_DIR / ONNX_SOURCE_FILE
        if not source_file.exists() or json.loads(source_file.read_text()) != onnx_source(settings):
            raise RuntimeError(
                f"No ONNX models for the configured checkpoints in {settings.ONNX_DIR}. "
                "Run: uv run python -m src.ml.export"
            )
        self.detector = self._session(settings.ONNX_DIR / DETECTOR_ONNX) if load_detector else None
        self.encoder = self._session(settings.ONNX_DIR / ENCODER_ONNX)

    @staticmethod
    def _session(path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        # The arena keeps memory for the largest photo seen (about 700 MB more), for no speed.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def detect(
        self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, boxes = self.detector.run(
            ["logits", "pred_boxes"],
            {"pixel_values": pixel_values.numpy(), "pixel_mask": pixel_mask.numpy()},
        )
        return torch.from_numpy(logits), torch.from_numpy(boxes)

    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        (embeddings,) = self.encoder.run(["embeddings"], {"pixel_values": batch.numpy()})
        return torch.from_numpy(embeddings)


def create_backend(settings: MLConfig, *, load_detector: bool) -> Backend:
    backend = OnnxBackend if settings.DEVICE == "cpu" else TorchBackend
    return backend(settings, load_detector=load_detector)
