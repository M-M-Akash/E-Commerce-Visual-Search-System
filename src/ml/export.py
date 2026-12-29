"""Convert both models to ONNX, which serves them on a CPU. Run once per machine or image build:

    uv run python -m src.ml.export

Full precision (fp32): embeddings match PyTorch, so products need no re-indexing.
"""

import json

import torch
from torch import nn
from torch.export import Dim

from src.ml.backends import load_torch_detector, load_torch_encoder, onnx_source
from src.ml.config import MLConfig, ml_settings
from src.ml.constants import (
    DETECTOR_ONNX,
    ENCODER_INPUT_SIZE,
    ENCODER_ONNX,
    LAST_LAYER_FILE,
    ONNX_SOURCE_FILE,
)
from src.ml.encoder import LastLayer


class _Detector(nn.Module):
    """Plain tensors in and out instead of a transformers output object."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        return outputs.logits, outputs.pred_boxes


class _Swin(nn.Module):
    def __init__(self, swin: nn.Module) -> None:
        super().__init__()
        self.swin = swin

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.swin(pixel_values).pooler_output


def is_exported(settings: MLConfig) -> bool:
    """True when the files already match the configured checkpoints."""
    source_file = settings.ONNX_DIR / ONNX_SOURCE_FILE
    return (
        source_file.exists()
        and json.loads(source_file.read_text()) == onnx_source(settings)
        and (settings.ONNX_DIR / DETECTOR_ONNX).exists()
        and (settings.ONNX_DIR / ENCODER_ONNX).exists()
        and (settings.ONNX_DIR / LAST_LAYER_FILE).exists()
    )


def export(settings: MLConfig) -> None:
    settings.ONNX_DIR.mkdir(parents=True, exist_ok=True)
    source_file = settings.ONNX_DIR / ONNX_SOURCE_FILE
    source_file.unlink(missing_ok=True)  # written last, so a half-finished export is not used

    height, width = Dim("height", min=2, max=4096), Dim("width", min=2, max=4096)
    torch.onnx.export(
        _Detector(load_torch_detector(settings)),
        (torch.randn(1, 3, 640, 512), torch.ones(1, 640, 512, dtype=torch.long)),
        settings.ONNX_DIR / DETECTOR_ONNX,
        input_names=["pixel_values", "pixel_mask"],
        output_names=["logits", "pred_boxes"],
        dynamic_shapes=({2: height, 3: width}, {1: height, 2: width}),
        dynamo=True,
        external_data=False,
    )
    encoder = load_torch_encoder(settings)
    last_layer = LastLayer.from_torch(encoder.embedding_layer)
    (settings.ONNX_DIR / LAST_LAYER_FILE).write_bytes(last_layer.to_bytes())
    torch.onnx.export(
        _Swin(encoder.swin),
        (torch.randn(2, 3, ENCODER_INPUT_SIZE, ENCODER_INPUT_SIZE),),
        settings.ONNX_DIR / ENCODER_ONNX,
        input_names=["pixel_values"],
        output_names=["swin_output"],
        dynamic_shapes=({0: Dim("batch", min=1, max=1024)},),
        dynamo=True,
        external_data=False,
    )
    source_file.write_text(json.dumps(onnx_source(settings), indent=2))
    print(f"Exported both models to {settings.ONNX_DIR}")


def export_if_needed(settings: MLConfig) -> None:
    if settings.DEVICE != "cpu":
        print(f"ML_DEVICE={settings.DEVICE} serves PyTorch; no ONNX export needed")
    elif is_exported(settings):
        print(f"ONNX models in {settings.ONNX_DIR} are up to date")
    else:
        export(settings)


if __name__ == "__main__":
    export_if_needed(ml_settings)
