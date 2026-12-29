"""ONNX and PyTorch must agree: gallery vectors made by one are searched with the other."""

from pathlib import Path

import numpy as np
import pytest

from src.ml import backends
from src.ml.config import MLConfig
from src.ml.constants import ONNX_SOURCE_FILE
from src.ml.service import Detection, VisualSearchModels

PHOTOS = [Path(f"media/query_image{i}.png") for i in (1, 3, 6)]


def _analyze(models: VisualSearchModels) -> list[tuple[list[Detection], np.ndarray]]:
    """(detections, embeddings) for each photo, using the same two steps as a search."""
    results = []
    for photo in PHOTOS:
        image, detections = models.decode_and_detect(photo.read_bytes())
        results.append(
            (detections, models.last_layer.embed(models.item_outputs(image, detections)))
        )
    return results


def test_cpu_serves_with_onnx_and_gpu_with_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    # No GPU here: check which class is chosen without loading anything into it.
    monkeypatch.setattr(backends, "OnnxBackend", lambda settings, **_: "onnx")
    monkeypatch.setattr(backends, "TorchBackend", lambda settings, **_: "torch")
    for device, expected in (("cpu", "onnx"), ("cuda", "torch")):
        assert backends.create_backend(MLConfig(DEVICE=device), load_detector=True) == expected


@pytest.mark.skipif(
    not (MLConfig().ONNX_DIR / ONNX_SOURCE_FILE).exists(),
    reason="run `python -m src.ml.export` first",
)
def test_onnx_matches_torch() -> None:
    settings = MLConfig(DEVICE="cpu")
    models = VisualSearchModels(settings)
    onnx_results = _analyze(models)
    # The GPU implementation, run on the CPU, is the reference.
    models.backend = backends.TorchBackend(settings, load_detector=True)
    for (boxes, vectors), (onnx_boxes, onnx_vectors) in zip(
        _analyze(models), onnx_results, strict=True
    ):
        assert boxes
        assert [d.category for d in onnx_boxes] == [d.category for d in boxes]
        for a, b in zip(onnx_boxes, boxes, strict=True):
            np.testing.assert_allclose(a.box, b.box, atol=2)
        assert (onnx_vectors * vectors).sum(axis=1).min() > 0.9999


def test_missing_export_says_how_to_fix_it(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="src.ml.export"):
        VisualSearchModels(MLConfig(DEVICE="cpu", ONNX_DIR=tmp_path))
