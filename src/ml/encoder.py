"""Swin image encoder that maps a product crop to a 128-d L2-normalised embedding."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.numpy import load, save
from safetensors.torch import load_model
from torch import nn
from transformers import SwinConfig, SwinModel

from src.ml.constants import EMBEDDING_DIM, SWIN_OUTPUT_DIM


@dataclass(frozen=True, slots=True, eq=False)
class LastLayer:
    """The only part of the encoder that fine-tuning changes. Everything before it is shared,
    so one pass of a photo through Swin gives its embedding for any number of these."""

    weight: np.ndarray
    bias: np.ndarray

    def __post_init__(self) -> None:
        shapes = (self.weight.shape, self.bias.shape)
        if shapes != ((EMBEDDING_DIM, SWIN_OUTPUT_DIM), (EMBEDDING_DIM,)):
            raise ValueError(f"Not a last layer of this encoder: {shapes}")

    def embed(self, swin_outputs: np.ndarray) -> np.ndarray:
        """L2-normalised embeddings, one per row."""
        vectors = swin_outputs @ self.weight.T + self.bias
        lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return (vectors / np.maximum(lengths, 1e-12)).astype(np.float32)

    @classmethod
    def from_torch(cls, layer: nn.Linear) -> "LastLayer":
        return cls(*(p.detach().cpu().numpy().copy() for p in (layer.weight, layer.bias)))

    def to_torch(self) -> nn.Linear:
        layer = nn.Linear(self.weight.shape[1], self.weight.shape[0]).requires_grad_(False)
        layer.weight.copy_(torch.from_numpy(self.weight.copy()))
        layer.bias.copy_(torch.from_numpy(self.bias.copy()))
        return layer

    @classmethod
    def from_bytes(cls, data: bytes) -> "LastLayer":
        return cls(**load(data))

    def to_bytes(self) -> bytes:
        return save({"weight": self.weight, "bias": self.bias})


class ImageEncoder(nn.Module):
    def __init__(self, config: SwinConfig, embedding_dim: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.swin = SwinModel(config=config)
        self.embedding_layer = nn.Linear(config.hidden_size, embedding_dim)

    def forward(self, image_tensor: torch.Tensor) -> torch.Tensor:
        features = self.swin(image_tensor).pooler_output
        embeddings = self.embedding_layer(features)
        return F.normalize(embeddings, p=2, dim=1)

    @classmethod
    def from_hub(
        cls, checkpoint: str, revision: str | None = None, local_files_only: bool = False
    ) -> "ImageEncoder":
        config = SwinConfig.from_pretrained(
            checkpoint, revision=revision, local_files_only=local_files_only
        )
        model = cls(config)
        weights = hf_hub_download(
            checkpoint, "model.safetensors", revision=revision, local_files_only=local_files_only
        )
        load_model(model, weights, strict=True)
        return model
