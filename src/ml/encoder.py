"""Swin image encoder that maps a product crop to a 128-d L2-normalised embedding."""

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model
from torch import nn
from transformers import SwinConfig, SwinModel

from src.ml.constants import EMBEDDING_DIM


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
