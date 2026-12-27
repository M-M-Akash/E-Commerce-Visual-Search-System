"""Model loading and synchronous, CPU-bound inference.

Everything in this module blocks. Call it through `InferenceRunner` from async code,
never directly inside an `async def` route.
"""

import io
import logging
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.ops import nms
from transformers import AutoConfig, AutoImageProcessor

from src.ml.backends import create_backend
from src.ml.config import MLConfig
from src.ml.constants import EMBEDDING_DIM, ENCODER_INPUT_SIZE
from src.ml.exceptions import InvalidImage

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Detection:
    category: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original-image pixels


class VisualSearchModels:
    """Detector + encoder, loaded once per process and shared by all requests.

    Forward passes don't change any state, so concurrent calls from the inference threads
    are safe.
    """

    def __init__(self, settings: MLConfig, *, load_detector: bool = True) -> None:
        """`load_detector=False` for a process that only embeds whole product photos."""
        self.settings = settings
        Image.MAX_IMAGE_PIXELS = settings.MAX_IMAGE_PIXELS
        if settings.TORCH_NUM_THREADS:
            torch.set_num_threads(settings.TORCH_NUM_THREADS)

        started = time.perf_counter()
        offline = settings.HF_OFFLINE
        self.has_detector = load_detector
        self.id2label: dict[int, str] = {}
        if load_detector:
            self.detector_processor = AutoImageProcessor.from_pretrained(
                settings.DETECTOR_CHECKPOINT,
                revision=settings.DETECTOR_REVISION,
                local_files_only=offline,
                use_fast=False,
            )
            self.id2label = AutoConfig.from_pretrained(
                settings.DETECTOR_CHECKPOINT,
                revision=settings.DETECTOR_REVISION,
                local_files_only=offline,
            ).id2label

        encoder_processor = AutoImageProcessor.from_pretrained(
            settings.ENCODER_CHECKPOINT,
            revision=settings.ENCODER_REVISION,
            local_files_only=offline,
            use_fast=False,
        )
        self.backend = create_backend(settings, load_detector=load_detector)
        # Must stay identical to the transform used to embed the product photos.
        self.encoder_transform = T.Compose(
            [
                T.Resize((ENCODER_INPUT_SIZE, ENCODER_INPUT_SIZE)),
                T.ToTensor(),
                T.Normalize(mean=encoder_processor.image_mean, std=encoder_processor.image_std),
            ]
        )
        logger.info(
            "Models loaded in %.1fs (%s with %s, threads=%d)",
            time.perf_counter() - started,
            settings.DEVICE,
            type(self.backend).__name__,
            torch.get_num_threads(),
        )

    @property
    def categories(self) -> list[str]:
        return [self.id2label[i] for i in sorted(self.id2label)]

    @staticmethod
    def decode_image(data: bytes) -> Image.Image:
        try:
            image = Image.open(io.BytesIO(data))
            image = ImageOps.exif_transpose(image)  # respect phone-camera orientation
            return image.convert("RGB")
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise InvalidImage() from exc

    def detect(self, image: Image.Image) -> list[Detection]:
        if not self.has_detector:
            raise RuntimeError("Detector not loaded (load_detector=False)")
        width, height = image.size
        # State the layout: otherwise a photo 1 or 3 pixels high is misread as channels-first.
        inputs = self.detector_processor(
            images=[image], return_tensors="pt", input_data_format="channels_last"
        )
        logits, pred_boxes = self.backend.detect(inputs["pixel_values"], inputs["pixel_mask"])
        result = self.detector_processor.post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=pred_boxes),
            threshold=self.settings.DETECTION_THRESHOLD,
            target_sizes=torch.tensor([[height, width]]),
        )[0]

        boxes = result["boxes"].clone()  # torch's inference tensors are read-only
        scores = result["scores"]
        labels = result["labels"]
        if len(boxes) == 0:
            return []

        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height)
        # Class-agnostic NMS: one physical item should yield one result row.
        keep = nms(boxes, scores, self.settings.NMS_IOU_THRESHOLD)[: self.settings.MAX_DETECTIONS]

        detections = []
        for i in keep.tolist():
            x1, y1, x2, y2 = boxes[i].tolist()
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            detections.append(
                Detection(
                    category=self.id2label[int(labels[i])],
                    score=float(scores[i]),
                    box=(x1, y1, x2, y2),
                )
            )
        return detections

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        batch = torch.stack([self.encoder_transform(image) for image in images])
        return self.backend.encode(batch).numpy().astype(np.float32)

    # A search runs in these two steps, so the boxes can be shown before the matches.

    def decode_and_detect(self, data: bytes) -> tuple[Image.Image, list[Detection]]:
        image = self.decode_image(data)
        return image, self.detect(image)

    def embed_items(self, image: Image.Image, detections: list[Detection]) -> np.ndarray:
        return self.embed([image.crop(d.box) for d in detections])

    def embed_product_photo(self, data: bytes) -> tuple[np.ndarray, int, int]:
        """Whole-image embedding for a clean product shot: (vector, width, height).

        Same transform as for query crops, so the vectors are comparable."""
        image = self.decode_image(data)
        return self.embed([image])[0], image.width, image.height

    def locate_item(
        self, data: bytes, category: str
    ) -> tuple[tuple[float, float, float, float] | None, int, int]:
        """The largest detected item of exactly this category: (box or None, width, height)."""
        image, detections = self.decode_and_detect(data)
        boxes = [d.box for d in detections if d.category == category]
        largest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
        return largest, image.width, image.height
