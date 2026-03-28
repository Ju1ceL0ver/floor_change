from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
)

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class LayoutPrediction:
    segmentation: np.ndarray
    floor_mask: np.ndarray
    wall_mask: np.ndarray


@dataclass(slots=True)
class SegmentationConfig:
    checkpoint_path: str
    device: str = "cpu"
    floor_label: int = 2
    wall_label: int = 1
    resize_inputs: bool = False


def build_mask2former_config(num_labels: int = 3) -> Mask2FormerConfig:
    config = Mask2FormerConfig(
        num_labels=num_labels,
        backbone_config={
            "model_type": "swin",
            "embed_dim": 128,
            "depths": [2, 2, 18, 2],
            "num_heads": [4, 8, 16, 32],
            "window_size": 12,
            "out_features": ["stage1", "stage2", "stage3", "stage4"],
            "out_indices": [1, 2, 3, 4],
            "use_absolute_embeddings": False,
        },
    )
    config.id2label = {0: "other", 1: "wall", 2: "floor"}
    config.label2id = {label: index for index, label in config.id2label.items()}
    return config


class RoomLayoutSegmenter:
    def __init__(self, config: SegmentationConfig) -> None:
        self.config = config
        self._device = torch.device(config.device)
        self._model: Mask2FormerForUniversalSegmentation | None = None
        self._processor: Mask2FormerImageProcessor | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        if self.is_loaded:
            return

        checkpoint_path = Path(self.config.checkpoint_path)
        if not checkpoint_path.exists():
            raise RuntimeError(f"Mask2Former checkpoint not found: {checkpoint_path}")

        LOGGER.info(
            "Loading Mask2Former checkpoint=%s device=%s",
            checkpoint_path,
            self.config.device,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise RuntimeError(
                "Checkpoint does not contain model_state_dict. "
                "Expected a training checkpoint with model weights."
            )

        model = Mask2FormerForUniversalSegmentation(build_mask2former_config())
        model.load_state_dict(state_dict)
        model.to(self._device)
        model.eval()

        processor = Mask2FormerImageProcessor(do_resize=self.config.resize_inputs)
        self._model = model
        self._processor = processor
        LOGGER.info("Mask2Former is ready for segmentation")

    def segment(self, image: Image.Image) -> LayoutPrediction:
        self.load()
        assert self._model is not None
        assert self._processor is not None

        rgb_image = image.convert("RGB")
        inputs = self._processor(images=rgb_image, return_tensors="pt")
        inputs = {
            name: tensor.to(self._device) if torch.is_tensor(tensor) else tensor
            for name, tensor in inputs.items()
        }

        with torch.inference_mode():
            outputs = self._model(**inputs)

        segmentation = self._processor.post_process_semantic_segmentation(
            outputs,
            target_sizes=[rgb_image.size[::-1]],
        )[0].cpu().numpy().astype(np.uint8)

        return LayoutPrediction(
            segmentation=segmentation,
            floor_mask=(segmentation == self.config.floor_label).astype(np.uint8) * 255,
            wall_mask=(segmentation == self.config.wall_label).astype(np.uint8) * 255,
        )
