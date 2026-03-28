from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tomllib
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

from app.floor_plane_learning import (
    _refine_params_with_floor_mask,
    build_or_load_cache as build_teacher_cache,
    params_to_quad_tensor,
    plane_params_to_quad_pixels,
    sanitize_plane_params,
    weighted_plane_loss,
)
from app.geometry import GeometryConfig
from app.pipeline import CONFIG_PATH

RGB_METHOD_NAME = "rgb_resnet_quad"


@dataclass(slots=True)
class RGBFloorPlaneConfig:
    enabled: bool = True
    lsun_root: str = r"C:\Users\Juice_Lover\Downloads\LSUN2016_surface_relabel\surface_relabel"
    teacher_cache_path: str = "outputs/floor_plane_learning/lsun_geometry_cache.npz"
    rgb_cache_path: str = "outputs/floor_plane_learning/lsun_rgb_teacher_cache_320.npz"
    checkpoint_path: str = "outputs/floor_plane_learning/best_rgb_resnet_geometry_320.pt"
    metrics_path: str = "outputs/floor_plane_learning/train_rgb_metrics_320.json"
    warm_start_checkpoint: str = "outputs/floor_plane_learning/best_rgb_resnet_geometry.pt"
    input_size: int = 320
    batch_size: int = 8
    epochs: int = 14
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    hidden_dim: int = 256
    dropout: float = 0.2
    patience: int = 4
    seed: int = 13
    num_workers: int = 0
    pretrained: bool = True
    force_rebuild_cache: bool = False
    use_amp: bool = True
    channels_last: bool = True
    matmul_precision: str = "high"
    x_extent: float = 4.5
    center_extent: float = 2.0
    max_theta_deg: float = 87.0

    @classmethod
    def from_settings(cls, path: Path = CONFIG_PATH) -> "RGBFloorPlaneConfig":
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
        benchmark = raw.get("benchmark", {})
        section = raw.get("learned_floor_plane_rgb", {})
        defaults = cls()
        return cls(
            enabled=section.get("enabled", defaults.enabled),
            lsun_root=section.get("lsun_root", benchmark.get("lsun_root", defaults.lsun_root)),
            teacher_cache_path=section.get("teacher_cache_path", defaults.teacher_cache_path),
            rgb_cache_path=section.get("rgb_cache_path", defaults.rgb_cache_path),
            checkpoint_path=section.get("checkpoint_path", defaults.checkpoint_path),
            metrics_path=section.get("metrics_path", defaults.metrics_path),
            warm_start_checkpoint=section.get("warm_start_checkpoint", defaults.warm_start_checkpoint),
            input_size=int(section.get("input_size", defaults.input_size)),
            batch_size=int(section.get("batch_size", defaults.batch_size)),
            epochs=int(section.get("epochs", defaults.epochs)),
            learning_rate=float(section.get("learning_rate", defaults.learning_rate)),
            weight_decay=float(section.get("weight_decay", defaults.weight_decay)),
            hidden_dim=int(section.get("hidden_dim", defaults.hidden_dim)),
            dropout=float(section.get("dropout", defaults.dropout)),
            patience=int(section.get("patience", defaults.patience)),
            seed=int(section.get("seed", defaults.seed)),
            num_workers=int(section.get("num_workers", defaults.num_workers)),
            pretrained=bool(section.get("pretrained", defaults.pretrained)),
            force_rebuild_cache=bool(section.get("force_rebuild_cache", defaults.force_rebuild_cache)),
            use_amp=bool(section.get("use_amp", defaults.use_amp)),
            channels_last=bool(section.get("channels_last", defaults.channels_last)),
            matmul_precision=str(section.get("matmul_precision", defaults.matmul_precision)),
            x_extent=float(section.get("x_extent", defaults.x_extent)),
            center_extent=float(section.get("center_extent", defaults.center_extent)),
            max_theta_deg=float(section.get("max_theta_deg", defaults.max_theta_deg)),
        )


@dataclass(slots=True)
class RGBCacheSplit:
    images: np.ndarray
    targets: np.ndarray
    sample_keys: list[str]
    widths: np.ndarray
    heights: np.ndarray


def set_rgb_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _resize_image(image_rgb: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.uint8)


def _load_teacher_splits(config: RGBFloorPlaneConfig) -> dict[str, Any]:
    teacher_cfg = CONFIG_PATH
    return build_teacher_cache(
        config=__import__("app.floor_plane_learning", fromlist=["LearnedFloorPlaneConfig"]).LearnedFloorPlaneConfig.from_settings(teacher_cfg),
        geometry_config=GeometryConfig(),
    )


def build_or_load_rgb_cache(config: RGBFloorPlaneConfig) -> dict[str, RGBCacheSplit]:
    cache_path = Path(config.rgb_cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not config.force_rebuild_cache:
        cached = np.load(cache_path, allow_pickle=True)
        cached_config_json = str(cached.get("config_json", ""))
        current_config_json = json.dumps(asdict(config), ensure_ascii=False)
        if cached_config_json == current_config_json:
            result: dict[str, RGBCacheSplit] = {}
            for split_name in ("train", "val"):
                image_key = f"{split_name}_images"
                if image_key not in cached:
                    continue
                result[split_name] = RGBCacheSplit(
                    images=cached[f"{split_name}_images"],
                    targets=cached[f"{split_name}_targets"],
                    sample_keys=[str(value) for value in cached[f"{split_name}_sample_keys"].tolist()],
                    widths=cached[f"{split_name}_widths"],
                    heights=cached[f"{split_name}_heights"],
                )
            if result:
                return result

    teacher_splits = _load_teacher_splits(config)
    root = Path(config.lsun_root)
    arrays: dict[str, Any] = {"config_json": json.dumps(asdict(config), ensure_ascii=False)}
    result: dict[str, RGBCacheSplit] = {}
    for split_name in ("train", "val"):
        teacher_split = teacher_splits[split_name]
        images: list[np.ndarray] = []
        iterator = tqdm(teacher_split.sample_keys, desc=f"RGB cache {split_name}", unit="image")
        for sample_key in iterator:
            key_split, stem_name = sample_key.split("/", 1)
            image_path = root / key_split / f"{stem_name}.jpg"
            image_rgb = np.asarray(Image.open(image_path).convert("RGB"))
            images.append(_resize_image(image_rgb, config.input_size))
        result[split_name] = RGBCacheSplit(
            images=np.asarray(images, dtype=np.uint8),
            targets=teacher_split.targets.astype(np.float32),
            sample_keys=list(teacher_split.sample_keys),
            widths=teacher_split.widths.astype(np.int32),
            heights=teacher_split.heights.astype(np.int32),
        )
        arrays[f"{split_name}_images"] = result[split_name].images
        arrays[f"{split_name}_targets"] = result[split_name].targets
        arrays[f"{split_name}_sample_keys"] = np.asarray(result[split_name].sample_keys, dtype=object)
        arrays[f"{split_name}_widths"] = result[split_name].widths
        arrays[f"{split_name}_heights"] = result[split_name].heights

    np.savez_compressed(cache_path, **arrays)
    return result


class RGBFloorPlaneDataset(Dataset):
    image_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    image_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __init__(self, split: RGBCacheSplit) -> None:
        self.images = split.images
        self.targets = split.targets

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image = torch.from_numpy(self.images[index].transpose(2, 0, 1).astype(np.float32) / 255.0)
        image = (image - self.image_mean) / self.image_std
        target = torch.from_numpy(self.targets[index].astype(np.float32))
        return {"image": image, "target": target}


class RGBResNetPlaneRegressor(nn.Module):
    def __init__(self, config: RGBFloorPlaneConfig) -> None:
        super().__init__()
        try:
            weights = ResNet18_Weights.DEFAULT if config.pretrained else None
            backbone = resnet18(weights=weights)
        except Exception:
            backbone = resnet18(weights=None)
        self.center_extent = float(config.center_extent)
        self.x_extent = float(config.x_extent)
        self.theta_extent = float(math.radians(config.max_theta_deg))
        features = int(backbone.fc.in_features)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(features, config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 6),
        )

    def decode(self, raw: torch.Tensor) -> torch.Tensor:
        center = 0.5 + self.center_extent * torch.tanh(raw[:, 0])
        half_width = 0.20 + self.x_extent * torch.sigmoid(raw[:, 1])
        bottom_left = center - half_width
        bottom_right = center + half_width
        theta_left = -self.theta_extent * torch.sigmoid(raw[:, 2])
        theta_right = self.theta_extent * torch.sigmoid(raw[:, 3])
        back_left = torch.sigmoid(raw[:, 4])
        back_right = torch.sigmoid(raw[:, 5])
        return torch.stack(
            [bottom_left, bottom_right, theta_left, theta_right, back_left, back_right],
            dim=1,
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.decode(self.head(self.backbone(image)))


def create_rgb_model(config: RGBFloorPlaneConfig) -> RGBResNetPlaneRegressor:
    return RGBResNetPlaneRegressor(config)


def save_rgb_training_metrics(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


_RGB_MODEL_CACHE: dict[tuple[str, str], tuple[RGBResNetPlaneRegressor | None, RGBFloorPlaneConfig | None, dict[str, Any] | None]] = {}


def load_rgb_model(
    checkpoint_path: Path | str | None = None,
) -> tuple[RGBResNetPlaneRegressor | None, RGBFloorPlaneConfig | None, dict[str, Any] | None]:
    global _RGB_MODEL_CACHE
    config = RGBFloorPlaneConfig.from_settings()
    resolved_checkpoint = str(Path(checkpoint_path or config.checkpoint_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_key = (resolved_checkpoint, str(device))
    if cache_key in _RGB_MODEL_CACHE:
        return _RGB_MODEL_CACHE[cache_key]
    checkpoint = Path(resolved_checkpoint)
    if not checkpoint.exists():
        return None, config, None
    payload = torch.load(checkpoint, map_location=device)
    model = RGBResNetPlaneRegressor(config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    if config.channels_last:
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    metadata = {
        "epoch": payload.get("epoch"),
        "best_val_loss": payload.get("best_val_loss"),
        "device": str(device),
    }
    _RGB_MODEL_CACHE[cache_key] = (model, config, metadata)
    return _RGB_MODEL_CACHE[cache_key]


@torch.inference_mode()
def predict_rgb_floor_plane_quad(
    image_rgb: np.ndarray,
    floor_mask: np.ndarray | None = None,
    checkpoint_path: Path | str | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    model, config, metadata = load_rgb_model(checkpoint_path)
    if model is None or config is None:
        return None, {"error": "checkpoint_not_found"}
    device = next(model.parameters()).device
    resized = _resize_image(image_rgb, config.input_size).astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(device)
    if config.channels_last:
        tensor = tensor.contiguous(memory_format=torch.channels_last)
    mean = RGBFloorPlaneDataset.image_mean.unsqueeze(0).to(device)
    std = RGBFloorPlaneDataset.image_std.unsqueeze(0).to(device)
    tensor = (tensor - mean) / std
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
        enabled=bool(config.use_amp),
    ):
        params = model(tensor)
    params = params.float().cpu().numpy()[0]
    params = sanitize_plane_params(params, config)
    refined_params = params.copy()
    if floor_mask is not None and np.any(floor_mask > 0):
        refined_params = _refine_params_with_floor_mask(refined_params, floor_mask, config)
    quad = plane_params_to_quad_pixels(refined_params, image_rgb.shape[1], image_rgb.shape[0], config)
    if quad is None:
        return None, {"error": "predicted_quad_invalid"}
    return quad.astype(np.float32), {
        "method": RGB_METHOD_NAME,
        "predicted_params": params.astype(float).round(6).tolist(),
        "refined_params": refined_params.astype(float).round(6).tolist(),
        "checkpoint": str(Path(checkpoint_path or config.checkpoint_path)),
        "model_metadata": metadata or {},
    }
