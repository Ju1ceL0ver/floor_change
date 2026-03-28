from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tomllib
import torch
from scipy.io import loadmat
from torch import nn
from torch.utils.data import Dataset
from tqdm import tqdm

from app.geometry import GeometryConfig
from app.pipeline import CONFIG_PATH

LEARNED_METHOD_NAME = "learned_geometry_quad"
TARGET_METHOD_NAME = "layout_plane_solver"
DEFAULT_CANDIDATE_METHODS = (
    "wall_contact_quad",
    "mask_vp_quad",
    "current_auto_quad",
    "mask_convex_quad",
)


@dataclass(slots=True)
class LearnedFloorPlaneConfig:
    enabled: bool = True
    lsun_root: str = r"C:\Users\Juice_Lover\Downloads\LSUN2016_surface_relabel\surface_relabel"
    cache_path: str = "outputs/floor_plane_learning/lsun_geometry_cache.npz"
    checkpoint_path: str = "outputs/floor_plane_learning/best_learned_geometry.pt"
    metrics_path: str = "outputs/floor_plane_learning/train_metrics.json"
    train_splits: tuple[str, ...] = ("train",)
    val_splits: tuple[str, ...] = ("val",)
    input_size: int = 160
    profile_bins: int = 64
    batch_size: int = 64
    epochs: int = 18
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    hidden_dim: int = 256
    dropout: float = 0.1
    patience: int = 5
    seed: int = 13
    num_workers: int = 0
    x_extent: float = 4.5
    center_extent: float = 2.0
    max_theta_deg: float = 87.0
    candidate_methods: tuple[str, ...] = field(default_factory=lambda: DEFAULT_CANDIDATE_METHODS)
    force_rebuild_cache: bool = False

    @classmethod
    def from_settings(cls, path: Path = CONFIG_PATH) -> "LearnedFloorPlaneConfig":
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
        benchmark = raw.get("benchmark", {})
        section = raw.get("learned_floor_plane", {})
        defaults = cls()
        return cls(
            enabled=section.get("enabled", defaults.enabled),
            lsun_root=section.get("lsun_root", benchmark.get("lsun_root", defaults.lsun_root)),
            cache_path=section.get("cache_path", defaults.cache_path),
            checkpoint_path=section.get("checkpoint_path", defaults.checkpoint_path),
            metrics_path=section.get("metrics_path", defaults.metrics_path),
            train_splits=tuple(section.get("train_splits", list(defaults.train_splits))),
            val_splits=tuple(section.get("val_splits", list(defaults.val_splits))),
            input_size=int(section.get("input_size", defaults.input_size)),
            profile_bins=int(section.get("profile_bins", defaults.profile_bins)),
            batch_size=int(section.get("batch_size", defaults.batch_size)),
            epochs=int(section.get("epochs", defaults.epochs)),
            learning_rate=float(section.get("learning_rate", defaults.learning_rate)),
            weight_decay=float(section.get("weight_decay", defaults.weight_decay)),
            hidden_dim=int(section.get("hidden_dim", defaults.hidden_dim)),
            dropout=float(section.get("dropout", defaults.dropout)),
            patience=int(section.get("patience", defaults.patience)),
            seed=int(section.get("seed", defaults.seed)),
            num_workers=int(section.get("num_workers", defaults.num_workers)),
            x_extent=float(section.get("x_extent", defaults.x_extent)),
            center_extent=float(section.get("center_extent", defaults.center_extent)),
            max_theta_deg=float(section.get("max_theta_deg", defaults.max_theta_deg)),
            candidate_methods=tuple(section.get("candidate_methods", list(defaults.candidate_methods))),
            force_rebuild_cache=bool(section.get("force_rebuild_cache", defaults.force_rebuild_cache)),
        )


@dataclass(slots=True)
class CacheSplit:
    masks: np.ndarray
    profiles: np.ndarray
    candidates: np.ndarray
    targets: np.ndarray
    widths: np.ndarray
    heights: np.ndarray
    sample_keys: list[str]


def set_learning_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_plane_params() -> np.ndarray:
    return np.asarray([-0.35, 1.35, -0.80, 0.80, 0.68, 0.68], dtype=np.float32)


def _line_intersection(line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray | None:
    point = np.cross(line_a.astype(np.float64), line_b.astype(np.float64))
    if abs(float(point[2])) < 1e-8:
        return None
    return (point[:2] / point[2]).astype(np.float32)


def sanitize_plane_params(params: np.ndarray, config: LearnedFloorPlaneConfig) -> np.ndarray:
    result = np.asarray(params, dtype=np.float32).copy()
    result[0] = float(np.clip(result[0], -config.x_extent, 0.95))
    result[1] = float(np.clip(result[1], 0.05, config.x_extent))
    if result[1] < result[0] + 0.08:
        midpoint = 0.5 * (result[0] + result[1])
        result[0] = midpoint - 0.04
        result[1] = midpoint + 0.04
    theta_limit = math.radians(config.max_theta_deg)
    result[2] = float(np.clip(result[2], -theta_limit, -1e-4))
    result[3] = float(np.clip(result[3], 1e-4, theta_limit))
    result[4] = float(np.clip(result[4], 0.05, 0.98))
    result[5] = float(np.clip(result[5], 0.05, 0.98))
    return result


def plane_params_to_quad_norm(
    params: np.ndarray,
    config: LearnedFloorPlaneConfig | None = None,
) -> np.ndarray | None:
    config = config or LearnedFloorPlaneConfig()
    physical = sanitize_plane_params(params, config)
    left_slope = math.tan(float(physical[2]))
    right_slope = math.tan(float(physical[3]))
    back_slope = float(physical[5] - physical[4])
    left_line = np.asarray([1.0, -left_slope, -(float(physical[0]) - left_slope)], dtype=np.float32)
    right_line = np.asarray([1.0, -right_slope, -(float(physical[1]) - right_slope)], dtype=np.float32)
    back_line = np.asarray([back_slope, -1.0, float(physical[4])], dtype=np.float32)
    top_left = _line_intersection(left_line, back_line)
    top_right = _line_intersection(right_line, back_line)
    if top_left is None or top_right is None:
        return None
    bottom_left = np.asarray([physical[0], 1.0], dtype=np.float32)
    bottom_right = np.asarray([physical[1], 1.0], dtype=np.float32)
    quad = np.asarray([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)
    if not np.isfinite(quad).all():
        return None
    return quad


def plane_params_to_quad_pixels(
    params: np.ndarray,
    width: int,
    height: int,
    config: LearnedFloorPlaneConfig | None = None,
) -> np.ndarray | None:
    quad_norm = plane_params_to_quad_norm(params, config)
    if quad_norm is None:
        return None
    scale = np.asarray([max(width - 1, 1), max(height - 1, 1)], dtype=np.float32)
    return quad_norm * scale


def quad_to_plane_params(
    quad: np.ndarray,
    width: int,
    height: int,
    config: LearnedFloorPlaneConfig | None = None,
) -> np.ndarray | None:
    config = config or LearnedFloorPlaneConfig()
    quad_array = np.asarray(quad, dtype=np.float32)
    if quad_array.shape != (4, 2):
        return None
    width_scale = float(max(width - 1, 1))
    height_scale = float(max(height - 1, 1))
    quad_norm = quad_array / np.asarray([width_scale, height_scale], dtype=np.float32)

    def _x_at_bottom(point_a: np.ndarray, point_b: np.ndarray) -> float:
        dy = float(point_b[1] - point_a[1])
        if abs(dy) < 1e-8:
            return float(point_a[0])
        t_value = (1.0 - float(point_a[1])) / dy
        return float(point_a[0] + t_value * float(point_b[0] - point_a[0]))

    bottom_left_x = _x_at_bottom(quad_norm[0], quad_norm[3])
    bottom_right_x = _x_at_bottom(quad_norm[1], quad_norm[2])
    left_dy = float(quad_norm[0, 1] - quad_norm[3, 1])
    right_dy = float(quad_norm[1, 1] - quad_norm[2, 1])
    if abs(left_dy) < 1e-8 or abs(right_dy) < 1e-8:
        return None
    theta_left = math.atan(float((quad_norm[0, 0] - quad_norm[3, 0]) / left_dy))
    theta_right = math.atan(float((quad_norm[1, 0] - quad_norm[2, 0]) / right_dy))
    dx_top = float(quad_norm[1, 0] - quad_norm[0, 0])
    if abs(dx_top) < 1e-8:
        back_left = float(quad_norm[0, 1])
        back_right = float(quad_norm[1, 1])
    else:
        back_slope = float((quad_norm[1, 1] - quad_norm[0, 1]) / dx_top)
        back_intercept = float(quad_norm[0, 1] - back_slope * quad_norm[0, 0])
        back_left = back_intercept
        back_right = back_slope + back_intercept
    params = np.asarray(
        [bottom_left_x, bottom_right_x, theta_left, theta_right, back_left, back_right],
        dtype=np.float32,
    )
    if not np.isfinite(params).all():
        return None
    return sanitize_plane_params(params, config)


def _resized_mask_stack(floor_mask: np.ndarray, wall_mask: np.ndarray, size: int) -> np.ndarray:
    floor_resized = cv2.resize((floor_mask > 0).astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST)
    wall_resized = cv2.resize((wall_mask > 0).astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST)
    return np.stack([floor_resized, wall_resized], axis=0).astype(np.uint8)


def _sample_mask_profile(mask: np.ndarray, axis: int, reducer: str, bins: int, default_value: float) -> np.ndarray:
    height, width = mask.shape
    length = width if axis == 1 else height
    edges = np.linspace(0, length, bins + 1, dtype=np.int32)
    values = np.full((bins,), default_value, dtype=np.float32)
    for index in range(bins):
        start = int(edges[index])
        end = int(edges[index + 1])
        if end <= start:
            end = min(length, start + 1)
        if axis == 1:
            chunk = mask[:, start:end]
            coords = np.argwhere(chunk > 0)
            if coords.size == 0:
                continue
            values[index] = float(coords[:, 0].min() if reducer == "min" else coords[:, 0].max()) / max(height - 1, 1)
        else:
            chunk = mask[start:end, :]
            coords = np.argwhere(chunk > 0)
            if coords.size == 0:
                continue
            values[index] = float(coords[:, 1].min() if reducer == "min" else coords[:, 1].max()) / max(width - 1, 1)
    return values


def _span_width_profile(mask: np.ndarray, bins: int) -> np.ndarray:
    height, width = mask.shape
    edges = np.linspace(0, height, bins + 1, dtype=np.int32)
    values = np.zeros((bins,), dtype=np.float32)
    for index in range(bins):
        start = int(edges[index])
        end = int(edges[index + 1])
        if end <= start:
            end = min(height, start + 1)
        chunk = mask[start:end, :]
        xs = np.where(chunk.any(axis=0))[0]
        if xs.size:
            values[index] = float(xs.max() - xs.min() + 1) / max(width, 1)
    return values


def _contact_profile(floor_mask: np.ndarray, wall_mask: np.ndarray, bins: int) -> np.ndarray:
    dilated_wall = cv2.dilate((wall_mask > 0).astype(np.uint8) * 255, np.ones((9, 9), dtype=np.uint8), iterations=1)
    contact = ((floor_mask > 0) & (dilated_wall > 0)).astype(np.uint8) * 255
    return _sample_mask_profile(contact, axis=1, reducer="min", bins=bins, default_value=1.0)


def build_profile_vector(floor_mask: np.ndarray, wall_mask: np.ndarray, bins: int) -> np.ndarray:
    floor_u8 = (floor_mask > 0).astype(np.uint8) * 255
    wall_u8 = (wall_mask > 0).astype(np.uint8) * 255
    top = _sample_mask_profile(floor_u8, axis=1, reducer="min", bins=bins, default_value=1.0)
    bottom = _sample_mask_profile(floor_u8, axis=1, reducer="max", bins=bins, default_value=1.0)
    left = _sample_mask_profile(floor_u8, axis=0, reducer="min", bins=bins, default_value=0.0)
    right = _sample_mask_profile(floor_u8, axis=0, reducer="max", bins=bins, default_value=1.0)
    width_profile = _span_width_profile(floor_u8, bins=bins)
    contact = _contact_profile(floor_u8, wall_u8, bins=bins)
    area_features = np.asarray(
        [
            float((floor_u8 > 0).mean()),
            float((wall_u8 > 0).mean()),
            float(((floor_u8 > 0) & (wall_u8 > 0)).mean()),
        ],
        dtype=np.float32,
    )
    return np.concatenate([top, bottom, left, right, width_profile, contact, area_features], axis=0).astype(np.float32)


def _candidate_feature_vector(
    floor_mask: np.ndarray,
    wall_mask: np.ndarray,
    geometry_config: GeometryConfig,
    config: LearnedFloorPlaneConfig,
) -> np.ndarray:
    records = _collect_candidate_records(floor_mask, wall_mask, geometry_config, config)
    feature_values: list[float] = []
    for record in records:
        feature_values.extend(float(value) for value in record["params"])
        feature_values.append(float(record["valid"]))
    return np.asarray(feature_values, dtype=np.float32)


def _collect_candidate_records(
    floor_mask: np.ndarray,
    wall_mask: np.ndarray,
    geometry_config: GeometryConfig,
    config: LearnedFloorPlaneConfig,
) -> list[dict[str, Any]]:
    from app.floor_plane_methods import run_floor_plane_method
    from app.floor_plane_methods import mask_metrics, polygon_to_mask

    floor_binary = (floor_mask > 0).astype(np.uint8)
    height, width = floor_mask.shape
    default_params = default_plane_params()
    records: list[dict[str, Any]] = []
    for method_name in config.candidate_methods:
        output = run_floor_plane_method(
            name=method_name,
            floor_mask=floor_mask,
            wall_mask=wall_mask,
            geometry_config=geometry_config,
        )
        if output.status == "ok" and output.construction_quad is not None:
            params = quad_to_plane_params(output.construction_quad, width, height, config)
            if params is None:
                params = default_params
                valid = 0.0
                iou = 0.0
            else:
                valid = 1.0
                if output.frame_clipped_polygon is not None:
                    pred_mask = polygon_to_mask(output.frame_clipped_polygon, width, height)
                    iou = float(mask_metrics(pred_mask, floor_binary)["iou"])
                else:
                    iou = 0.0
        else:
            params = default_params
            valid = 0.0
            iou = 0.0
        records.append(
            {
                "method": method_name,
                "params": np.asarray(params, dtype=np.float32),
                "valid": valid,
                "iou": iou,
            }
        )
    return records


def _params_floor_iou(
    params: np.ndarray,
    floor_mask: np.ndarray,
    config: LearnedFloorPlaneConfig,
) -> float:
    from app.floor_plane_methods import _build_output_from_quad, mask_metrics, polygon_to_mask

    quad = plane_params_to_quad_pixels(params, floor_mask.shape[1], floor_mask.shape[0], config)
    if quad is None:
        return -1.0
    output = _build_output_from_quad(
        quad=quad,
        width=floor_mask.shape[1],
        height=floor_mask.shape[0],
        metadata={},
    )
    if output.status != "ok" or output.frame_clipped_polygon is None:
        return -1.0
    pred_mask = polygon_to_mask(output.frame_clipped_polygon, floor_mask.shape[1], floor_mask.shape[0])
    return float(mask_metrics(pred_mask, (floor_mask > 0).astype(np.uint8))["iou"])


def _refine_params_with_floor_mask(
    params: np.ndarray,
    floor_mask: np.ndarray,
    config: LearnedFloorPlaneConfig,
) -> np.ndarray:
    best = sanitize_plane_params(params, config)
    best_score = _params_floor_iou(best, floor_mask, config)
    if best_score < 0.0:
        return best

    search_schedule = (
        (0, 0.28),
        (1, 0.28),
        (4, 0.050),
        (5, 0.050),
        (0, 0.14),
        (1, 0.14),
        (4, 0.025),
        (5, 0.025),
        (0, 0.07),
        (1, 0.07),
        (4, 0.0125),
        (5, 0.0125),
    )
    for param_index, step in search_schedule:
        improved = True
        while improved:
            improved = False
            for delta in (-step, step):
                candidate = best.copy()
                candidate[param_index] += float(delta)
                candidate = sanitize_plane_params(candidate, config)
                score = _params_floor_iou(candidate, floor_mask, config)
                if score > best_score + 1e-5:
                    best = candidate
                    best_score = score
                    improved = True
    return best


def _iter_lsun_stems(root: Path, splits: tuple[str, ...]) -> list[tuple[str, Path]]:
    tasks: list[tuple[str, Path]] = []
    for split_name in splits:
        split_dir = root / split_name
        for mat_path in sorted(split_dir.glob("*.mat")):
            tasks.append((split_name, mat_path.with_suffix("")))
    return tasks


def _build_cache_split(
    split_tasks: list[tuple[str, Path]],
    geometry_config: GeometryConfig,
    config: LearnedFloorPlaneConfig,
) -> CacheSplit:
    from app.floor_plane_methods import run_floor_plane_method

    masks: list[np.ndarray] = []
    profiles: list[np.ndarray] = []
    candidates: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    widths: list[int] = []
    heights: list[int] = []
    sample_keys: list[str] = []

    iterator = tqdm(split_tasks, desc="Cache build", unit="scene")
    for split_name, stem in iterator:
        layout = loadmat(stem.with_suffix(".mat"))["layout"].astype(np.uint8)
        floor_mask = (layout == 4).astype(np.uint8) * 255
        wall_mask = np.isin(layout, [1, 2, 3]).astype(np.uint8) * 255
        target_output = run_floor_plane_method(
            name=TARGET_METHOD_NAME,
            floor_mask=floor_mask,
            wall_mask=wall_mask,
            layout_labels=layout,
            geometry_config=geometry_config,
        )
        if target_output.status != "ok" or target_output.construction_quad is None:
            continue

        params = quad_to_plane_params(target_output.construction_quad, layout.shape[1], layout.shape[0], config)
        if params is None:
            continue

        masks.append(_resized_mask_stack(floor_mask, wall_mask, config.input_size))
        profiles.append(build_profile_vector(floor_mask, wall_mask, config.profile_bins))
        candidates.append(_candidate_feature_vector(floor_mask, wall_mask, geometry_config, config))
        targets.append(params)
        widths.append(int(layout.shape[1]))
        heights.append(int(layout.shape[0]))
        sample_keys.append(f"{split_name}/{stem.name}")

    if not masks:
        raise RuntimeError("No training samples were cached for learned floor-plane model.")

    return CacheSplit(
        masks=np.asarray(masks, dtype=np.uint8),
        profiles=np.asarray(profiles, dtype=np.float32),
        candidates=np.asarray(candidates, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        widths=np.asarray(widths, dtype=np.int32),
        heights=np.asarray(heights, dtype=np.int32),
        sample_keys=sample_keys,
    )


def build_or_load_cache(
    config: LearnedFloorPlaneConfig,
    geometry_config: GeometryConfig | None = None,
) -> dict[str, CacheSplit]:
    geometry_config = geometry_config or GeometryConfig()
    cache_path = Path(config.cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and not config.force_rebuild_cache:
        cached = np.load(cache_path, allow_pickle=True)
        splits: dict[str, CacheSplit] = {}
        for split_name in ("train", "val"):
            split_key = f"{split_name}_masks"
            if split_key not in cached:
                continue
            sample_keys = [str(value) for value in cached[f"{split_name}_sample_keys"].tolist()]
            splits[split_name] = CacheSplit(
                masks=cached[f"{split_name}_masks"],
                profiles=cached[f"{split_name}_profiles"],
                candidates=cached[f"{split_name}_candidates"],
                targets=cached[f"{split_name}_targets"],
                widths=cached[f"{split_name}_widths"],
                heights=cached[f"{split_name}_heights"],
                sample_keys=sample_keys,
            )
        if splits:
            return splits

    root = Path(config.lsun_root)
    train_tasks = _iter_lsun_stems(root, config.train_splits)
    val_tasks = _iter_lsun_stems(root, config.val_splits)
    splits = {
        "train": _build_cache_split(train_tasks, geometry_config, config),
        "val": _build_cache_split(val_tasks, geometry_config, config),
    }

    arrays: dict[str, Any] = {"config_json": json.dumps(asdict(config), ensure_ascii=False)}
    for split_name, split in splits.items():
        arrays[f"{split_name}_masks"] = split.masks
        arrays[f"{split_name}_profiles"] = split.profiles
        arrays[f"{split_name}_candidates"] = split.candidates
        arrays[f"{split_name}_targets"] = split.targets
        arrays[f"{split_name}_widths"] = split.widths
        arrays[f"{split_name}_heights"] = split.heights
        arrays[f"{split_name}_sample_keys"] = np.asarray(split.sample_keys, dtype=object)
    np.savez_compressed(cache_path, **arrays)
    return splits


class FloorPlaneTrainDataset(Dataset):
    def __init__(self, split: CacheSplit) -> None:
        self.masks = split.masks
        self.profiles = split.profiles
        self.candidates = split.candidates
        self.targets = split.targets

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        masks = torch.from_numpy(self.masks[index].astype(np.float32) / 255.0)
        profiles = torch.from_numpy(self.profiles[index].astype(np.float32))
        candidates = torch.from_numpy(self.candidates[index].astype(np.float32))
        targets = torch.from_numpy(self.targets[index].astype(np.float32))
        return {
            "masks": masks,
            "profiles": profiles,
            "candidates": candidates,
            "targets": targets,
        }


class LearnedFloorPlaneNet(nn.Module):
    def __init__(self, profile_dim: int, candidate_dim: int, config: LearnedFloorPlaneConfig) -> None:
        super().__init__()
        self.center_extent = float(config.center_extent)
        self.x_extent = float(config.x_extent)
        self.theta_extent = float(math.radians(config.max_theta_deg))

        self.mask_encoder = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.feature_encoder = nn.Sequential(
            nn.Linear(profile_dim + candidate_dim, config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + config.hidden_dim, config.hidden_dim),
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

    def forward(self, masks: torch.Tensor, profiles: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        encoded_mask = self.mask_encoder(masks).flatten(1)
        encoded_features = self.feature_encoder(torch.cat([profiles, candidates], dim=1))
        raw = self.head(torch.cat([encoded_mask, encoded_features], dim=1))
        return self.decode(raw)


def params_to_quad_tensor(params: torch.Tensor) -> torch.Tensor:
    bottom_left = params[:, 0]
    bottom_right = params[:, 1]
    left_slope = torch.tan(params[:, 2])
    right_slope = torch.tan(params[:, 3])
    back_slope = params[:, 5] - params[:, 4]
    back_intercept = params[:, 4]

    batch_size = params.shape[0]
    top_points: list[torch.Tensor] = []
    for side_x, side_slope in ((bottom_left, left_slope), (bottom_right, right_slope)):
        matrix = torch.stack(
            [
                torch.stack([torch.ones_like(side_x), -side_slope], dim=1),
                torch.stack([-back_slope, torch.ones_like(side_x)], dim=1),
            ],
            dim=1,
        )
        rhs = torch.stack([side_x - side_slope, back_intercept], dim=1)
        solution = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
        top_points.append(solution)

    top_left, top_right = top_points
    bottom_right_point = torch.stack([bottom_right, torch.ones_like(bottom_right)], dim=1)
    bottom_left_point = torch.stack([bottom_left, torch.ones_like(bottom_left)], dim=1)
    return torch.stack([top_left, top_right, bottom_right_point, bottom_left_point], dim=1).reshape(batch_size, 4, 2)


def weighted_plane_loss(predicted: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    param_weights = predicted.new_tensor([0.8, 0.8, 1.5, 1.5, 1.2, 1.2])
    param_error = torch.nn.functional.smooth_l1_loss(predicted, target, reduction="none")
    param_loss = (param_error * param_weights).mean()

    predicted_quad = params_to_quad_tensor(predicted)
    target_quad = params_to_quad_tensor(target)
    corner_weights = predicted.new_tensor(
        [[1.6, 1.6], [1.6, 1.6], [0.9, 0.9], [0.9, 0.9]],
    ).view(1, 4, 2)
    quad_error = torch.nn.functional.smooth_l1_loss(predicted_quad, target_quad, reduction="none")
    quad_loss = (quad_error * corner_weights).mean()

    total = param_loss + 2.2 * quad_loss
    return total, {
        "loss": float(total.detach().cpu()),
        "param_loss": float(param_loss.detach().cpu()),
        "quad_loss": float(quad_loss.detach().cpu()),
    }


def create_model_from_cache(split: CacheSplit, config: LearnedFloorPlaneConfig) -> LearnedFloorPlaneNet:
    return LearnedFloorPlaneNet(
        profile_dim=int(split.profiles.shape[1]),
        candidate_dim=int(split.candidates.shape[1]),
        config=config,
    )


def save_training_metrics(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def load_learned_model(
    checkpoint_path: Path | str | None = None,
) -> tuple[LearnedFloorPlaneNet | None, LearnedFloorPlaneConfig | None, dict[str, Any] | None]:
    config = LearnedFloorPlaneConfig.from_settings()
    checkpoint = Path(checkpoint_path or config.checkpoint_path)
    if not checkpoint.exists():
        return None, config, None
    payload = torch.load(checkpoint, map_location="cpu")
    profile_dim = int(payload["profile_dim"])
    candidate_dim = int(payload["candidate_dim"])
    model = LearnedFloorPlaneNet(profile_dim=profile_dim, candidate_dim=candidate_dim, config=config)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    metadata = {
        "epoch": payload.get("epoch"),
        "best_val_loss": payload.get("best_val_loss"),
    }
    return model, config, metadata


@torch.inference_mode()
def predict_floor_plane_quad(
    floor_mask: np.ndarray,
    wall_mask: np.ndarray,
    geometry_config: GeometryConfig | None = None,
    checkpoint_path: Path | str | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    geometry_config = geometry_config or GeometryConfig()
    model, config, metadata = load_learned_model(checkpoint_path)
    if model is None or config is None:
        return None, {"error": "checkpoint_not_found"}

    mask_stack = _resized_mask_stack(floor_mask, wall_mask, config.input_size)
    profile = build_profile_vector(floor_mask, wall_mask, config.profile_bins)
    candidate_records = _collect_candidate_records(floor_mask, wall_mask, geometry_config, config)
    candidate_features: list[float] = []
    for record in candidate_records:
        candidate_features.extend(float(value) for value in record["params"])
        candidate_features.append(float(record["valid"]))
    candidates = np.asarray(candidate_features, dtype=np.float32)

    masks_tensor = torch.from_numpy(mask_stack.astype(np.float32) / 255.0).unsqueeze(0)
    profile_tensor = torch.from_numpy(profile.astype(np.float32)).unsqueeze(0)
    candidates_tensor = torch.from_numpy(candidates.astype(np.float32)).unsqueeze(0)
    predicted_params = model(masks_tensor, profile_tensor, candidates_tensor).cpu().numpy()[0]
    best_candidate = None
    valid_candidates = [record for record in candidate_records if record["valid"] > 0.5]
    if valid_candidates:
        best_candidate = max(valid_candidates, key=lambda record: record["iou"])
        predicted_params[:2] = best_candidate["params"][:2]
    refined_params = _refine_params_with_floor_mask(predicted_params, floor_mask, config)
    quad = plane_params_to_quad_pixels(refined_params, floor_mask.shape[1], floor_mask.shape[0], config)
    if quad is None:
        return None, {"error": "predicted_quad_invalid"}
    return quad.astype(np.float32), {
        "method": LEARNED_METHOD_NAME,
        "predicted_params": predicted_params.astype(float).round(6).tolist(),
        "refined_params": refined_params.astype(float).round(6).tolist(),
        "candidate_methods": list(config.candidate_methods),
        "best_candidate": best_candidate["method"] if best_candidate is not None else None,
        "checkpoint": str(Path(checkpoint_path or config.checkpoint_path)),
        "model_metadata": metadata or {},
    }
