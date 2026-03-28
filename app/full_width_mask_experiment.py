from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from app.geometry import FloorPlaneEstimator, PlaneEstimate
from app.pipeline import PipelineConfig
from app.rendering import render_floor_texture
from app.segmentation import RoomLayoutSegmenter

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EXPERIMENT_DIRNAME = "full_width_mask_experiment"
SHIFT_STRENGTH = 0.9
MAX_HORIZONTAL_SHIFT_RATIO = 0.28


def _collect_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def _build_pairs(room_paths: list[Path], floor_paths: list[Path], pair_mode: str) -> list[tuple[Path, Path]]:
    normalized_mode = pair_mode.strip().lower()
    if normalized_mode == "zip":
        return list(zip(room_paths, floor_paths, strict=False))
    if normalized_mode == "cartesian":
        return list(product(room_paths, floor_paths))
    raise RuntimeError(f"Unsupported batch pair_mode={pair_mode!r}. Use cartesian or zip.")


def _line_from_points(point_a: np.ndarray, point_b: np.ndarray) -> tuple[float, float]:
    x1, y1 = float(point_a[0]), float(point_a[1])
    x2, y2 = float(point_b[0]), float(point_b[1])
    if abs(x2 - x1) < 1e-6:
        return 0.0, (y1 + y2) * 0.5
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return slope, intercept


def _clip_y(y_coord: float, height: int) -> float:
    return float(np.clip(y_coord, 0.0, height - 1.0))


def _build_full_width_plane(auto_plane: PlaneEstimate) -> PlaneEstimate:
    quad = auto_plane.quad.astype(np.float32)
    height, width = auto_plane.visible_floor_mask.shape

    bottom_slope, bottom_intercept = _line_from_points(quad[3], quad[2])

    bottom_left_x = 0.0
    bottom_right_x = float(width - 1)
    bottom_left = np.asarray(
        [bottom_left_x, _clip_y(bottom_slope * bottom_left_x + bottom_intercept, height)],
        dtype=np.float32,
    )
    bottom_right = np.asarray(
        [bottom_right_x, _clip_y(bottom_slope * bottom_right_x + bottom_intercept, height)],
        dtype=np.float32,
    )

    top_center = (quad[0] + quad[1]) * 0.5
    bottom_center = (quad[3] + quad[2]) * 0.5
    depth_vector = bottom_center - top_center
    horizontal_shift = float(
        np.clip(
            depth_vector[0] * SHIFT_STRENGTH,
            -width * MAX_HORIZONTAL_SHIFT_RATIO,
            width * MAX_HORIZONTAL_SHIFT_RATIO,
        )
    )
    vertical_shift = float(max(1.0, depth_vector[1]))

    top_left = np.asarray(
        [bottom_left[0] - horizontal_shift, _clip_y(bottom_left[1] - vertical_shift, height)],
        dtype=np.float32,
    )
    top_right = np.asarray(
        [bottom_right[0] - horizontal_shift, _clip_y(bottom_right[1] - vertical_shift, height)],
        dtype=np.float32,
    )
    full_width_quad = np.asarray([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)

    full_plane_mask = np.zeros_like(auto_plane.plane_mask)
    mask_polygon = full_width_quad.copy()
    mask_polygon[:, 0] = np.clip(mask_polygon[:, 0], 0.0, width - 1.0)
    mask_polygon[:, 1] = np.clip(mask_polygon[:, 1], 0.0, height - 1.0)
    cv2.fillConvexPoly(full_plane_mask, np.round(mask_polygon).astype(np.int32), 255)

    metadata = dict(auto_plane.metadata)
    metadata["mode"] = "full_width_affine_tilt_experiment"
    metadata["base_quad"] = auto_plane.quad.astype(float).round(2).tolist()
    metadata["horizontal_shift"] = horizontal_shift
    metadata["vertical_shift"] = vertical_shift
    return replace(auto_plane, plane_mask=full_plane_mask, quad=full_width_quad, metadata=metadata)


def main() -> None:
    config = PipelineConfig.from_file()
    root_dir = Path(config.config_path).resolve().parent.parent
    rooms_dir = (root_dir / config.batch.rooms_dir).resolve()
    floors_dir = (root_dir / config.batch.floors_dir).resolve()
    output_dir = (root_dir / config.batch.output_dir / EXPERIMENT_DIRNAME).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    room_paths = _collect_images(rooms_dir)
    floor_paths = _collect_images(floors_dir)
    if not room_paths:
        raise RuntimeError(f"No room images found in {rooms_dir}")
    if not floor_paths:
        raise RuntimeError(f"No floor textures found in {floors_dir}")

    segmenter = RoomLayoutSegmenter(config.segmentation)
    segmenter.load()
    estimator = FloorPlaneEstimator(config.geometry)

    pairs = _build_pairs(room_paths, floor_paths, config.batch.pair_mode)
    for room_path, floor_path in tqdm(pairs, desc="Full-width floor experiment", unit="pair"):
        with Image.open(room_path) as room_image:
            room_rgb = room_image.convert("RGB")
        with Image.open(floor_path) as floor_image:
            floor_rgb = floor_image.convert("RGB")

        layout = segmenter.segment(room_rgb)
        auto_plane = estimator.estimate(
            visible_floor_mask=layout.floor_mask,
            wall_mask=layout.wall_mask,
        )
        full_width_plane = _build_full_width_plane(auto_plane)
        artifacts = render_floor_texture(
            room_rgb=np.array(room_rgb),
            texture_rgb=np.array(floor_rgb),
            plane_estimate=full_width_plane,
            config=config.rendering,
        )

        base_name = f"{room_path.stem}__{floor_path.stem}"
        artifacts.image.save(output_dir / f"{base_name}.png")
        artifacts.debug_image.save(output_dir / f"{base_name}__debug.png")
        artifacts.visible_floor_mask.save(output_dir / f"{base_name}__visible_mask.png")
        artifacts.plane_mask.save(output_dir / f"{base_name}__plane_mask.png")


if __name__ == "__main__":
    main()
