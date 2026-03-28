from __future__ import annotations

import fnmatch
import json
import math
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
import tomllib
from PIL import Image, ImageDraw, ImageTk

from app.geometry import FloorPlaneEstimator
from app.pipeline import CONFIG_PATH, PipelineConfig
from app.rendering import _make_mirror_tiled_texture, _orient_texture
from app.segmentation import RoomLayoutSegmenter

POINT_COUNT = 4
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LEGACY_POINT_ORDER = ["top_left", "top_right", "bottom_right", "bottom_left"]


@dataclass(slots=True)
class AnnotationToolConfig:
    images_dir: str = "rooms"
    output_path: str = "annotations/floor_plane_keypoints.json"
    dataset_output_path: str = "annotations/floor_pose_dataset.json"
    window_width: int = 1600
    window_height: int = 980
    magnifier_radius: int = 28
    magnifier_scale: int = 5
    canvas_pad_ratio: float = 0.22
    canvas_pad_min_px: int = 140
    pad_scale_step: float = 0.25
    min_pad_scale: float = 0.5
    max_pad_scale: float = 4.0
    preview_alpha: float = 0.38
    preview_default_rotation_deg: float = 0.0
    preview_rotation_step_deg: float = 5.0
    preview_default_scale: float = 1.0
    preview_scale_step: float = 0.1
    preview_min_scale: float = 0.35
    preview_max_scale: float = 3.0
    preview_texture_subset: list[str] | None = None

    @classmethod
    def from_settings(cls, path: Path = CONFIG_PATH) -> "AnnotationToolConfig":
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
        section = raw.get("annotation", {})
        return cls(
            images_dir=section.get("images_dir", "rooms"),
            output_path=section.get("output_path", "annotations/floor_plane_keypoints.json"),
            dataset_output_path=section.get("dataset_output_path", "annotations/floor_pose_dataset.json"),
            window_width=section.get("window_width", 1600),
            window_height=section.get("window_height", 980),
            magnifier_radius=section.get("magnifier_radius", 28),
            magnifier_scale=section.get("magnifier_scale", 5),
            canvas_pad_ratio=section.get("canvas_pad_ratio", 0.22),
            canvas_pad_min_px=section.get("canvas_pad_min_px", 140),
            pad_scale_step=section.get("pad_scale_step", 0.25),
            min_pad_scale=section.get("min_pad_scale", 0.5),
            max_pad_scale=section.get("max_pad_scale", 4.0),
            preview_alpha=section.get("preview_alpha", 0.38),
            preview_default_rotation_deg=section.get("preview_default_rotation_deg", 0.0),
            preview_rotation_step_deg=section.get("preview_rotation_step_deg", 5.0),
            preview_default_scale=section.get("preview_default_scale", 1.0),
            preview_scale_step=section.get("preview_scale_step", 0.1),
            preview_min_scale=section.get("preview_min_scale", 0.35),
            preview_max_scale=section.get("preview_max_scale", 3.0),
            preview_texture_subset=section.get("preview_texture_subset", []),
        )


def _polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    coords = np.asarray(points, dtype=np.float64)
    x_coords = coords[:, 0]
    y_coords = coords[:, 1]
    return 0.5 * float(
        np.dot(x_coords, np.roll(y_coords, -1)) - np.dot(y_coords, np.roll(x_coords, -1))
    )


def _order_convex_polygon(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) < 3:
        return list(points)
    coords = np.asarray(points, dtype=np.float64)
    center = coords.mean(axis=0)
    angles = np.arctan2(coords[:, 1] - center[1], coords[:, 0] - center[0])
    ordered = coords[np.argsort(angles)]
    polygon = [(float(x_coord), float(y_coord)) for x_coord, y_coord in ordered]
    if _polygon_area(polygon) < 0.0:
        polygon.reverse()
    start_index = min(range(len(polygon)), key=lambda idx: (polygon[idx][1], polygon[idx][0]))
    return polygon[start_index:] + polygon[:start_index]


def _deduplicate_polygon(points: list[tuple[float, float]], eps: float = 1e-5) -> list[tuple[float, float]]:
    if not points:
        return []
    unique_points = [points[0]]
    for point in points[1:]:
        if math.dist(point, unique_points[-1]) > eps:
            unique_points.append(point)
    if len(unique_points) > 1 and math.dist(unique_points[0], unique_points[-1]) <= eps:
        unique_points.pop()
    return unique_points


def _clip_segment_to_boundary(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    boundary: str,
    value: float,
) -> tuple[float, float]:
    x1, y1 = point_a
    x2, y2 = point_b
    dx = x2 - x1
    dy = y2 - y1
    if boundary in {"left", "right"}:
        if abs(dx) < 1e-8:
            return float(value), float(y1)
        t_value = (value - x1) / dx
        return float(value), float(y1 + t_value * dy)
    if abs(dy) < 1e-8:
        return float(x1), float(value)
    t_value = (value - y1) / dy
    return float(x1 + t_value * dx), float(value)


def _inside_boundary(point: tuple[float, float], boundary: str, value: float) -> bool:
    x_coord, y_coord = point
    if boundary == "left":
        return x_coord >= value
    if boundary == "right":
        return x_coord <= value
    if boundary == "top":
        return y_coord >= value
    return y_coord <= value


def clip_polygon_to_frame(
    polygon: list[tuple[float, float]],
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    if not polygon:
        return []
    clipped = list(polygon)
    boundaries = [
        ("left", 0.0),
        ("right", float(width - 1)),
        ("top", 0.0),
        ("bottom", float(height - 1)),
    ]
    for boundary_name, boundary_value in boundaries:
        if not clipped:
            break
        output: list[tuple[float, float]] = []
        previous = clipped[-1]
        previous_inside = _inside_boundary(previous, boundary_name, boundary_value)
        for current in clipped:
            current_inside = _inside_boundary(current, boundary_name, boundary_value)
            if current_inside:
                if not previous_inside:
                    output.append(_clip_segment_to_boundary(previous, current, boundary_name, boundary_value))
                output.append(current)
            elif previous_inside:
                output.append(_clip_segment_to_boundary(previous, current, boundary_name, boundary_value))
            previous = current
            previous_inside = current_inside
        clipped = _deduplicate_polygon(output)
    return _deduplicate_polygon(clipped)


def _rotate_texture(texture_rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-6:
        return texture_rgb.copy()

    height, width = texture_rgb.shape[:2]
    center = (width * 0.5, height * 0.5)
    rotation = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_term = abs(rotation[0, 0])
    sin_term = abs(rotation[0, 1])
    bound_width = max(1, int(round(height * sin_term + width * cos_term)))
    bound_height = max(1, int(round(height * cos_term + width * sin_term)))
    rotation[0, 2] += bound_width * 0.5 - center[0]
    rotation[1, 2] += bound_height * 0.5 - center[1]

    return cv2.warpAffine(
        texture_rgb,
        rotation,
        (bound_width, bound_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


class AnnotationStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict:
        if not self.path.exists():
            return {
                "version": 3,
                "point_count": POINT_COUNT,
                "point_ordering": "free_click_order",
                "coordinate_space": "image_pixels_with_outside_frame_allowed",
                "protocol": (
                    "Annotate four construction vertices in free order. "
                    "Vertices may be outside the frame. "
                    "A frame-clipped polygon is derived automatically."
                ),
                "images": {},
            }
        with self.path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("images", {})
        data.setdefault("point_count", POINT_COUNT)
        data.setdefault("point_ordering", "free_click_order")
        data.setdefault("coordinate_space", "image_pixels_with_outside_frame_allowed")
        return data

    def get(self, relative_image_path: str) -> dict | None:
        return self.data["images"].get(relative_image_path)

    def upsert(self, relative_image_path: str, record: dict) -> None:
        self.data["images"][relative_image_path] = record

    def save(self) -> None:
        with self.path.open("w", encoding="utf-8") as fh:
            json.dump(self.data, fh, ensure_ascii=False, indent=2)

    def status_counts(self) -> tuple[int, int, int]:
        total = len(self.data["images"])
        annotated = 0
        skipped = 0
        for record in self.data["images"].values():
            status = record.get("status")
            if status == "annotated":
                annotated += 1
            elif status == "skipped":
                skipped += 1
        return total, annotated, skipped


class PairDatasetStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict:
        if not self.path.exists():
            return {
                "version": 1,
                "task": "room_floor_pose_dataset",
                "target": (
                    "Predict four construction floor-plane points plus preview rotation "
                    "and board scale for a room-floor pair."
                ),
                "samples": {},
            }
        with self.path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("samples", {})
        return data

    @staticmethod
    def make_key(room_image_path: str, floor_texture_path: str) -> str:
        return f"{room_image_path}::{floor_texture_path}"

    def get(self, room_image_path: str, floor_texture_path: str) -> dict | None:
        key = self.make_key(room_image_path, floor_texture_path)
        return self.data["samples"].get(key)

    def upsert(self, room_image_path: str, floor_texture_path: str, record: dict) -> None:
        key = self.make_key(room_image_path, floor_texture_path)
        self.data["samples"][key] = record

    def save(self) -> None:
        with self.path.open("w", encoding="utf-8") as fh:
            json.dump(self.data, fh, ensure_ascii=False, indent=2)

    def status_counts(self) -> tuple[int, int, int]:
        total = len(self.data["samples"])
        annotated = 0
        skipped = 0
        for record in self.data["samples"].values():
            status = record.get("status")
            if status == "annotated":
                annotated += 1
            elif status == "skipped":
                skipped += 1
        return total, annotated, skipped

    def count_for_room(self, room_image_path: str) -> int:
        count = 0
        prefix = f"{room_image_path}::"
        for key in self.data["samples"]:
            if key.startswith(prefix):
                count += 1
        return count


class PlaneAutoInitializer:
    def __init__(self, pipeline_config: PipelineConfig) -> None:
        self.segmenter = RoomLayoutSegmenter(pipeline_config.segmentation)
        self.estimator = FloorPlaneEstimator(pipeline_config.geometry)
        self._loaded = False

    def predict_points(self, image: Image.Image) -> list[tuple[float, float]]:
        if not self._loaded:
            self.segmenter.load()
            self._loaded = True
        layout = self.segmenter.segment(image)
        plane = self.estimator.estimate(
            visible_floor_mask=layout.floor_mask,
            wall_mask=layout.wall_mask,
        )
        return [(float(point[0]), float(point[1])) for point in plane.quad.tolist()]


class PlaneAnnotatorApp:
    def __init__(self) -> None:
        self.pipeline_config = PipelineConfig.from_file()
        self.tool_config = AnnotationToolConfig.from_settings()
        self.root_dir = CONFIG_PATH.resolve().parent.parent
        self.images_dir = (self.root_dir / self.tool_config.images_dir).resolve()
        self.store = AnnotationStore((self.root_dir / self.tool_config.output_path).resolve())
        self.image_paths = self._collect_images(self.images_dir)
        if not self.image_paths:
            raise RuntimeError(f"No images found in {self.images_dir}")

        self.auto_initializer = PlaneAutoInitializer(self.pipeline_config)
        self.preview_texture_paths = self._collect_images(
            (self.root_dir / self.pipeline_config.batch.floors_dir).resolve()
        )
        self.preview_index = 0
        self.preview_enabled = True
        self.preview_texture_base_rgb: np.ndarray | None = None
        self.preview_texture_rgb: np.ndarray | None = None
        self.preview_rotation_deg = self.tool_config.preview_default_rotation_deg
        self.preview_board_scale = self.tool_config.preview_default_scale
        self.current_index = 0
        self.current_image_path: Path | None = None
        self.current_image: Image.Image | None = None
        self.padded_image: Image.Image | None = None
        self.photo_image: ImageTk.PhotoImage | None = None
        self.magnifier_photo: ImageTk.PhotoImage | None = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.pad_x = 0
        self.pad_y = 0
        self.pad_scale = 1.0
        self.points: list[tuple[float, float] | None] = [None] * POINT_COUNT
        self.occluded: list[bool] = [False] * POINT_COUNT
        self.selected_index = 0
        self.dragging_index: int | None = None
        self.started_from_auto = False
        self.dirty = False

        self.root = tk.Tk()
        self.root.title("Floor Plane Annotator")
        self.root.geometry(f"{self.tool_config.window_width}x{self.tool_config.window_height}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.selection_var = tk.IntVar(value=self.selected_index)
        self.status_var = tk.StringVar(value="")
        self.progress_var = tk.StringVar(value="")
        self.image_var = tk.StringVar(value="")
        self.summary_var = tk.StringVar(value="")
        self.notice_var = tk.StringVar(value="")
        self.preview_var = tk.StringVar(value="")
        self.preview_rotation_var = tk.DoubleVar(value=self.preview_rotation_deg)
        self.preview_scale_var = tk.DoubleVar(value=self.preview_board_scale)
        self.preview_rotation_text_var = tk.StringVar(value="")
        self.preview_scale_text_var = tk.StringVar(value="")
        self.point_text_vars = [tk.StringVar(value="-") for _ in range(POINT_COUNT)]
        self.occluded_vars = [tk.BooleanVar(value=False) for _ in range(POINT_COUNT)]

        self._load_preview_texture()
        self._build_ui()
        self._bind_shortcuts()
        self._load_image(0)

    def _collect_images(self, directory: Path) -> list[Path]:
        if not directory.exists():
            return []
        return sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )

    def _refresh_preview_meta(self) -> None:
        if not self.preview_texture_paths:
            self.preview_var.set("Preview: unavailable, no textures found in floors/")
            self.preview_rotation_text_var.set("-")
            self.preview_scale_text_var.set("-")
            return
        texture_name = self.preview_texture_paths[self.preview_index].name
        state = "on" if self.preview_enabled else "off"
        self.preview_rotation_text_var.set(f"{self.preview_rotation_deg:.1f} deg")
        self.preview_scale_text_var.set(f"{self.preview_board_scale:.2f}x")
        self.preview_var.set(
            "Preview: "
            f"{state}\n"
            f"Texture: {texture_name}\n"
            f"Alpha: {self.tool_config.preview_alpha:.2f}\n"
            f"Rotation: {self.preview_rotation_deg:.1f} deg\n"
            f"Board size: {self.preview_board_scale:.2f}x"
        )

    def _update_preview_texture_transform(self) -> None:
        if self.preview_texture_base_rgb is None:
            self.preview_texture_rgb = None
            return
        self.preview_texture_rgb = _rotate_texture(
            self.preview_texture_base_rgb,
            self.preview_rotation_deg,
        )

    def _load_preview_texture(self) -> None:
        if not self.preview_texture_paths:
            self.preview_enabled = False
            self.preview_texture_base_rgb = None
            self.preview_texture_rgb = None
            self._refresh_preview_meta()
            return

        texture_path = self.preview_texture_paths[self.preview_index % len(self.preview_texture_paths)]
        try:
            with Image.open(texture_path) as texture_image:
                texture_rgb = np.asarray(texture_image.convert("RGB"), dtype=np.uint8)
            self.preview_texture_base_rgb = _orient_texture(texture_rgb)
            self._update_preview_texture_transform()
            self._refresh_preview_meta()
        except Exception as exc:
            self.preview_texture_base_rgb = None
            self.preview_texture_rgb = None
            self.preview_enabled = False
            self.preview_var.set(f"Preview: failed to load {texture_path.name}")
            self.notice_var.set(f"Preview texture load failed: {exc}")

    def _toggle_preview(self) -> None:
        if not self.preview_texture_paths:
            self.notice_var.set("No preview textures found in floors/.")
            return
        if self.preview_texture_rgb is None:
            self._load_preview_texture()
            if self.preview_texture_rgb is None:
                return
        self.preview_enabled = not self.preview_enabled
        self.notice_var.set(
            "Live floor preview enabled." if self.preview_enabled else "Live floor preview disabled."
        )
        self._refresh_preview_meta()
        self._redraw()

    def _cycle_preview_texture(self) -> None:
        if not self.preview_texture_paths:
            self.notice_var.set("No preview textures found in floors/.")
            return
        self.preview_index = (self.preview_index + 1) % len(self.preview_texture_paths)
        self._load_preview_texture()
        if self.preview_texture_rgb is not None:
            self.notice_var.set(
                f"Preview texture: {self.preview_texture_paths[self.preview_index].name}"
            )
            self._redraw()

    def _set_preview_rotation(self, value: float, redraw: bool = True) -> None:
        clipped = float(np.clip(value, -180.0, 180.0))
        self.preview_rotation_deg = clipped
        self.preview_rotation_var.set(clipped)
        self._update_preview_texture_transform()
        self._refresh_preview_meta()
        if redraw:
            self._redraw()

    def _set_preview_scale(self, value: float, redraw: bool = True) -> None:
        clipped = float(
            np.clip(
                value,
                self.tool_config.preview_min_scale,
                self.tool_config.preview_max_scale,
            )
        )
        self.preview_board_scale = clipped
        self.preview_scale_var.set(clipped)
        self._refresh_preview_meta()
        if redraw:
            self._redraw()

    def _on_preview_rotation_changed(self, value: str) -> None:
        self._set_preview_rotation(float(value))

    def _on_preview_scale_changed(self, value: str) -> None:
        self._set_preview_scale(float(value))

    def _step_preview_rotation(self, delta_deg: float) -> None:
        self._set_preview_rotation(self.preview_rotation_deg + delta_deg)

    def _step_preview_scale(self, delta: float) -> None:
        self._set_preview_scale(self.preview_board_scale + delta)

    def _reset_preview_adjustments(self) -> None:
        self._set_preview_rotation(self.tool_config.preview_default_rotation_deg, redraw=False)
        self._set_preview_scale(self.tool_config.preview_default_scale, redraw=False)
        self.notice_var.set("Preview rotation and board size reset.")
        self._refresh_preview_meta()
        self._redraw()

    def _render_live_preview(self, display_image: Image.Image) -> Image.Image:
        if not self.preview_enabled or self.preview_texture_rgb is None:
            return display_image

        construction_polygon = self._get_construction_polygon()
        if len(construction_polygon) != POINT_COUNT:
            return display_image

        display_quad = np.asarray(
            [
                [(point[0] + self.pad_x) * self.scale, (point[1] + self.pad_y) * self.scale]
                for point in construction_polygon
            ],
            dtype=np.float32,
        )

        top_width = np.linalg.norm(display_quad[1] - display_quad[0])
        bottom_width = np.linalg.norm(display_quad[2] - display_quad[3])
        left_depth = np.linalg.norm(display_quad[3] - display_quad[0])
        right_depth = np.linalg.norm(display_quad[2] - display_quad[1])
        texture_width = max(64, int(round(max(top_width, bottom_width) / self.preview_board_scale)))
        texture_height = max(
            64,
            int(round(((left_depth + right_depth) * 0.5) / self.preview_board_scale)),
        )

        tiled_texture = _make_mirror_tiled_texture(
            self.preview_texture_rgb,
            (texture_width, texture_height),
        )
        source_quad = np.asarray(
            [
                [0.0, 0.0],
                [texture_width - 1.0, 0.0],
                [texture_width - 1.0, texture_height - 1.0],
                [0.0, texture_height - 1.0],
            ],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(source_quad, display_quad)

        base_rgb = np.asarray(display_image, dtype=np.uint8).copy()
        warped_texture = cv2.warpPerspective(
            tiled_texture,
            homography,
            (display_image.width, display_image.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        alpha_mask = np.zeros((display_image.height, display_image.width), dtype=np.float32)
        cv2.fillPoly(alpha_mask, [np.round(display_quad).astype(np.int32)], 1.0)
        alpha_mask = cv2.GaussianBlur(alpha_mask, (0, 0), sigmaX=1.2, sigmaY=1.2)
        alpha = np.clip(alpha_mask * self.tool_config.preview_alpha, 0.0, 1.0)[..., None]

        preview_rgb = (
            base_rgb.astype(np.float32) * (1.0 - alpha) + warped_texture.astype(np.float32) * alpha
        ).clip(0, 255)
        return Image.fromarray(preview_rgb.astype(np.uint8))

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = ttk.Frame(self.root, padding=8)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        ttk.Label(header, textvariable=self.progress_var).grid(row=0, column=0, sticky="w")
        ttk.Label(header, textvariable=self.image_var).grid(row=0, column=1, sticky="w", padx=(12, 0))
        ttk.Label(header, textvariable=self.status_var).grid(row=0, column=2, sticky="e")

        body = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        body.grid(row=1, column=0, sticky="nsew")

        canvas_frame = ttk.Frame(body, padding=(8, 0, 8, 8))
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_frame, background="#111111", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        body.add(canvas_frame, weight=5)

        side = ttk.Frame(body, padding=(0, 0, 8, 8), width=380)
        side.columnconfigure(0, weight=1)
        body.add(side, weight=0)

        ttk.Label(
            side,
            text=(
                "Protocol:\n"
                "1. Mark 4 construction vertices of the floor plane.\n"
                "2. Slot order is free; sorting happens later.\n"
                "3. Furniture is ignored; continue the plane behind it.\n"
                "4. Gray padded area is only for outside-frame construction.\n"
                "5. Green polygon is derived automatically by clipping to the frame.\n"
                "6. Preview overlay is only a visual reference for perspective."
            ),
            justify=tk.LEFT,
        ).grid(row=0, column=0, sticky="ew", pady=(0, 10))

        points_frame = ttk.LabelFrame(side, text="Free Points", padding=8)
        points_frame.grid(row=1, column=0, sticky="ew")
        for index in range(POINT_COUNT):
            button = ttk.Radiobutton(
                points_frame,
                text=f"{index + 1}. point",
                value=index,
                variable=self.selection_var,
                command=self._on_select_point,
            )
            button.grid(row=index, column=0, sticky="w")
            ttk.Label(points_frame, textvariable=self.point_text_vars[index]).grid(
                row=index, column=1, sticky="w", padx=(8, 0)
            )
            check = ttk.Checkbutton(
                points_frame,
                text="occluded",
                variable=self.occluded_vars[index],
                command=lambda point_index=index: self._on_toggle_occluded(point_index),
            )
            check.grid(row=index, column=2, sticky="w", padx=(8, 0))

        actions = ttk.Frame(side, padding=(0, 10, 0, 0))
        actions.grid(row=2, column=0, sticky="ew")
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)

        ttk.Button(actions, text="Auto seed (A)", command=self._apply_auto_plane).grid(
            row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 4)
        )
        ttk.Button(actions, text="Save (Ctrl+S)", command=self._save_current).grid(
            row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 4)
        )
        ttk.Button(actions, text="Pad + (=)", command=self._increase_padding).grid(
            row=1, column=0, sticky="ew", padx=(0, 4), pady=(0, 4)
        )
        ttk.Button(actions, text="Pad - (-)", command=self._decrease_padding).grid(
            row=1, column=1, sticky="ew", padx=(4, 0), pady=(0, 4)
        )
        ttk.Button(actions, text="Preview (P)", command=self._toggle_preview).grid(
            row=2, column=0, sticky="ew", padx=(0, 4), pady=(0, 4)
        )
        ttk.Button(actions, text="Next floor (F)", command=self._cycle_preview_texture).grid(
            row=2, column=1, sticky="ew", padx=(4, 0), pady=(0, 4)
        )
        ttk.Button(actions, text="Save + Next (Space)", command=self._save_and_next).grid(
            row=3, column=0, sticky="ew", padx=(0, 4), pady=(0, 4)
        )
        ttk.Button(actions, text="Prev ([)", command=self._go_prev).grid(
            row=3, column=1, sticky="ew", padx=(4, 0), pady=(0, 4)
        )
        ttk.Button(actions, text="Next (])", command=self._go_next).grid(
            row=4, column=0, sticky="ew", padx=(0, 4), pady=(0, 4)
        )
        ttk.Button(actions, text="Skip image", command=self._mark_skipped).grid(
            row=4, column=1, sticky="ew", padx=(4, 0), pady=(0, 4)
        )
        ttk.Button(actions, text="Reset", command=self._reset_points).grid(
            row=5, column=0, sticky="ew", padx=(0, 4), pady=(0, 4)
        )
        ttk.Button(actions, text="Clear selected (Del)", command=self._clear_selected_point).grid(
            row=5, column=1, sticky="ew", padx=(4, 0), pady=(0, 4)
        )

        preview_controls = ttk.LabelFrame(side, text="Preview Controls", padding=8)
        preview_controls.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        preview_controls.columnconfigure(1, weight=1)

        ttk.Label(preview_controls, text="Rotation").grid(row=0, column=0, sticky="w")
        ttk.Scale(
            preview_controls,
            from_=-180.0,
            to=180.0,
            orient=tk.HORIZONTAL,
            variable=self.preview_rotation_var,
            command=self._on_preview_rotation_changed,
        ).grid(row=0, column=1, sticky="ew", padx=(8, 8))
        ttk.Label(preview_controls, textvariable=self.preview_rotation_text_var, width=9).grid(
            row=0, column=2, sticky="e"
        )
        ttk.Button(
            preview_controls,
            text="Rot - (Q)",
            command=lambda: self._step_preview_rotation(-self.tool_config.preview_rotation_step_deg),
        ).grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(
            preview_controls,
            text="Rot + (E)",
            command=lambda: self._step_preview_rotation(self.tool_config.preview_rotation_step_deg),
        ).grid(row=1, column=1, sticky="ew", padx=(8, 8), pady=(6, 0))
        ttk.Button(
            preview_controls,
            text="Reset (0)",
            command=self._reset_preview_adjustments,
        ).grid(row=1, column=2, sticky="ew", pady=(6, 0))

        ttk.Label(preview_controls, text="Board size").grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Scale(
            preview_controls,
            from_=self.tool_config.preview_min_scale,
            to=self.tool_config.preview_max_scale,
            orient=tk.HORIZONTAL,
            variable=self.preview_scale_var,
            command=self._on_preview_scale_changed,
        ).grid(row=2, column=1, sticky="ew", padx=(8, 8), pady=(8, 0))
        ttk.Label(preview_controls, textvariable=self.preview_scale_text_var, width=9).grid(
            row=2, column=2, sticky="e", pady=(8, 0)
        )
        ttk.Button(
            preview_controls,
            text="Size - (Z)",
            command=lambda: self._step_preview_scale(-self.tool_config.preview_scale_step),
        ).grid(row=3, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(
            preview_controls,
            text="Size + (X)",
            command=lambda: self._step_preview_scale(self.tool_config.preview_scale_step),
        ).grid(row=3, column=1, sticky="ew", padx=(8, 8), pady=(6, 0))

        ttk.Label(side, textvariable=self.summary_var, justify=tk.LEFT).grid(
            row=4, column=0, sticky="ew", pady=(8, 8)
        )
        tk.Label(side, textvariable=self.notice_var, justify=tk.LEFT, fg="#8b0000").grid(
            row=5, column=0, sticky="ew", pady=(0, 8)
        )
        ttk.Label(side, textvariable=self.preview_var, justify=tk.LEFT).grid(
            row=6, column=0, sticky="ew", pady=(0, 8)
        )

        ttk.Label(side, text="Magnifier").grid(row=7, column=0, sticky="w")
        self.magnifier_label = ttk.Label(side)
        self.magnifier_label.grid(row=8, column=0, sticky="w", pady=(4, 8))

        ttk.Label(
            side,
            text=(
                "Shortcuts:\n"
                "1-4 select point slot\n"
                "Arrows nudge selected point by 1 px\n"
                "Shift + Arrows nudge by 10 px\n"
                "O toggle occluded\n"
                "Delete clears selected point\n"
                "= / - grow or shrink construction padding\n"
                "P toggle live floor preview\n"
                "F switch preview texture\n"
                "Q / E rotate preview boards\n"
                "Z / X shrink or enlarge board size\n"
                "0 reset preview transform"
            ),
            justify=tk.LEFT,
        ).grid(row=9, column=0, sticky="ew")

        self.canvas.bind("<Configure>", lambda _event: self._redraw())
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda _event: self._stop_drag())
        self.canvas.bind("<Motion>", self._on_canvas_motion)

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Control-s>", lambda _event: self._save_current())
        self.root.bind("<space>", lambda _event: self._save_and_next())
        self.root.bind("<KeyPress-a>", lambda _event: self._apply_auto_plane())
        self.root.bind("<KeyPress-o>", lambda _event: self._toggle_selected_occluded())
        self.root.bind("<KeyPress-r>", lambda _event: self._reset_points())
        self.root.bind("<Delete>", lambda _event: self._clear_selected_point())
        self.root.bind("<KeyPress-bracketleft>", lambda _event: self._go_prev())
        self.root.bind("<KeyPress-bracketright>", lambda _event: self._go_next())
        self.root.bind("<KeyPress-equal>", lambda _event: self._increase_padding())
        self.root.bind("<KeyPress-minus>", lambda _event: self._decrease_padding())
        self.root.bind("<KeyPress-p>", lambda _event: self._toggle_preview())
        self.root.bind("<KeyPress-P>", lambda _event: self._toggle_preview())
        self.root.bind("<KeyPress-f>", lambda _event: self._cycle_preview_texture())
        self.root.bind("<KeyPress-F>", lambda _event: self._cycle_preview_texture())
        self.root.bind(
            "<KeyPress-q>",
            lambda _event: self._step_preview_rotation(-self.tool_config.preview_rotation_step_deg),
        )
        self.root.bind(
            "<KeyPress-Q>",
            lambda _event: self._step_preview_rotation(-self.tool_config.preview_rotation_step_deg),
        )
        self.root.bind(
            "<KeyPress-e>",
            lambda _event: self._step_preview_rotation(self.tool_config.preview_rotation_step_deg),
        )
        self.root.bind(
            "<KeyPress-E>",
            lambda _event: self._step_preview_rotation(self.tool_config.preview_rotation_step_deg),
        )
        self.root.bind(
            "<KeyPress-z>",
            lambda _event: self._step_preview_scale(-self.tool_config.preview_scale_step),
        )
        self.root.bind(
            "<KeyPress-Z>",
            lambda _event: self._step_preview_scale(-self.tool_config.preview_scale_step),
        )
        self.root.bind(
            "<KeyPress-x>",
            lambda _event: self._step_preview_scale(self.tool_config.preview_scale_step),
        )
        self.root.bind(
            "<KeyPress-X>",
            lambda _event: self._step_preview_scale(self.tool_config.preview_scale_step),
        )
        self.root.bind("<KeyPress-0>", lambda _event: self._reset_preview_adjustments())
        self.root.bind("<KeyPress-1>", lambda _event: self._set_selected_index(0))
        self.root.bind("<KeyPress-2>", lambda _event: self._set_selected_index(1))
        self.root.bind("<KeyPress-3>", lambda _event: self._set_selected_index(2))
        self.root.bind("<KeyPress-4>", lambda _event: self._set_selected_index(3))
        for direction in ["Left", "Right", "Up", "Down"]:
            self.root.bind(f"<KeyPress-{direction}>", self._on_nudge)
            self.root.bind(f"<Shift-KeyPress-{direction}>", self._on_nudge)

    def _compute_padding(self, image: Image.Image) -> tuple[int, int]:
        base_x = max(self.tool_config.canvas_pad_min_px, int(round(image.width * self.tool_config.canvas_pad_ratio)))
        base_y = max(self.tool_config.canvas_pad_min_px, int(round(image.height * self.tool_config.canvas_pad_ratio)))
        return (
            int(round(base_x * self.pad_scale)),
            int(round(base_y * self.pad_scale)),
        )

    def _build_padded_image(self, image: Image.Image) -> Image.Image:
        padded = Image.new(
            "RGB",
            (image.width + 2 * self.pad_x, image.height + 2 * self.pad_y),
            (58, 58, 58),
        )
        padded.paste(image, (self.pad_x, self.pad_y))
        draw = ImageDraw.Draw(padded)
        left = self.pad_x
        top = self.pad_y
        right = left + image.width - 1
        bottom = top + image.height - 1
        draw.rectangle((left, top, right, bottom), outline=(230, 230, 230), width=2)
        return padded

    def _rebuild_padded_state(self) -> None:
        assert self.current_image is not None
        self.pad_x, self.pad_y = self._compute_padding(self.current_image)
        self.padded_image = self._build_padded_image(self.current_image)

    def _relative_image_path(self) -> str:
        assert self.current_image_path is not None
        return self.current_image_path.relative_to(self.root_dir).as_posix()

    def _load_record_into_state(self, record: dict) -> None:
        raw_points = record.get("construction_points")
        if not isinstance(raw_points, list):
            raw_points = record.get("points")
        if isinstance(raw_points, list):
            for index in range(min(POINT_COUNT, len(raw_points))):
                point_value = raw_points[index]
                if point_value is not None:
                    self.points[index] = (float(point_value[0]), float(point_value[1]))
        elif isinstance(raw_points, dict):
            for index, point_name in enumerate(LEGACY_POINT_ORDER):
                point_value = raw_points.get(point_name)
                if point_value is not None and index < POINT_COUNT:
                    self.points[index] = (float(point_value[0]), float(point_value[1]))

        raw_occluded = record.get("occluded")
        if isinstance(raw_occluded, list):
            for index in range(min(POINT_COUNT, len(raw_occluded))):
                self.occluded[index] = bool(raw_occluded[index])
        elif isinstance(raw_occluded, dict):
            for index, point_name in enumerate(LEGACY_POINT_ORDER):
                self.occluded[index] = bool(raw_occluded.get(point_name, False))

    def _first_empty_index(self) -> int:
        for index, point in enumerate(self.points):
            if point is None:
                return index
        return self.selected_index

    def _get_construction_polygon(self) -> list[tuple[float, float]]:
        existing_points = [point for point in self.points if point is not None]
        if len(existing_points) != POINT_COUNT:
            return []
        return _order_convex_polygon(existing_points)

    def _get_frame_clipped_polygon(self) -> list[tuple[float, float]]:
        assert self.current_image is not None
        polygon = self._get_construction_polygon()
        if not polygon:
            return []
        return clip_polygon_to_frame(polygon, self.current_image.width, self.current_image.height)

    def _load_image(self, index: int) -> None:
        self.current_index = max(0, min(index, len(self.image_paths) - 1))
        self.current_image_path = self.image_paths[self.current_index]
        with Image.open(self.current_image_path) as image:
            self.current_image = image.convert("RGB")
        self.pad_scale = 1.0
        self._rebuild_padded_state()
        self.started_from_auto = False
        self.dirty = False
        self.notice_var.set("")

        self.points = [None] * POINT_COUNT
        self.occluded = [False] * POINT_COUNT
        record = self.store.get(self._relative_image_path())
        if record is not None:
            self._load_record_into_state(record)
            self.started_from_auto = record.get("source") == "manual_from_auto_seed"

        self.selected_index = self._first_empty_index()
        self.selection_var.set(self.selected_index)
        self._refresh_meta()
        self._redraw()

    def _refresh_meta(self) -> None:
        assert self.current_image_path is not None
        record = self.store.get(self._relative_image_path())
        saved_status = record.get("status", "new") if record is not None else "new"
        current_status = "dirty" if self.dirty else saved_status
        self.progress_var.set(f"Image {self.current_index + 1}/{len(self.image_paths)}")
        self.image_var.set(self.current_image_path.name)
        self.status_var.set(f"status: {current_status}")

        total, annotated, skipped = self.store.status_counts()
        clipped_polygon = self._get_frame_clipped_polygon()
        self.summary_var.set(
            f"Saved records: {total}\nAnnotated: {annotated}\nSkipped: {skipped}\n"
            f"Pad: x={self.pad_x}px, y={self.pad_y}px, scale={self.pad_scale:.2f}\n"
            f"Clipped polygon vertices: {len(clipped_polygon)}\n"
            f"Output: {self.store.path}"
        )
        self._refresh_preview_meta()
        for index in range(POINT_COUNT):
            point_value = self.points[index]
            if point_value is None:
                self.point_text_vars[index].set("-")
            else:
                self.point_text_vars[index].set(f"({point_value[0]:.1f}, {point_value[1]:.1f})")
            self.occluded_vars[index].set(self.occluded[index])

    def _on_select_point(self) -> None:
        self.selected_index = int(self.selection_var.get())
        self._redraw()

    def _set_selected_index(self, index: int) -> None:
        self.selected_index = index
        self.selection_var.set(index)
        self._redraw()

    def _display_to_image(self, x_coord: float, y_coord: float) -> tuple[float, float] | None:
        assert self.current_image is not None
        virtual_x = (x_coord - self.offset_x) / self.scale
        virtual_y = (y_coord - self.offset_y) / self.scale
        image_x = virtual_x - self.pad_x
        image_y = virtual_y - self.pad_y
        min_x = -float(self.pad_x)
        max_x = float(self.current_image.width - 1 + self.pad_x)
        min_y = -float(self.pad_y)
        max_y = float(self.current_image.height - 1 + self.pad_y)
        if image_x < min_x or image_x > max_x or image_y < min_y or image_y > max_y:
            return None
        return float(image_x), float(image_y)

    def _image_to_display(self, point: tuple[float, float]) -> tuple[float, float]:
        return (
            (point[0] + self.pad_x) * self.scale + self.offset_x,
            (point[1] + self.pad_y) * self.scale + self.offset_y,
        )

    def _image_to_padded(self, point: tuple[float, float]) -> tuple[float, float]:
        return point[0] + self.pad_x, point[1] + self.pad_y

    def _clip_point_to_annotation_area(self, point: tuple[float, float]) -> tuple[float, float]:
        assert self.current_image is not None
        min_x = -float(self.pad_x)
        max_x = float(self.current_image.width - 1 + self.pad_x)
        min_y = -float(self.pad_y)
        max_y = float(self.current_image.height - 1 + self.pad_y)
        return (
            float(np.clip(point[0], min_x, max_x)),
            float(np.clip(point[1], min_y, max_y)),
        )

    def _find_nearby_point(self, display_x: float, display_y: float, radius: float = 12.0) -> int | None:
        for index, point in enumerate(self.points):
            if point is None:
                continue
            candidate_x, candidate_y = self._image_to_display(point)
            if (candidate_x - display_x) ** 2 + (candidate_y - display_y) ** 2 <= radius ** 2:
                return index
        return None

    def _place_point(self, index: int, image_x: float, image_y: float) -> None:
        was_empty = self.points[index] is None
        self.points[index] = self._clip_point_to_annotation_area((image_x, image_y))
        self.dirty = True
        self._refresh_meta()
        self._redraw()
        if was_empty:
            self._set_selected_index(self._first_empty_index())

    def _on_canvas_click(self, event: tk.Event) -> None:
        image_point = self._display_to_image(event.x, event.y)
        if image_point is None:
            return
        nearby_index = self._find_nearby_point(event.x, event.y)
        if nearby_index is not None:
            self.dragging_index = nearby_index
            self._set_selected_index(nearby_index)
            self._place_point(nearby_index, image_point[0], image_point[1])
            return
        self.dragging_index = self.selected_index
        self._place_point(self.selected_index, image_point[0], image_point[1])

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self.dragging_index is None:
            return
        image_point = self._display_to_image(event.x, event.y)
        if image_point is None:
            return
        self._place_point(self.dragging_index, image_point[0], image_point[1])

    def _stop_drag(self) -> None:
        self.dragging_index = None

    def _on_canvas_motion(self, event: tk.Event) -> None:
        self._update_magnifier(event.x, event.y)

    def _update_magnifier(self, display_x: float, display_y: float) -> None:
        if self.padded_image is None:
            return
        image_point = self._display_to_image(display_x, display_y)
        if image_point is None:
            return

        padded_x, padded_y = self._image_to_padded(image_point)
        crop_radius = self.tool_config.magnifier_radius
        x_coord = int(round(padded_x))
        y_coord = int(round(padded_y))
        left = max(0, x_coord - crop_radius)
        top = max(0, y_coord - crop_radius)
        right = min(self.padded_image.width, x_coord + crop_radius + 1)
        bottom = min(self.padded_image.height, y_coord + crop_radius + 1)

        crop = self.padded_image.crop((left, top, right, bottom)).copy()
        draw = ImageDraw.Draw(crop)
        center_x = x_coord - left
        center_y = y_coord - top
        draw.line((center_x, 0, center_x, crop.height), fill=(255, 255, 0), width=1)
        draw.line((0, center_y, crop.width, center_y), fill=(255, 255, 0), width=1)

        preview = crop.resize(
            (crop.width * self.tool_config.magnifier_scale, crop.height * self.tool_config.magnifier_scale),
            Image.Resampling.NEAREST,
        )
        self.magnifier_photo = ImageTk.PhotoImage(preview)
        self.magnifier_label.configure(image=self.magnifier_photo)

    def _on_toggle_occluded(self, index: int) -> None:
        self.occluded[index] = self.occluded_vars[index].get()
        self.dirty = True
        self._refresh_meta()
        self._redraw()

    def _toggle_selected_occluded(self) -> None:
        self.occluded[self.selected_index] = not self.occluded[self.selected_index]
        self.occluded_vars[self.selected_index].set(self.occluded[self.selected_index])
        self.dirty = True
        self._refresh_meta()
        self._redraw()

    def _clear_selected_point(self) -> None:
        self.points[self.selected_index] = None
        self.occluded[self.selected_index] = False
        self.occluded_vars[self.selected_index].set(False)
        self.dirty = True
        self._refresh_meta()
        self._redraw()

    def _reset_points(self) -> None:
        self.points = [None] * POINT_COUNT
        self.occluded = [False] * POINT_COUNT
        self.started_from_auto = False
        self.dirty = True
        self._set_selected_index(0)
        self._refresh_meta()
        self._redraw()

    def _increase_padding(self) -> None:
        next_scale = min(self.tool_config.max_pad_scale, self.pad_scale + self.tool_config.pad_scale_step)
        if abs(next_scale - self.pad_scale) < 1e-6:
            return
        self.pad_scale = next_scale
        self._rebuild_padded_state()
        self.notice_var.set("Construction padding increased.")
        self._refresh_meta()
        self._redraw()

    def _decrease_padding(self) -> None:
        next_scale = max(self.tool_config.min_pad_scale, self.pad_scale - self.tool_config.pad_scale_step)
        if abs(next_scale - self.pad_scale) < 1e-6:
            return
        self.pad_scale = next_scale
        self._rebuild_padded_state()
        self.notice_var.set("Construction padding decreased.")
        self._refresh_meta()
        self._redraw()

    def _on_nudge(self, event: tk.Event) -> None:
        if self.points[self.selected_index] is None:
            return
        step = 10.0 if (event.state & 0x0001) else 1.0
        x_coord, y_coord = self.points[self.selected_index]
        if event.keysym == "Left":
            x_coord -= step
        elif event.keysym == "Right":
            x_coord += step
        elif event.keysym == "Up":
            y_coord -= step
        elif event.keysym == "Down":
            y_coord += step
        else:
            return
        self._place_point(self.selected_index, x_coord, y_coord)

    def _build_record(self, status: str) -> dict:
        assert self.current_image is not None
        construction_polygon = self._get_construction_polygon()
        frame_clipped_polygon = self._get_frame_clipped_polygon()
        return {
            "status": status,
            "image_width": self.current_image.width,
            "image_height": self.current_image.height,
            "coordinate_space": "image_pixels_with_outside_frame_allowed",
            "point_ordering": "free_click_order",
            "construction_padding": {"x": self.pad_x, "y": self.pad_y, "scale": self.pad_scale},
            "construction_points": [list(point) if point is not None else None for point in self.points],
            "construction_quad": [list(point) for point in construction_polygon] if construction_polygon else None,
            "frame_clipped_polygon": [list(point) for point in frame_clipped_polygon] if frame_clipped_polygon else None,
            "occluded": [bool(value) for value in self.occluded],
            "source": "manual_from_auto_seed" if self.started_from_auto else "manual",
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }

    def _save_current(self) -> None:
        status = "annotated" if all(point is not None for point in self.points) else "in_progress"
        self.store.upsert(self._relative_image_path(), self._build_record(status))
        self.store.save()
        self.dirty = False
        self.notice_var.set("Saved construction quad and derived frame-clipped polygon.")
        self._refresh_meta()

    def _save_and_next(self) -> None:
        self._save_current()
        self._go_next()

    def _mark_skipped(self) -> None:
        self.store.upsert(self._relative_image_path(), self._build_record("skipped"))
        self.store.save()
        self.dirty = False
        self._refresh_meta()
        self._go_next()

    def _go_prev(self) -> None:
        if self.dirty:
            self._save_current()
        self._load_image(self.current_index - 1)

    def _go_next(self) -> None:
        if self.dirty:
            self._save_current()
        self._load_image(self.current_index + 1)

    def _apply_auto_plane(self) -> None:
        if self.current_image is None:
            return
        try:
            auto_points = self.auto_initializer.predict_points(self.current_image)
        except Exception as exc:
            self.notice_var.set(f"Auto seed failed: {exc}")
            return
        self.points = [None] * POINT_COUNT
        self.occluded = [False] * POINT_COUNT
        for index in range(min(POINT_COUNT, len(auto_points))):
            self.points[index] = auto_points[index]
        self.started_from_auto = True
        self.dirty = True
        self.notice_var.set("Auto seed applied. Continue editing in padded construction space if needed.")
        self._set_selected_index(self._first_empty_index())
        self._refresh_meta()
        self._redraw()

    def _draw_polygon(self, polygon: list[tuple[float, float]], color: str, dash: tuple[int, int] | None = None) -> None:
        if len(polygon) < 2:
            return
        display_polygon = [self._image_to_display(point) for point in polygon]
        flat_coords = [coord for point in display_polygon for coord in point]
        if len(display_polygon) == 2:
            self.canvas.create_line(*flat_coords, fill=color, width=2, dash=dash)
            return
        self.canvas.create_polygon(*flat_coords, outline=color, fill="", width=2, dash=dash)

    def _redraw(self) -> None:
        if self.padded_image is None:
            return
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        self.scale = min(canvas_width / self.padded_image.width, canvas_height / self.padded_image.height)
        display_width = max(1, int(round(self.padded_image.width * self.scale)))
        display_height = max(1, int(round(self.padded_image.height * self.scale)))
        self.offset_x = (canvas_width - display_width) // 2
        self.offset_y = (canvas_height - display_height) // 2

        display_image = self.padded_image.resize((display_width, display_height), Image.Resampling.LANCZOS)
        display_image = self._render_live_preview(display_image)
        self.photo_image = ImageTk.PhotoImage(display_image)
        self.canvas.delete("all")
        self.canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW, image=self.photo_image)

        self._draw_polygon(self._get_construction_polygon(), "#00e5ff")
        self._draw_polygon(self._get_frame_clipped_polygon(), "#7cff5c", dash=(6, 4))

        for index, point in enumerate(self.points):
            if point is None:
                continue
            x_coord, y_coord = self._image_to_display(point)
            radius = 6 if index == self.selected_index else 5
            fill = "#ff9b21" if index == self.selected_index else "#ff4d00"
            if self.occluded[index]:
                self.canvas.create_oval(
                    x_coord - radius,
                    y_coord - radius,
                    x_coord + radius,
                    y_coord + radius,
                    outline=fill,
                    width=2,
                )
            else:
                self.canvas.create_oval(
                    x_coord - radius,
                    y_coord - radius,
                    x_coord + radius,
                    y_coord + radius,
                    fill=fill,
                    outline="white",
                    width=1,
                )
            self.canvas.create_text(
                x_coord + 12,
                y_coord - 12,
                text=str(index + 1),
                fill="white",
                anchor=tk.NW,
                font=("Segoe UI", 10, "bold"),
            )

    def _on_close(self) -> None:
        if self.dirty:
            self._save_current()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    app = PlaneAnnotatorApp()
    app.run()


if __name__ == "__main__":
    main()
