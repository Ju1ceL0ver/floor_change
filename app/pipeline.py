from __future__ import annotations

import io
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tomllib
from PIL import Image

from app.geometry import FloorPlaneEstimator, GeometryConfig, PlaneHint
from app.floor_plane_methods import run_floor_plane_method
from app.rendering import RenderArtifacts, RenderingConfig, render_floor_texture
from app.segmentation import RoomLayoutSegmenter, SegmentationConfig

LOGGER = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.toml"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "best_mask2former.pt"


@dataclass(slots=True)
class BatchConfig:
    rooms_dir: str = "rooms"
    floors_dir: str = "floors"
    output_dir: str = "outputs"
    pair_mode: str = "cartesian"


@dataclass(slots=True)
class PipelineConfig:
    segmentation: SegmentationConfig = field(
        default_factory=lambda: SegmentationConfig(checkpoint_path=str(DEFAULT_CHECKPOINT))
    )
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    rendering: RenderingConfig = field(default_factory=RenderingConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)
    config_path: str = field(default=str(CONFIG_PATH))

    @classmethod
    def from_file(cls, path: Path = CONFIG_PATH) -> "PipelineConfig":
        try:
            with path.open("rb") as fh:
                raw_config = tomllib.load(fh)
        except FileNotFoundError as exc:
            raise RuntimeError(f"Config file not found: {path}") from exc
        root_dir = path.resolve().parent.parent

        segmentation_raw = raw_config.get("segmentation", {})
        geometry_raw = raw_config.get("geometry", {})
        rendering_raw = raw_config.get("rendering", {})
        batch_raw = raw_config.get("batch", {})

        checkpoint_path = Path(
            segmentation_raw.get("checkpoint_path", str(DEFAULT_CHECKPOINT))
        )
        if not checkpoint_path.is_absolute():
            checkpoint_path = (root_dir / checkpoint_path).resolve()

        segmentation = SegmentationConfig(
            checkpoint_path=str(checkpoint_path),
            device=segmentation_raw.get("device", "cpu"),
            floor_label=segmentation_raw.get("floor_label", 2),
            wall_label=segmentation_raw.get("wall_label", 1),
            resize_inputs=segmentation_raw.get("resize_inputs", False),
        )
        geometry = GeometryConfig(
            mode=geometry_raw.get("mode", "current_auto_quad"),
            min_component_area_ratio=geometry_raw.get("min_component_area_ratio", 0.0015),
            cleanup_kernel_size=geometry_raw.get("cleanup_kernel_size", 7),
            plane_close_kernel_size=geometry_raw.get("plane_close_kernel_size", 15),
            side_fit_start_ratio=geometry_raw.get("side_fit_start_ratio", 0.33),
            top_band_percentile=geometry_raw.get("top_band_percentile", 40.0),
            bottom_band_percentile=geometry_raw.get("bottom_band_percentile", 75.0),
            wall_contact_dilation_ratio=geometry_raw.get("wall_contact_dilation_ratio", 0.03),
            min_contact_columns=geometry_raw.get("min_contact_columns", 24),
            max_top_line_slope=geometry_raw.get("max_top_line_slope", 0.18),
            max_bottom_line_slope=geometry_raw.get("max_bottom_line_slope", 0.08),
        )
        rendering = RenderingConfig(
            texture_scale=rendering_raw.get("texture_scale", 1.0),
            feather_sigma=rendering_raw.get("feather_sigma", 1.2),
            illumination_sigma=rendering_raw.get("illumination_sigma", 31.0),
            shadow_sigma=rendering_raw.get("shadow_sigma", 9.0),
            shadow_floor=rendering_raw.get("shadow_floor", 0.75),
            illumination_min=rendering_raw.get("illumination_min", 0.75),
            illumination_max=rendering_raw.get("illumination_max", 1.35),
            brightness_gain_min=rendering_raw.get("brightness_gain_min", 0.85),
            brightness_gain_max=rendering_raw.get("brightness_gain_max", 1.15),
            match_room_floor_direction=rendering_raw.get("match_room_floor_direction", True),
        )
        batch = BatchConfig(
            rooms_dir=batch_raw.get("rooms_dir", "rooms"),
            floors_dir=batch_raw.get("floors_dir", "floors"),
            output_dir=batch_raw.get("output_dir", "outputs"),
            pair_mode=batch_raw.get("pair_mode", "cartesian"),
        )
        return cls(
            segmentation=segmentation,
            geometry=geometry,
            rendering=rendering,
            batch=batch,
            config_path=str(path),
        )


class FloorChangeService:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig.from_file()
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._segmenter: RoomLayoutSegmenter | None = None
        self._plane_estimator = FloorPlaneEstimator(self.config.geometry)
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._segmenter is not None and self._segmenter.is_loaded

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def describe(self) -> dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "config_path": self.config.config_path,
            "segmentation": asdict(self.config.segmentation),
            "geometry": asdict(self.config.geometry),
            "rendering": asdict(self.config.rendering),
            "batch": asdict(self.config.batch),
            "load_error": self._load_error,
        }

    def load(self) -> None:
        self._load_components()

    def _load_components(self) -> None:
        if self._segmenter is not None and self._segmenter.is_loaded:
            return

        with self._load_lock:
            if self._segmenter is not None and self._segmenter.is_loaded:
                return

            try:
                segmenter = RoomLayoutSegmenter(self.config.segmentation)
                segmenter.load()
                self._segmenter = segmenter
                self._load_error = None
            except Exception as exc:
                self._load_error = str(exc)
                LOGGER.exception("Failed to initialize deterministic floor pipeline")
                raise

    def render(
        self,
        room_image: Image.Image,
        floor_reference: Image.Image,
        request_id: str = "-",
        plane_hint: PlaneHint | None = None,
    ) -> RenderArtifacts:
        self._load_components()
        assert self._segmenter is not None

        room_rgb = np.array(room_image.convert("RGB"))
        floor_rgb = np.array(floor_reference.convert("RGB"))

        started_at = time.perf_counter()
        with self._infer_lock:
            LOGGER.info("Request %s: segmenting room layout", request_id)
            layout = self._segmenter.segment(room_image)

            LOGGER.info("Request %s: estimating floor plane", request_id)
            if plane_hint is not None:
                plane_estimate = self._plane_estimator.estimate(
                    visible_floor_mask=layout.floor_mask,
                    wall_mask=layout.wall_mask,
                    plane_hint=plane_hint,
                )
            else:
                geometry_mode = self.config.geometry.mode.strip().lower()
                if geometry_mode == "current_auto_quad":
                    plane_estimate = self._plane_estimator.estimate(
                        visible_floor_mask=layout.floor_mask,
                        wall_mask=layout.wall_mask,
                    )
                else:
                    method_output = run_floor_plane_method(
                        name=geometry_mode,
                        floor_mask=layout.floor_mask,
                        wall_mask=layout.wall_mask,
                        image_rgb=room_rgb,
                        geometry_config=self.config.geometry,
                    )
                    if method_output.status == "ok" and method_output.construction_quad is not None:
                        plane_estimate = self._plane_estimator.estimate(
                            visible_floor_mask=layout.floor_mask,
                            wall_mask=layout.wall_mask,
                            plane_hint=PlaneHint(quad=method_output.construction_quad),
                        )
                        plane_estimate.metadata["geometry_mode"] = geometry_mode
                    else:
                        LOGGER.warning(
                            "Request %s: geometry mode %s failed (%s), falling back to current_auto_quad",
                            request_id,
                            geometry_mode,
                            method_output.metadata.get("error", method_output.status),
                        )
                        plane_estimate = self._plane_estimator.estimate(
                            visible_floor_mask=layout.floor_mask,
                            wall_mask=layout.wall_mask,
                        )
                        plane_estimate.metadata["geometry_mode"] = "current_auto_quad_fallback"

            LOGGER.info("Request %s: rendering projective texture", request_id)
            artifacts = render_floor_texture(
                room_rgb=room_rgb,
                texture_rgb=floor_rgb,
                plane_estimate=plane_estimate,
                config=self.config.rendering,
            )

        LOGGER.info(
            "Request %s: deterministic render finished in %.2f seconds",
            request_id,
            time.perf_counter() - started_at,
        )
        return artifacts

    def generate(
        self,
        room_image: Image.Image,
        floor_reference: Image.Image,
        request_id: str = "-",
    ) -> bytes:
        artifacts = self.render(
            room_image=room_image,
            floor_reference=floor_reference,
            request_id=request_id,
        )
        buffer = io.BytesIO()
        artifacts.image.save(buffer, format="PNG")
        return buffer.getvalue()

    def generate_hf(
        self,
        room_image: Image.Image,
        floor_reference: Image.Image,
        request_id: str = "-",
    ) -> bytes:
        LOGGER.info(
            "Request %s: /generate/hf is kept as a compatibility alias for deterministic rendering",
            request_id,
        )
        return self.generate(room_image=room_image, floor_reference=floor_reference, request_id=request_id)


_SERVICE: FloorChangeService | None = None
_SERVICE_LOCK = threading.Lock()


def get_service() -> FloorChangeService:
    global _SERVICE
    if _SERVICE is not None:
        return _SERVICE

    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = FloorChangeService()
        return _SERVICE
