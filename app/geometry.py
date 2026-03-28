from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class GeometryConfig:
    mode: str = "current_auto_quad"
    min_component_area_ratio: float = 0.0015
    cleanup_kernel_size: int = 7
    plane_close_kernel_size: int = 15
    side_fit_start_ratio: float = 0.33
    top_band_percentile: float = 40.0
    bottom_band_percentile: float = 75.0
    wall_contact_dilation_ratio: float = 0.03
    min_contact_columns: int = 24
    max_top_line_slope: float = 0.18
    max_bottom_line_slope: float = 0.08


@dataclass(slots=True)
class PlaneHint:
    quad: np.ndarray


@dataclass(slots=True)
class PlaneEstimate:
    visible_floor_mask: np.ndarray
    plane_mask: np.ndarray
    quad: np.ndarray
    metadata: dict[str, float | int | str | list[float] | None]


def _ensure_odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _clip_quad(quad: np.ndarray, width: int, height: int) -> np.ndarray:
    clipped = quad.astype(np.float32).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, width - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, height - 1)
    return clipped


def _points_from_top_envelope(mask: np.ndarray) -> np.ndarray:
    points: list[tuple[float, float]] = []
    for x in np.where(mask.any(axis=0))[0]:
        ys = np.where(mask[:, x] > 0)[0]
        if ys.size:
            points.append((float(x), float(ys.min())))
    if not points:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def _points_from_bottom_envelope(mask: np.ndarray) -> np.ndarray:
    points: list[tuple[float, float]] = []
    for x in np.where(mask.any(axis=0))[0]:
        ys = np.where(mask[:, x] > 0)[0]
        if ys.size:
            points.append((float(x), float(ys.max())))
    if not points:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def _row_spans(mask: np.ndarray) -> np.ndarray:
    spans: list[tuple[float, float, float]] = []
    for y in np.where(mask.any(axis=1))[0]:
        xs = np.where(mask[y] > 0)[0]
        if xs.size:
            spans.append((float(y), float(xs.min()), float(xs.max())))
    if not spans:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(spans, dtype=np.float32)


def _fit_line_x_of_y(points: np.ndarray) -> np.ndarray:
    if len(points) < 2:
        x = float(points[0, 0]) if len(points) else 0.0
        return np.asarray([1.0, 0.0, -x], dtype=np.float32)

    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    weights = y - y.min() + 1.0
    for _ in range(2):
        slope, intercept = np.polyfit(y, x, 1, w=weights)
        residual = np.abs((slope * y + intercept) - x)
        keep = residual <= max(4.0, float(np.percentile(residual, 85)))
        x = x[keep]
        y = y[keep]
        weights = weights[keep]
        if len(x) < 2:
            break

    if len(x) < 2:
        x_value = float(points[:, 0].mean())
        return np.asarray([1.0, 0.0, -x_value], dtype=np.float32)

    slope, intercept = np.polyfit(y, x, 1, w=weights)
    return np.asarray([1.0, -slope, -intercept], dtype=np.float32)


def _fit_line_y_of_x(points: np.ndarray) -> np.ndarray:
    if len(points) < 2:
        y = float(points[0, 1]) if len(points) else 0.0
        return np.asarray([0.0, -1.0, y], dtype=np.float32)

    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    weights = np.ones_like(x)
    for _ in range(2):
        slope, intercept = np.polyfit(x, y, 1, w=weights)
        residual = np.abs((slope * x + intercept) - y)
        keep = residual <= max(4.0, float(np.percentile(residual, 85)))
        x = x[keep]
        y = y[keep]
        weights = weights[keep]
        if len(x) < 2:
            break

    if len(x) < 2:
        y_value = float(points[:, 1].mean())
        return np.asarray([0.0, -1.0, y_value], dtype=np.float32)

    slope, intercept = np.polyfit(x, y, 1, w=weights)
    return np.asarray([slope, -1.0, intercept], dtype=np.float32)


def _cap_y_of_x_line(line: np.ndarray, center: np.ndarray, max_abs_slope: float) -> np.ndarray:
    slope = float(line[0])
    slope = float(np.clip(slope, -max_abs_slope, max_abs_slope))
    intercept = float(center[1] - slope * center[0])
    return np.asarray([slope, -1.0, intercept], dtype=np.float32)


def _line_intersection(line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray:
    point = np.cross(line_a, line_b)
    if abs(float(point[2])) < 1e-6:
        raise RuntimeError("Cannot intersect nearly parallel lines.")
    return (point[:2] / point[2]).astype(np.float32)


def _point_on_y_of_x_line(line: np.ndarray, x: float) -> np.ndarray:
    return np.asarray([x, float(line[0] * x + line[2])], dtype=np.float32)


def _clean_visible_floor_mask(mask: np.ndarray, config: GeometryConfig) -> np.ndarray:
    total_area = int(mask.shape[0] * mask.shape[1])
    min_area = max(64, int(total_area * config.min_component_area_ratio))
    mask_u8 = (mask > 0).astype(np.uint8) * 255

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    cleaned = np.zeros_like(mask_u8)
    for component_index in range(1, count):
        if stats[component_index, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == component_index] = 255

    kernel_size = _ensure_odd(config.cleanup_kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return cleaned


def _build_plane_mask(visible_floor_mask: np.ndarray, config: GeometryConfig) -> np.ndarray:
    plane_mask = np.zeros_like(visible_floor_mask)
    for y in np.where(visible_floor_mask.any(axis=1))[0]:
        xs = np.where(visible_floor_mask[y] > 0)[0]
        if xs.size:
            plane_mask[y, xs.min() : xs.max() + 1] = 255

    kernel_size = _ensure_odd(config.plane_close_kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    plane_mask = cv2.morphologyEx(plane_mask, cv2.MORPH_CLOSE, kernel)
    return plane_mask


def _find_wall_contact_points(
    visible_floor_mask: np.ndarray,
    wall_mask: np.ndarray,
    config: GeometryConfig,
) -> np.ndarray:
    height, width = visible_floor_mask.shape
    dilation_size = _ensure_odd(
        max(9, int(round(max(height, width) * config.wall_contact_dilation_ratio)))
    )
    kernel = np.ones((dilation_size, dilation_size), dtype=np.uint8)
    wall_near_floor = cv2.dilate((wall_mask > 0).astype(np.uint8) * 255, kernel, iterations=1) > 0
    contact = (visible_floor_mask > 0) & wall_near_floor

    points: list[tuple[float, float]] = []
    for x in np.where(contact.any(axis=0))[0]:
        ys = np.where(contact[:, x])[0]
        if ys.size:
            points.append((float(x), float(ys.min())))

    if not points:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


class FloorPlaneEstimator:
    def __init__(self, config: GeometryConfig) -> None:
        self.config = config

    def estimate(
        self,
        visible_floor_mask: np.ndarray,
        wall_mask: np.ndarray,
        plane_hint: PlaneHint | None = None,
    ) -> PlaneEstimate:
        clean_floor_mask = _clean_visible_floor_mask(visible_floor_mask, self.config)
        if not clean_floor_mask.any():
            raise RuntimeError("Floor mask is empty after cleanup. Cannot render floor plane.")

        plane_mask = _build_plane_mask(clean_floor_mask, self.config)
        if plane_hint is not None:
            return PlaneEstimate(
                visible_floor_mask=clean_floor_mask,
                plane_mask=plane_mask,
                quad=np.asarray(plane_hint.quad, dtype=np.float32),
                metadata={"mode": "hinted"},
            )

        spans = _row_spans(plane_mask)
        if len(spans) < 2:
            raise RuntimeError("Not enough floor rows to estimate a plane.")

        height, width = clean_floor_mask.shape
        top_envelope = _points_from_top_envelope(plane_mask)
        bottom_envelope = _points_from_bottom_envelope(plane_mask)
        if len(top_envelope) < 2 or len(bottom_envelope) < 2:
            raise RuntimeError("Not enough floor contour points to estimate a plane.")

        y_min = float(spans[:, 0].min())
        y_max = float(spans[:, 0].max())
        side_fit_start = y_min + self.config.side_fit_start_ratio * (y_max - y_min)
        side_spans = spans[spans[:, 0] >= side_fit_start]
        if len(side_spans) < 2:
            side_spans = spans

        left_line = _fit_line_x_of_y(np.column_stack([side_spans[:, 1], side_spans[:, 0]]))
        right_line = _fit_line_x_of_y(np.column_stack([side_spans[:, 2], side_spans[:, 0]]))

        top_threshold = float(np.percentile(top_envelope[:, 1], self.config.top_band_percentile))
        top_candidates = top_envelope[top_envelope[:, 1] <= top_threshold]
        if len(top_candidates) < 2:
            top_candidates = top_envelope

        wall_contact_points = _find_wall_contact_points(clean_floor_mask, wall_mask, self.config)
        if len(wall_contact_points) >= self.config.min_contact_columns:
            fit_points = np.vstack([top_candidates, wall_contact_points, wall_contact_points])
            top_center = np.median(wall_contact_points, axis=0)
        else:
            fit_points = top_candidates
            top_center = np.median(top_candidates, axis=0)
        top_line = _cap_y_of_x_line(
            _fit_line_y_of_x(fit_points),
            top_center.astype(np.float32),
            self.config.max_top_line_slope,
        )
        top_x_min = float(np.percentile(fit_points[:, 0], 2))
        top_x_max = float(np.percentile(fit_points[:, 0], 98))

        bottom_threshold = float(
            np.percentile(bottom_envelope[:, 1], self.config.bottom_band_percentile)
        )
        bottom_candidates = bottom_envelope[bottom_envelope[:, 1] >= bottom_threshold]
        if len(bottom_candidates) < 2:
            bottom_candidates = bottom_envelope
        bottom_center = np.median(bottom_candidates, axis=0)
        bottom_line = _cap_y_of_x_line(
            _fit_line_y_of_x(bottom_candidates),
            bottom_center.astype(np.float32),
            self.config.max_bottom_line_slope,
        )
        bottom_x_min = float(np.percentile(bottom_candidates[:, 0], 1))
        bottom_x_max = float(np.percentile(bottom_candidates[:, 0], 99))

        quad = np.stack(
            [
                _point_on_y_of_x_line(top_line, top_x_min),
                _point_on_y_of_x_line(top_line, top_x_max),
                _point_on_y_of_x_line(bottom_line, bottom_x_max),
                _point_on_y_of_x_line(bottom_line, bottom_x_min),
            ]
        )
        quad = _clip_quad(quad, width, height)

        vanishing_point: list[float] | None
        try:
            left_plane_line = _fit_line_x_of_y(np.stack([quad[3], quad[0]]))
            right_plane_line = _fit_line_x_of_y(np.stack([quad[2], quad[1]]))
            vp = _line_intersection(left_plane_line, right_plane_line)
            vanishing_point = [float(vp[0]), float(vp[1])]
        except RuntimeError:
            vanishing_point = None

        return PlaneEstimate(
            visible_floor_mask=clean_floor_mask,
            plane_mask=plane_mask,
            quad=quad,
            metadata={
                "mode": "auto",
                "contact_columns": int(len(wall_contact_points)),
                "top_threshold": top_threshold,
                "bottom_threshold": bottom_threshold,
                "vanishing_point": vanishing_point,
            },
        )
