from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.geometry import (
    FloorPlaneEstimator,
    GeometryConfig,
    _build_plane_mask,
    _clean_visible_floor_mask,
    _points_from_bottom_envelope,
)

LABEL_FRONTAL_WALL = 1
LABEL_LEFT_WALL = 2
LABEL_RIGHT_WALL = 3
LABEL_FLOOR = 4
LABEL_CEILING = 5


@dataclass(slots=True)
class FloorPlaneMethodSpec:
    name: str
    group: str
    requires_wall_mask: bool = False
    requires_layout: bool = False
    requires_image_rgb: bool = False
    description: str = ""


@dataclass(slots=True)
class FloorPlaneMethodOutput:
    construction_quad: np.ndarray | None
    frame_clipped_polygon: list[tuple[float, float]] | None
    homography: np.ndarray | None
    vanishing_point: np.ndarray | None
    status: str
    metadata: dict[str, Any]


@dataclass(slots=True)
class LineModel:
    point: np.ndarray
    direction: np.ndarray


METHOD_SPECS: tuple[FloorPlaneMethodSpec, ...] = (
    FloorPlaneMethodSpec(
        name="current_auto_quad",
        group="deployable",
        requires_wall_mask=True,
        description="Current FloorPlaneEstimator baseline with floor + merged wall mask.",
    ),
    FloorPlaneMethodSpec(
        name="mask_convex_quad",
        group="deployable",
        description="Convex-hull floor-only quad reconstruction.",
    ),
    FloorPlaneMethodSpec(
        name="mask_vp_quad",
        group="deployable",
        description="Floor-only vanishing-point quad from silhouette and side rays.",
    ),
    FloorPlaneMethodSpec(
        name="hybrid_mask_quad",
        group="deployable",
        requires_wall_mask=True,
        description="Auto-switch between stabilized floor-only VP quad and wall-contact quad.",
    ),
    FloorPlaneMethodSpec(
        name="wall_contact_quad",
        group="deployable",
        requires_wall_mask=True,
        description="Floor + merged wall contact stabilized back-boundary solver.",
    ),
    FloorPlaneMethodSpec(
        name="learned_geometry_quad",
        group="deployable",
        requires_wall_mask=True,
        description="Learned plane-geometry regressor from floor/wall masks plus heuristic candidates.",
    ),
    FloorPlaneMethodSpec(
        name="rgb_resnet_quad",
        group="deployable",
        requires_image_rgb=True,
        description="RGB-only ResNet student distilled from LSUN layout-plane teacher targets.",
    ),
    FloorPlaneMethodSpec(
        name="layout_plane_solver",
        group="oracle",
        requires_layout=True,
        description="Oracle solver using GT left/right/front room layout boundaries.",
    ),
    FloorPlaneMethodSpec(
        name="oracle_homography_fit",
        group="oracle",
        description="Upper bound from direct quad refinement against the full floor mask.",
    ),
)


def get_method_specs() -> tuple[FloorPlaneMethodSpec, ...]:
    return METHOD_SPECS


def get_method_spec(name: str) -> FloorPlaneMethodSpec:
    for spec in METHOD_SPECS:
        if spec.name == name:
            return spec
    raise KeyError(f"Unknown floor-plane method: {name}")


def polygon_to_mask(
    polygon: list[tuple[float, float]] | list[list[float]],
    width: int,
    height: int,
) -> np.ndarray:
    return _rasterize_polygon([(float(x_coord), float(y_coord)) for x_coord, y_coord in polygon], width, height)


def mask_metrics(pred_mask: np.ndarray, true_mask: np.ndarray) -> dict[str, float]:
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)
    intersection = int(np.logical_and(pred, true).sum())
    union = int(np.logical_or(pred, true).sum())
    pred_area = int(pred.sum())
    true_area = int(true.sum())
    precision = intersection / max(pred_area, 1)
    recall = intersection / max(true_area, 1)
    iou = intersection / max(union, 1)
    return {
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "intersection": intersection,
        "union": union,
        "pred_area": pred_area,
        "true_area": true_area,
    }


def quad_boundary_lines(quad: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "back": (quad[0], quad[1]),
        "right": (quad[1], quad[2]),
        "left": (quad[3], quad[0]),
    }


def point_to_line_distance(points: np.ndarray, line_points: tuple[np.ndarray, np.ndarray]) -> float:
    if points.size == 0:
        return float("nan")
    point_a, point_b = line_points
    line_coeffs = _line_coefficients(point_a, point_b)
    numerator = np.abs(points[:, 0] * line_coeffs[0] + points[:, 1] * line_coeffs[1] + line_coeffs[2])
    denominator = math.hypot(float(line_coeffs[0]), float(line_coeffs[1]))
    if denominator < 1e-8:
        return float("inf")
    return float(np.mean(numerator / denominator))


def _ensure_mask_u8(mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return np.zeros((1, 1), dtype=np.uint8)
    mask_array = np.asarray(mask)
    if mask_array.ndim != 2:
        raise ValueError("Expected a 2D mask.")
    return (mask_array > 0).astype(np.uint8) * 255


def _prepare_plane_floor_mask(floor_mask: np.ndarray, geometry_config: GeometryConfig) -> np.ndarray:
    clean_floor = _clean_visible_floor_mask(floor_mask, geometry_config)
    if not clean_floor.any():
        return floor_mask
    plane_mask = _build_plane_mask(clean_floor, geometry_config)
    return plane_mask if plane_mask.any() else clean_floor


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector.astype(np.float64)
    return vector.astype(np.float64) / norm


def _fit_line(points: np.ndarray) -> LineModel | None:
    if points.shape[0] < 2:
        return None
    fitted = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
    direction = np.asarray([float(fitted[0]), float(fitted[1])], dtype=np.float64)
    point = np.asarray([float(fitted[2]), float(fitted[3])], dtype=np.float64)
    return LineModel(point=point, direction=_normalize(direction))


def _line_from_segment(point_a: np.ndarray, point_b: np.ndarray) -> LineModel | None:
    direction = point_b.astype(np.float64) - point_a.astype(np.float64)
    if np.linalg.norm(direction) < 1e-6:
        return None
    return LineModel(point=point_a.astype(np.float64), direction=_normalize(direction))


def _line_intersection(line_a: LineModel, line_b: LineModel) -> tuple[float, float] | None:
    matrix = np.asarray(
        [
            [line_a.direction[0], -line_b.direction[0]],
            [line_a.direction[1], -line_b.direction[1]],
        ],
        dtype=np.float64,
    )
    rhs = line_b.point - line_a.point
    determinant = float(np.linalg.det(matrix))
    if abs(determinant) < 1e-8:
        return None
    t_value = np.linalg.solve(matrix, rhs)[0]
    intersection = line_a.point + t_value * line_a.direction
    return float(intersection[0]), float(intersection[1])


def _line_to_x_of_y(line: LineModel) -> np.ndarray:
    if abs(line.direction[1]) < 1e-8:
        return np.asarray([1.0, 0.0, -float(line.point[0])], dtype=np.float32)
    slope = float(line.direction[0] / line.direction[1])
    intercept = float(line.point[0] - slope * line.point[1])
    return np.asarray([1.0, -slope, -intercept], dtype=np.float32)


def _line_intersection_with_y(line: np.ndarray, y_value: float) -> tuple[float, float] | None:
    if abs(float(line[0])) < 1e-8:
        return None
    x_value = float((-line[1] * y_value - line[2]) / line[0])
    return float(x_value), float(y_value)


def _point_on_y_of_x_line(line: np.ndarray, x_value: float) -> np.ndarray:
    return np.asarray([float(x_value), float(line[0] * x_value + line[2])], dtype=np.float32)


def _intersection_yx_with_xy(line_x_of_y: np.ndarray, line_y_of_x: np.ndarray) -> tuple[float, float] | None:
    point = np.cross(line_x_of_y.astype(np.float64), line_y_of_x.astype(np.float64))
    if abs(float(point[2])) < 1e-8:
        return None
    point_xy = point[:2] / point[2]
    return float(point_xy[0]), float(point_xy[1])


def _fit_line_x_of_y(points: np.ndarray) -> np.ndarray | None:
    if points.shape[0] < 2:
        return None
    x_values = points[:, 0].astype(np.float64)
    y_values = points[:, 1].astype(np.float64)
    weights = y_values - y_values.min() + 1.0
    for _ in range(2):
        slope, intercept = np.polyfit(y_values, x_values, 1, w=weights)
        residual = np.abs((slope * y_values + intercept) - x_values)
        keep = residual <= max(4.0, float(np.percentile(residual, 85.0)))
        x_values = x_values[keep]
        y_values = y_values[keep]
        weights = weights[keep]
        if x_values.size < 2:
            break
    if x_values.size < 2:
        return None
    slope, intercept = np.polyfit(y_values, x_values, 1, w=weights)
    return np.asarray([1.0, -slope, -intercept], dtype=np.float32)


def _fit_line_y_of_x(points: np.ndarray, max_abs_slope: float) -> np.ndarray | None:
    if points.shape[0] < 2:
        return None
    x_values = points[:, 0].astype(np.float64)
    y_values = points[:, 1].astype(np.float64)
    weights = np.ones_like(x_values)
    for _ in range(2):
        slope, intercept = np.polyfit(x_values, y_values, 1, w=weights)
        residual = np.abs((slope * x_values + intercept) - y_values)
        keep = residual <= max(4.0, float(np.percentile(residual, 85.0)))
        x_values = x_values[keep]
        y_values = y_values[keep]
        weights = weights[keep]
        if x_values.size < 2:
            break
    if x_values.size < 2:
        return None
    slope, intercept = np.polyfit(x_values, y_values, 1, w=weights)
    slope = float(np.clip(slope, -max_abs_slope, max_abs_slope))
    intercept = float(np.median(y_values) - slope * np.median(x_values))
    return np.asarray([slope, -1.0, intercept], dtype=np.float32)


def _points_from_top_envelope(mask: np.ndarray) -> np.ndarray:
    points: list[tuple[float, float]] = []
    for x_coord in np.where(mask.any(axis=0))[0]:
        y_coords = np.where(mask[:, x_coord] > 0)[0]
        if y_coords.size:
            points.append((float(x_coord), float(y_coords.min())))
    if not points:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def _row_spans(mask: np.ndarray) -> np.ndarray:
    spans: list[tuple[float, float, float]] = []
    for y_coord in np.where(mask.any(axis=1))[0]:
        x_coords = np.where(mask[y_coord] > 0)[0]
        if x_coords.size:
            spans.append((float(y_coord), float(x_coords.min()), float(x_coords.max())))
    if not spans:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(spans, dtype=np.float32)


def _wall_contact_points(floor_mask: np.ndarray, wall_mask: np.ndarray) -> np.ndarray:
    height, width = floor_mask.shape
    dilation_size = max(9, int(round(max(height, width) * 0.03)))
    if dilation_size % 2 == 0:
        dilation_size += 1
    kernel = np.ones((dilation_size, dilation_size), dtype=np.uint8)
    wall_near_floor = cv2.dilate((wall_mask > 0).astype(np.uint8) * 255, kernel, iterations=1) > 0
    contact = (floor_mask > 0) & wall_near_floor
    points: list[tuple[float, float]] = []
    for x_coord in np.where(contact.any(axis=0))[0]:
        y_coords = np.where(contact[:, x_coord])[0]
        if y_coords.size:
            points.append((float(x_coord), float(y_coords.min())))
    if not points:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def _approx_floor_polygon(floor_mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(floor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for epsilon_ratio in (0.005, 0.01, 0.015, 0.02, 0.03):
        approx = cv2.approxPolyDP(hull, epsilon_ratio * perimeter, True).reshape(-1, 2)
        if 3 <= approx.shape[0] <= 6:
            return approx.astype(np.float32)
    return hull.reshape(-1, 2).astype(np.float32)


def _min_area_rect_quad(floor_mask: np.ndarray) -> np.ndarray | None:
    y_coords, x_coords = np.nonzero(floor_mask)
    if x_coords.size < 16:
        return None
    points = np.column_stack([x_coords, y_coords]).astype(np.float32)
    rect = cv2.minAreaRect(points)
    return cv2.boxPoints(rect).astype(np.float32)


def _band_extents_quad(floor_mask: np.ndarray) -> np.ndarray | None:
    y_coords, x_coords = np.nonzero(floor_mask)
    if x_coords.size < 32:
        return None
    top_y = int(np.percentile(y_coords, 12.0))
    bottom_y = int(np.percentile(y_coords, 92.0))
    top_band = floor_mask[max(0, top_y - 3) : min(floor_mask.shape[0], top_y + 4), :]
    bottom_band = floor_mask[max(0, bottom_y - 3) : min(floor_mask.shape[0], bottom_y + 4), :]
    top_cols = np.nonzero(top_band.any(axis=0))[0]
    bottom_cols = np.nonzero(bottom_band.any(axis=0))[0]
    if top_cols.size < 2 or bottom_cols.size < 2:
        return None
    return np.asarray(
        [
            [float(top_cols.min()), float(top_y)],
            [float(top_cols.max()), float(top_y)],
            [float(bottom_cols.max()), float(bottom_y)],
            [float(bottom_cols.min()), float(bottom_y)],
        ],
        dtype=np.float32,
    )


def _boundary_points(layout: np.ndarray, src_label: int, dst_label: int) -> np.ndarray:
    src_mask = layout == src_label
    dst_mask = layout == dst_label
    if not src_mask.any() or not dst_mask.any():
        return np.empty((0, 2), dtype=np.float32)

    kernel = np.ones((3, 3), dtype=np.uint8)
    src_adjacent = cv2.dilate(src_mask.astype(np.uint8), kernel, iterations=1) > 0
    dst_adjacent = cv2.dilate(dst_mask.astype(np.uint8), kernel, iterations=1) > 0
    boundary = src_mask & dst_adjacent | (dst_mask & src_adjacent)
    y_coords, x_coords = np.nonzero(boundary)
    if x_coords.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.column_stack([x_coords, y_coords]).astype(np.float32)


def _sample_boundary_by_rows(
    points: np.ndarray,
    x_mode: str,
    y_percentile_low: float,
    y_percentile_high: float,
) -> np.ndarray:
    if points.shape[0] < 8:
        return points.astype(np.float32)
    y_low = np.percentile(points[:, 1], y_percentile_low)
    y_high = np.percentile(points[:, 1], y_percentile_high)
    filtered = points[(points[:, 1] >= y_low) & (points[:, 1] <= y_high)]
    if filtered.shape[0] < 8:
        filtered = points
    y_values = np.unique(np.round(filtered[:, 1]).astype(np.int32))
    sampled: list[list[float]] = []
    rounded_y = np.round(filtered[:, 1]).astype(np.int32)
    for y_value in y_values:
        row_points = filtered[rounded_y == y_value]
        if row_points.shape[0] == 0:
            continue
        x_value = float(row_points[:, 0].min() if x_mode == "min" else row_points[:, 0].max())
        sampled.append([x_value, float(y_value)])
    return np.asarray(sampled, dtype=np.float32) if sampled else points.astype(np.float32)


def _sample_boundary_by_cols(
    points: np.ndarray,
    y_mode: str,
    x_percentile_low: float,
    x_percentile_high: float,
) -> np.ndarray:
    if points.shape[0] < 8:
        return points.astype(np.float32)
    x_low = np.percentile(points[:, 0], x_percentile_low)
    x_high = np.percentile(points[:, 0], x_percentile_high)
    filtered = points[(points[:, 0] >= x_low) & (points[:, 0] <= x_high)]
    if filtered.shape[0] < 8:
        filtered = points
    x_values = np.unique(np.round(filtered[:, 0]).astype(np.int32))
    sampled: list[list[float]] = []
    rounded_x = np.round(filtered[:, 0]).astype(np.int32)
    for x_value in x_values:
        col_points = filtered[rounded_x == x_value]
        if col_points.shape[0] == 0:
            continue
        y_value = float(col_points[:, 1].min() if y_mode == "min" else col_points[:, 1].max())
        sampled.append([float(x_value), y_value])
    return np.asarray(sampled, dtype=np.float32) if sampled else points.astype(np.float32)


def _order_quad(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    summed = pts[:, 0] + pts[:, 1]
    diff = pts[:, 0] - pts[:, 1]
    top_left = pts[int(np.argmin(summed))]
    bottom_right = pts[int(np.argmax(summed))]
    top_right = pts[int(np.argmax(diff))]
    bottom_left = pts[int(np.argmin(diff))]
    ordered = np.asarray([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)
    if len({tuple(point.tolist()) for point in ordered}) < 4:
        by_y = pts[np.argsort(pts[:, 1])]
        top = by_y[:2][np.argsort(by_y[:2, 0])]
        bottom = by_y[2:][np.argsort(by_y[2:, 0])]
        ordered = np.asarray([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)
    return ordered


def _is_convex_quad(quad: np.ndarray) -> bool:
    pts = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    cross_signs: list[float] = []
    for idx in range(4):
        point_a = pts[idx]
        point_b = pts[(idx + 1) % 4]
        point_c = pts[(idx + 2) % 4]
        cross = np.cross(point_b - point_a, point_c - point_b)
        cross_signs.append(float(cross))
    has_positive = any(value > 1e-5 for value in cross_signs)
    has_negative = any(value < -1e-5 for value in cross_signs)
    return not (has_positive and has_negative)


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


def _clip_polygon_to_frame(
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


def _rasterize_polygon(polygon: list[tuple[float, float]], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(polygon) < 3:
        return mask
    polygon_int = np.round(np.asarray(polygon, dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [polygon_int], 1)
    return mask


def _polygon_area(points: np.ndarray) -> float:
    if points.shape[0] < 3:
        return 0.0
    return 0.5 * float(
        np.dot(points[:, 0], np.roll(points[:, 1], -1))
        - np.dot(points[:, 1], np.roll(points[:, 0], -1))
    )


def _quad_vanishing_point(quad: np.ndarray) -> np.ndarray | None:
    left_line = _line_coefficients(quad[3], quad[0])
    right_line = _line_coefficients(quad[2], quad[1])
    intersection = np.cross(left_line, right_line)
    if abs(float(intersection[2])) < 1e-8:
        return None
    return (intersection[:2] / intersection[2]).astype(np.float32)


def _line_coefficients(point_a: np.ndarray, point_b: np.ndarray) -> np.ndarray:
    x1, y1 = float(point_a[0]), float(point_a[1])
    x2, y2 = float(point_b[0]), float(point_b[1])
    return np.asarray([y1 - y2, x2 - x1, x1 * y2 - x2 * y1], dtype=np.float32)


def _extend_segment_for_canvas(
    point_a: np.ndarray,
    point_b: np.ndarray,
    width: int,
    height: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    direction = point_b.astype(np.float64) - point_a.astype(np.float64)
    if np.linalg.norm(direction) < 1e-6:
        point = np.round(point_a).astype(np.int32)
        return (int(point[0]), int(point[1])), (int(point[0]), int(point[1]))
    direction = direction / np.linalg.norm(direction)
    scale = max(width, height) * 2.0
    start = point_a.astype(np.float64) - direction * scale
    end = point_a.astype(np.float64) + direction * scale
    start_int = np.round(start).astype(np.int32)
    end_int = np.round(end).astype(np.int32)
    return (int(start_int[0]), int(start_int[1])), (int(end_int[0]), int(end_int[1]))


def _floor_boundary_samples(floor_mask: np.ndarray) -> dict[str, np.ndarray]:
    spans = _row_spans(floor_mask)
    left_points = np.column_stack([spans[:, 1], spans[:, 0]]) if spans.size else np.empty((0, 2), dtype=np.float32)
    right_points = np.column_stack([spans[:, 2], spans[:, 0]]) if spans.size else np.empty((0, 2), dtype=np.float32)
    top_points = _points_from_top_envelope(floor_mask)
    return {
        "left": left_points.astype(np.float32),
        "right": right_points.astype(np.float32),
        "back": top_points.astype(np.float32),
    }


def _fit_side_lines(
    floor_mask: np.ndarray,
    geometry_config: GeometryConfig,
    start_ratio: float,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, float]:
    spans = _row_spans(floor_mask)
    if spans.shape[0] < 10:
        return None, None, spans, 0.0
    y_min = float(spans[:, 0].min())
    y_max = float(spans[:, 0].max())
    start_y = y_min + start_ratio * (y_max - y_min)
    side_spans = spans[spans[:, 0] >= start_y]
    if side_spans.shape[0] < 8:
        side_spans = spans
    left_line = _fit_line_x_of_y(np.column_stack([side_spans[:, 1], side_spans[:, 0]]))
    right_line = _fit_line_x_of_y(np.column_stack([side_spans[:, 2], side_spans[:, 0]]))
    return left_line, right_line, spans, start_y


def _fit_stabilized_back_line(
    floor_mask: np.ndarray,
    geometry_config: GeometryConfig,
    contact_points: np.ndarray | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    top_envelope = _points_from_top_envelope(floor_mask)
    if top_envelope.shape[0] < 8:
        return None, {"error": "not_enough_top_points"}

    contact_points = (
        np.asarray(contact_points, dtype=np.float32).reshape(-1, 2)
        if contact_points is not None and contact_points.size
        else np.empty((0, 2), dtype=np.float32)
    )
    top_points_source = top_envelope
    if contact_points.shape[0] >= max(8, geometry_config.min_contact_columns // 2):
        top_points_source = np.vstack([top_envelope, contact_points])

    thresholds = [
        max(8.0, geometry_config.top_band_percentile - 10.0),
        geometry_config.top_band_percentile,
        min(82.0, geometry_config.top_band_percentile + 10.0),
    ]

    best_line: np.ndarray | None = None
    best_meta: dict[str, Any] = {}
    best_score = float("inf")

    for threshold in thresholds:
        threshold_y = float(np.percentile(top_points_source[:, 1], threshold))
        top_points = top_envelope[top_envelope[:, 1] <= threshold_y]
        if top_points.shape[0] < 8:
            top_points = top_envelope
        candidate_point_sets = [top_points]
        if contact_points.shape[0] >= max(8, geometry_config.min_contact_columns // 2):
            candidate_point_sets.append(np.vstack([top_points, contact_points, contact_points]))
            candidate_point_sets.append(np.vstack([top_points, top_points, contact_points]))

        for fit_points in candidate_point_sets:
            line = _fit_line_y_of_x(fit_points, max_abs_slope=geometry_config.max_top_line_slope)
            if line is None:
                continue

            support_errors: list[float] = []
            top_error = point_to_line_distance(top_points, (_point_on_y_of_x_line(line, 0.0), _point_on_y_of_x_line(line, 1.0)))
            support_errors.append(top_error)
            contact_error = float("nan")
            if contact_points.shape[0] >= 8:
                contact_error = point_to_line_distance(
                    contact_points,
                    (_point_on_y_of_x_line(line, 0.0), _point_on_y_of_x_line(line, 1.0)),
                )
                support_errors.append(0.8 * contact_error)

            score = float(np.nanmean(support_errors))
            if score < best_score:
                best_score = score
                best_line = line
                best_meta = {
                    "top_threshold_y": threshold_y,
                    "top_support_error": float(top_error),
                    "contact_support_error": None if math.isnan(contact_error) else float(contact_error),
                    "contact_points": int(contact_points.shape[0]),
                    "fit_points": int(fit_points.shape[0]),
                }

    if best_line is None:
        return None, {"error": "top_fit_failed"}
    return best_line, best_meta


def _fit_stabilized_bottom_line(
    floor_mask: np.ndarray,
    geometry_config: GeometryConfig,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    bottom_envelope = _points_from_bottom_envelope(floor_mask)
    if bottom_envelope.shape[0] < 8:
        return None, {"error": "not_enough_bottom_points"}

    thresholds = [
        max(52.0, geometry_config.bottom_band_percentile - 12.0),
        geometry_config.bottom_band_percentile,
        min(98.0, geometry_config.bottom_band_percentile + 10.0),
    ]
    best_line: np.ndarray | None = None
    best_meta: dict[str, Any] = {}
    best_score = float("inf")

    for threshold in thresholds:
        threshold_y = float(np.percentile(bottom_envelope[:, 1], threshold))
        bottom_points = bottom_envelope[bottom_envelope[:, 1] >= threshold_y]
        if bottom_points.shape[0] < 8:
            bottom_points = bottom_envelope
        line = _fit_line_y_of_x(bottom_points, max_abs_slope=geometry_config.max_bottom_line_slope)
        if line is None:
            continue
        error = point_to_line_distance(
            bottom_points,
            (_point_on_y_of_x_line(line, 0.0), _point_on_y_of_x_line(line, 1.0)),
        )
        if error < best_score:
            best_score = error
            best_line = line
            best_meta = {
                "bottom_threshold_y": threshold_y,
                "bottom_support_error": float(error),
                "bottom_points": int(bottom_points.shape[0]),
            }

    if best_line is None:
        return None, {"error": "bottom_fit_failed"}
    return best_line, best_meta


def _quad_bottom_line(quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return quad[3], quad[2]


def _candidate_quality_score(
    quad: np.ndarray | None,
    plane_floor_mask: np.ndarray,
    visible_floor_mask: np.ndarray,
    wall_mask: np.ndarray | None,
    metadata: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    if quad is None:
        return -1e9, metadata

    output = _build_output_from_quad(quad, plane_floor_mask.shape[1], plane_floor_mask.shape[0], metadata={})
    if output.status != "ok" or output.frame_clipped_polygon is None or output.construction_quad is None:
        return -1e9, metadata | {"candidate_status": output.status}

    pred_mask = _rasterize_polygon(
        output.frame_clipped_polygon,
        plane_floor_mask.shape[1],
        plane_floor_mask.shape[0],
    )
    plane_metrics = mask_metrics(pred_mask, (plane_floor_mask > 0).astype(np.uint8))
    visible_metrics = mask_metrics(pred_mask, (visible_floor_mask > 0).astype(np.uint8))
    boundary_samples = _floor_boundary_samples(plane_floor_mask)
    boundary_lines = quad_boundary_lines(output.construction_quad)
    back_error = point_to_line_distance(boundary_samples["back"], boundary_lines["back"])
    left_error = point_to_line_distance(boundary_samples["left"], boundary_lines["left"])
    right_error = point_to_line_distance(boundary_samples["right"], boundary_lines["right"])
    bottom_envelope = _points_from_bottom_envelope(plane_floor_mask)
    bottom_error = point_to_line_distance(bottom_envelope, _quad_bottom_line(output.construction_quad))
    contact_points = (
        _wall_contact_points(visible_floor_mask, wall_mask)
        if wall_mask is not None
        else np.empty((0, 2), dtype=np.float32)
    )
    contact_error = (
        point_to_line_distance(contact_points, boundary_lines["back"])
        if contact_points.shape[0] >= max(8, 3)
        else 0.0
    )

    top_width = float(np.linalg.norm(output.construction_quad[1] - output.construction_quad[0]))
    bottom_width = float(np.linalg.norm(output.construction_quad[2] - output.construction_quad[3]))
    width_ratio = top_width / max(bottom_width, 1e-3)
    width_penalty = max(0.0, width_ratio - 0.92) * 1.5

    vp_penalty = 0.0
    if output.vanishing_point is None or not np.isfinite(output.vanishing_point).all():
        vp_penalty = 0.2
    else:
        top_y = float(np.mean(output.construction_quad[:2, 1]))
        if float(output.vanishing_point[1]) >= top_y:
            vp_penalty += 0.15 + 0.0008 * (float(output.vanishing_point[1]) - top_y)

    score = (
        3.4 * plane_metrics["iou"]
        + 1.2 * visible_metrics["recall"]
        + 0.35 * plane_metrics["precision"]
        - 0.0038 * min(back_error, 120.0)
        - 0.0018 * min(bottom_error, 120.0)
        - 0.0015 * min((left_error + right_error) * 0.5, 120.0)
        - 0.0012 * min(contact_error, 120.0)
        - width_penalty
        - vp_penalty
    )
    return float(score), metadata | {
        "quality_score": float(score),
        "plane_iou_proxy": float(plane_metrics["iou"]),
        "plane_precision_proxy": float(plane_metrics["precision"]),
        "visible_recall_proxy": float(visible_metrics["recall"]),
        "back_error_proxy": float(back_error),
        "bottom_error_proxy": float(bottom_error),
        "left_error_proxy": float(left_error),
        "right_error_proxy": float(right_error),
        "contact_error_proxy": float(contact_error),
        "top_width_ratio": float(width_ratio),
    }


def _build_output_from_quad(
    quad: np.ndarray | None,
    width: int,
    height: int,
    metadata: dict[str, Any] | None = None,
) -> FloorPlaneMethodOutput:
    metadata = metadata or {}
    if quad is None:
        return FloorPlaneMethodOutput(
            construction_quad=None,
            frame_clipped_polygon=None,
            homography=None,
            vanishing_point=None,
            status="failed",
            metadata=metadata,
        )

    quad_array = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if quad_array.shape != (4, 2) or not np.isfinite(quad_array).all():
        return FloorPlaneMethodOutput(None, None, None, None, "failed", metadata | {"error": "invalid_quad_shape"})

    ordered_quad = _order_quad(quad_array)
    if not _is_convex_quad(ordered_quad):
        return FloorPlaneMethodOutput(None, None, None, None, "failed", metadata | {"error": "non_convex_quad"})

    if np.any(np.abs(ordered_quad[:, 0]) > width * 4.0) or np.any(np.abs(ordered_quad[:, 1]) > height * 4.0):
        return FloorPlaneMethodOutput(None, None, None, None, "failed", metadata | {"error": "quad_out_of_bounds"})

    clipped_polygon = _clip_polygon_to_frame(
        [(float(x_coord), float(y_coord)) for x_coord, y_coord in ordered_quad],
        width,
        height,
    )
    if len(clipped_polygon) < 3:
        return FloorPlaneMethodOutput(None, None, None, None, "failed", metadata | {"error": "empty_clipped_polygon"})

    clipped_area = abs(_polygon_area(np.asarray(clipped_polygon, dtype=np.float32)))
    if clipped_area < 32.0:
        return FloorPlaneMethodOutput(None, None, None, None, "failed", metadata | {"error": "tiny_clipped_polygon"})

    homography = cv2.getPerspectiveTransform(
        np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32),
        ordered_quad.astype(np.float32),
    )
    return FloorPlaneMethodOutput(
        construction_quad=ordered_quad,
        frame_clipped_polygon=clipped_polygon,
        homography=homography.astype(np.float32),
        vanishing_point=_quad_vanishing_point(ordered_quad),
        status="ok",
        metadata=metadata,
    )


def _current_auto_quad(
    floor_mask: np.ndarray,
    wall_mask: np.ndarray | None,
    geometry_config: GeometryConfig,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if wall_mask is None:
        return None, {"error": "wall_mask_required"}
    estimator = FloorPlaneEstimator(geometry_config)
    try:
        plane = estimator.estimate(visible_floor_mask=floor_mask, wall_mask=wall_mask)
    except RuntimeError as exc:
        return None, {"error": str(exc)}
    return plane.quad.astype(np.float32), dict(plane.metadata)


def _mask_convex_quad(floor_mask: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
    polygon = _approx_floor_polygon(floor_mask)
    if polygon.shape[0] < 3:
        return None, {"error": "not_enough_polygon_points"}

    segments: list[tuple[int, int, np.ndarray, float]] = []
    for index in range(polygon.shape[0]):
        point_a = polygon[index]
        point_b = polygon[(index + 1) % polygon.shape[0]]
        midpoint = 0.5 * (point_a + point_b)
        length = float(np.linalg.norm(point_b - point_a))
        segments.append((index, (index + 1) % polygon.shape[0], midpoint, length))

    top_segment = min(segments, key=lambda item: (item[2][1], -item[3]))
    bottom_segment = max(segments, key=lambda item: (item[2][1], item[3]))
    left_segment = min(segments, key=lambda item: (item[2][0], -item[3]))
    right_segment = max(segments, key=lambda item: (item[2][0], item[3]))

    top_line = _line_from_segment(polygon[top_segment[0]], polygon[top_segment[1]])
    bottom_line = _line_from_segment(polygon[bottom_segment[0]], polygon[bottom_segment[1]])
    left_line = _line_from_segment(polygon[left_segment[0]], polygon[left_segment[1]])
    right_line = _line_from_segment(polygon[right_segment[0]], polygon[right_segment[1]])
    if top_line is None or bottom_line is None or left_line is None or right_line is None:
        return None, {"error": "segment_fit_failed"}

    intersections = [
        _line_intersection(left_line, top_line),
        _line_intersection(right_line, top_line),
        _line_intersection(right_line, bottom_line),
        _line_intersection(left_line, bottom_line),
    ]
    if any(point is None for point in intersections):
        return None, {"error": "parallel_edges"}
    return np.asarray(intersections, dtype=np.float32), {"polygon_vertices": int(polygon.shape[0])}


def _mask_vp_quad(
    floor_mask: np.ndarray,
    geometry_config: GeometryConfig,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    left_line, right_line, spans, start_y = _fit_side_lines(
        floor_mask,
        geometry_config,
        start_ratio=0.22,
    )
    if spans.shape[0] < 10:
        return None, {"error": "not_enough_rows"}
    if left_line is None or right_line is None:
        return None, {"error": "side_fit_failed"}
    top_line, top_meta = _fit_stabilized_back_line(floor_mask, geometry_config)
    if top_line is None:
        return None, top_meta

    top_left = _intersection_yx_with_xy(left_line, top_line)
    top_right = _intersection_yx_with_xy(right_line, top_line)
    if top_left is None or top_right is None:
        return None, {"error": "top_intersection_failed"}

    bottom_line, bottom_meta = _fit_stabilized_bottom_line(floor_mask, geometry_config)
    if bottom_line is None:
        return None, bottom_meta

    bottom_left = _intersection_yx_with_xy(left_line, bottom_line)
    bottom_right = _intersection_yx_with_xy(right_line, bottom_line)
    if bottom_left is None or bottom_right is None:
        return None, {"error": "bottom_projection_failed"}

    return np.asarray([top_left, top_right, bottom_right, bottom_left], dtype=np.float32), {
        "start_y": start_y,
        **top_meta,
        **bottom_meta,
    }


def _wall_contact_quad(
    floor_mask: np.ndarray,
    wall_mask: np.ndarray | None,
    geometry_config: GeometryConfig,
    visible_floor_mask: np.ndarray | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if wall_mask is None:
        return None, {"error": "wall_mask_required"}
    left_line, right_line, spans, start_y = _fit_side_lines(
        floor_mask,
        geometry_config,
        start_ratio=0.20,
    )
    if spans.shape[0] < 10:
        return None, {"error": "not_enough_rows"}
    if left_line is None or right_line is None:
        return None, {"error": "side_fit_failed"}

    contact_source_mask = visible_floor_mask if visible_floor_mask is not None else floor_mask
    contact_points = _wall_contact_points(contact_source_mask, wall_mask)
    top_line, top_meta = _fit_stabilized_back_line(
        floor_mask,
        geometry_config,
        contact_points=contact_points,
    )
    if top_line is None:
        return None, top_meta

    top_left = _intersection_yx_with_xy(left_line, top_line)
    top_right = _intersection_yx_with_xy(right_line, top_line)
    if top_left is None or top_right is None:
        return None, {"error": "top_intersection_failed"}

    bottom_line, bottom_meta = _fit_stabilized_bottom_line(floor_mask, geometry_config)
    if bottom_line is None:
        return None, bottom_meta

    bottom_left = _intersection_yx_with_xy(left_line, bottom_line)
    bottom_right = _intersection_yx_with_xy(right_line, bottom_line)
    if bottom_left is None or bottom_right is None:
        return None, {"error": "bottom_projection_failed"}

    return np.asarray([top_left, top_right, bottom_right, bottom_left], dtype=np.float32), {
        "contact_points": int(contact_points.shape[0]),
        "start_y": start_y,
        **top_meta,
        **bottom_meta,
    }


def _hybrid_mask_quad(
    plane_floor_mask: np.ndarray,
    visible_floor_mask: np.ndarray,
    wall_mask: np.ndarray | None,
    geometry_config: GeometryConfig,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    candidates: list[tuple[str, np.ndarray | None, dict[str, Any]]] = []

    vp_quad, vp_meta = _mask_vp_quad(plane_floor_mask, geometry_config)
    candidates.append(("mask_vp_quad", vp_quad, vp_meta))

    if wall_mask is not None:
        wall_quad, wall_meta = _wall_contact_quad(
            plane_floor_mask,
            wall_mask,
            geometry_config,
            visible_floor_mask=visible_floor_mask,
        )
        candidates.append(("wall_contact_quad", wall_quad, wall_meta))

    best_name: str | None = None
    best_quad: np.ndarray | None = None
    best_metadata: dict[str, Any] = {"error": "all_candidates_failed"}
    best_score = -1e9
    scored_candidates: list[dict[str, Any]] = []

    for candidate_name, candidate_quad, candidate_meta in candidates:
        score, scored_meta = _candidate_quality_score(
            quad=candidate_quad,
            plane_floor_mask=plane_floor_mask,
            visible_floor_mask=visible_floor_mask,
            wall_mask=wall_mask,
            metadata=candidate_meta | {"candidate_method": candidate_name},
        )
        scored_candidates.append(scored_meta)
        if score > best_score:
            best_score = score
            best_name = candidate_name
            best_quad = candidate_quad
            best_metadata = scored_meta

    if best_quad is None and wall_mask is not None:
        fallback_quad, fallback_meta = _current_auto_quad(visible_floor_mask, wall_mask, geometry_config)
        if fallback_quad is not None:
            best_quad = fallback_quad
            best_name = "current_auto_quad_fallback"
            best_metadata = fallback_meta | {"selected_candidate": best_name, "candidate_scores": scored_candidates}

    if best_quad is None:
        return None, best_metadata | {"selected_candidate": None, "candidate_scores": scored_candidates}

    return best_quad, best_metadata | {
        "selected_candidate": best_name,
        "candidate_scores": scored_candidates,
    }


def _learned_geometry_quad(
    floor_mask: np.ndarray,
    wall_mask: np.ndarray | None,
    geometry_config: GeometryConfig,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if wall_mask is None:
        return None, {"error": "wall_mask_required"}
    from app.floor_plane_learning import predict_floor_plane_quad

    return predict_floor_plane_quad(
        floor_mask=floor_mask,
        wall_mask=wall_mask,
        geometry_config=geometry_config,
    )


def _rgb_resnet_quad(
    image_rgb: np.ndarray | None,
    floor_mask: np.ndarray,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if image_rgb is None:
        return None, {"error": "image_rgb_required"}
    from app.floor_plane_rgb_learning import predict_rgb_floor_plane_quad

    return predict_rgb_floor_plane_quad(image_rgb=image_rgb, floor_mask=floor_mask)


def _layout_plane_solver(layout_labels: np.ndarray | None) -> tuple[np.ndarray | None, dict[str, Any]]:
    if layout_labels is None:
        return None, {"error": "layout_required"}
    from app.lsun_layout_to_quad_experiment import _estimate_floor_quad

    quad, selected_candidate, candidate_metrics = _estimate_floor_quad(layout_labels.astype(np.uint8))
    if quad is None:
        return None, {"error": "lsun_layout_solver_failed"}
    return np.asarray(quad, dtype=np.float32), {
        "selected_candidate": selected_candidate,
        "candidate_metrics": candidate_metrics,
    }


def _oracle_score_quad(
    quad: np.ndarray,
    floor_mask: np.ndarray,
    boundary_samples: dict[str, np.ndarray],
) -> float:
    output = _build_output_from_quad(quad, floor_mask.shape[1], floor_mask.shape[0], metadata={})
    if output.status != "ok" or output.frame_clipped_polygon is None or output.construction_quad is None:
        return -1.0
    pred_mask = _rasterize_polygon(output.frame_clipped_polygon, floor_mask.shape[1], floor_mask.shape[0])
    metrics = mask_metrics(pred_mask, (floor_mask > 0).astype(np.uint8))
    lines = quad_boundary_lines(output.construction_quad)
    boundary_error = 0.0
    for boundary_name in ("left", "right", "back"):
        boundary_error += point_to_line_distance(boundary_samples[boundary_name], lines[boundary_name])
    boundary_error /= 3.0
    return float(metrics["iou"] - 0.0015 * min(boundary_error, 120.0))


def _oracle_neighbor_quads(quad: np.ndarray, step: float) -> list[np.ndarray]:
    neighbors: list[np.ndarray] = []
    for point_index in range(4):
        for axis in range(2):
            for delta in (-step, step):
                candidate = quad.copy().astype(np.float32)
                candidate[point_index, axis] += delta
                neighbors.append(candidate)
    for delta in (-step, step):
        candidate = quad.copy().astype(np.float32)
        candidate[[0, 1], 1] += delta
        neighbors.append(candidate)
        candidate = quad.copy().astype(np.float32)
        candidate[[2, 3], 1] += delta
        neighbors.append(candidate)
        candidate = quad.copy().astype(np.float32)
        candidate[[0, 3], 0] += delta
        neighbors.append(candidate)
        candidate = quad.copy().astype(np.float32)
        candidate[[1, 2], 0] += delta
        neighbors.append(candidate)
    return neighbors


def _oracle_homography_fit(
    floor_mask: np.ndarray,
    geometry_config: GeometryConfig,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    scale = 1.0
    work_mask = floor_mask
    max_side = float(max(floor_mask.shape[0], floor_mask.shape[1]))
    if max_side > 1024.0:
        scale = 1024.0 / max_side
        work_mask = cv2.resize(
            floor_mask,
            (max(2, int(round(floor_mask.shape[1] * scale))), max(2, int(round(floor_mask.shape[0] * scale)))),
            interpolation=cv2.INTER_NEAREST,
        )

    seeds: list[np.ndarray] = []
    for seed_quad in (
        _mask_convex_quad(work_mask)[0],
        _mask_vp_quad(work_mask, geometry_config)[0],
        _min_area_rect_quad(work_mask),
        _band_extents_quad(work_mask),
    ):
        if seed_quad is not None:
            seeds.append(seed_quad.astype(np.float32))
    if not seeds:
        return None, {"error": "no_seed_quad"}

    boundary_samples = _floor_boundary_samples(work_mask)
    best_quad: np.ndarray | None = None
    best_score = -1.0
    best_seed_index = -1
    for seed_index, seed_quad in enumerate(seeds):
        score = _oracle_score_quad(seed_quad, work_mask, boundary_samples)
        if score > best_score:
            best_quad = seed_quad.copy()
            best_score = score
            best_seed_index = seed_index
    if best_quad is None:
        return None, {"error": "seed_scoring_failed"}

    improved_quad = best_quad.copy()
    for step in (24.0, 12.0, 6.0, 3.0, 1.0):
        for _pass_index in range(3):
            best_candidate = improved_quad
            best_candidate_score = best_score
            for candidate in _oracle_neighbor_quads(improved_quad, step):
                score = _oracle_score_quad(candidate, work_mask, boundary_samples)
                if score > best_candidate_score + 1e-6:
                    best_candidate_score = score
                    best_candidate = candidate
            if best_candidate_score > best_score + 1e-6:
                best_score = best_candidate_score
                improved_quad = best_candidate
            else:
                break
    if scale != 1.0:
        improved_quad = improved_quad.astype(np.float32) / float(scale)
    return improved_quad.astype(np.float32), {
        "seed_count": len(seeds),
        "best_seed_index": best_seed_index,
        "oracle_score": float(best_score),
        "work_scale": float(scale),
    }


def run_floor_plane_method(
    name: str,
    floor_mask: np.ndarray,
    wall_mask: np.ndarray | None = None,
    layout_labels: np.ndarray | None = None,
    image_rgb: np.ndarray | None = None,
    geometry_config: GeometryConfig | None = None,
) -> FloorPlaneMethodOutput:
    geometry_config = geometry_config or GeometryConfig()
    floor_mask_u8 = _ensure_mask_u8(floor_mask)
    plane_floor_mask_u8 = _prepare_plane_floor_mask(floor_mask_u8, geometry_config)
    wall_mask_u8 = _ensure_mask_u8(wall_mask) if wall_mask is not None else None

    if name == "current_auto_quad":
        quad, metadata = _current_auto_quad(floor_mask_u8, wall_mask_u8, geometry_config)
    elif name == "mask_convex_quad":
        quad, metadata = _mask_convex_quad(plane_floor_mask_u8)
    elif name == "mask_vp_quad":
        quad, metadata = _mask_vp_quad(plane_floor_mask_u8, geometry_config)
    elif name == "hybrid_mask_quad":
        quad, metadata = _hybrid_mask_quad(
            plane_floor_mask=plane_floor_mask_u8,
            visible_floor_mask=floor_mask_u8,
            wall_mask=wall_mask_u8,
            geometry_config=geometry_config,
        )
    elif name == "wall_contact_quad":
        quad, metadata = _wall_contact_quad(
            plane_floor_mask_u8,
            wall_mask_u8,
            geometry_config,
            visible_floor_mask=floor_mask_u8,
        )
    elif name == "learned_geometry_quad":
        quad, metadata = _learned_geometry_quad(floor_mask_u8, wall_mask_u8, geometry_config)
    elif name == "rgb_resnet_quad":
        quad, metadata = _rgb_resnet_quad(image_rgb, floor_mask_u8)
    elif name == "layout_plane_solver":
        quad, metadata = _layout_plane_solver(layout_labels)
    elif name == "oracle_homography_fit":
        quad, metadata = _oracle_homography_fit(floor_mask_u8, geometry_config)
    else:
        raise KeyError(f"Unknown floor-plane method: {name}")

    return _build_output_from_quad(
        quad=quad,
        width=floor_mask_u8.shape[1],
        height=floor_mask_u8.shape[0],
        metadata=metadata | {"method": name},
    )


def draw_method_debug(
    image_rgb: np.ndarray,
    floor_mask: np.ndarray,
    output: FloorPlaneMethodOutput,
    gt_polygon: list[tuple[float, float]] | None = None,
    gt_vanishing_point: np.ndarray | None = None,
    pad_ratio: float = 0.22,
) -> np.ndarray:
    pad_x = max(120, int(round(image_rgb.shape[1] * pad_ratio)))
    pad_y = max(90, int(round(image_rgb.shape[0] * pad_ratio)))
    canvas = np.full(
        (image_rgb.shape[0] + 2 * pad_y, image_rgb.shape[1] + 2 * pad_x, 3),
        28,
        dtype=np.uint8,
    )
    overlay = image_rgb.copy()
    floor_overlay = np.zeros_like(image_rgb)
    floor_overlay[:, :, 2] = _ensure_mask_u8(floor_mask)
    overlay = cv2.addWeighted(overlay, 0.72, floor_overlay, 0.28, 0.0)
    canvas[pad_y : pad_y + image_rgb.shape[0], pad_x : pad_x + image_rgb.shape[1]] = overlay

    cv2.rectangle(
        canvas,
        (pad_x, pad_y),
        (pad_x + image_rgb.shape[1] - 1, pad_y + image_rgb.shape[0] - 1),
        (255, 255, 255),
        2,
    )

    if gt_polygon is not None and len(gt_polygon) >= 3:
        gt_canvas = np.asarray(gt_polygon, dtype=np.float32) + np.asarray([pad_x, pad_y], dtype=np.float32)
        cv2.polylines(canvas, [np.round(gt_canvas).astype(np.int32)], True, (0, 160, 255), 2)

    if output.construction_quad is not None:
        quad_canvas = output.construction_quad.astype(np.float32) + np.asarray([pad_x, pad_y], dtype=np.float32)
        quad_int = np.round(quad_canvas).astype(np.int32)
        cv2.polylines(canvas, [quad_int], True, (0, 255, 255), 2)
        for idx, point in enumerate(quad_int):
            cv2.circle(canvas, tuple(point), 4, (255, 80, 0), -1)
            cv2.putText(
                canvas,
                str(idx + 1),
                (int(point[0]) + 6, int(point[1]) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        for line_name, (point_a, point_b) in quad_boundary_lines(output.construction_quad).items():
            extended = _extend_segment_for_canvas(
                point_a + np.asarray([pad_x, pad_y], dtype=np.float32),
                point_b + np.asarray([pad_x, pad_y], dtype=np.float32),
                canvas.shape[1],
                canvas.shape[0],
            )
            color = {"left": (255, 220, 0), "right": (255, 220, 0), "back": (80, 255, 80)}[line_name]
            cv2.line(canvas, extended[0], extended[1], color, 1, cv2.LINE_AA)

    if output.frame_clipped_polygon is not None and len(output.frame_clipped_polygon) >= 3:
        clipped_canvas = np.asarray(output.frame_clipped_polygon, dtype=np.float32) + np.asarray(
            [pad_x, pad_y],
            dtype=np.float32,
        )
        cv2.polylines(canvas, [np.round(clipped_canvas).astype(np.int32)], True, (0, 255, 0), 2)

    for point, color in (
        (output.vanishing_point, (0, 0, 255)),
        (gt_vanishing_point, (255, 128, 0)),
    ):
        if point is None or not np.isfinite(point).all():
            continue
        point_int = np.round(point + np.asarray([pad_x, pad_y], dtype=np.float32)).astype(np.int32)
        cv2.drawMarker(canvas, tuple(point_int), color, cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)

    return canvas
