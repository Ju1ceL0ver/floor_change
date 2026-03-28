from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.io import loadmat
from tqdm import tqdm

try:
    import joblib
except ImportError:
    joblib = None

LSUN_ROOT = Path(r"C:\Users\Juice_Lover\Downloads\LSUN2016_surface_relabel\surface_relabel")
OUTPUT_DIR = Path("outputs/lsun_layout_to_quad_experiment")
OUTPUT_JSON = OUTPUT_DIR / "lsun_floor_quads.json"
SPLITS = ("train", "val")
MAX_SAMPLES_PER_SPLIT: int | None = None
SAVE_DEBUG_LIMIT = 120
PARALLEL_N_JOBS = -1
PARALLEL_BATCH_SIZE = 128

LABEL_FRONTAL_WALL = 1
LABEL_LEFT_WALL = 2
LABEL_RIGHT_WALL = 3
LABEL_FLOOR = 4
LABEL_CEILING = 5
MIN_FLOOR_AREA_RATIO = 0.06
MIN_VISIBLE_SURFACES = 3


@dataclass(slots=True)
class LineModel:
    point: np.ndarray
    direction: np.ndarray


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


def _sample_boundary_by_rows(
    points: np.ndarray,
    x_mode: str = "median",
    y_percentile_low: float = 10.0,
    y_percentile_high: float = 95.0,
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
    for y_value in y_values:
        row_points = filtered[np.round(filtered[:, 1]).astype(np.int32) == y_value]
        if row_points.shape[0] == 0:
            continue
        if x_mode == "min":
            x_value = float(row_points[:, 0].min())
        elif x_mode == "max":
            x_value = float(row_points[:, 0].max())
        else:
            x_value = float(np.median(row_points[:, 0]))
        sampled.append([x_value, float(y_value)])
    if len(sampled) < 2:
        return filtered.astype(np.float32)
    return np.asarray(sampled, dtype=np.float32)


def _sample_boundary_by_cols(
    points: np.ndarray,
    y_mode: str = "median",
    x_percentile_low: float = 5.0,
    x_percentile_high: float = 95.0,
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
    for x_value in x_values:
        col_points = filtered[np.round(filtered[:, 0]).astype(np.int32) == x_value]
        if col_points.shape[0] == 0:
            continue
        if y_mode == "min":
            y_value = float(col_points[:, 1].min())
        elif y_mode == "max":
            y_value = float(col_points[:, 1].max())
        else:
            y_value = float(np.median(col_points[:, 1]))
        sampled.append([float(x_value), y_value])
    if len(sampled) < 2:
        return filtered.astype(np.float32)
    return np.asarray(sampled, dtype=np.float32)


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


def _line_intersection_with_y(line: LineModel, y_value: float) -> tuple[float, float] | None:
    if abs(line.direction[1]) < 1e-8:
        return None
    t_value = (y_value - line.point[1]) / line.direction[1]
    point = line.point + t_value * line.direction
    return float(point[0]), float(point[1])


def _polygon_area(points: np.ndarray) -> float:
    if points.shape[0] < 3:
        return 0.0
    return 0.5 * float(
        np.dot(points[:, 0], np.roll(points[:, 1], -1))
        - np.dot(points[:, 1], np.roll(points[:, 0], -1))
    )


def _order_polygon(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 3:
        return points.astype(np.float64)
    coords = points.astype(np.float64)
    center = coords.mean(axis=0)
    angles = np.arctan2(coords[:, 1] - center[1], coords[:, 0] - center[0])
    ordered = coords[np.argsort(angles)]
    if _polygon_area(ordered) < 0.0:
        ordered = ordered[::-1]
    start_index = min(range(len(ordered)), key=lambda idx: (ordered[idx, 1], ordered[idx, 0]))
    return np.roll(ordered, -start_index, axis=0)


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


def _mask_metrics(pred_mask: np.ndarray, true_mask: np.ndarray) -> dict[str, float]:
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


def _contour_points(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)
    contour = max(contours, key=cv2.contourArea)
    return contour.reshape(-1, 2).astype(np.float32)


def _approx_floor_polygon(floor_mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(floor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.empty((0, 2), dtype=np.float64)
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for epsilon_ratio in (0.005, 0.01, 0.015, 0.02, 0.03):
        approx = cv2.approxPolyDP(hull, epsilon_ratio * perimeter, True).reshape(-1, 2)
        if 3 <= approx.shape[0] <= 6:
            return _order_polygon(approx)
    return _order_polygon(hull.reshape(-1, 2))


def _line_from_segment(point_a: np.ndarray, point_b: np.ndarray) -> LineModel | None:
    direction = point_b.astype(np.float64) - point_a.astype(np.float64)
    if np.linalg.norm(direction) < 1e-6:
        return None
    return LineModel(point=point_a.astype(np.float64), direction=_normalize(direction))


def _min_area_rect_quad(floor_mask: np.ndarray) -> list[list[float]] | None:
    y_coords, x_coords = np.nonzero(floor_mask)
    if x_coords.size < 16:
        return None
    points = np.column_stack([x_coords, y_coords]).astype(np.float32)
    rect = cv2.minAreaRect(points)
    box = cv2.boxPoints(rect)
    box = _order_polygon(box.astype(np.float64))
    return [[float(x_coord), float(y_coord)] for x_coord, y_coord in box]


def _band_extents_quad(floor_mask: np.ndarray) -> list[list[float]] | None:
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
    quad = np.asarray(
        [
            [float(top_cols.min()), float(top_y)],
            [float(top_cols.max()), float(top_y)],
            [float(bottom_cols.max()), float(bottom_y)],
            [float(bottom_cols.min()), float(bottom_y)],
        ],
        dtype=np.float64,
    )
    quad = _order_polygon(quad)
    return [[float(x_coord), float(y_coord)] for x_coord, y_coord in quad]


def _quad_from_floor_polygon(floor_mask: np.ndarray) -> list[list[float]] | None:
    polygon = _approx_floor_polygon(floor_mask)
    if polygon.shape[0] < 3:
        return None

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
        return None

    intersections = [
        _line_intersection(left_line, top_line),
        _line_intersection(right_line, top_line),
        _line_intersection(right_line, bottom_line),
        _line_intersection(left_line, bottom_line),
    ]
    if any(point is None for point in intersections):
        return None
    quad = _order_polygon(np.asarray(intersections, dtype=np.float64))
    return [[float(x_coord), float(y_coord)] for x_coord, y_coord in quad]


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


def _fit_vertical_side(points: np.ndarray, side: str) -> LineModel | None:
    if points.shape[0] < 8:
        return None
    sampled = _sample_boundary_by_rows(
        points,
        x_mode="min" if side == "left" else "max",
        y_percentile_low=12.0,
        y_percentile_high=95.0,
    )
    return _fit_line(sampled)


def _fit_horizontal_edge(points: np.ndarray, keep: str) -> LineModel | None:
    if points.shape[0] < 8:
        return None
    sampled = _sample_boundary_by_cols(
        points,
        y_mode="min" if keep == "top" else "max",
        x_percentile_low=5.0,
        x_percentile_high=95.0,
    )
    if sampled.shape[0] < 2:
        return None
    if keep == "top":
        threshold = np.percentile(sampled[:, 1], 55.0)
        edge_points = sampled[sampled[:, 1] <= threshold]
    else:
        threshold = np.percentile(sampled[:, 1], 45.0)
        edge_points = sampled[sampled[:, 1] >= threshold]
    if edge_points.shape[0] < 2:
        edge_points = sampled
    return _fit_line(edge_points)


def _fallback_floor_edges(floor_mask: np.ndarray) -> tuple[LineModel | None, LineModel | None]:
    contour = _contour_points(floor_mask)
    if contour.shape[0] < 8:
        return None, None
    top_line = _fit_horizontal_edge(contour, keep="top")
    bottom_line = _fit_horizontal_edge(contour, keep="bottom")
    return top_line, bottom_line


def _find_boundary_junction(points_a: np.ndarray, points_b: np.ndarray, max_distance: float = 18.0) -> tuple[float, float] | None:
    if points_a.shape[0] == 0 or points_b.shape[0] == 0:
        return None
    best_distance = float("inf")
    best_point: tuple[float, float] | None = None
    for point_a in points_a.astype(np.float64):
        deltas = points_b.astype(np.float64) - point_a
        distances = np.sum(deltas * deltas, axis=1)
        min_index = int(np.argmin(distances))
        distance = float(np.sqrt(distances[min_index]))
        if distance < best_distance:
            point_b = points_b[min_index].astype(np.float64)
            midpoint = 0.5 * (point_a + point_b)
            best_distance = distance
            best_point = (float(midpoint[0]), float(midpoint[1]))
    if best_distance > max_distance:
        return None
    return best_point


def _bottom_band_anchor(floor_mask: np.ndarray, side: str) -> tuple[float, float] | None:
    y_coords, x_coords = np.nonzero(floor_mask)
    if x_coords.size < 16:
        return None
    threshold = np.percentile(y_coords, 90.0)
    bottom_points = np.column_stack([x_coords, y_coords]).astype(np.float64)
    bottom_points = bottom_points[bottom_points[:, 1] >= threshold]
    if bottom_points.shape[0] < 4:
        return None
    if side == "left":
        x_limit = np.percentile(bottom_points[:, 0], 20.0)
        anchor_points = bottom_points[bottom_points[:, 0] <= x_limit]
    else:
        x_limit = np.percentile(bottom_points[:, 0], 80.0)
        anchor_points = bottom_points[bottom_points[:, 0] >= x_limit]
    if anchor_points.shape[0] < 2:
        anchor_points = bottom_points
    return float(np.median(anchor_points[:, 0])), float(np.median(anchor_points[:, 1]))


def _plane_geometry_floor_quad(layout: np.ndarray) -> list[list[float]] | None:
    floor_mask = (layout == LABEL_FLOOR).astype(np.uint8)
    if int(floor_mask.sum()) < 64:
        return None

    floor_left = _boundary_points(layout, LABEL_FLOOR, LABEL_LEFT_WALL)
    floor_right = _boundary_points(layout, LABEL_FLOOR, LABEL_RIGHT_WALL)
    floor_front = _boundary_points(layout, LABEL_FLOOR, LABEL_FRONTAL_WALL)

    top_left = _find_boundary_junction(floor_left, floor_front)
    top_right = _find_boundary_junction(floor_right, floor_front)
    fallback_top, _ = _fallback_floor_edges(floor_mask)
    if top_left is None or top_right is None:
        left_line_fit = _fit_vertical_side(floor_left, side="left")
        right_line_fit = _fit_vertical_side(floor_right, side="right")
        top_line_fit = _fit_horizontal_edge(floor_front, keep="top") or fallback_top
        if left_line_fit is None or right_line_fit is None or top_line_fit is None:
            return None
        top_left = _line_intersection(left_line_fit, top_line_fit)
        top_right = _line_intersection(right_line_fit, top_line_fit)
        if top_left is None or top_right is None:
            return None

    bottom_left_anchor = _bottom_band_anchor(floor_mask, side="left")
    bottom_right_anchor = _bottom_band_anchor(floor_mask, side="right")
    if bottom_left_anchor is None or bottom_right_anchor is None:
        return None

    top_left_array = np.asarray(top_left, dtype=np.float64)
    top_right_array = np.asarray(top_right, dtype=np.float64)
    bottom_left_anchor_array = np.asarray(bottom_left_anchor, dtype=np.float64)
    bottom_right_anchor_array = np.asarray(bottom_right_anchor, dtype=np.float64)

    top_line = _line_from_segment(top_left_array, top_right_array)
    left_line = _line_from_segment(top_left_array, bottom_left_anchor_array)
    right_line = _line_from_segment(top_right_array, bottom_right_anchor_array)
    if left_line is None or right_line is None or top_line is None:
        return None

    vanishing_point = _line_intersection(left_line, right_line)
    if vanishing_point is None:
        return None
    if top_left[0] >= top_right[0]:
        return None
    if vanishing_point[1] > max(top_left[1], top_right[1]) + 24.0:
        return None

    bottom_y = float(layout.shape[0] - 1)
    bottom_left = _line_intersection_with_y(left_line, bottom_y)
    bottom_right = _line_intersection_with_y(right_line, bottom_y)
    if bottom_left is None or bottom_right is None:
        return None
    if bottom_left[0] >= bottom_right[0]:
        return None

    quad = np.asarray([top_left, top_right, bottom_right, bottom_left], dtype=np.float64)
    if not np.isfinite(quad).all():
        return None
    width = layout.shape[1]
    height = layout.shape[0]
    if np.any(np.abs(quad[:, 0]) > width * 4.0) or np.any(np.abs(quad[:, 1]) > height * 4.0):
        return None

    quad = _order_polygon(quad)
    clipped = _clip_polygon_to_frame(
        [(float(x_coord), float(y_coord)) for x_coord, y_coord in quad],
        width,
        height,
    )
    if len(clipped) < 3:
        return None
    clipped_area = abs(_polygon_area(np.asarray(clipped, dtype=np.float64)))
    if clipped_area < 32.0:
        return None
    return [[float(x_coord), float(y_coord)] for x_coord, y_coord in quad]


def _quad_candidate_metrics(
    quad: list[list[float]] | None,
    floor_mask: np.ndarray,
    width: int,
    height: int,
) -> tuple[list[tuple[float, float]], dict[str, float] | None]:
    if quad is None:
        return [], None
    clipped = _clip_polygon_to_frame(
        [(float(x_coord), float(y_coord)) for x_coord, y_coord in quad],
        width,
        height,
    )
    if len(clipped) < 3:
        return [], None
    clipped_area = abs(_polygon_area(np.asarray(clipped, dtype=np.float64)))
    if clipped_area < 32.0:
        return [], None
    pred_mask = _rasterize_polygon(clipped, width, height)
    return clipped, _mask_metrics(pred_mask, floor_mask)


def _line_based_floor_quad(layout: np.ndarray) -> list[list[float]] | None:
    floor_mask = (layout == LABEL_FLOOR).astype(np.uint8)
    if int(floor_mask.sum()) < 64:
        return None

    floor_left = _boundary_points(layout, LABEL_FLOOR, LABEL_LEFT_WALL)
    floor_right = _boundary_points(layout, LABEL_FLOOR, LABEL_RIGHT_WALL)
    floor_front = _boundary_points(layout, LABEL_FLOOR, LABEL_FRONTAL_WALL)

    left_line = _fit_vertical_side(floor_left, side="left")
    right_line = _fit_vertical_side(floor_right, side="right")

    top_line = _fit_horizontal_edge(floor_front, keep="top")
    bottom_line = _fit_horizontal_edge(_contour_points(floor_mask), keep="bottom")

    fallback_top, fallback_bottom = _fallback_floor_edges(floor_mask)
    top_line = top_line or fallback_top
    bottom_line = bottom_line or fallback_bottom

    if left_line is None or right_line is None or top_line is None or bottom_line is None:
        return None

    intersections = [
        _line_intersection(left_line, top_line),
        _line_intersection(right_line, top_line),
        _line_intersection(right_line, bottom_line),
        _line_intersection(left_line, bottom_line),
    ]
    if any(point is None for point in intersections):
        return None

    quad = np.asarray(intersections, dtype=np.float64)
    if not np.isfinite(quad).all():
        return None
    width = layout.shape[1]
    height = layout.shape[0]
    if np.any(np.abs(quad[:, 0]) > width * 4.0) or np.any(np.abs(quad[:, 1]) > height * 4.0):
        return None

    center = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0])
    quad = quad[np.argsort(angles)]
    area = _polygon_area(quad)
    if area < 0.0:
        quad = quad[::-1]
    top_start = min(range(4), key=lambda idx: (quad[idx, 1], quad[idx, 0]))
    quad = np.roll(quad, -top_start, axis=0)
    clipped = _clip_polygon_to_frame(
        [(float(x_coord), float(y_coord)) for x_coord, y_coord in quad],
        width,
        height,
    )
    clipped_area = abs(_polygon_area(np.asarray(clipped, dtype=np.float64))) if len(clipped) >= 3 else 0.0
    if clipped_area < 32.0:
        return None
    return [[float(x_coord), float(y_coord)] for x_coord, y_coord in quad]


def _estimate_floor_quad(layout: np.ndarray) -> tuple[list[list[float]] | None, str, dict[str, dict[str, float] | None]]:
    floor_mask = (layout == LABEL_FLOOR).astype(np.uint8)
    width = layout.shape[1]
    height = layout.shape[0]
    candidates = {
        "polygon": _quad_from_floor_polygon(floor_mask),
        "line": _line_based_floor_quad(layout),
        "plane_geometry": _plane_geometry_floor_quad(layout),
        "min_area_rect": _min_area_rect_quad(floor_mask),
        "band_extents": _band_extents_quad(floor_mask),
    }

    best_name = "none"
    best_quad: list[list[float]] | None = None
    best_iou = -1.0
    candidate_metrics: dict[str, dict[str, float] | None] = {}
    for name, quad in candidates.items():
        _, metrics = _quad_candidate_metrics(quad, floor_mask, width, height)
        candidate_metrics[name] = metrics
        if metrics is not None and metrics["iou"] > best_iou:
            best_iou = metrics["iou"]
            best_name = name
            best_quad = quad
    return best_quad, best_name, candidate_metrics


def _layout_filter_info(layout: np.ndarray) -> dict[str, float | int | bool]:
    height, width = layout.shape
    floor_area = int((layout == LABEL_FLOOR).sum())
    floor_area_ratio = floor_area / max(height * width, 1)
    visible_surfaces = int(sum(1 for label in (1, 2, 3, 4, 5) if np.any(layout == label)))
    has_left = bool(np.any(layout == LABEL_LEFT_WALL))
    has_right = bool(np.any(layout == LABEL_RIGHT_WALL))
    has_front = bool(np.any(layout == LABEL_FRONTAL_WALL))
    eligible = floor_area_ratio >= MIN_FLOOR_AREA_RATIO and visible_surfaces >= MIN_VISIBLE_SURFACES and (
        (has_left and has_right) or has_front
    )
    return {
        "floor_area": floor_area,
        "floor_area_ratio": floor_area_ratio,
        "visible_surfaces": visible_surfaces,
        "has_left_wall": has_left,
        "has_right_wall": has_right,
        "has_frontal_wall": has_front,
        "eligible": eligible,
    }


def _draw_debug(image_rgb: np.ndarray, layout: np.ndarray, quad: list[list[float]] | None) -> np.ndarray:
    debug = image_rgb.copy()

    palette = {
        LABEL_FRONTAL_WALL: np.asarray([0, 0, 0], dtype=np.uint8),
        LABEL_LEFT_WALL: np.asarray([0, 0, 0], dtype=np.uint8),
        LABEL_RIGHT_WALL: np.asarray([0, 0, 0], dtype=np.uint8),
        LABEL_FLOOR: np.asarray([0, 0, 225], dtype=np.uint8),
        LABEL_CEILING: np.asarray([0, 0, 0], dtype=np.uint8),
    }
    overlay = np.zeros_like(debug)
    for label, color in palette.items():
        overlay[layout == label] = color
    debug = cv2.addWeighted(debug, 0.45, overlay, 0.55, 0.0)

    if quad is not None:
        quad_int = np.round(np.asarray(quad, dtype=np.float32)).astype(np.int32)
        cv2.polylines(debug, [quad_int], isClosed=True, color=(0, 255, 255), thickness=2)
        for idx, point in enumerate(quad_int):
            cv2.circle(debug, tuple(point), 4, (255, 80, 0), -1)
            cv2.putText(
                debug,
                str(idx + 1),
                (int(point[0]) + 6, int(point[1]) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        clipped = _clip_polygon_to_frame(
            [(float(x_coord), float(y_coord)) for x_coord, y_coord in quad],
            layout.shape[1],
            layout.shape[0],
        )
        if len(clipped) >= 3:
            clipped_int = np.round(np.asarray(clipped, dtype=np.float32)).astype(np.int32)
            cv2.polylines(debug, [clipped_int], isClosed=True, color=(0, 255, 0), thickness=2)
    return debug


def _draw_debug_padded(image_rgb: np.ndarray, layout: np.ndarray, quad: list[list[float]] | None) -> np.ndarray:
    pad_x = max(120, image_rgb.shape[1] // 4)
    pad_y = max(90, image_rgb.shape[0] // 4)
    canvas = np.full(
        (image_rgb.shape[0] + 2 * pad_y, image_rgb.shape[1] + 2 * pad_x, 3),
        36,
        dtype=np.uint8,
    )
    debug = _draw_debug(image_rgb, layout, None)
    canvas[pad_y : pad_y + image_rgb.shape[0], pad_x : pad_x + image_rgb.shape[1]] = debug

    cv2.rectangle(
        canvas,
        (pad_x, pad_y),
        (pad_x + image_rgb.shape[1] - 1, pad_y + image_rgb.shape[0] - 1),
        (255, 255, 255),
        2,
    )

    if quad is not None:
        quad_array = np.asarray(quad, dtype=np.float32)
        quad_canvas = quad_array + np.asarray([pad_x, pad_y], dtype=np.float32)
        quad_int = np.round(quad_canvas).astype(np.int32)
        cv2.polylines(canvas, [quad_int], isClosed=True, color=(0, 255, 255), thickness=2)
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
        clipped = _clip_polygon_to_frame(
            [(float(x_coord), float(y_coord)) for x_coord, y_coord in quad],
            layout.shape[1],
            layout.shape[0],
        )
        if len(clipped) >= 3:
            clipped_canvas = np.asarray(clipped, dtype=np.float32) + np.asarray([pad_x, pad_y], dtype=np.float32)
            clipped_int = np.round(clipped_canvas).astype(np.int32)
            cv2.polylines(canvas, [clipped_int], isClosed=True, color=(0, 255, 0), thickness=2)
    return canvas


def _iter_stems(split_dir: Path) -> list[Path]:
    stems = []
    for image_path in sorted(split_dir.glob("*.jpg")):
        stem = image_path.with_suffix("")
        if stem.with_suffix(".mat").exists():
            stems.append(stem)
    if MAX_SAMPLES_PER_SPLIT is not None:
        stems = stems[:MAX_SAMPLES_PER_SPLIT]
    return stems


def _process_stem(split_name: str, stem: Path) -> tuple[str, dict]:
    layout = loadmat(stem.with_suffix(".mat"))["layout"].astype(np.uint8)
    quad, candidate_name, candidate_metrics = _estimate_floor_quad(layout)
    floor_mask = (layout == LABEL_FLOOR).astype(np.uint8)
    filter_info = _layout_filter_info(layout)
    clipped_polygon: list[tuple[float, float]] = []
    metrics: dict[str, float] | None = None
    if quad is not None:
        clipped_polygon, metrics = _quad_candidate_metrics(
            quad,
            floor_mask,
            layout.shape[1],
            layout.shape[0],
        )
    record_key = f"{split_name}/{stem.name}"
    record = {
        "split": split_name,
        "stem": stem.name,
        "image_path": str(stem.with_suffix(".jpg")),
        "layout_path": str(stem.with_suffix(".mat")),
        "width": int(layout.shape[1]),
        "height": int(layout.shape[0]),
        "construction_quad": quad,
        "frame_clipped_polygon": [list(point) for point in clipped_polygon] if clipped_polygon else None,
        "metrics": metrics,
        "selected_candidate": candidate_name,
        "candidate_metrics": candidate_metrics,
        "filter_info": filter_info,
        "status": "ok" if quad is not None else "failed",
    }
    return record_key, record


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = {}
    tasks: list[tuple[str, Path]] = []
    for split_name in SPLITS:
        split_dir = LSUN_ROOT / split_name
        for stem in _iter_stems(split_dir):
            tasks.append((split_name, stem))

    for batch_start in tqdm(range(0, len(tasks), PARALLEL_BATCH_SIZE), desc="LSUN batches"):
        batch = tasks[batch_start : batch_start + PARALLEL_BATCH_SIZE]
        if joblib is not None and PARALLEL_N_JOBS != 1 and len(batch) > 1:
            batch_results = joblib.Parallel(n_jobs=PARALLEL_N_JOBS, prefer="processes")(
                joblib.delayed(_process_stem)(split_name, stem) for split_name, stem in batch
            )
        else:
            batch_results = [_process_stem(split_name, stem) for split_name, stem in batch]
        for record_key, record in batch_results:
            records[record_key] = record

    metric_sums = {
        "iou": 0.0,
        "precision": 0.0,
        "recall": 0.0,
    }
    metric_count = 0
    eligible_metric_sums = {
        "iou": 0.0,
        "precision": 0.0,
        "recall": 0.0,
    }
    eligible_metric_count = 0
    for record in records.values():
        metrics = record["metrics"]
        if metrics is None:
            continue
        metric_sums["iou"] += metrics["iou"]
        metric_sums["precision"] += metrics["precision"]
        metric_sums["recall"] += metrics["recall"]
        metric_count += 1
        if bool(record["filter_info"]["eligible"]):
            eligible_metric_sums["iou"] += metrics["iou"]
            eligible_metric_sums["precision"] += metrics["precision"]
            eligible_metric_sums["recall"] += metrics["recall"]
            eligible_metric_count += 1

    for split_name, stem in tasks[:SAVE_DEBUG_LIMIT]:
        record = records[f"{split_name}/{stem.name}"]
        layout = loadmat(stem.with_suffix(".mat"))["layout"].astype(np.uint8)
        image_rgb = np.asarray(Image.open(stem.with_suffix(".jpg")).convert("RGB"))
        debug = _draw_debug(image_rgb, layout, record["construction_quad"])
        Image.fromarray(debug).save(OUTPUT_DIR / f"{split_name}__{stem.name}__debug.png")
        debug_padded = _draw_debug_padded(image_rgb, layout, record["construction_quad"])
        Image.fromarray(debug_padded).save(
            OUTPUT_DIR / f"{split_name}__{stem.name}__debug_padded.png"
        )

    success_count = sum(1 for record in records.values() if record["construction_quad"] is not None)
    payload = {
        "source_root": str(LSUN_ROOT),
        "splits": list(SPLITS),
        "max_samples_per_split": MAX_SAMPLES_PER_SPLIT,
        "total_records": len(records),
        "successful_quads": success_count,
        "success_ratio": (success_count / max(len(records), 1)),
        "mean_iou": (metric_sums["iou"] / max(metric_count, 1)),
        "mean_precision": (metric_sums["precision"] / max(metric_count, 1)),
        "mean_recall": (metric_sums["recall"] / max(metric_count, 1)),
        "eligible_records": int(sum(1 for record in records.values() if bool(record["filter_info"]["eligible"]))),
        "eligible_successful_quads": int(
            sum(
                1
                for record in records.values()
                if bool(record["filter_info"]["eligible"]) and record["construction_quad"] is not None
            )
        ),
        "eligible_mean_iou": (eligible_metric_sums["iou"] / max(eligible_metric_count, 1)),
        "eligible_mean_precision": (eligible_metric_sums["precision"] / max(eligible_metric_count, 1)),
        "eligible_mean_recall": (eligible_metric_sums["recall"] / max(eligible_metric_count, 1)),
        "records": records,
    }
    with OUTPUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print(f"Saved {len(records)} records to {OUTPUT_JSON}")
    print(f"Successful quads: {success_count}/{len(records)}")
    print(f"Mean IoU: {payload['mean_iou']:.4f}")
    print(f"Mean precision: {payload['mean_precision']:.4f}")
    print(f"Mean recall: {payload['mean_recall']:.4f}")
    print(
        f"Eligible scenes: {payload['eligible_successful_quads']}/{payload['eligible_records']} "
        f"with mean IoU {payload['eligible_mean_iou']:.4f}"
    )


if __name__ == "__main__":
    main()
