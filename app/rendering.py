from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from app.geometry import PlaneEstimate


@dataclass(slots=True)
class RenderingConfig:
    texture_scale: float = 1.0
    feather_sigma: float = 1.2
    illumination_sigma: float = 31.0
    shadow_sigma: float = 9.0
    shadow_floor: float = 0.75
    illumination_min: float = 0.75
    illumination_max: float = 1.35
    brightness_gain_min: float = 0.85
    brightness_gain_max: float = 1.15
    match_room_floor_direction: bool = True


@dataclass(slots=True)
class RenderArtifacts:
    image: Image.Image
    debug_image: Image.Image
    visible_floor_mask: Image.Image
    plane_mask: Image.Image


def _orient_texture(texture_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(texture_rgb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    if float(np.mean(np.abs(grad_y))) > float(np.mean(np.abs(grad_x))):
        return np.rot90(texture_rgb).copy()
    return texture_rgb


def _normalize_undirected_angle(angle_deg: float) -> float:
    angle = float(angle_deg) % 180.0
    if angle < 0.0:
        angle += 180.0
    return angle


def _smallest_undirected_delta(target_deg: float, source_deg: float) -> float:
    return float(((target_deg - source_deg + 90.0) % 180.0) - 90.0)


def _rotate_texture(texture_rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    angle = float(angle_deg)
    if abs(angle) < 0.5:
        return texture_rgb
    height, width = texture_rgb.shape[:2]
    center = (width * 0.5, height * 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_value = abs(float(matrix[0, 0]))
    sin_value = abs(float(matrix[0, 1]))
    new_width = int(math.ceil(width * cos_value + height * sin_value))
    new_height = int(math.ceil(height * cos_value + width * sin_value))
    matrix[0, 2] += (new_width * 0.5) - center[0]
    matrix[1, 2] += (new_height * 0.5) - center[1]
    return cv2.warpAffine(
        texture_rgb,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _gradient_dominant_line_angle(gray: np.ndarray, mask: np.ndarray | None = None) -> tuple[float | None, float]:
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    if mask is not None:
        magnitude = magnitude * (mask > 0).astype(np.float32)
    valid = magnitude > float(np.percentile(magnitude[magnitude > 0], 70.0)) if np.any(magnitude > 0) else None
    if valid is None or not np.any(valid):
        return None, 0.0
    line_angles = (np.degrees(np.arctan2(grad_y[valid], grad_x[valid])) + 90.0) % 180.0
    weights = magnitude[valid]
    histogram, _ = np.histogram(line_angles, bins=180, range=(0.0, 180.0), weights=weights)
    histogram = cv2.GaussianBlur(histogram.astype(np.float32)[None, :], (1, 0), sigmaX=2.0)[0]
    angle = float(np.argmax(histogram))
    confidence = float(histogram.max() / max(histogram.sum(), 1e-6))
    return angle, confidence


def _dominant_line_angle(image_rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[float | None, float]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    if mask is not None:
        work_mask = (mask > 0).astype(np.uint8) * 255
        erode_size = max(3, int(round(min(mask.shape[:2]) * 0.01)))
        if erode_size % 2 == 0:
            erode_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
        work_mask = cv2.erode(work_mask, kernel, iterations=1)
    else:
        work_mask = None

    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2, sigmaY=1.2)
    edges = cv2.Canny(blurred, 60, 150)
    if work_mask is not None:
        edges = cv2.bitwise_and(edges, work_mask)

    min_line_length = max(24, int(round(min(gray.shape[:2]) * 0.12)))
    max_line_gap = max(6, int(round(min(gray.shape[:2]) * 0.03)))
    lines = cv2.HoughLinesP(
        edges,
        1.0,
        np.pi / 180.0,
        threshold=max(24, int(round(min(gray.shape[:2]) * 0.06))),
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    if lines is not None and len(lines) > 0:
        histogram = np.zeros(180, dtype=np.float32)
        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = [float(value) for value in line]
            angle = _normalize_undirected_angle(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            length = float(math.hypot(x2 - x1, y2 - y1))
            histogram[int(round(angle)) % 180] += length
        histogram = cv2.GaussianBlur(histogram[None, :], (1, 0), sigmaX=2.0)[0]
        angle = float(np.argmax(histogram))
        confidence = float(histogram.max() / max(histogram.sum(), 1e-6))
        if confidence >= 0.08:
            return angle, confidence

    return _gradient_dominant_line_angle(blurred, work_mask)


def _match_texture_direction(
    room_rgb: np.ndarray,
    texture_rgb: np.ndarray,
    plane_estimate: PlaneEstimate,
    rectified_size: tuple[int, int],
) -> tuple[np.ndarray, dict[str, float | None]]:
    quad = plane_estimate.quad.astype(np.float32)
    rectified_width, rectified_height = rectified_size
    rectified_quad = np.asarray(
        [
            [0.0, 0.0],
            [rectified_width - 1.0, 0.0],
            [rectified_width - 1.0, rectified_height - 1.0],
            [0.0, rectified_height - 1.0],
        ],
        dtype=np.float32,
    )
    inverse_h = cv2.getPerspectiveTransform(quad, rectified_quad)
    rectified_room = cv2.warpPerspective(
        room_rgb,
        inverse_h,
        (rectified_width, rectified_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    rectified_mask = cv2.warpPerspective(
        plane_estimate.visible_floor_mask,
        inverse_h,
        (rectified_width, rectified_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )

    room_angle, room_conf = _dominant_line_angle(rectified_room, rectified_mask)
    source_oriented = _orient_texture(texture_rgb)
    texture_angle, texture_conf = _dominant_line_angle(source_oriented, None)
    if room_angle is None or texture_angle is None:
        return source_oriented, {
            "room_floor_angle_deg": room_angle,
            "room_floor_angle_confidence": room_conf,
            "texture_angle_deg": texture_angle,
            "texture_angle_confidence": texture_conf,
            "texture_rotation_deg": 0.0,
        }
    rotation = _smallest_undirected_delta(room_angle, texture_angle)
    rotation = float(np.clip(rotation, -90.0, 90.0))
    matched = _rotate_texture(source_oriented, rotation)
    return matched, {
        "room_floor_angle_deg": float(room_angle),
        "room_floor_angle_confidence": float(room_conf),
        "texture_angle_deg": float(texture_angle),
        "texture_angle_confidence": float(texture_conf),
        "texture_rotation_deg": float(rotation),
    }


def _make_mirror_tiled_texture(texture_rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    mirrored_x = np.concatenate([texture_rgb, texture_rgb[:, ::-1]], axis=1)
    mirrored_xy = np.concatenate([mirrored_x, mirrored_x[::-1]], axis=0)

    repeat_y = max(1, math.ceil(height / mirrored_xy.shape[0]))
    repeat_x = max(1, math.ceil(width / mirrored_xy.shape[1]))
    tiled = np.tile(mirrored_xy, (repeat_y, repeat_x, 1))
    return tiled[:height, :width].copy()


def _masked_gaussian_blur(channel: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    numerator = cv2.GaussianBlur(
        channel.astype(np.float32) * mask,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )
    denominator = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return numerator / np.maximum(denominator, 1e-4)


def _apply_room_lighting(
    warped_texture: np.ndarray,
    room_rgb: np.ndarray,
    visible_floor_mask: np.ndarray,
    config: RenderingConfig,
) -> np.ndarray:
    mask = (visible_floor_mask > 0).astype(np.float32)
    if not mask.any():
        return warped_texture

    room_lab = cv2.cvtColor(room_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    warped_lab = cv2.cvtColor(warped_texture, cv2.COLOR_RGB2LAB).astype(np.float32)

    room_l = room_lab[:, :, 0] / 255.0
    warped_l = warped_lab[:, :, 0] / 255.0

    low_frequency_light = _masked_gaussian_blur(room_l, mask, config.illumination_sigma)
    local_light = _masked_gaussian_blur(room_l, mask, config.shadow_sigma)
    shadow_ratio = np.clip(
        room_l / np.maximum(local_light, 1e-3),
        config.shadow_floor,
        1.0,
    )

    target_brightness = float(np.median(low_frequency_light[mask > 0]))
    current_brightness = float(np.median(warped_l[mask > 0]))
    gain = np.clip(
        target_brightness / max(current_brightness, 1e-3),
        config.brightness_gain_min,
        config.brightness_gain_max,
    )
    illumination = np.clip(
        low_frequency_light / max(target_brightness, 1e-3),
        config.illumination_min,
        config.illumination_max,
    )

    warped_lab[:, :, 0] = np.clip(
        warped_l * gain * illumination * shadow_ratio * 255.0,
        0.0,
        255.0,
    )
    return cv2.cvtColor(warped_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _draw_debug_overlay(room_rgb: np.ndarray, plane_estimate: PlaneEstimate) -> np.ndarray:
    debug = room_rgb.copy()
    quad = plane_estimate.quad.astype(np.int32)
    cv2.polylines(debug, [quad], isClosed=True, color=(0, 255, 255), thickness=2)

    for point in quad:
        cv2.circle(debug, tuple(point), radius=4, color=(255, 64, 0), thickness=-1)

    mask_preview = np.zeros_like(room_rgb)
    mask_preview[:, :, 1] = plane_estimate.plane_mask
    mask_preview[:, :, 2] = plane_estimate.visible_floor_mask
    return cv2.addWeighted(debug, 0.8, mask_preview, 0.2, 0.0)


def render_floor_texture(
    room_rgb: np.ndarray,
    texture_rgb: np.ndarray,
    plane_estimate: PlaneEstimate,
    config: RenderingConfig,
) -> RenderArtifacts:
    quad = plane_estimate.quad.astype(np.float32)
    bottom_width = max(256, int(round(np.linalg.norm(quad[2] - quad[3]) / config.texture_scale)))
    left_depth = np.linalg.norm(quad[3] - quad[0])
    right_depth = np.linalg.norm(quad[2] - quad[1])
    average_depth = max(
        256,
        int(round(((left_depth + right_depth) * 0.5) / config.texture_scale)),
    )

    if config.match_room_floor_direction:
        source_texture, direction_metadata = _match_texture_direction(
            room_rgb=room_rgb,
            texture_rgb=texture_rgb,
            plane_estimate=plane_estimate,
            rectified_size=(bottom_width, average_depth),
        )
        plane_estimate.metadata.update(direction_metadata)
    else:
        source_texture = _orient_texture(texture_rgb)
    tiled_texture = _make_mirror_tiled_texture(source_texture, (bottom_width, average_depth))
    source_quad = np.asarray(
        [
            [0.0, 0.0],
            [bottom_width - 1.0, 0.0],
            [bottom_width - 1.0, average_depth - 1.0],
            [0.0, average_depth - 1.0],
        ],
        dtype=np.float32,
    )

    homography = cv2.getPerspectiveTransform(source_quad, quad)
    warped_texture = cv2.warpPerspective(
        tiled_texture,
        homography,
        (room_rgb.shape[1], room_rgb.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    lit_texture = _apply_room_lighting(
        warped_texture,
        room_rgb,
        plane_estimate.visible_floor_mask,
        config,
    )

    alpha = cv2.GaussianBlur(
        (plane_estimate.visible_floor_mask > 0).astype(np.float32),
        (0, 0),
        sigmaX=config.feather_sigma,
        sigmaY=config.feather_sigma,
    )[..., None]
    composite = (
        room_rgb.astype(np.float32) * (1.0 - alpha) + lit_texture.astype(np.float32) * alpha
    ).clip(0, 255)

    return RenderArtifacts(
        image=Image.fromarray(composite.astype(np.uint8)),
        debug_image=Image.fromarray(_draw_debug_overlay(room_rgb, plane_estimate)),
        visible_floor_mask=Image.fromarray(plane_estimate.visible_floor_mask),
        plane_mask=Image.fromarray(plane_estimate.plane_mask),
    )
