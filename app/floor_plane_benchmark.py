from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tomllib
from PIL import Image
from scipy.io import loadmat
from tqdm import tqdm

try:
    import joblib
except ImportError:
    joblib = None

from app.floor_plane_methods import (
    LABEL_FLOOR,
    LABEL_FRONTAL_WALL,
    LABEL_LEFT_WALL,
    LABEL_RIGHT_WALL,
    FloorPlaneMethodOutput,
    draw_method_debug,
    get_method_spec,
    get_method_specs,
    mask_metrics,
    point_to_line_distance,
    polygon_to_mask,
    quad_boundary_lines,
    run_floor_plane_method,
)
from app.floor_plane_methods import (
    _boundary_points,
    _fit_line,
    _line_intersection,
    _sample_boundary_by_cols,
    _sample_boundary_by_rows,
)
from app.geometry import GeometryConfig, PlaneEstimate
from app.pipeline import CONFIG_PATH, PipelineConfig
from app.rendering import render_floor_texture
from app.segmentation import RoomLayoutSegmenter


@dataclass(slots=True)
class BenchmarkConfig:
    lsun_root: str = r"C:\Users\Juice_Lover\Downloads\LSUN2016_surface_relabel\surface_relabel"
    output_dir: str = "outputs/floor_plane_benchmark"
    splits: tuple[str, ...] = ("val",)
    parallel_n_jobs: int = -1
    parallel_batch_size: int = 24
    save_best_per_method: int = 20
    save_worst_per_method: int = 20
    local_annotation_path: str = "annotations/floor_plane_keypoints.json"
    local_top_k_methods: int = 3
    local_preview_floor: str = "floors/catalog.webp"
    config_path: str = field(default=str(CONFIG_PATH))

    @classmethod
    def from_file(cls, path: Path = CONFIG_PATH) -> "BenchmarkConfig":
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
        section = raw.get("benchmark", {})
        defaults = cls()
        splits = tuple(section.get("splits", ["val"]))
        return cls(
            lsun_root=section.get("lsun_root", defaults.lsun_root),
            output_dir=section.get("output_dir", defaults.output_dir),
            splits=splits,
            parallel_n_jobs=section.get("parallel_n_jobs", defaults.parallel_n_jobs),
            parallel_batch_size=section.get("parallel_batch_size", defaults.parallel_batch_size),
            save_best_per_method=section.get("save_best_per_method", defaults.save_best_per_method),
            save_worst_per_method=section.get("save_worst_per_method", defaults.save_worst_per_method),
            local_annotation_path=section.get("local_annotation_path", defaults.local_annotation_path),
            local_top_k_methods=section.get("local_top_k_methods", defaults.local_top_k_methods),
            local_preview_floor=section.get("local_preview_floor", defaults.local_preview_floor),
            config_path=str(path),
        )


def _largest_contour_polygon(mask: np.ndarray) -> list[tuple[float, float]]:
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    return [(float(x_coord), float(y_coord)) for x_coord, y_coord in contour]


def _fit_gt_boundary_line(boundary_name: str, points: np.ndarray):
    if points.shape[0] < 8:
        return None
    if boundary_name == "left":
        sampled = _sample_boundary_by_rows(points, "min", 8.0, 96.0)
    elif boundary_name == "right":
        sampled = _sample_boundary_by_rows(points, "max", 8.0, 96.0)
    else:
        sampled = _sample_boundary_by_cols(points, "min", 4.0, 96.0)
    return _fit_line(sampled)


def _line_angle_error_deg(gt_line, predicted_line: tuple[np.ndarray, np.ndarray]) -> float | None:
    if gt_line is None:
        return None
    predicted_direction = predicted_line[1].astype(np.float64) - predicted_line[0].astype(np.float64)
    predicted_norm = float(np.linalg.norm(predicted_direction))
    if predicted_norm < 1e-8:
        return 90.0
    predicted_direction /= predicted_norm
    gt_direction = gt_line.direction.astype(np.float64)
    gt_norm = float(np.linalg.norm(gt_direction))
    if gt_norm < 1e-8:
        return None
    gt_direction /= gt_norm
    cosine = float(np.clip(abs(np.dot(predicted_direction, gt_direction)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _ground_truth_info(layout: np.ndarray) -> dict[str, Any]:
    floor_mask = (layout == LABEL_FLOOR).astype(np.uint8)
    merged_wall_mask = np.isin(layout, [LABEL_FRONTAL_WALL, LABEL_LEFT_WALL, LABEL_RIGHT_WALL]).astype(np.uint8) * 255
    left_boundary = _boundary_points(layout, LABEL_FLOOR, LABEL_LEFT_WALL)
    right_boundary = _boundary_points(layout, LABEL_FLOOR, LABEL_RIGHT_WALL)
    back_boundary = _boundary_points(layout, LABEL_FLOOR, LABEL_FRONTAL_WALL)

    gt_vp = None
    left_line = _fit_line(_sample_boundary_by_rows(left_boundary, "min", 8.0, 96.0)) if left_boundary.shape[0] >= 8 else None
    right_line = _fit_line(_sample_boundary_by_rows(right_boundary, "max", 8.0, 96.0)) if right_boundary.shape[0] >= 8 else None
    if left_line is not None and right_line is not None:
        point = _line_intersection(left_line, right_line)
        if point is not None:
            gt_vp = np.asarray(point, dtype=np.float32)

    return {
        "floor_mask": floor_mask,
        "merged_wall_mask": merged_wall_mask,
        "boundaries": {
            "left": left_boundary.astype(np.float32),
            "right": right_boundary.astype(np.float32),
            "back": back_boundary.astype(np.float32),
        },
        "boundary_lines": {
            "left": _fit_gt_boundary_line("left", left_boundary.astype(np.float32)),
            "right": _fit_gt_boundary_line("right", right_boundary.astype(np.float32)),
            "back": _fit_gt_boundary_line("back", back_boundary.astype(np.float32)),
        },
        "vanishing_point": gt_vp,
        "floor_polygon": _largest_contour_polygon(floor_mask),
    }


def _method_record(
    sample_key: str,
    split_name: str,
    width: int,
    height: int,
    method_name: str,
    output: FloorPlaneMethodOutput,
    gt_info: dict[str, Any],
) -> dict[str, Any]:
    spec = get_method_spec(method_name)
    diag = math.hypot(width, height)
    if output.status == "ok" and output.frame_clipped_polygon is not None and output.construction_quad is not None:
        pred_mask = polygon_to_mask(output.frame_clipped_polygon, width, height)
        metrics = mask_metrics(pred_mask, gt_info["floor_mask"])
        predicted_lines = quad_boundary_lines(output.construction_quad)
        line_errors = {
            name: point_to_line_distance(gt_info["boundaries"][name], predicted_lines[name])
            if gt_info["boundaries"][name].shape[0] > 0 else None
            for name in ("left", "right", "back")
        }
        angle_errors = {
            name: _line_angle_error_deg(gt_info["boundary_lines"][name], predicted_lines[name])
            if gt_info["boundary_lines"][name] is not None else None
            for name in ("left", "right", "back")
        }
        if gt_info["vanishing_point"] is not None and output.vanishing_point is not None:
            vp_error = float(np.linalg.norm(output.vanishing_point - gt_info["vanishing_point"]))
        elif gt_info["vanishing_point"] is not None:
            vp_error = float(diag * 4.0)
        else:
            vp_error = None
    else:
        metrics = {"iou": 0.0, "precision": 0.0, "recall": 0.0}
        line_errors = {
            name: float(diag)
            if gt_info["boundaries"][name].shape[0] > 0 else None
            for name in ("left", "right", "back")
        }
        angle_errors = {
            name: 90.0 if gt_info["boundary_lines"][name] is not None else None
            for name in ("left", "right", "back")
        }
        vp_error = float(diag * 4.0) if gt_info["vanishing_point"] is not None else None

    line_error_values = [value for value in line_errors.values() if value is not None]
    angle_error_values = [value for value in angle_errors.values() if value is not None]
    return {
        "sample_key": sample_key,
        "split": split_name,
        "method": method_name,
        "group": spec.group,
        "status": output.status,
        "failed": output.status != "ok",
        "width": width,
        "height": height,
        "metrics": metrics,
        "line_errors": line_errors,
        "angle_errors_deg": angle_errors,
        "mean_boundary_error": float(np.mean(line_error_values)) if line_error_values else None,
        "mean_angle_error_deg": float(np.mean(angle_error_values)) if angle_error_values else None,
        "vp_error": vp_error,
        "construction_quad": output.construction_quad.astype(float).round(4).tolist() if output.construction_quad is not None else None,
        "frame_clipped_polygon": [list(point) for point in output.frame_clipped_polygon] if output.frame_clipped_polygon is not None else None,
        "vanishing_point": output.vanishing_point.astype(float).round(4).tolist() if output.vanishing_point is not None else None,
        "metadata": output.metadata,
    }


def _process_lsun_sample(
    split_name: str,
    stem_path: str,
    method_names: tuple[str, ...],
    geometry_config: GeometryConfig,
) -> list[dict[str, Any]]:
    stem = Path(stem_path)
    image_rgb = np.asarray(Image.open(stem.with_suffix(".jpg")).convert("RGB"))
    layout = loadmat(stem.with_suffix(".mat"))["layout"].astype(np.uint8)
    gt_info = _ground_truth_info(layout)
    floor_mask = gt_info["floor_mask"] * 255
    wall_mask = gt_info["merged_wall_mask"]

    sample_records: list[dict[str, Any]] = []
    sample_key = f"{split_name}/{stem.name}"
    for method_name in method_names:
        output = run_floor_plane_method(
            name=method_name,
            floor_mask=floor_mask,
            wall_mask=wall_mask,
            layout_labels=layout,
            image_rgb=image_rgb,
            geometry_config=geometry_config,
        )
        sample_records.append(
            _method_record(
                sample_key=sample_key,
                split_name=split_name,
                width=layout.shape[1],
                height=layout.shape[0],
                method_name=method_name,
                output=output,
                gt_info=gt_info,
            )
        )
    return sample_records


def _aggregate_method_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["method"], []).append(record)

    summaries: list[dict[str, Any]] = []
    for method_name, method_records in grouped.items():
        spec = get_method_spec(method_name)
        total = len(method_records)
        failed = sum(1 for record in method_records if record["failed"])
        mean_iou = float(np.mean([record["metrics"]["iou"] for record in method_records]))
        mean_precision = float(np.mean([record["metrics"]["precision"] for record in method_records]))
        mean_recall = float(np.mean([record["metrics"]["recall"] for record in method_records]))

        line_means: dict[str, float | None] = {}
        for line_name in ("left", "right", "back"):
            values = [record["line_errors"][line_name] for record in method_records if record["line_errors"][line_name] is not None]
            line_means[line_name] = float(np.mean(values)) if values else None
        boundary_values = [record["mean_boundary_error"] for record in method_records if record["mean_boundary_error"] is not None]
        angle_values = [record["mean_angle_error_deg"] for record in method_records if record["mean_angle_error_deg"] is not None]
        vp_values = [record["vp_error"] for record in method_records if record["vp_error"] is not None]

        summaries.append(
            {
                "method": method_name,
                "group": spec.group,
                "samples": total,
                "failed": failed,
                "failure_rate": failed / max(total, 1),
                "mean_iou": mean_iou,
                "mean_precision": mean_precision,
                "mean_recall": mean_recall,
                "mean_left_boundary_error": line_means["left"],
                "mean_right_boundary_error": line_means["right"],
                "mean_back_boundary_error": line_means["back"],
                "mean_boundary_error": float(np.mean(boundary_values)) if boundary_values else None,
                "mean_angle_error_deg": float(np.mean(angle_values)) if angle_values else None,
                "mean_vp_error": float(np.mean(vp_values)) if vp_values else None,
            }
        )

    summaries.sort(
        key=lambda item: (
            -item["mean_iou"],
            item["mean_boundary_error"] if item["mean_boundary_error"] is not None else float("inf"),
            item["failure_rate"],
            item["mean_vp_error"] if item["mean_vp_error"] is not None else float("inf"),
        )
    )
    return summaries


def _perspective_sorted(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        summaries,
        key=lambda item: (
            item["mean_angle_error_deg"] if item["mean_angle_error_deg"] is not None else float("inf"),
            item["mean_boundary_error"] if item["mean_boundary_error"] is not None else float("inf"),
            item["failure_rate"],
            -item["mean_iou"],
        ),
    )


def _save_method_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    fieldnames = [
        "method",
        "group",
        "samples",
        "failed",
        "failure_rate",
        "mean_iou",
        "mean_precision",
        "mean_recall",
        "mean_left_boundary_error",
        "mean_right_boundary_error",
        "mean_back_boundary_error",
        "mean_boundary_error",
        "mean_angle_error_deg",
        "mean_vp_error",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)


def _save_per_sample_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _iter_lsun_tasks(config: BenchmarkConfig) -> list[tuple[str, str]]:
    tasks: list[tuple[str, str]] = []
    root = Path(config.lsun_root)
    for split_name in config.splits:
        split_dir = root / split_name
        for image_path in sorted(split_dir.glob("*.jpg")):
            stem = image_path.with_suffix("")
            if stem.with_suffix(".mat").exists():
                tasks.append((split_name, str(stem)))
    return tasks


def _run_lsun_benchmark(config: BenchmarkConfig, geometry_config: GeometryConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = _iter_lsun_tasks(config)
    method_names = tuple(spec.name for spec in get_method_specs())
    all_records: list[dict[str, Any]] = []
    for batch_start in tqdm(range(0, len(tasks), config.parallel_batch_size), desc="LSUN benchmark batches"):
        batch = tasks[batch_start : batch_start + config.parallel_batch_size]
        if joblib is not None and config.parallel_n_jobs != 1 and len(batch) > 1:
            batch_results = joblib.Parallel(n_jobs=config.parallel_n_jobs, prefer="processes")(
                joblib.delayed(_process_lsun_sample)(split_name, stem_path, method_names, geometry_config)
                for split_name, stem_path in batch
            )
        else:
            batch_results = [
                _process_lsun_sample(split_name, stem_path, method_names, geometry_config)
                for split_name, stem_path in batch
            ]
        for sample_records in batch_results:
            all_records.extend(sample_records)
    return all_records, _aggregate_method_records(all_records)


def _save_lsun_debug(
    output_dir: Path,
    records: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    config: BenchmarkConfig,
) -> None:
    debug_root = output_dir / "lsun_debug"
    debug_root.mkdir(parents=True, exist_ok=True)
    by_method: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_method.setdefault(record["method"], []).append(record)

    for summary in summaries:
        method_name = summary["method"]
        method_dir = debug_root / method_name
        method_dir.mkdir(parents=True, exist_ok=True)
        valid_records = [record for record in by_method.get(method_name, []) if record["status"] == "ok"]
        best = sorted(valid_records, key=lambda item: item["metrics"]["iou"], reverse=True)[: config.save_best_per_method]
        worst = sorted(valid_records, key=lambda item: item["metrics"]["iou"])[: config.save_worst_per_method]
        for prefix, selected in (("best", best), ("worst", worst)):
            for rank, record in enumerate(selected, start=1):
                split_name, stem_name = record["sample_key"].split("/", 1)
                stem = Path(config.lsun_root) / split_name / stem_name
                image_rgb = np.asarray(Image.open(stem.with_suffix(".jpg")).convert("RGB"))
                layout = loadmat(stem.with_suffix(".mat"))["layout"].astype(np.uint8)
                gt_info = _ground_truth_info(layout)
                output = FloorPlaneMethodOutput(
                    construction_quad=np.asarray(record["construction_quad"], dtype=np.float32) if record["construction_quad"] is not None else None,
                    frame_clipped_polygon=[(float(x_coord), float(y_coord)) for x_coord, y_coord in record["frame_clipped_polygon"]] if record["frame_clipped_polygon"] is not None else None,
                    homography=None,
                    vanishing_point=np.asarray(record["vanishing_point"], dtype=np.float32) if record["vanishing_point"] is not None else None,
                    status=record["status"],
                    metadata=record["metadata"],
                )
                debug = draw_method_debug(
                    image_rgb=image_rgb,
                    floor_mask=gt_info["floor_mask"] * 255,
                    output=output,
                    gt_polygon=gt_info["floor_polygon"],
                    gt_vanishing_point=gt_info["vanishing_point"],
                )
                Image.fromarray(debug).save(method_dir / f"{prefix}_{rank:02d}__{stem_name}.png")


def _run_local_secondary(
    config: BenchmarkConfig,
    pipeline_config: PipelineConfig,
    deployable_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    if not deployable_summaries:
        return {"status": "skipped", "reason": "no deployable methods available"}
    annotation_path = Path(config.local_annotation_path)
    if not annotation_path.exists():
        return {"status": "skipped", "reason": f"annotation file not found: {annotation_path}"}

    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = payload.get("images", {})
    if not images:
        return {"status": "skipped", "reason": "no annotated images"}

    top_methods = [summary["method"] for summary in deployable_summaries[: config.local_top_k_methods]]
    top_specs = [get_method_spec(name) for name in top_methods]
    needs_wall_mask = any(spec.requires_wall_mask for spec in top_specs)

    segmenter = None
    if needs_wall_mask:
        segmenter = RoomLayoutSegmenter(pipeline_config.segmentation)
        segmenter.load()

    preview_floor_path = Path(config.local_preview_floor)
    if not preview_floor_path.is_absolute():
        preview_floor_path = (Path(config.config_path).resolve().parent.parent / preview_floor_path).resolve()
    preview_texture = np.asarray(Image.open(preview_floor_path).convert("RGB"))

    secondary_root = Path(config.output_dir) / "local_secondary"
    secondary_root.mkdir(parents=True, exist_ok=True)

    method_records: dict[str, list[dict[str, Any]]] = {name: [] for name in top_methods}
    for image_key, annotation in images.items():
        gt_polygon = annotation.get("frame_clipped_polygon")
        if not gt_polygon:
            continue
        image_path = Path(image_key)
        if not image_path.is_absolute():
            image_path = (Path(config.config_path).resolve().parent.parent / image_path).resolve()
        room_image = Image.open(image_path).convert("RGB")
        room_rgb = np.asarray(room_image)
        width, height = room_image.size
        floor_mask = polygon_to_mask(gt_polygon, width, height).astype(np.uint8) * 255
        wall_mask = segmenter.segment(room_image).wall_mask if segmenter is not None else None
        gt_mask = (floor_mask > 0).astype(np.uint8)

        for method_name in top_methods:
            output = run_floor_plane_method(
                name=method_name,
                floor_mask=floor_mask,
                wall_mask=wall_mask,
                layout_labels=None,
                image_rgb=room_rgb,
                geometry_config=pipeline_config.geometry,
            )
            overlay_dir = secondary_root / method_name
            overlay_dir.mkdir(parents=True, exist_ok=True)
            pred_mask = polygon_to_mask(output.frame_clipped_polygon, width, height) if output.frame_clipped_polygon else np.zeros_like(gt_mask)
            metrics = mask_metrics(pred_mask, gt_mask)
            method_records[method_name].append(
                {
                    "image": str(image_path),
                    "status": output.status,
                    "iou": metrics["iou"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                }
            )
            debug = draw_method_debug(
                image_rgb=room_rgb,
                floor_mask=floor_mask,
                output=output,
                gt_polygon=[(float(x_coord), float(y_coord)) for x_coord, y_coord in gt_polygon],
                gt_vanishing_point=None,
            )
            stem = image_path.stem
            Image.fromarray(debug).save(overlay_dir / f"{stem}__overlay.png")

            if output.status == "ok" and output.construction_quad is not None and output.frame_clipped_polygon is not None:
                pred_mask_u8 = pred_mask.astype(np.uint8) * 255
                plane_estimate = PlaneEstimate(
                    visible_floor_mask=pred_mask_u8,
                    plane_mask=pred_mask_u8,
                    quad=output.construction_quad.astype(np.float32),
                    metadata={"benchmark_method": method_name},
                )
                preview = render_floor_texture(
                    room_rgb=room_rgb,
                    texture_rgb=preview_texture,
                    plane_estimate=plane_estimate,
                    config=pipeline_config.rendering,
                )
                preview.image.save(overlay_dir / f"{stem}__warp_preview.png")

    summary = {
        "status": "ok",
        "top_methods": top_methods,
        "methods": {
            name: {
                "samples": len(items),
                "mean_iou": float(np.mean([item["iou"] for item in items])) if items else None,
                "mean_precision": float(np.mean([item["precision"] for item in items])) if items else None,
                "mean_recall": float(np.mean([item["recall"] for item in items])) if items else None,
            }
            for name, items in method_records.items()
        },
    }
    (secondary_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    pipeline_config = PipelineConfig.from_file()
    benchmark_config = BenchmarkConfig.from_file()
    output_dir = Path(benchmark_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records, summaries = _run_lsun_benchmark(benchmark_config, pipeline_config.geometry)
    _save_method_csv(output_dir / "method_metrics.csv", summaries)
    _save_per_sample_jsonl(output_dir / "per_sample.jsonl", records)
    _save_lsun_debug(output_dir, records, summaries, benchmark_config)

    deployable = [summary for summary in summaries if summary["group"] == "deployable"]
    oracle = [summary for summary in summaries if summary["group"] == "oracle"]
    perspective_all = _perspective_sorted(summaries)
    deployable_perspective = _perspective_sorted(deployable)
    oracle_perspective = _perspective_sorted(oracle)
    try:
        local_secondary = _run_local_secondary(benchmark_config, pipeline_config, deployable_perspective)
    except Exception as exc:
        local_secondary = {"status": "failed", "reason": str(exc)}

    summary_payload = {
        "config": asdict(benchmark_config),
        "joblib_available": joblib is not None,
        "leaderboards": {
            "all": summaries,
            "deployable": deployable,
            "oracle": oracle,
            "perspective_all": perspective_all,
            "perspective_deployable": deployable_perspective,
            "perspective_oracle": oracle_perspective,
        },
        "lsun": {
            "splits": list(benchmark_config.splits),
            "sample_records": len({record["sample_key"] for record in records}),
            "method_records": len(records),
        },
        "local_secondary": local_secondary,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved floor-plane benchmark to {output_dir}")
    print("Leaderboard:")
    for index, row in enumerate(summaries, start=1):
        boundary_value = row["mean_boundary_error"]
        boundary_text = f"{boundary_value:.2f}" if boundary_value is not None else "nan"
        angle_value = row["mean_angle_error_deg"]
        angle_text = f"{angle_value:.2f}" if angle_value is not None else "nan"
        print(
            f"{index:02d}. {row['method']}: IoU={row['mean_iou']:.4f} "
            f"boundary={boundary_text} angle={angle_text} "
            f"failure={row['failure_rate']:.3f}"
        )

    print("Perspective leaderboard:")
    for index, row in enumerate(perspective_all, start=1):
        boundary_value = row["mean_boundary_error"]
        boundary_text = f"{boundary_value:.2f}" if boundary_value is not None else "nan"
        angle_value = row["mean_angle_error_deg"]
        angle_text = f"{angle_value:.2f}" if angle_value is not None else "nan"
        print(
            f"{index:02d}. {row['method']}: angle={angle_text} "
            f"boundary={boundary_text} IoU={row['mean_iou']:.4f}"
        )


if __name__ == "__main__":
    main()
