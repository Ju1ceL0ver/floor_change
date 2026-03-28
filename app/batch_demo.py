from __future__ import annotations

from itertools import product
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from app.pipeline import get_service

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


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


def main() -> None:
    service = get_service()
    service.load()

    root_dir = Path(service.config.config_path).resolve().parent.parent
    batch_config = service.config.batch
    rooms_dir = (root_dir / batch_config.rooms_dir).resolve()
    floors_dir = (root_dir / batch_config.floors_dir).resolve()
    output_dir = (root_dir / batch_config.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    room_paths = _collect_images(rooms_dir)
    floor_paths = _collect_images(floors_dir)
    if not room_paths:
        raise RuntimeError(f"No room images found in {rooms_dir}")
    if not floor_paths:
        raise RuntimeError(f"No floor textures found in {floors_dir}")

    pairs = _build_pairs(room_paths, floor_paths, batch_config.pair_mode)
    for room_path, floor_path in tqdm(pairs, desc="Rendering floor replacements", unit="pair"):
        with Image.open(room_path) as room_image:
            room_rgb = room_image.convert("RGB")
        with Image.open(floor_path) as floor_image:
            floor_rgb = floor_image.convert("RGB")

        request_id = f"{room_path.stem}_{floor_path.stem}"
        artifacts = service.render(room_rgb, floor_rgb, request_id=request_id)
        base_name = f"{room_path.stem}__{floor_path.stem}"
        artifacts.image.save(output_dir / f"{base_name}.png")
        artifacts.debug_image.save(output_dir / f"{base_name}__debug.png")
        artifacts.visible_floor_mask.save(output_dir / f"{base_name}__visible_mask.png")
        artifacts.plane_mask.save(output_dir / f"{base_name}__plane_mask.png")


if __name__ == "__main__":
    main()
