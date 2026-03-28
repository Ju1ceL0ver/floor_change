from __future__ import annotations

from itertools import product
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm

from app.pipeline import get_service

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
GAP_PX = 20
PANEL_BG = (18, 18, 18)
CANVAS_BG = (245, 245, 245)
TEXT_COLOR = (255, 255, 255)


def _collect_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def _fit_panel(image: Image.Image, panel_size: tuple[int, int]) -> Image.Image:
    fitted = ImageOps.contain(image.convert("RGB"), panel_size, method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", panel_size, PANEL_BG)
    offset = (
        (panel_size[0] - fitted.width) // 2,
        (panel_size[1] - fitted.height) // 2,
    )
    canvas.paste(fitted, offset)
    return canvas


def _captioned_panel(image: Image.Image, panel_size: tuple[int, int], caption: str) -> Image.Image:
    caption_height = 42
    panel = Image.new("RGB", (panel_size[0], panel_size[1] + caption_height), PANEL_BG)
    panel.paste(_fit_panel(image, panel_size), (0, caption_height))
    draw = ImageDraw.Draw(panel)
    draw.text((12, 12), caption, fill=TEXT_COLOR)
    return panel


def _build_triptych(
    room_image: Image.Image,
    floor_image: Image.Image,
    result_image: Image.Image,
    room_name: str,
    floor_name: str,
) -> Image.Image:
    panel_size = result_image.size
    room_panel = _captioned_panel(room_image, panel_size, f"room: {room_name}")
    floor_panel = _captioned_panel(floor_image, panel_size, f"catalog: {floor_name}")
    result_panel = _captioned_panel(result_image, panel_size, "replacement")

    total_width = room_panel.width * 3 + GAP_PX * 4
    total_height = room_panel.height + GAP_PX * 2
    canvas = Image.new("RGB", (total_width, total_height), CANVAS_BG)
    x = GAP_PX
    for panel in (room_panel, floor_panel, result_panel):
        canvas.paste(panel, (x, GAP_PX))
        x += panel.width + GAP_PX
    return canvas


def main() -> None:
    service = get_service()
    service.load()

    root_dir = Path(service.config.config_path).resolve().parent.parent
    rooms_dir = (root_dir / service.config.batch.rooms_dir).resolve()
    floors_dir = (root_dir / service.config.batch.floors_dir).resolve()
    mode_name = service.config.geometry.mode.strip().lower()
    output_dir = (root_dir / service.config.batch.output_dir / f"triptychs_{mode_name}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    room_paths = _collect_images(rooms_dir)
    floor_paths = _collect_images(floors_dir)
    if not room_paths:
        raise RuntimeError(f"No room images found in {rooms_dir}")
    if not floor_paths:
        raise RuntimeError(f"No floor textures found in {floors_dir}")

    pairs = list(product(room_paths, floor_paths))
    for room_path, floor_path in tqdm(pairs, desc="Generating triptychs", unit="pair"):
        with Image.open(room_path) as room_image_handle:
            room_image = room_image_handle.convert("RGB")
        with Image.open(floor_path) as floor_image_handle:
            floor_image = floor_image_handle.convert("RGB")

        request_id = f"triptych_{room_path.stem}_{floor_path.stem}"
        artifacts = service.render(room_image, floor_image, request_id=request_id)
        triptych = _build_triptych(
            room_image=room_image,
            floor_image=floor_image,
            result_image=artifacts.image,
            room_name=room_path.stem,
            floor_name=floor_path.stem,
        )

        base_name = f"{room_path.stem}__{floor_path.stem}"
        triptych.save(output_dir / f"{base_name}__triptych.png")
        artifacts.image.save(output_dir / f"{base_name}__replacement.png")


if __name__ == "__main__":
    main()
