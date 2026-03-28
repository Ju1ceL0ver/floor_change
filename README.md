# Floor Change API

Deterministic floor replacement service built around:

- `Mask2Former` room layout segmentation
- automatic floor-plane estimation from floor and wall masks
- projective texture warp instead of generative image synthesis
- room-light transfer and occlusion-safe compositing

This design is meant for accurate straight lines, stable seams and predictable results on many room photos.

The default geometry mode is now `learned_geometry_quad`, with automatic fallback to `current_auto_quad` if the learned checkpoint is missing or invalid.

## Create the environment

```powershell
conda env create -f environment.cpu.yml
conda activate floor-change-cpu
```

## Run the API

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

The service loads the local checkpoint from [config/settings.toml](C:/Users/Juice_Lover/floor_change/config/settings.toml).

## Endpoints

### `GET /health`

Returns the active deterministic pipeline config and whether the segmenter is already loaded.

### `POST /generate`

Multipart form fields:

- `images`: exactly 2 files in order: room image, then floor texture image

Example:

```powershell
curl -X POST "http://127.0.0.1:8000/generate" `
  -F "images=@rooms\\room.jpg" `
  -F "images=@floors\\catalog.webp" `
  -o result.png
```

### `POST /generate/hf`

Compatibility alias for `/generate`. It now uses the same deterministic pipeline.

## Batch test on folders

Put test room photos into `rooms/` and floor textures into `floors/`, then run:

```powershell
python -m app.batch_demo
```

Generated files go to `outputs/`:

- final render: `room__floor.png`
- debug plane overlay: `room__floor__debug.png`
- visible floor mask: `room__floor__visible_mask.png`
- filled plane mask: `room__floor__plane_mask.png`

`pair_mode` is configured in `config/settings.toml`:

- `cartesian`: every room with every floor
- `zip`: first room with first floor, second with second, and so on

## Full-width mask experiment

If the auto plane width distorts the floor texture too much, run:

```powershell
python -m app.full_width_mask_experiment
```

This experiment:

- keeps only the top and bottom floor boundaries
- expands the render plane to the full image width
- avoids side-edge perspective squeezing
- clips the final result strictly by the visible floor mask from `Mask2Former`

Outputs are written to `outputs/full_width_mask_experiment/`.

## Floor-plane benchmark

To compare several plane-consistent floor warp solvers on `LSUN val`, run:

```powershell
python -m app.floor_plane_benchmark
```

The benchmark reads `benchmark` settings from [config/settings.toml](C:/Users/Juice_Lover/floor_change/config/settings.toml) and writes:

- `outputs/floor_plane_benchmark/summary.json`
- `outputs/floor_plane_benchmark/method_metrics.csv`
- `outputs/floor_plane_benchmark/per_sample.jsonl`
- `outputs/floor_plane_benchmark/lsun_debug/<method>/...`
- `outputs/floor_plane_benchmark/local_secondary/...`

Compared methods:

- `current_auto_quad`
- `mask_convex_quad`
- `mask_vp_quad`
- `wall_contact_quad`
- `learned_geometry_quad`
- `layout_plane_solver`
- `oracle_homography_fit`

The main ranking is based on floor-region IoU on `LSUN val`. Boundary errors and vanishing-point errors are reported as tie-breaker geometry diagnostics.

## Learned floor-plane model

To train the learned deployable plane solver on `LSUN train` and validate it on `LSUN val`, run:

```powershell
python -m app.train_floor_plane_model
```

The training config is stored in the `learned_floor_plane` section of [config/settings.toml](C:/Users/Juice_Lover/floor_change/config/settings.toml).

Artifacts are written to:

- `outputs/floor_plane_learning/lsun_geometry_cache.npz`
- `outputs/floor_plane_learning/best_learned_geometry.pt`
- `outputs/floor_plane_learning/train_metrics.json`

The learned solver uses:

- resized floor and wall masks
- profile features from all floor pixels
- heuristic candidate quads as auxiliary priors
- a deterministic post-refine step against the floor mask to preserve perspective while improving coverage

## Plane annotation tool

To annotate a small floor-plane keypoint model, run:

```powershell
python -m app.plane_annotator
```

The tool reads images from `annotation.images_dir` and saves labels to `annotation.output_path`.

Label protocol:

- annotate the full floor plane, not only the visible floor mask
- imagine furniture is transparent and continue the plane behind it
- point order is free: just mark 4 construction vertices in any slot order
- points may be outside the image frame; the annotator gives a padded construction area around the image
- the tool saves both `construction_quad` and an automatically derived `frame_clipped_polygon`
- post-processing can sort the 4 points later by geometry
- mark a point as `occluded` if it is inferred behind furniture or another obstacle

The annotator supports:

- direct point placement on the image
- direct point placement outside the image frame in padded space
- live padding resize with `=` and `-`
- live semi-transparent floor preview warped by the current construction quad
- `P` to toggle the preview and `F` to cycle through textures from `floors/`
- preview board rotation with `Q` / `E`
- preview board size scaling with `Z` / `X`
- `0` resets preview rotation and board size to defaults
- point dragging
- arrow-key nudging for precise edits
- per-point `occluded` flags
- auto-seeding from the current geometric estimator through the `Auto plane` action

## Notes

- The current geometry stage is fully automatic.
- The renderer is already split from geometry, so a future small model with 4 plane corners or other floor-plane hints can be plugged in without changing the compositing stage.
- If the segmentation checkpoint label order changes after retraining, update `floor_label` and `wall_label` in the config.
