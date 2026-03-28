from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.floor_plane_learning import (
    FloorPlaneTrainDataset,
    LearnedFloorPlaneConfig,
    build_or_load_cache,
    create_model_from_cache,
    params_to_quad_tensor,
    save_training_metrics,
    set_learning_seed,
    weighted_plane_loss,
)
from app.geometry import GeometryConfig


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_param_loss = 0.0
    total_quad_loss = 0.0
    total_corner_mae = 0.0
    total_count = 0

    iterator = tqdm(loader, desc="Train" if training else "Val", unit="batch", leave=False)
    for batch in iterator:
        masks = batch["masks"]
        profiles = batch["profiles"]
        candidates = batch["candidates"]
        targets = batch["targets"]

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            predicted = model(masks, profiles, candidates)
            loss, metrics = weighted_plane_loss(predicted, targets)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

        predicted_quad = params_to_quad_tensor(predicted)
        target_quad = params_to_quad_tensor(targets)
        corner_mae = torch.mean(torch.abs(predicted_quad - target_quad)).detach().cpu().item()

        batch_size = int(masks.shape[0])
        total_count += batch_size
        total_loss += metrics["loss"] * batch_size
        total_param_loss += metrics["param_loss"] * batch_size
        total_quad_loss += metrics["quad_loss"] * batch_size
        total_corner_mae += corner_mae * batch_size
        iterator.set_postfix(loss=f"{metrics['loss']:.4f}", quad=f"{metrics['quad_loss']:.4f}", mae=f"{corner_mae:.4f}")

    if total_count == 0:
        return {"loss": 0.0, "param_loss": 0.0, "quad_loss": 0.0, "corner_mae": 0.0}
    return {
        "loss": total_loss / total_count,
        "param_loss": total_param_loss / total_count,
        "quad_loss": total_quad_loss / total_count,
        "corner_mae": total_corner_mae / total_count,
    }


def main() -> None:
    config = LearnedFloorPlaneConfig.from_settings()
    geometry_config = GeometryConfig()
    set_learning_seed(config.seed)

    print("Building/loading learned floor-plane cache...")
    cache = build_or_load_cache(config, geometry_config)
    train_dataset = FloorPlaneTrainDataset(cache["train"])
    val_dataset = FloorPlaneTrainDataset(cache["val"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        drop_last=False,
    )

    model = create_model_from_cache(cache["train"], config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    checkpoint_path = Path(config.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(config.metrics_path)
    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_payload: dict | None = None
    stale_epochs = 0

    epoch_iterator = tqdm(range(1, config.epochs + 1), desc="Epochs", unit="epoch")
    for epoch_index in epoch_iterator:
        train_metrics = _run_epoch(model, train_loader, optimizer)
        with torch.inference_mode():
            val_metrics = _run_epoch(model, val_loader, optimizer=None)

        epoch_record = {
            "epoch": epoch_index,
            "train_loss": train_metrics["loss"],
            "train_param_loss": train_metrics["param_loss"],
            "train_quad_loss": train_metrics["quad_loss"],
            "train_corner_mae": train_metrics["corner_mae"],
            "val_loss": val_metrics["loss"],
            "val_param_loss": val_metrics["param_loss"],
            "val_quad_loss": val_metrics["quad_loss"],
            "val_corner_mae": val_metrics["corner_mae"],
        }
        history.append(epoch_record)
        epoch_iterator.set_postfix(
            train=f"{train_metrics['loss']:.4f}",
            val=f"{val_metrics['loss']:.4f}",
            corner=f"{val_metrics['corner_mae']:.4f}",
        )

        if val_metrics["loss"] + 1e-6 < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch_index
            stale_epochs = 0
            best_payload = {
                "epoch": epoch_index,
                "best_val_loss": best_val_loss,
                "model_state_dict": model.state_dict(),
                "profile_dim": int(cache["train"].profiles.shape[1]),
                "candidate_dim": int(cache["train"].candidates.shape[1]),
                "config": asdict(config),
                "geometry_config": asdict(geometry_config),
            }
            torch.save(best_payload, checkpoint_path)
        else:
            stale_epochs += 1

        save_training_metrics(
            metrics_path,
            {
                "config": asdict(config),
                "geometry_config": asdict(geometry_config),
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "history": history,
            },
        )

        if stale_epochs >= config.patience:
            break

    if best_payload is None:
        raise RuntimeError("Training completed without producing a valid checkpoint.")

    print(f"Best epoch: {best_epoch}")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
