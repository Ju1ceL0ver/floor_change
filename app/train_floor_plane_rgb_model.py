from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.floor_plane_learning import params_to_quad_tensor, weighted_plane_loss
from app.floor_plane_rgb_learning import (
    RGBFloorPlaneConfig,
    RGBFloorPlaneDataset,
    build_or_load_rgb_cache,
    create_rgb_model,
    save_rgb_training_metrics,
    set_rgb_seed,
)


def _last_checkpoint_path(best_checkpoint_path: Path) -> Path:
    return best_checkpoint_path.with_name(f"{best_checkpoint_path.stem}_last{best_checkpoint_path.suffix}")


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    scaler: torch.cuda.amp.GradScaler | None,
    channels_last: bool,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_param_loss = 0.0
    total_quad_loss = 0.0
    total_corner_mae = 0.0
    total_count = 0

    iterator = tqdm(loader, desc="Train RGB" if training else "Val RGB", unit="batch", leave=False)
    for batch in iterator:
        images = batch["image"].to(device, non_blocking=device.type == "cuda")
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        targets = batch["target"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp and amp_dtype is not None,
            ):
                predicted = model(images)
            predicted_fp32 = predicted.float()
            targets_fp32 = targets.float()
            loss, metrics = weighted_plane_loss(predicted_fp32, targets_fp32)
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()

        predicted_quad = params_to_quad_tensor(predicted_fp32)
        target_quad = params_to_quad_tensor(targets_fp32)
        corner_mae = torch.mean(torch.abs(predicted_quad - target_quad)).detach().cpu().item()
        batch_size = int(images.shape[0])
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
    config = RGBFloorPlaneConfig.from_settings()
    set_rgb_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision(config.matmul_precision)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    use_amp = bool(config.use_amp and (device.type == "cuda" or device.type == "cpu"))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(config.use_amp and device.type == "cuda"))

    print(f"Building/loading RGB teacher cache on device={device}...")
    cache = build_or_load_rgb_cache(config)
    train_dataset = RGBFloorPlaneDataset(cache["train"])
    val_dataset = RGBFloorPlaneDataset(cache["val"])
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    model = create_rgb_model(config).to(device)
    if config.channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    checkpoint_path = Path(config.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    last_checkpoint_path = _last_checkpoint_path(checkpoint_path)
    metrics_path = Path(config.metrics_path)
    history: list[dict[str, float | int | str]] = []
    best_val_loss = float("inf")
    best_epoch = -1
    stale_epochs = 0
    start_epoch = 1

    resume_checkpoint = last_checkpoint_path if last_checkpoint_path.exists() else checkpoint_path
    if resume_checkpoint.exists():
        payload = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(payload["model_state_dict"])
        best_val_loss = float(payload.get("best_val_loss", best_val_loss))
        best_epoch = int(payload.get("best_epoch", payload.get("epoch", best_epoch)))
        optimizer_state = payload.get("optimizer_state_dict")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as fh:
                existing = __import__("json").load(fh)
            history = list(existing.get("history", []))
        if history:
            start_epoch = max(int(item["epoch"]) for item in history) + 1
        else:
            start_epoch = int(payload.get("last_epoch", payload.get("epoch", 0))) + 1
        stale_epochs = int(payload.get("stale_epochs", stale_epochs))
        print(
            f"Resuming RGB training from epoch {start_epoch} "
            f"using {resume_checkpoint.name} with best_val_loss={best_val_loss:.6f}"
        )
    else:
        warm_start_path = Path(config.warm_start_checkpoint)
        if warm_start_path.exists():
            payload = torch.load(warm_start_path, map_location=device)
            model.load_state_dict(payload["model_state_dict"])
            print(f"Warm-starting RGB training from {warm_start_path.name}")

    epoch_iterator = tqdm(range(start_epoch, config.epochs + 1), desc="RGB epochs", unit="epoch")
    for epoch_index in epoch_iterator:
        train_metrics = _run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
            channels_last=config.channels_last,
        )
        with torch.inference_mode():
            val_metrics = _run_epoch(
                model,
                val_loader,
                optimizer=None,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                scaler=None,
                channels_last=config.channels_last,
            )

        record = {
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
        history.append(record)
        epoch_iterator.set_postfix(
            train=f"{train_metrics['loss']:.4f}",
            val=f"{val_metrics['loss']:.4f}",
            corner=f"{val_metrics['corner_mae']:.4f}",
        )

        if val_metrics["loss"] + 1e-6 < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch_index
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch_index,
                    "best_val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": asdict(config),
                    "device": str(device),
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1

        torch.save(
            {
                "epoch": epoch_index,
                "last_epoch": epoch_index,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "stale_epochs": stale_epochs,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": asdict(config),
                "device": str(device),
            },
            last_checkpoint_path,
        )
        save_rgb_training_metrics(
            metrics_path,
            {
                "config": asdict(config),
                "device": str(device),
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "history": history,
            },
        )

        if stale_epochs >= config.patience:
            break

    print(f"Best epoch: {best_epoch}")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
