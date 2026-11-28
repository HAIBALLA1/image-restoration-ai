"""Hydra training command and resumable validation-driven trainer."""

import json
import logging
import math
from pathlib import Path
from time import perf_counter

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from image_restoration.data import make_datasets, make_loader
from image_restoration.metrics import image_metrics, summarize
from image_restoration.models import build_model, parameter_count
from image_restoration.runtime import atomic_save, read_checkpoint, setup, tracking_run
from image_restoration.visualize import training_curves

log = logging.getLogger(__name__)


def objective(name: str) -> nn.Module:
    if name == "mse":
        return nn.MSELoss()
    if name == "l1":
        return nn.L1Loss()
    raise ValueError(f"Unknown loss: {name}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    amp: bool,
) -> float:
    """Update the model and return the mean training loss per image."""
    model.train()
    total_loss = 0.0
    image_count = 0
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp):
            loss = criterion(model(noisy), clean)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach().item() * len(clean)
        image_count += len(clean)
    return total_loss / image_count


@torch.inference_mode()
def validate(model, loader, criterion, device) -> dict[str, float]:
    model.eval()
    total = 0.0
    scores = []
    for noisy, clean in loader:
        prediction = model(noisy.to(device)).cpu()
        total += criterion(prediction, clean).item() * len(clean)
        scores.extend(image_metrics(a, b) for a, b in zip(prediction, clean, strict=True))
    stats = summarize(scores)
    return {"val_loss": total / len(scores), **{key: stats[f"{key}_mean"] for key in scores[0]}}


def train(cfg: DictConfig) -> list[dict]:
    device = setup(cfg)
    settings = cfg.training
    if (
        min(settings.epochs, settings.batch_size, settings.patience, settings.step_size) < 1
        or settings.lr <= 0
        or settings.workers < 0
        or not 0 < settings.gamma <= 1
    ):
        raise ValueError("Invalid training settings")
    data = make_datasets(cfg, test=False)
    model_spec = OmegaConf.to_container(cfg.model, resolve=True)
    model = build_model(**model_spec).to(device)
    criterion = objective(settings.loss)
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    if settings.optimizer not in optimizers:
        raise ValueError(f"Unknown optimizer: {settings.optimizer}")
    optimizer = optimizers[settings.optimizer](
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, settings.step_size, settings.gamma)
    amp = settings.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    destination = Path(cfg.output)
    destination.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.to_container(cfg, resolve=True)
    signature = {
        "model": model_spec,
        "data": config["data"],
        "noise": config["noise"],
        "seed": cfg.seed,
        "training": {
            key: value
            for key, value in config["training"].items()
            if key not in {"resume", "epochs"}
        },
    }
    first, stale, best, history = 1, 0, math.inf, []
    best_weights = None
    if settings.resume:
        state = read_checkpoint(Path(settings.resume))
        if state["signature"] != signature:
            raise ValueError("Resume configuration must match checkpoint training settings")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first, stale, best, history = (
            state["epoch"] + 1,
            state["stale"],
            state["best"],
            state["history"],
        )
        best_weights = state["best_weights"]
        if first > settings.epochs or stale >= settings.patience:
            raise ValueError("Checkpoint already meets the epoch or early stopping limit")
        atomic_save(
            {"version": 1, "model": model_spec, "weights": best_weights, "config": config},
            destination / "best.pt",
        )

    validation = make_loader(data["validation"], cfg, device)
    started = perf_counter()
    with tracking_run(cfg, f"train-{cfg.model.name}") as tracker:
        if tracker:
            tracker.log_param("trainable_parameters", parameter_count(model))
        for epoch in range(first, settings.epochs + 1):
            data["train"].epoch = epoch
            training_loader = make_loader(data["train"], cfg, device)
            train_loss = train_one_epoch(
                model, training_loader, criterion, optimizer, scaler, device, amp=amp
            )
            row = validate(model, validation, criterion, device)
            row.update(
                epoch=epoch,
                train_loss=train_loss,
                lr=optimizer.param_groups[0]["lr"],
            )
            if not math.isfinite(row["val_loss"]) or not math.isfinite(row["train_loss"]):
                raise FloatingPointError("Nonfinite training or validation loss")
            history.append(row)
            log.info("Epoch %d: %s", epoch, row)
            if tracker:
                tracker.log_metrics(
                    {k: v for k, v in row.items() if k != "epoch" and math.isfinite(v)}, step=epoch
                )
            scheduler.step()
            weights = model.state_dict()
            base = {"version": 1, "model": model_spec, "weights": weights, "config": config}
            if row["val_loss"] < best:
                best, stale = row["val_loss"], 0
                best_weights = {key: value.detach().cpu().clone() for key, value in weights.items()}
                atomic_save(base, destination / "best.pt")
            else:
                stale += 1
            atomic_save(
                base
                | {
                    "signature": signature,
                    "epoch": epoch,
                    "best": best,
                    "stale": stale,
                    "best_weights": best_weights,
                    "history": history,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                destination / "last.pt",
            )
            if stale >= settings.patience:
                break
        elapsed = perf_counter() - started
        history_path = destination / "history.json"
        public_history = [
            {key: value if math.isfinite(value) else None for key, value in row.items()}
            for row in history
        ]
        history_path.write_text(json.dumps(public_history, indent=2) + "\n", encoding="utf-8")
        curve_path = destination / "training.png"
        training_curves(public_history, curve_path)
        if tracker:
            tracker.log_metric("training_seconds", elapsed)
            for path in (
                history_path,
                curve_path,
                destination / "best.pt",
                destination / "last.pt",
            ):
                tracker.log_artifact(str(path))
    return history


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
