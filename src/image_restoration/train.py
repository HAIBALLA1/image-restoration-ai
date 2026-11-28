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
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    gradient_scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    amp: bool,
) -> float:
    """Update the model and return the mean training loss per image."""
    model.train()
    total_loss = 0.0
    image_count = 0
    for noisy_images, clean_images in loader:
        noisy_images, clean_images = noisy_images.to(device), clean_images.to(device)
        # Clear old gradients before computing the update for this batch.
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp):
            restored_images = model(noisy_images)
            batch_loss = loss_function(restored_images, clean_images)
        # Scaling protects small gradients when CUDA mixed precision is enabled.
        gradient_scaler.scale(batch_loss).backward()
        gradient_scaler.step(optimizer)
        gradient_scaler.update()

        # Weight each batch by its size because the last batch may be smaller.
        batch_size = len(clean_images)
        total_loss += batch_loss.detach().item() * batch_size
        image_count += batch_size

    return total_loss / image_count


@torch.inference_mode()
def validate(model, loader, loss_function, device) -> dict[str, float]:
    """Measure loss and image quality on the validation set."""
    model.eval()
    total_loss = 0.0
    image_scores = []
    for noisy_images, clean_images in loader:
        restored_images = model(noisy_images.to(device)).cpu()
        total_loss += loss_function(restored_images, clean_images).item() * len(clean_images)
        for restored_image, clean_image in zip(restored_images, clean_images, strict=True):
            image_scores.append(image_metrics(restored_image, clean_image))
    average_scores = summarize(image_scores)
    validation_metrics = {"val_loss": total_loss / len(image_scores)}
    for metric_name in image_scores[0]:
        validation_metrics[metric_name] = average_scores[f"{metric_name}_mean"]
    return validation_metrics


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
    datasets = make_datasets(cfg, test=False)
    training_data = datasets["train"]
    model_config = OmegaConf.to_container(cfg.model, resolve=True)
    model = build_model(**model_config).to(device)
    loss_function = objective(settings.loss)
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    if settings.optimizer not in optimizers:
        raise ValueError(f"Unknown optimizer: {settings.optimizer}")
    optimizer = optimizers[settings.optimizer](
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, settings.step_size, settings.gamma)
    use_mixed_precision = settings.amp and device.type == "cuda"
    gradient_scaler = torch.amp.GradScaler("cuda", enabled=use_mixed_precision)
    output_dir = Path(cfg.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.to_container(cfg, resolve=True)
    resume_settings = {
        "model": model_config,
        "data": config["data"],
        "noise": config["noise"],
        "seed": cfg.seed,
        "training": {
            key: value
            for key, value in config["training"].items()
            if key not in {"resume", "epochs"}
        },
    }
    start_epoch = 1
    epochs_without_improvement = 0
    best_validation_loss = math.inf
    history = []
    best_weights = None
    if settings.resume:
        checkpoint = read_checkpoint(Path(settings.resume))
        if checkpoint["signature"] != resume_settings:
            raise ValueError("Resume configuration must match checkpoint training settings")
        # Restore both the model and the settings that control its next update.
        model.load_state_dict(checkpoint["weights"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        gradient_scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        epochs_without_improvement = checkpoint["stale"]
        best_validation_loss = checkpoint["best"]
        history = checkpoint["history"]
        best_weights = checkpoint["best_weights"]
        if start_epoch > settings.epochs or epochs_without_improvement >= settings.patience:
            raise ValueError("Checkpoint already meets the epoch or early stopping limit")
        atomic_save(
            {"version": 1, "model": model_config, "weights": best_weights, "config": config},
            output_dir / "best.pt",
        )

    validation_loader = make_loader(datasets["validation"], cfg, device)
    start_time = perf_counter()
    with tracking_run(cfg, f"train-{cfg.model.name}") as mlflow_run:
        if mlflow_run:
            mlflow_run.log_param("trainable_parameters", parameter_count(model))
        for epoch in range(start_epoch, settings.epochs + 1):
            # The epoch sets the seeds for training noise and batch order.
            training_data.epoch = epoch
            training_loader = make_loader(training_data, cfg, device)
            train_loss = train_one_epoch(
                model,
                training_loader,
                loss_function,
                optimizer,
                gradient_scaler,
                device,
                amp=use_mixed_precision,
            )
            epoch_metrics = validate(model, validation_loader, loss_function, device)
            epoch_metrics.update(
                epoch=epoch,
                train_loss=train_loss,
                lr=optimizer.param_groups[0]["lr"],
            )
            if not math.isfinite(epoch_metrics["val_loss"]) or not math.isfinite(
                epoch_metrics["train_loss"]
            ):
                raise FloatingPointError("Nonfinite training or validation loss")
            history.append(epoch_metrics)
            log.info("Epoch %d: %s", epoch, epoch_metrics)
            if mlflow_run:
                mlflow_run.log_metrics(
                    {
                        name: value
                        for name, value in epoch_metrics.items()
                        if name != "epoch" and math.isfinite(value)
                    },
                    step=epoch,
                )
            scheduler.step()
            model_weights = model.state_dict()
            model_checkpoint = {
                "version": 1,
                "model": model_config,
                "weights": model_weights,
                "config": config,
            }
            # Validation loss determines which checkpoint to use for inference.
            if epoch_metrics["val_loss"] < best_validation_loss:
                best_validation_loss = epoch_metrics["val_loss"]
                epochs_without_improvement = 0
                best_weights = {
                    key: value.detach().cpu().clone() for key, value in model_weights.items()
                }
                atomic_save(model_checkpoint, output_dir / "best.pt")
            else:
                epochs_without_improvement += 1
            # Save the latest training state so the next epoch can be resumed.
            atomic_save(
                model_checkpoint
                | {
                    "signature": resume_settings,
                    "epoch": epoch,
                    "best": best_validation_loss,
                    "stale": epochs_without_improvement,
                    "best_weights": best_weights,
                    "history": history,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": gradient_scaler.state_dict(),
                },
                output_dir / "last.pt",
            )
            if epochs_without_improvement >= settings.patience:
                break
        training_seconds = perf_counter() - start_time
        history_path = output_dir / "history.json"
        public_history = [
            {key: value if math.isfinite(value) else None for key, value in epoch_metrics.items()}
            for epoch_metrics in history
        ]
        history_path.write_text(json.dumps(public_history, indent=2) + "\n", encoding="utf-8")
        curve_path = output_dir / "training.png"
        training_curves(public_history, curve_path)
        if mlflow_run:
            mlflow_run.log_metric("training_seconds", training_seconds)
            for path in (
                history_path,
                curve_path,
                output_dir / "best.pt",
                output_dir / "last.pt",
            ):
                mlflow_run.log_artifact(str(path))
    return history


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
