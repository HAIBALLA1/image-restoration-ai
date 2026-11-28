"""Shared runtime setup and checkpoint IO."""

import logging
import os
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from image_restoration.models import build_model


def resolve_device(name: str) -> torch.device:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if name == "auto"
        else torch.device(name)
    )
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Expected auto, cpu or cuda[:index]")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"Unavailable device: {device}")
    return device


def setup(cfg: DictConfig) -> torch.device:
    if cfg.seed < 0 or cfg.cpu_threads < 1:
        raise ValueError("Expected a nonnegative seed and positive thread count")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed % 2**32)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.cpu_threads)
    cv2.setNumThreads(cfg.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    logging.basicConfig(level=logging.INFO)
    return resolve_device(cfg.device)


def atomic_save(payload: dict, path: Path) -> None:
    # Replace the checkpoint only after the new file has been written successfully.
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("version") != 1:
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return checkpoint


def load_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = read_checkpoint(path)
    model = build_model(**checkpoint["model"])
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval(), checkpoint


@contextmanager
def tracking_run(cfg: DictConfig, name: str):
    """Open a tracking run only when requested."""
    if not cfg.tracking.enabled:
        yield None
        return
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Install the tracking extra to use MLflow") from exc
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", cfg.tracking.uri))
    mlflow.set_experiment(cfg.experiment)
    with mlflow.start_run(run_name=name):
        mlflow.log_text(OmegaConf.to_yaml(cfg, resolve=True), "hydra_config.yaml")
        for group in ("model", "data", "training", "noise"):
            mlflow.log_params({f"{group}.{key}": value for key, value in cfg[group].items()})
        mlflow.log_params({"seed": cfg.seed, "device": cfg.device})
        yield mlflow
