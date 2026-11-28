"""Checkpoint inference on individual images or recursively on a folder."""

import argparse
import logging
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from image_restoration.data import image_paths, read_rgb, to_tensor
from image_restoration.runtime import load_model, resolve_device

log = logging.getLogger(__name__)


@torch.inference_mode()
def predict(model: nn.Module, image: Tensor, device: torch.device) -> Tensor:
    return model(image.unsqueeze(0).to(device))[0].cpu()


def write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write image: {path}")


def restore_images(
    checkpoint: Path,
    source: Path,
    output: Path,
    device_name: str = "auto",
    expected_model: str | None = None,
    compare: bool = False,
) -> list[Path]:
    device = resolve_device(device_name)
    model, payload = load_model(checkpoint, device)
    if expected_model and payload["model"]["name"] != expected_model:
        raise ValueError(
            f"Checkpoint contains {payload['model']['name']}, expected {expected_model}"
        )
    folder = source.is_dir()
    if folder and output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output directory must be outside the input directory")
    images = image_paths(source) if folder else [source]
    if not images:
        raise ValueError(f"No supported images in {source}")
    written = []
    for path in images:
        rgb = read_rgb(path)
        image = to_tensor(rgb.astype(np.float32) / 255)
        start = perf_counter()
        restored = predict(model, image, device)
        elapsed = (perf_counter() - start) * 1000
        encoded = np.rint(restored.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        relative = path.relative_to(source) if folder else Path(path.name)
        destination = output / relative.with_name(relative.name + ".restored.png")
        if compare:
            encoded = np.concatenate((rgb, encoded), axis=1)
        write_rgb(destination, encoded)
        written.append(destination)
        log.info("%s → %s (%.3f ms, %s)", path, destination, elapsed, device)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model", choices=["dae", "unet"])
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    restore_images(args.checkpoint, args.source, args.output, args.device, args.model, args.compare)


if __name__ == "__main__":
    main()
