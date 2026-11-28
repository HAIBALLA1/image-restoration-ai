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
    # Add a batch dimension for the model and remove it for image export.
    image_batch = image.unsqueeze(0).to(device)
    restored_batch = model(image_batch)
    return restored_batch[0].cpu()


def write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr_image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr_image):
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
    model, checkpoint_data = load_model(checkpoint, device)
    if expected_model and checkpoint_data["model"]["name"] != expected_model:
        raise ValueError(
            f"Checkpoint contains {checkpoint_data['model']['name']}, expected {expected_model}"
        )
    source_is_folder = source.is_dir()
    if source_is_folder and output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output directory must be outside the input directory")
    input_paths = image_paths(source) if source_is_folder else [source]
    if not input_paths:
        raise ValueError(f"No supported images in {source}")
    saved_paths = []
    for path in input_paths:
        rgb_image = read_rgb(path)
        image = to_tensor(rgb_image.astype(np.float32) / 255)
        start_time = perf_counter()
        restored = predict(model, image, device)
        elapsed_ms = (perf_counter() - start_time) * 1000
        # Convert CHW floats in [0, 1] to HWC bytes for PNG output.
        output_image = np.rint(restored.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        relative_path = path.relative_to(source) if source_is_folder else Path(path.name)
        output_path = output / relative_path.with_name(relative_path.name + ".restored.png")
        if compare:
            output_image = np.concatenate((rgb_image, output_image), axis=1)
        write_rgb(output_path, output_image)
        saved_paths.append(output_path)
        log.info("%s → %s (%.3f ms, %s)", path, output_path, elapsed_ms, device)
    return saved_paths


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
