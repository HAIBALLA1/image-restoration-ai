"""Paired benchmarking and independent checkpoint evaluation."""

import csv
import hashlib
import json
import logging
import math
import platform
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import cv2
import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from image_restoration.classical import restore_classical
from image_restoration.data import RestorationDataset, make_datasets
from image_restoration.inference import predict, write_rgb
from image_restoration.metrics import image_metrics, summarize
from image_restoration.models import parameter_count
from image_restoration.runtime import load_model, setup, tracking_run
from image_restoration.visualize import benchmark_figures, examples

log = logging.getLogger(__name__)

FILTER_LABELS = {
    "gaussian": "Gaussian Filter",
    "median": "Median Filter",
    "bilateral": "Bilateral Filter",
    "nlm": "Non-Local Means",
}
MODEL_LABELS = {"dae": "Autoencoder", "unet": "U-Net"}


def validation_filters(dataset: RestorationDataset, grids: DictConfig) -> dict:
    """Select each filter candidate by mean per-image validation MSE."""
    selected = {}
    for key, label in FILTER_LABELS.items():
        filter_options = [dict(candidate) for candidate in grids[key]]
        if not filter_options:
            raise ValueError(f"Empty baseline grid: {key}")
        total_losses = np.zeros(len(filter_options))
        for noisy, clean in dataset:
            for index, parameters in enumerate(filter_options):
                restored = restore_classical(noisy, key, **parameters)
                total_losses[index] += (restored - clean).square().mean().item()
        best = int(total_losses.argmin())
        selected[label] = (key, filter_options[best], float(total_losses[best] / len(dataset)))
    return selected


def score_condition(
    dataset: RestorationDataset,
    methods: dict[str, Callable[[Tensor], Tensor]],
    warmup: int,
    visual: bool,
    classical: str,
) -> tuple[dict, list[dict], list[str], dict]:
    """Score identical input tensors and retain fixed and low-PSNR examples."""
    if warmup < 0:
        raise ValueError("Warmup must be nonnegative")
    # Run each method before timing to reduce the cost of first-use initialization.
    warmup_image, _ = dataset[0]
    for restore in methods.values():
        for _ in range(warmup):
            restore(warmup_image)
    scores = {name: [] for name in methods}
    example_images = []
    labels = []
    texture_scores = []
    lowest_psnr_example, lowest_psnr_index, lowest_psnr = None, None, math.inf
    model_names = [name for name in MODEL_LABELS.values() if name in methods]
    example_ranking_methods = model_names or [classical]
    example_indices = {0, len(dataset) // 2}
    for index, (noisy, clean) in enumerate(dataset):
        # Neighboring pixel differences provide a simple measure of image texture.
        horizontal_difference = (clean[..., 1:] - clean[..., :-1]).abs().mean().item()
        vertical_difference = (clean[:, 1:] - clean[:, :-1]).abs().mean().item()
        texture_scores.append((horizontal_difference + vertical_difference) / 2)
        panel = {"Ground Truth": clean}
        for name, restore in methods.items():
            start = perf_counter_ns()
            reconstruction = restore(noisy)
            latency_ms = (perf_counter_ns() - start) / 1e6
            measured = image_metrics(reconstruction, clean)
            measured["latency_ms"] = latency_ms
            scores[name].append(measured)
            if visual and (name in {"Noisy Input", classical} or name in model_names):
                panel[name] = reconstruction
        if visual and index in example_indices:
            example_images.append(panel)
            labels.append(f"Test image {index}")
        if visual and index not in example_indices:
            value = min(scores[name][-1]["psnr"] for name in example_ranking_methods)
            if value < lowest_psnr:
                lowest_psnr_example, lowest_psnr_index, lowest_psnr = panel, index, value
    # Include a difficult example alongside the two fixed comparison images.
    if lowest_psnr_example is not None:
        example_images.append(lowest_psnr_example)
        labels.append(f"Low PSNR · image {lowest_psnr_index}")
    groups = {}
    # Compare images in the lowest and highest thirds of the texture ranking.
    if len(texture_scores) >= 3:
        low, _, high = np.array_split(np.argsort(texture_scores, kind="stable"), 3)
        for label, indices in (("low", low), ("high", high)):
            groups[label] = {
                "images": len(indices),
                "mean_gradient": float(np.mean([texture_scores[i] for i in indices])),
                "quality": {
                    method: summarize(
                        [
                            {key: value for key, value in samples[i].items() if key != "latency_ms"}
                            for i in indices
                        ]
                    )
                    for method, samples in scores.items()
                },
            }
    return (
        {name: summarize(samples) for name, samples in scores.items()},
        example_images,
        labels,
        groups,
    )


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and math.isinf(value):
        return "Infinity"
    return value


def export_report(root: Path, report: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rows = report["rows"]
    with (root / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "benchmark.json").write_text(
        json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "| Noise | Intensity | Method | MSE ↓ | PSNR ↑ | SSIM ↑ | ms/image ↓ | Parameters |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {noise} | {intensity:g} | {method} | {mse_mean:.5f} | {psnr_mean:.2f} | "
            "{ssim_mean:.4f} | {latency_ms_mean:.3f} | {parameters:,} |".format(**row)
        )
    (root / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def benchmark(cfg: DictConfig, *, single: bool = False) -> dict:
    device = setup(cfg)
    data = make_datasets(cfg)
    settings = cfg.benchmark
    methods = {"Noisy Input": lambda image: image}
    parameter_counts = {"Noisy Input": 0}
    checkpoint_details, missing_checkpoints = {}, {}
    names = [cfg.model.name] if single else list(MODEL_LABELS)
    for name in names:
        path = Path(settings[name])
        if not path.is_file():
            if single:
                raise FileNotFoundError(path)
            missing_checkpoints[name] = str(path)
            log.warning("Skipping %s; missing checkpoint %s", name, path)
            continue
        model, state = load_model(path, device)
        if state["model"]["name"] != name:
            raise ValueError(f"Expected {name} checkpoint at {path}")
        label = MODEL_LABELS[name]
        methods[label] = partial(predict, model, device=device)
        parameter_counts[label] = parameter_count(model)
        with path.open("rb") as handle:
            checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        checkpoint_details[label] = {
            "path": str(path),
            "sha256": checkpoint_hash,
            "config": state["config"],
        }
    reference = (cfg.noise.kind, cfg.noise.intensity)
    conditions = [reference]
    if not single:
        for noise_type in ("gaussian", "salt_pepper", "poisson"):
            for intensity in settings[noise_type]:
                noise_condition = (noise_type, intensity)
                if noise_condition not in conditions:
                    conditions.append(noise_condition)

    rows = []
    filter_choices = []
    texture_groups = []
    assets = Path(settings.assets)
    for noise, level in conditions:
        data["validation"].noise = data["test"].noise = (noise, level)
        # Tune filters on validation images before measuring their test performance.
        selected = {} if single else validation_filters(data["validation"], settings.baseline_grid)
        classical = (
            min(selected, key=lambda label: selected[label][2]) if selected else "Noisy Input"
        )
        filters = {
            label: partial(restore_classical, name=key, **params)
            for label, (key, params, _) in selected.items()
        }
        methods_in_display_order = {"Noisy Input": methods["Noisy Input"]} | filters | methods
        visual = (noise, level) == reference
        scores, examples_to_plot, labels, groups = score_condition(
            data["test"], methods_in_display_order, settings.warmup, visual, classical
        )
        for method, measured in scores.items():
            training_noise = checkpoint_details.get(method, {}).get("config", {}).get("noise")
            condition = "n/a"
            if training_noise:
                if training_noise == {"kind": noise, "intensity": level}:
                    condition = "matched"
                else:
                    condition = "unseen"
            rows.append(
                {
                    "noise": noise,
                    "intensity": level,
                    "method": method,
                    "condition": condition,
                    "images": len(data["test"]),
                    "device": str(device) if method in checkpoint_details else "cpu",
                    "parameters": parameter_counts.get(method, 0),
                    **measured,
                }
            )
        filter_choices.append(
            {"noise": noise, "intensity": level, "filters": selected, "visual_baseline": classical}
        )
        texture_groups.append({"noise": noise, "intensity": level, "groups": groups})
        if examples_to_plot:
            noisy = examples_to_plot[0]["Noisy Input"].permute(1, 2, 0).numpy()
            write_rgb(
                assets / "examples" / "noisy_input.png", np.rint(noisy * 255).astype(np.uint8)
            )
            examples(
                examples_to_plot,
                labels,
                assets / "examples",
                f"{cfg.data.name} test · {noise} {level:g} · {classical}",
            )
        log.info("Measured %s intensity %g on %d test images", noise, level, len(data["test"]))
    cpu_info = Path("/proc/cpuinfo")
    cpu = platform.processor() or platform.machine()
    if cpu_info.exists():
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in cpu_info.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    report = {
        "hardware": {
            "platform": platform.platform(),
            "cpu": cpu,
            "cpu_threads": cfg.cpu_threads,
            "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "versions": {
            "torch": str(torch.__version__),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "timing": {
            "warmup_per_method": settings.warmup,
            "batch_size": 1,
            "scope": "CPU tensor to CPU tensor; includes device transfers",
        },
        "config": OmegaConf.to_container(cfg, resolve=True),
        "splits": {
            name: {
                "images": len(dataset),
                "index_sha256": hashlib.sha256(
                    np.asarray(dataset.indices, dtype="<i8")
                ).hexdigest(),
            }
            for name, dataset in data.items()
        },
        "checkpoints": checkpoint_details,
        "missing_checkpoints": missing_checkpoints,
        "selected_filters": filter_choices,
        "texture_groups": texture_groups,
        "rows": rows,
    }
    root = Path(settings.output)
    export_report(root, report)
    benchmark_figures(rows, assets / "figures", reference)
    with tracking_run(cfg, "evaluate" if single else "benchmark") as tracker:
        if tracker:
            for index, row in enumerate(rows):
                tracker.log_metrics(
                    {
                        f"{row['method']}/{key}": value
                        for key, value in row.items()
                        if key.endswith("_mean") and math.isfinite(value)
                    },
                    step=index,
                )
            for path in (root / "benchmark.json", root / "benchmark.csv", root / "benchmark.md"):
                tracker.log_artifact(str(path))
            for name in (
                "examples/comparison.png",
                "examples/error_maps.png",
                "examples/noisy_input.png",
                "figures/benchmark.png",
                "figures/robustness.png",
            ):
                tracker.log_artifact(str(assets / name))
    return report


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    benchmark(cfg)


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def evaluate_main(cfg: DictConfig) -> None:
    benchmark(cfg, single=True)


if __name__ == "__main__":
    main()
