"""Headless figures built from measured history and paired predictions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from torch import Tensor


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training_curves(history: list[dict], path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for axis, metric_names, axis_label in zip(
        axes.flat,
        [("train_loss", "val_loss"), ("psnr",), ("ssim",), ("lr",)],
        ["Objective", "Validation PSNR (dB)", "Validation SSIM", "Learning rate"],
        strict=True,
    ):
        for key in metric_names:
            axis.plot(epochs, [row[key] for row in history], marker=".", label=key)
        if len(metric_names) > 1:
            axis.legend()
        axis.set(xlabel="Epoch", ylabel=axis_label)
        axis.grid(alpha=0.2)
    save_figure(figure, path)


def examples(samples: list[dict[str, Tensor]], labels: list[str], root: Path, title: str) -> None:
    from image_restoration.metrics import image_metrics

    columns = list(samples[0])
    for show_errors, filename in [(False, "comparison.png"), (True, "error_maps.png")]:
        names = columns[1:] if show_errors else columns
        figure, axes = plt.subplots(
            len(samples),
            len(names),
            figsize=(2.35 * len(names), 2.1 * len(samples)),
            squeeze=False,
            layout="constrained",
        )
        figure.suptitle(title + (" · mean absolute RGB error" if show_errors else ""))
        for row, sample in enumerate(samples):
            clean = sample["Ground Truth"]
            for column_index, name in enumerate(names):
                axis = axes[row, column_index]
                image = sample[name]
                if show_errors:
                    # Average across RGB channels and use the same scale for every panel.
                    pixel_errors = (image - clean).abs().mean(0).numpy()
                    error_plot = axis.imshow(
                        pixel_errors,
                        vmin=0,
                        vmax=0.5,
                        cmap="magma",
                        interpolation="nearest",
                    )
                else:
                    axis.imshow(
                        np.clip(image.permute(1, 2, 0).numpy(), 0, 1), interpolation="nearest"
                    )
                    if name != "Ground Truth":
                        scores = image_metrics(image, clean)
                        axis.set_xlabel(f"{scores['psnr']:.2f} dB · SSIM {scores['ssim']:.3f}")
                axis.set(xticks=[], yticks=[])
                if row == 0:
                    axis.set_title(name)
                if column_index == 0:
                    axis.set_ylabel(labels[row])
        if show_errors:
            figure.colorbar(
                error_plot, ax=axes.ravel(), label="Absolute error", extend="max", shrink=0.75
            )
        save_figure(figure, root / filename)


def benchmark_figures(rows: list[dict], root: Path, reference: tuple[str, float]) -> None:
    noise_types = sorted({row["noise"] for row in rows})
    methods = list(dict.fromkeys(row["method"] for row in rows))
    figure, axes = plt.subplots(
        len(noise_types),
        3,
        figsize=(12, 3.3 * len(noise_types)),
        squeeze=False,
        layout="constrained",
    )
    for index, noise in enumerate(noise_types):
        for axis, metric, label in zip(
            axes[index],
            ("psnr_mean", "ssim_mean", "mse_mean"),
            ("PSNR (dB)", "SSIM", "MSE"),
            strict=True,
        ):
            for method in methods:
                matching_results = sorted(
                    (row for row in rows if row["noise"] == noise and row["method"] == method),
                    key=lambda row: row["intensity"],
                )
                axis.plot(
                    [row["intensity"] for row in matching_results],
                    [row[metric] for row in matching_results],
                    marker=".",
                    label=method,
                )
            axis.set(xlabel=f"{noise} intensity", ylabel=label)
            axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    save_figure(figure, root / "robustness.png")

    # Use a single noise condition for the speed and quality comparison.
    matching_results = [row for row in rows if (row["noise"], row["intensity"]) == reference]
    names = [row["method"] for row in matching_results]
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    figure.suptitle(f"{reference[0]} intensity {reference[1]:g}")
    for axis, key, label in zip(
        axes.flat,
        ("psnr_mean", "latency_ms_mean", "parameters"),
        ("PSNR (dB)", "Latency (ms/image)", "Trainable parameters"),
    ):
        axis.barh(names, [row[key] for row in matching_results], color="#28608a")
        axis.set_xlabel(label)
        axis.grid(axis="x", alpha=0.2)
    for row in matching_results:
        latency_ms, psnr = row["latency_ms_mean"], row["psnr_mean"]
        axes[1, 1].scatter(latency_ms, psnr, label=row["method"])
    axes[1, 1].set(xlabel="Latency (ms/image)", ylabel="PSNR (dB)", xscale="log")
    axes[1, 1].legend(fontsize=8)
    save_figure(figure, root / "benchmark.png")
