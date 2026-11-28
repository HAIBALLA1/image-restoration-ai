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
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for ax, keys, unit in zip(
        axes.flat,
        [("train_loss", "val_loss"), ("psnr",), ("ssim",), ("lr",)],
        ["Objective", "Validation PSNR (dB)", "Validation SSIM", "Learning rate"],
        strict=True,
    ):
        for key in keys:
            ax.plot(epochs, [row[key] for row in history], marker=".", label=key)
        if len(keys) > 1:
            ax.legend()
        ax.set(xlabel="Epoch", ylabel=unit)
        ax.grid(alpha=0.2)
    save_figure(fig, path)


def examples(samples: list[dict[str, Tensor]], labels: list[str], root: Path, title: str) -> None:
    from image_restoration.metrics import image_metrics

    columns = list(samples[0])
    for errors, filename in [(False, "comparison.png"), (True, "error_maps.png")]:
        names = columns[1:] if errors else columns
        fig, axes = plt.subplots(
            len(samples),
            len(names),
            figsize=(2.35 * len(names), 2.1 * len(samples)),
            squeeze=False,
            layout="constrained",
        )
        fig.suptitle(title + (" · mean absolute RGB error" if errors else ""))
        for row, sample in enumerate(samples):
            clean = sample["Ground Truth"]
            for col, name in enumerate(names):
                ax = axes[row, col]
                image = sample[name]
                if errors:
                    shown = ax.imshow(
                        (image - clean).abs().mean(0).numpy(),
                        vmin=0,
                        vmax=0.5,
                        cmap="magma",
                        interpolation="nearest",
                    )
                else:
                    ax.imshow(
                        np.clip(image.permute(1, 2, 0).numpy(), 0, 1), interpolation="nearest"
                    )
                    if name != "Ground Truth":
                        scores = image_metrics(image, clean)
                        ax.set_xlabel(f"{scores['psnr']:.2f} dB · SSIM {scores['ssim']:.3f}")
                ax.set(xticks=[], yticks=[])
                if row == 0:
                    ax.set_title(name)
                if col == 0:
                    ax.set_ylabel(labels[row])
        if errors:
            fig.colorbar(shown, ax=axes.ravel(), label="Absolute error", extend="max", shrink=0.75)
        save_figure(fig, root / filename)


def benchmark_figures(rows: list[dict], root: Path, reference: tuple[str, float]) -> None:
    groups = sorted({row["noise"] for row in rows})
    methods = list(dict.fromkeys(row["method"] for row in rows))
    fig, axes = plt.subplots(
        len(groups), 3, figsize=(12, 3.3 * len(groups)), squeeze=False, layout="constrained"
    )
    for index, noise in enumerate(groups):
        for ax, metric, label in zip(
            axes[index],
            ("psnr_mean", "ssim_mean", "mse_mean"),
            ("PSNR (dB)", "SSIM", "MSE"),
            strict=True,
        ):
            for method in methods:
                subset = sorted(
                    (row for row in rows if row["noise"] == noise and row["method"] == method),
                    key=lambda row: row["intensity"],
                )
                ax.plot(
                    [row["intensity"] for row in subset],
                    [row[metric] for row in subset],
                    marker=".",
                    label=method,
                )
            ax.set(xlabel=f"{noise} intensity", ylabel=label)
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    save_figure(fig, root / "robustness.png")

    subset = [row for row in rows if (row["noise"], row["intensity"]) == reference]
    names = [row["method"] for row in subset]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle(f"{reference[0]} intensity {reference[1]:g}")
    for ax, key, label in zip(
        axes.flat,
        ("psnr_mean", "latency_ms_mean", "parameters"),
        ("PSNR (dB)", "Latency (ms/image)", "Trainable parameters"),
    ):
        ax.barh(names, [row[key] for row in subset], color="#28608a")
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.2)
    for row in subset:
        x, y = row["latency_ms_mean"], row["psnr_mean"]
        axes[1, 1].scatter(x, y, label=row["method"])
    axes[1, 1].set(xlabel="Latency (ms/image)", ylabel="PSNR (dB)", xscale="log")
    axes[1, 1].legend(fontsize=8)
    save_figure(fig, root / "benchmark.png")
