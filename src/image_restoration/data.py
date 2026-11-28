"""Clean image sources, deterministic split construction and paired degradations."""

from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from image_restoration.noise import degrade

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def image_paths(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)


def read_rgb(path: Path) -> NDArray[np.uint8]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_tensor(image: NDArray[np.float32]) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


def synthetic_image(index: int, size: int) -> NDArray[np.uint8]:
    """Generate distinct color fields with edges and repeated textures."""
    rng = np.random.default_rng(78123 + index)
    y, x = np.mgrid[:size, :size] / size
    colors = rng.uniform(0.15, 0.85, (4, 3))
    image = colors[0] + (colors[1] - colors[0]) * (0.65 * x + 0.35 * y)[..., None]
    cx, cy = rng.uniform(0.25, 0.75, 2)
    circle = ((x - cx) ** 2 + (y - cy) ** 2) < rng.uniform(0.08, 0.27) ** 2
    image[circle] = colors[2]
    stripe = (y > rng.uniform(0.48, 0.8)) & (x < rng.uniform(0.22, 0.52))
    texture = colors[3] + 0.12 * np.sin(rng.integers(3, 13) * 2 * np.pi * x)[..., None]
    image[stripe] = np.clip(texture[stripe], 0, 1)
    return np.rint(image * 255).astype(np.uint8)


class RestorationDataset(Dataset):
    """Produce paired RGB float32 CHW tensors with values in [0, 1]."""

    def __init__(
        self,
        source: Sequence | NDArray,
        cfg: DictConfig,
        indices: Sequence[int],
        split: str,
        noise: tuple[str, float],
    ):
        self.source = source
        self.indices = indices
        self.size = cfg.data.size
        self.split = split
        self.seed = cfg.seed
        self.augment = cfg.data.augment and split == "train"
        self.noise = noise
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[Tensor, Tensor]:
        index = int(self.indices[position])
        raw = self.source[index]
        if isinstance(raw, Path):
            raw = read_rgb(raw)
        elif isinstance(raw, int):
            raw = synthetic_image(raw, self.size)
        if self.size and raw.shape[:2] != (self.size, self.size):
            interpolation = cv2.INTER_AREA if max(raw.shape[:2]) > self.size else cv2.INTER_LINEAR
            raw = cv2.resize(raw, (self.size, self.size), interpolation=interpolation)
        stage = {"train": 0, "validation": 1, "test": 2}[self.split]
        rng = np.random.default_rng([self.seed, stage, self.epoch, index])
        if self.augment and rng.random() < 0.5:
            raw = raw[:, ::-1]
        clean = raw.astype(np.float32) / 255
        return to_tensor(degrade(clean, *self.noise, rng)), to_tensor(clean)


def make_datasets(cfg: DictConfig, *, test: bool = True) -> dict[str, RestorationDataset]:
    """Split unique source images before preprocessing and degradation."""
    data = cfg.data
    if not 0 < data.validation_fraction < 1 or not 0 <= data.test_fraction < 1:
        raise ValueError("Invalid split fractions")
    if data.size is not None and data.size < 3:
        raise ValueError("Image size must be at least three pixels")
    official = None
    if data.name == "cifar10":
        from torchvision.datasets import CIFAR10

        source = CIFAR10(data.root, train=True, download=data.download).data
        official = CIFAR10(data.root, train=False, download=False).data
    elif data.name == "synthetic":
        if data.size is None:
            raise ValueError("Synthetic images require a size")
        source = range(data.count)
    elif data.name == "folder":
        unique = {}
        for path in image_paths(Path(data.root)):
            rgb = read_rgb(path)
            unique.setdefault((rgb.shape, sha256(rgb.tobytes()).digest()), path)
        source = list(unique.values())
    else:
        raise ValueError(f"Unknown dataset: {data.name}")

    order = np.random.default_rng(cfg.seed).permutation(len(source))
    if official is not None:
        seen = {sha256(image.tobytes()).digest() for image in official}
        unique_indices = []
        for index in order:
            digest = sha256(source[index].tobytes()).digest()
            if digest not in seen:
                seen.add(digest)
                unique_indices.append(index)
        order = np.asarray(unique_indices, dtype=np.int64)
    n_val = round(len(order) * data.validation_fraction)
    n_test = round(len(order) * data.test_fraction) if data.name != "cifar10" else 0
    if not 0 < n_val < len(order) - n_test or (test and official is None and n_test < 1):
        raise ValueError("Dataset and fractions must produce nonempty disjoint splits")
    for limit in (data.train_limit, data.validation_limit, data.test_limit):
        if limit is not None and limit < 1:
            raise ValueError("Split limits must be positive")
    noise = (cfg.noise.kind, cfg.noise.intensity)
    datasets = {
        "train": RestorationDataset(
            source, cfg, order[n_val + n_test :][: data.train_limit], "train", noise
        ),
        "validation": RestorationDataset(
            source, cfg, order[:n_val][: data.validation_limit], "validation", noise
        ),
    }
    if test:
        if official is None:
            datasets["test"] = RestorationDataset(
                source, cfg, order[n_val : n_val + n_test][: data.test_limit], "test", noise
            )
        else:
            datasets["test"] = RestorationDataset(
                official,
                cfg,
                np.random.default_rng([cfg.seed, 2]).permutation(len(official))[: data.test_limit],
                "test",
                noise,
            )
    return datasets


def make_loader(dataset: RestorationDataset, cfg: DictConfig, device: torch.device) -> DataLoader:
    """Use an epoch-specific shuffle seed so that checkpoint resumes reproduce order."""
    batch_size = cfg.training.batch_size if cfg.data.size else 1
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=dataset.split == "train",
        generator=torch.Generator().manual_seed(cfg.seed + dataset.epoch),
        num_workers=cfg.training.workers,
        pin_memory=device.type == "cuda",
    )
