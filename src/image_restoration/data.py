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
    # PyTorch expects channels first, while OpenCV returns channels last.
    channels_first = image.transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(channels_first))


def synthetic_image(index: int, size: int) -> NDArray[np.uint8]:
    """Generate distinct color fields with edges and repeated textures."""
    rng = np.random.default_rng(78123 + index)
    y, x = np.mgrid[:size, :size] / size
    colors = rng.uniform(0.15, 0.85, (4, 3))
    image = colors[0] + (colors[1] - colors[0]) * (0.65 * x + 0.35 * y)[..., None]
    center_x, center_y = rng.uniform(0.25, 0.75, 2)
    circle = ((x - center_x) ** 2 + (y - center_y) ** 2) < rng.uniform(0.08, 0.27) ** 2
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
        source_image = self.source[index]
        if isinstance(source_image, Path):
            source_image = read_rgb(source_image)
        elif isinstance(source_image, int):
            source_image = synthetic_image(source_image, self.size)
        if self.size and source_image.shape[:2] != (self.size, self.size):
            interpolation = (
                cv2.INTER_AREA if max(source_image.shape[:2]) > self.size else cv2.INTER_LINEAR
            )
            source_image = cv2.resize(
                source_image, (self.size, self.size), interpolation=interpolation
            )
        # Keep validation and test noise reproducible while training noise changes each epoch.
        split_number = {"train": 0, "validation": 1, "test": 2}[self.split]
        rng = np.random.default_rng([self.seed, split_number, self.epoch, index])
        if self.augment and rng.random() < 0.5:
            source_image = source_image[:, ::-1]
        clean_image = source_image.astype(np.float32) / 255
        noise_type, intensity = self.noise
        noisy_image = degrade(clean_image, noise_type, intensity, rng)
        return to_tensor(noisy_image), to_tensor(clean_image)


def make_datasets(cfg: DictConfig, *, test: bool = True) -> dict[str, RestorationDataset]:
    """Split unique source images before preprocessing and degradation."""
    data = cfg.data
    if not 0 < data.validation_fraction < 1 or not 0 <= data.test_fraction < 1:
        raise ValueError("Invalid split fractions")
    if data.size is not None and data.size < 3:
        raise ValueError("Image size must be at least three pixels")
    official_test_images = None
    if data.name == "cifar10":
        from torchvision.datasets import CIFAR10

        source = CIFAR10(data.root, train=True, download=data.download).data
        official_test_images = CIFAR10(data.root, train=False, download=False).data
    elif data.name == "synthetic":
        if data.size is None:
            raise ValueError("Synthetic images require a size")
        source = range(data.count)
    elif data.name == "folder":
        unique_paths = {}
        for path in image_paths(Path(data.root)):
            rgb = read_rgb(path)
            unique_paths.setdefault((rgb.shape, sha256(rgb.tobytes()).digest()), path)
        source = list(unique_paths.values())
    else:
        raise ValueError(f"Unknown dataset: {data.name}")

    shuffled_indices = np.random.default_rng(cfg.seed).permutation(len(source))
    if official_test_images is not None:
        # Remove training duplicates before splitting so copies cannot leak across splits.
        seen_image_hashes = {sha256(image.tobytes()).digest() for image in official_test_images}
        unique_indices = []
        for index in shuffled_indices:
            image_hash = sha256(source[index].tobytes()).digest()
            if image_hash not in seen_image_hashes:
                seen_image_hashes.add(image_hash)
                unique_indices.append(index)
        shuffled_indices = np.asarray(unique_indices, dtype=np.int64)
    validation_count = round(len(shuffled_indices) * data.validation_fraction)
    test_count = round(len(shuffled_indices) * data.test_fraction) if data.name != "cifar10" else 0
    if not 0 < validation_count < len(shuffled_indices) - test_count or (
        test and official_test_images is None and test_count < 1
    ):
        raise ValueError("Dataset and fractions must produce nonempty disjoint splits")
    for limit in (data.train_limit, data.validation_limit, data.test_limit):
        if limit is not None and limit < 1:
            raise ValueError("Split limits must be positive")
    noise = (cfg.noise.kind, cfg.noise.intensity)
    # Reserve validation and test indices before applying the optional size limits.
    validation_indices = shuffled_indices[:validation_count]
    training_start = validation_count + test_count
    training_indices = shuffled_indices[training_start:]
    datasets = {
        "train": RestorationDataset(
            source, cfg, training_indices[: data.train_limit], "train", noise
        ),
        "validation": RestorationDataset(
            source, cfg, validation_indices[: data.validation_limit], "validation", noise
        ),
    }
    if test:
        if official_test_images is None:
            test_indices = shuffled_indices[validation_count:training_start]
            datasets["test"] = RestorationDataset(
                source, cfg, test_indices[: data.test_limit], "test", noise
            )
        else:
            datasets["test"] = RestorationDataset(
                official_test_images,
                cfg,
                np.random.default_rng([cfg.seed, 2]).permutation(len(official_test_images))[
                    : data.test_limit
                ],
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
