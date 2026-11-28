from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from image_restoration.benchmark import benchmark
from image_restoration.classical import restore_classical
from image_restoration.data import make_datasets, make_loader, read_rgb, to_tensor
from image_restoration.inference import restore_images, write_rgb
from image_restoration.metrics import image_metrics, summarize
from image_restoration.models import build_model, parameter_count
from image_restoration.noise import degrade
from image_restoration.runtime import read_checkpoint
from image_restoration.train import objective, train


def config(*overrides):
    with initialize_config_dir(
        version_base="1.3", config_dir=str(files("image_restoration").joinpath("configs"))
    ):
        return compose(config_name="config", overrides=list(overrides))


@pytest.mark.parametrize("name", ["gaussian", "salt_pepper", "poisson"])
def test_noise(name):
    image = np.full((11, 13, 3), 0.5, np.float32)
    noisy_image = degrade(image, name, 0.25, np.random.default_rng(42))
    repeated_image = degrade(image, name, 0.25, np.random.default_rng(42))
    assert noisy_image.shape == image.shape and noisy_image.dtype == np.float32
    assert np.array_equal(noisy_image, repeated_image)
    assert not np.array_equal(noisy_image, image)
    assert 0 <= noisy_image.min() <= noisy_image.max() <= 1
    assert np.array_equal(degrade(image, name, 0, np.random.default_rng(1)), image)
    with pytest.raises(ValueError):
        degrade(image, name, -1, np.random.default_rng(1))


def test_impulse_noise_changes_entire_pixels():
    image = np.full((9, 12, 3), 0.5, np.float32)
    output = degrade(image, "salt_pepper", 1, np.random.default_rng(3))
    assert set(np.unique(output)) == {0, 1}
    assert np.array_equal(output[..., 0], output[..., 2])


def test_folder_decode_resize_and_split(tmp_path):
    for index in range(12):
        rgb = np.full((9, 11, 3), (index * 12, 12, 223), dtype=np.uint8)
        write_rgb(tmp_path / f"{index}.png", rgb)
    (tmp_path / "duplicate.png").write_bytes((tmp_path / "0.png").read_bytes())
    assert read_rgb(tmp_path / "0.png")[0, 0].tolist() == [0, 12, 223]
    with pytest.raises(ValueError):
        read_rgb(tmp_path / "missing.png")
    cfg = config("data=folder", f"data.root={tmp_path}", "data.size=16", "noise.intensity=0")
    splits = make_datasets(cfg)
    again = make_datasets(cfg)
    ids = [int(index) for split in splits.values() for index in split.indices]
    assert len(ids) == len(set(ids)) == 12
    for name, split in splits.items():
        assert np.array_equal(split.indices, again[name].indices)
        noisy, clean = split[0]
        assert torch.equal(noisy, clean)
        assert clean.shape == (3, 16, 16) and clean.dtype == torch.float32
        assert clean[2, 0, 0].item() == pytest.approx(223 / 255)
    noisy, clean = next(iter(make_loader(splits["train"], cfg, torch.device("cpu"))))
    assert noisy.shape == clean.shape == (8, 3, 16, 16)


def test_eval_noise_is_independent_of_training_epoch():
    splits = make_datasets(config("data.count=20"))
    before = splits["validation"][0][0]
    train_before = splits["train"][0][0]
    splits["train"].epoch += 1
    assert torch.equal(before, splits["validation"][0][0])
    assert not torch.equal(train_before, splits["train"][0][0])


@pytest.mark.parametrize("name", ["dae", "unet"])
@pytest.mark.parametrize("shape", [(1, 3, 3, 5), (2, 3, 17, 29)])
def test_model(name, shape):
    torch.set_num_threads(2)
    model = build_model(name, 4, 8)
    input_images = torch.rand(shape)
    restored_images = model(input_images)
    assert restored_images.shape == input_images.shape and torch.isfinite(restored_images).all()
    assert restored_images.min() >= 0 and restored_images.max() <= 1
    restored_images.mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert parameter_count(model) > 0


@pytest.mark.parametrize("name", ["gaussian", "median", "bilateral", "nlm"])
def test_classical(name):
    rgb = np.full((15, 17, 3), (0.2, 0.5, 0.8), dtype=np.float32)
    restored = restore_classical(to_tensor(rgb), name)
    assert restored.shape == (3, 15, 17) and restored.dtype == torch.float32
    assert torch.allclose(restored, to_tensor(rgb), atol=0.025)


def test_known_metrics_and_losses():
    x, y = torch.zeros(3, 8, 9), torch.full((3, 8, 9), 0.5)
    assert image_metrics(x, x) == {"mse": 0.0, "psnr": float("inf"), "ssim": 1.0}
    out = image_metrics(x, y)
    assert out["mse"] == pytest.approx(0.25)
    assert out["psnr"] == pytest.approx(6.020599913)
    assert out["ssim"] == pytest.approx(0.0001 / 0.2501)
    assert summarize([out, out])["psnr_std"] == 0
    assert objective("mse")(x, y).item() == pytest.approx(0.25)
    assert objective("l1")(x, y).item() == pytest.approx(0.5)


@pytest.mark.smoke
def test_pipeline(tmp_path):
    root = tmp_path / "checkpoints"
    cfg = config(
        "device=cpu",
        "data.count=18",
        "data.size=16",
        "model.c1=4",
        "model.c2=8",
        "training.epochs=1",
        "training.batch_size=4",
        f"output={root}",
        f"benchmark.dae={root / 'best.pt'}",
        f"benchmark.unet={tmp_path / 'missing.pt'}",
        f"benchmark.output={tmp_path / 'report'}",
        "benchmark.warmup=1",
        "benchmark.gaussian=[]",
        "benchmark.salt_pepper=[]",
        "benchmark.poisson=[]",
    )
    result = train(cfg)
    assert len(result) == 1 and 0 < result[0]["val_loss"] < 1
    state = read_checkpoint(root / "last.pt")
    assert state["epoch"] == 1 and state["optimizer"]["state"]
    cfg.training.epochs = 2
    cfg.training.resume = str(root / "last.pt")
    assert [row["epoch"] for row in train(cfg)] == [1, 2]
    assert read_checkpoint(root / "last.pt")["scheduler"]["last_epoch"] == 2
    # Compare resumed training with a fresh run through both epochs.
    uninterrupted_config = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    uninterrupted_config.training.resume = None
    uninterrupted_config.output = str(tmp_path / "uninterrupted")
    train(uninterrupted_config)
    resumed_weights = read_checkpoint(root / "last.pt")["weights"]
    uninterrupted_weights = read_checkpoint(Path(uninterrupted_config.output) / "last.pt")[
        "weights"
    ]
    for parameter_name, weights in resumed_weights.items():
        assert torch.equal(weights, uninterrupted_weights[parameter_name])

    image = np.full((19, 21, 3), (25, 103, 224), np.uint8)
    source = tmp_path / "source" / "nested" / "example.png"
    write_rgb(source, image)
    output = restore_images(
        root / "best.pt", tmp_path / "source", tmp_path / "inferred", "cpu", "dae", compare=True
    )
    restored = read_rgb(output[0])
    assert restored.shape == (19, 42, 3)
    assert np.array_equal(restored[:, :21], image)
    assert not np.array_equal(restored[:, 21:], image)
    report = benchmark(cfg)
    assert len(report["rows"]) == 6 and "unet" in report["missing_checkpoints"]
    assert report["splits"]["test"]["images"] == 3
    assert report["texture_groups"][0]["groups"]["high"]["images"] == 1
    assert (tmp_path / "report" / "benchmark.json").is_file()
    assert (tmp_path / "report" / "assets" / "examples" / "comparison.png").is_file()
