"""Convolutional RGB denoisers with shape-preserving prediction."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def pad_image(x: Tensor) -> Tensor:
    h, w = x.shape[-2:]
    return F.pad(x, (0, max(8 - w, (-w) % 4), 0, max(8 - h, (-h) % 4)), mode="replicate")


class DenoisingAutoencoder(nn.Module):
    """Compress images to quarter resolution before transposed-convolution decoding."""

    def __init__(self, c1: int = 32, c2: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            conv(3, c1), conv(c1, c1), nn.MaxPool2d(2), conv(c1, c2), nn.MaxPool2d(2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c2, c1, 2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c1, c1, 2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        return self.decoder(self.encoder(pad_image(x)))[..., :h, :w]


class UNet(nn.Module):
    """Two-scale encoder–decoder with concatenated spatial skip connections."""

    def __init__(self, c1: int = 32, c2: int = 64):
        super().__init__()
        self.first = nn.Sequential(conv(3, c1), conv(c1, c1))
        self.second = nn.Sequential(conv(c1, c2), conv(c2, c2))
        self.bridge = nn.Sequential(conv(c2, c2 * 2), conv(c2 * 2, c2 * 2))
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(c2 * 2, c2, 2, stride=2)
        self.decode2 = nn.Sequential(conv(c2 * 2, c2), conv(c2, c2))
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.decode1 = nn.Sequential(conv(c1 * 2, c1), conv(c1, c1), nn.Conv2d(c1, 3, 1))

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        first = self.first(pad_image(x))
        second = self.second(self.pool(first))
        bridge = self.bridge(self.pool(second))
        d2 = self.decode2(torch.cat((self.up2(bridge), second), dim=1))
        return self.decode1(torch.cat((self.up1(d2), first), dim=1)).sigmoid()[..., :h, :w]


def build_model(name: str, c1: int = 32, c2: int = 64) -> nn.Module:
    models = {"dae": DenoisingAutoencoder, "unet": UNet}
    if name not in models or min(c1, c2) < 1:
        raise ValueError("Expected dae or unet with positive channel widths")
    return models[name](c1, c2)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
