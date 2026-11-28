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
    height, width = x.shape[-2:]
    # Two pooling layers need spatial dimensions divisible by four.
    bottom_padding = max(8 - height, (-height) % 4)
    right_padding = max(8 - width, (-width) % 4)
    return F.pad(x, (0, right_padding, 0, bottom_padding), mode="replicate")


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
        height, width = x.shape[-2:]
        padded_image = pad_image(x)
        compressed_image = self.encoder(padded_image)
        restored_image = self.decoder(compressed_image)
        return restored_image[..., :height, :width]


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
        height, width = x.shape[-2:]
        full_size_features = self.first(pad_image(x))
        half_size_features = self.second(self.pool(full_size_features))
        compressed_features = self.bridge(self.pool(half_size_features))

        # Join the upsampled features with the matching encoder features.
        half_size_input = torch.cat((self.up2(compressed_features), half_size_features), dim=1)
        half_size_decoded = self.decode2(half_size_input)
        full_size_input = torch.cat((self.up1(half_size_decoded), full_size_features), dim=1)
        restored_image = self.decode1(full_size_input).sigmoid()
        return restored_image[..., :height, :width]


def build_model(name: str, c1: int = 32, c2: int = 64) -> nn.Module:
    models = {"dae": DenoisingAutoencoder, "unet": UNet}
    if name not in models or min(c1, c2) < 1:
        raise ValueError("Expected dae or unet with positive channel widths")
    return models[name](c1, c2)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
