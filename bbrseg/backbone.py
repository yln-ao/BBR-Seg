from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=2, stride=2, bias=False
        )
        self.block = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape[2:] != skip.shape[2:]:
            raise ValueError(
                f"Decoder/skip shape mismatch: {tuple(x.shape)} vs {tuple(skip.shape)}"
            )
        return self.block(torch.cat([x, skip], dim=1))


class UNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels: Sequence[int] = (16, 24, 56, 216, 360, 376),
    ):
        super().__init__()
        channels = tuple(int(value) for value in channels)
        if len(channels) < 5:
            raise ValueError("UNet3D channels must contain at least five levels")
        self.channels = channels
        self.feature_channels = channels[:3]

        self.stem = ConvBlock(in_channels, channels[0])
        self.encoders = nn.ModuleList(
            [DownBlock(channels[i - 1], channels[i]) for i in range(1, len(channels))]
        )
        self.decoders = nn.ModuleList(
            [
                UpBlock(channels[i], channels[i - 1], channels[i - 1])
                for i in range(len(channels) - 1, 0, -1)
            ]
        )
        self.coarse_head = nn.Conv3d(channels[0], num_classes, 1)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(
                module.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu"
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        skips = [self.stem(x)]
        for encoder in self.encoders:
            skips.append(encoder(skips[-1]))

        decoded = skips[-1]
        decoder_features = {}
        for decoder_index, decoder in enumerate(self.decoders):
            skip_index = len(skips) - 2 - decoder_index
            decoded = decoder(decoded, skips[skip_index])
            decoder_features[skip_index] = decoded

        f_full = decoder_features[0]
        f_half = decoder_features[1]
        f_quarter = decoder_features[2]
        z_c = self.coarse_head(f_full)
        return f_full, f_half, f_quarter, z_c
