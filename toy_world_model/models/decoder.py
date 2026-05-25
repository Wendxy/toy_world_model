from __future__ import annotations

from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from torch import nn


class _ResidualBlock2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class _UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
            _ResidualBlock2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LatentDecoder(nn.Module):
    def __init__(self, latent_dim: int = 64, out_channels: int = 3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.SiLU(inplace=True),
            nn.Linear(1024, 384 * 4 * 4),
            nn.SiLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (384, 4, 4)),
            _ResidualBlock2d(384),
            _UpsampleBlock(384, 256),
            _UpsampleBlock(256, 128),
            _UpsampleBlock(128, 64),
            _UpsampleBlock(64, 32),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.network(z))
