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


class _DownsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
            _ResidualBlock2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DeterministicEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, latent_dim: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.SiLU(inplace=True),
            _DownsampleBlock(64, 64),
            _DownsampleBlock(64, 128),
            _DownsampleBlock(128, 256),
            _DownsampleBlock(256, 384),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(384 * 4 * 4, 1024),
            nn.SiLU(inplace=True),
            nn.Linear(1024, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.features(x))


class VariationalEncoder(nn.Module):
    def __init__(self, in_channels: int = 9, latent_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.SiLU(inplace=True),
            _DownsampleBlock(64, 64),
            _DownsampleBlock(64, 128),
            _DownsampleBlock(128, 256),
            _DownsampleBlock(256, 384),
        )
        self.backbone = nn.Sequential(
            nn.Flatten(),
            nn.Linear(384 * 4 * 4, 1024),
            nn.SiLU(inplace=True),
        )
        self.mu_head = nn.Linear(1024, latent_dim)
        self.logvar_head = nn.Linear(1024, latent_dim)

    def forward(self, x: torch.Tensor, sample: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.backbone(self.features(x))
        mu = self.mu_head(features)
        logvar = self.logvar_head(features)
        if sample:
            std = torch.exp(0.5 * logvar)
            epsilon = torch.randn_like(std)
            z = mu + epsilon * std
        else:
            z = mu
        return z, mu, logvar
