from __future__ import annotations

from typing import Sequence

from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from torch import nn

DEFAULT_BACKGROUND_RGB = (248.0 / 255.0, 248.0 / 255.0, 250.0 / 255.0)


def l1_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return nn.functional.l1_loss(prediction, target)


def mse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return nn.functional.mse_loss(prediction, target)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return torch.mean(-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))


def foreground_mask_from_target(
    target: torch.Tensor,
    background_rgb: Sequence[float | int] = DEFAULT_BACKGROUND_RGB,
    foreground_threshold: float = 0.08,
) -> torch.Tensor:
    if target.ndim < 3:
        raise ValueError("foreground_mask_from_target expects image tensors with shape (..., C, H, W).")
    channel_dim = target.ndim - 3
    background = _background_tensor(target, background_rgb)
    color_distance = torch.abs(target - background).amax(dim=channel_dim, keepdim=True)
    return (color_distance > foreground_threshold).to(dtype=target.dtype)


def image_reconstruction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    base_weight: float = 1.0,
    foreground_weight: float = 8.0,
    background_weight: float = 0.5,
    foreground_threshold: float = 0.08,
    background_rgb: Sequence[float | int] = DEFAULT_BACKGROUND_RGB,
) -> torch.Tensor:
    diff = torch.abs(prediction - target)
    foreground_mask = foreground_mask_from_target(
        target,
        background_rgb=background_rgb,
        foreground_threshold=foreground_threshold,
    )
    background_mask = 1.0 - foreground_mask
    return (
        float(base_weight) * diff.mean()
        + float(foreground_weight) * masked_mean(diff, foreground_mask)
        + float(background_weight) * masked_mean(diff, background_mask)
    )


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded_mask = _expand_mask(mask, value).to(device=value.device, dtype=value.dtype)
    denominator = torch.clamp(expanded_mask.sum(), min=1.0)
    return (value * expanded_mask).sum() / denominator


def _background_tensor(target: torch.Tensor, background_rgb: Sequence[float | int]) -> torch.Tensor:
    normalized_rgb = [
        float(channel) / 255.0 if float(channel) > 1.0 else float(channel)
        for channel in background_rgb
    ]
    background = torch.tensor(normalized_rgb, device=target.device, dtype=target.dtype)
    view_shape = [1] * target.ndim
    view_shape[target.ndim - 3] = background.shape[0]
    return background.view(*view_shape)


def _expand_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    channel_dim = target.ndim - 3
    expanded = mask
    if expanded.ndim == target.ndim - 1:
        expanded = expanded.unsqueeze(channel_dim)
    while expanded.ndim < target.ndim:
        expanded = expanded.unsqueeze(0)
    if expanded.shape[channel_dim] == 1 and target.shape[channel_dim] != 1:
        expand_shape = list(expanded.shape)
        expand_shape[channel_dim] = target.shape[channel_dim]
        expanded = expanded.expand(*expand_shape)
    return expanded
