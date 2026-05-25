from __future__ import annotations

import math

import numpy as np
from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch

from toy_world_model.utils import tensor_to_numpy


def mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    diff = (prediction - target) ** 2
    if mask is not None:
        diff = diff * _expand_mask(mask, diff)
        denom = torch.clamp(_expand_mask(mask, diff).sum(), min=1.0)
        return float(diff.sum().item() / denom.item())
    return float(diff.mean().item())


def mae(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    diff = torch.abs(prediction - target)
    if mask is not None:
        diff = diff * _expand_mask(mask, diff)
        denom = torch.clamp(_expand_mask(mask, diff).sum(), min=1.0)
        return float(diff.sum().item() / denom.item())
    return float(diff.mean().item())


def psnr(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    mse_value = mse(prediction, target, mask)
    if mse_value <= 1e-12:
        return float("inf")
    return float(20.0 * math.log10(1.0) - 10.0 * math.log10(mse_value))


def ssim(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    if mask is not None:
        expanded = _expand_mask(mask, prediction)
        prediction = prediction * expanded
        target = target * expanded
    prediction_np = tensor_to_numpy(prediction, dtype=np.float64)
    target_np = tensor_to_numpy(target, dtype=np.float64)
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = prediction_np.mean()
    mu_y = target_np.mean()
    sigma_x = prediction_np.var()
    sigma_y = target_np.var()
    sigma_xy = ((prediction_np - mu_x) * (target_np - mu_y)).mean()
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    return float(numerator / denominator)


def binary_accuracy(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        prediction = prediction[mask > 0]
        target = target[mask > 0]
    if prediction.size == 0:
        return 0.0
    return float((prediction == target).mean())


def binary_f1(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        prediction = prediction[mask > 0]
        target = target[mask > 0]
    if prediction.size == 0:
        return 0.0
    true_positive = np.logical_and(prediction == 1, target == 1).sum()
    false_positive = np.logical_and(prediction == 1, target == 0).sum()
    false_negative = np.logical_and(prediction == 0, target == 1).sum()
    if true_positive == 0:
        return 0.0
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return float(2 * precision * recall / max(precision + recall, 1e-8))


def masked_position_error(
    prediction: np.ndarray, target: np.ndarray, presence_mask: np.ndarray
) -> float:
    if presence_mask.sum() == 0:
        return 0.0
    diff = np.abs(prediction - target).mean(axis=-1)
    return float((diff * presence_mask).sum() / presence_mask.sum())


def _expand_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    expanded = mask.to(device=target.device, dtype=target.dtype)
    if expanded.ndim == 3:
        expanded = expanded.unsqueeze(1)
    while expanded.ndim < target.ndim:
        expanded = expanded.unsqueeze(1)
    return expanded
