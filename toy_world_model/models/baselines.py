from __future__ import annotations

from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from torch import nn


class CopyFrameBaseline(nn.Module):
    def rollout(self, x0_or_stack: torch.Tensor, action_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x0_or_stack.ndim == 5:
            current = x0_or_stack[:, -1]
        else:
            channels = x0_or_stack.shape[1] // 3
            current = x0_or_stack[:, -3:] if channels > 1 else x0_or_stack
        predictions = current.unsqueeze(1).repeat(1, action_seq.shape[1], 1, 1, 1)
        latents = torch.zeros(predictions.shape[0], predictions.shape[1], 1, device=predictions.device)
        return predictions, latents


class PixelDynamicsPredictor(nn.Module):
    def __init__(self, frame_stack: int = 1, action_dim: int = 5, hidden_dim: int = 128) -> None:
        super().__init__()
        self.frame_stack = frame_stack
        in_channels = frame_stack * 3 + action_dim
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_dim, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward_one_step(self, frames: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        if frames.ndim == 5:
            batch_size, frame_stack, channels, height, width = frames.shape
            frames = frames.reshape(batch_size, frame_stack * channels, height, width)
        action_map = action[:, :, None, None].expand(-1, -1, frames.shape[-2], frames.shape[-1])
        return self.network(torch.cat([frames, action_map], dim=1))

    def rollout(self, x0_or_stack: torch.Tensor, action_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x0_or_stack.ndim == 4:
            batch_size, channels, height, width = x0_or_stack.shape
            frame_stack = channels // 3
            frames = x0_or_stack.view(batch_size, frame_stack, 3, height, width)
        else:
            frames = x0_or_stack
        predictions = []
        for step in range(action_seq.shape[1]):
            next_frame = self.forward_one_step(frames, action_seq[:, step])
            predictions.append(next_frame)
            frames = torch.cat([frames[:, 1:], next_frame.unsqueeze(1)], dim=1)
        stacked = torch.stack(predictions, dim=1)
        return stacked, torch.zeros(stacked.shape[0], stacked.shape[1], 1, device=stacked.device)
