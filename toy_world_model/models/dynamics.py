from __future__ import annotations

from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from torch import nn


class ResidualMLPDynamics(nn.Module):
    def __init__(self, latent_dim: int = 64, action_dim: int = 5, hidden_dim: int = 256, ignore_action: bool = False) -> None:
        super().__init__()
        self.action_dim = 0 if ignore_action else action_dim
        self.ignore_action = ignore_action
        input_dim = latent_dim + self.action_dim
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, action: torch.Tensor, hidden_state: torch.Tensor | None = None) -> tuple[torch.Tensor, None]:
        if self.ignore_action:
            inputs = z
        else:
            inputs = torch.cat([z, action], dim=-1)
        delta = self.model(inputs)
        return z + delta, None


class ResidualGRUDynamics(nn.Module):
    def __init__(self, latent_dim: int = 128, action_dim: int = 5, hidden_dim: int = 256, ignore_action: bool = False) -> None:
        super().__init__()
        self.action_dim = 0 if ignore_action else action_dim
        self.ignore_action = ignore_action
        self.gru = nn.GRUCell(latent_dim + self.action_dim, hidden_dim)
        self.delta_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.hidden_init = nn.Linear(latent_dim, hidden_dim)

    def forward(
        self, z: torch.Tensor, action: torch.Tensor, hidden_state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ignore_action:
            inputs = z
        else:
            inputs = torch.cat([z, action], dim=-1)
        if hidden_state is None:
            hidden_state = torch.tanh(self.hidden_init(z))
        hidden_state = self.gru(inputs, hidden_state)
        delta = self.delta_head(hidden_state)
        return z + delta, hidden_state
