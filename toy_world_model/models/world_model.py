from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from torch import nn

from toy_world_model.models.decoder import LatentDecoder
from toy_world_model.models.dynamics import ResidualGRUDynamics, ResidualMLPDynamics
from toy_world_model.models.encoder import DeterministicEncoder, VariationalEncoder


@dataclass
class ModelSpec:
    name: str
    frame_stack: int
    latent_dim: int
    action_dim: int = 5
    hidden_dim: int = 256
    variational: bool = False
    recurrent: bool = False
    ignore_action: bool = False


def resolve_model_spec(name: str, overrides: dict[str, Any] | None = None) -> ModelSpec:
    normalized = name.lower()
    if normalized == "mvp":
        spec = ModelSpec(name="mvp", frame_stack=1, latent_dim=128, hidden_dim=384, variational=False, recurrent=False)
    elif normalized == "research":
        spec = ModelSpec(name="research", frame_stack=3, latent_dim=128, variational=True, recurrent=True)
    elif normalized == "no_action":
        spec = ModelSpec(
            name="no_action",
            frame_stack=1,
            latent_dim=128,
            hidden_dim=384,
            variational=False,
            recurrent=False,
            ignore_action=True,
        )
    else:
        raise ValueError(f"Unknown world-model spec: {name}")

    if overrides:
        for field_name in ("frame_stack", "latent_dim", "action_dim", "hidden_dim"):
            if field_name in overrides and overrides[field_name] is not None:
                setattr(spec, field_name, int(overrides[field_name]))
        for field_name in ("variational", "recurrent", "ignore_action"):
            if field_name in overrides and overrides[field_name] is not None:
                setattr(spec, field_name, bool(overrides[field_name]))
    return spec


class LatentWorldModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        dynamics: nn.Module,
        decoder: nn.Module,
        frame_stack: int = 1,
        variational: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.dynamics = dynamics
        self.decoder = decoder
        self.frame_stack = frame_stack
        self.variational = variational

    def prepare_encoder_input(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim == 5:
            batch_size, frame_stack, channels, height, width = frames.shape
            return frames.reshape(batch_size, frame_stack * channels, height, width)
        return frames

    def encode(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoder_input = self.prepare_encoder_input(x)
        if self.variational:
            return self.encoder(encoder_input, sample=sample)
        return self.encoder(encoder_input)

    def predict_next(
        self, z: torch.Tensor, action: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.dynamics(z, action, h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def rollout(
        self, x0_or_stack: torch.Tensor, action_seq: torch.Tensor, sample_latent: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encode(x0_or_stack, sample=sample_latent)
        if self.variational:
            z, _, _ = encoded
        else:
            z = encoded
        hidden_state = None
        predicted_frames = []
        predicted_latents = []
        for step in range(action_seq.shape[1]):
            z, hidden_state = self.predict_next(z, action_seq[:, step], hidden_state)
            predicted_latents.append(z)
            predicted_frames.append(self.decode(z))
        return torch.stack(predicted_frames, dim=1), torch.stack(predicted_latents, dim=1)

    def reconstruct(self, frames: torch.Tensor, sample_latent: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        encoded = self.encode(frames, sample=sample_latent)
        extras: dict[str, torch.Tensor] = {}
        if self.variational:
            z, mu, logvar = encoded
            extras["mu"] = mu
            extras["logvar"] = logvar
        else:
            z = encoded
        return self.decode(z), extras


def build_world_model(spec: str | ModelSpec) -> LatentWorldModel:
    if isinstance(spec, str):
        spec = resolve_model_spec(spec)

    in_channels = 3 * spec.frame_stack
    if spec.variational:
        encoder = VariationalEncoder(in_channels=in_channels, latent_dim=spec.latent_dim)
    else:
        encoder = DeterministicEncoder(in_channels=in_channels, latent_dim=spec.latent_dim)
    if spec.recurrent:
        dynamics = ResidualGRUDynamics(
            latent_dim=spec.latent_dim,
            action_dim=spec.action_dim,
            hidden_dim=spec.hidden_dim,
            ignore_action=spec.ignore_action,
        )
    else:
        dynamics = ResidualMLPDynamics(
            latent_dim=spec.latent_dim,
            action_dim=spec.action_dim,
            hidden_dim=spec.hidden_dim,
            ignore_action=spec.ignore_action,
        )
    decoder = LatentDecoder(latent_dim=spec.latent_dim, out_channels=3)
    return LatentWorldModel(
        encoder=encoder,
        dynamics=dynamics,
        decoder=decoder,
        frame_stack=spec.frame_stack,
        variational=spec.variational,
    )


def checkpoint_to_model_spec(checkpoint: dict[str, Any]) -> ModelSpec:
    config = checkpoint["model_config"]
    return ModelSpec(**config)
