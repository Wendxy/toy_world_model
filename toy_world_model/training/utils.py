from __future__ import annotations

from pathlib import Path
from typing import Any

from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch

from toy_world_model.models import CopyFrameBaseline, PixelDynamicsPredictor, build_world_model
from toy_world_model.models.world_model import ModelSpec, checkpoint_to_model_spec
from toy_world_model.utils import ensure_dir, load_yaml, read_checkpoint, save_json, write_checkpoint


def select_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def freeze_module(module: torch.nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def unfreeze_module(module: torch.nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = True


def load_config(path: str | Path) -> dict[str, Any]:
    return load_yaml(path)


def save_metrics(path: str | Path, metrics: dict[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    save_json(path, metrics)


def save_model_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "training_config": training_config,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        payload.update(extra)
    write_checkpoint(path, payload)


def load_model_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = read_checkpoint(checkpoint_path, map_location=device)
    model_type = checkpoint["model_config"]["name"]
    if model_type == "pixel":
        model = PixelDynamicsPredictor(
            frame_stack=checkpoint["model_config"]["frame_stack"],
            action_dim=checkpoint["model_config"]["action_dim"],
            hidden_dim=checkpoint["model_config"]["hidden_dim"],
        )
    elif model_type == "copy":
        model = CopyFrameBaseline()
    else:
        spec = checkpoint_to_model_spec(checkpoint)
        model = build_world_model(spec)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def initialize_world_model_from_autoencoder(
    world_model: torch.nn.Module,
    autoencoder_checkpoint_path: str | Path | None,
    device: torch.device,
) -> None:
    if not autoencoder_checkpoint_path:
        return
    checkpoint = read_checkpoint(autoencoder_checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"]
    encoder_state = {key[len("encoder.") :]: value for key, value in state_dict.items() if key.startswith("encoder.")}
    decoder_state = {key[len("decoder.") :]: value for key, value in state_dict.items() if key.startswith("decoder.")}
    world_model.encoder.load_state_dict(encoder_state, strict=False)
    world_model.decoder.load_state_dict(decoder_state, strict=False)


def training_run_dir(base_dir: str | Path, run_name: str) -> Path:
    return ensure_dir(Path(base_dir) / run_name)


def to_model_spec_dict(spec: ModelSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "frame_stack": spec.frame_stack,
        "latent_dim": spec.latent_dim,
        "action_dim": spec.action_dim,
        "hidden_dim": spec.hidden_dim,
        "variational": spec.variational,
        "recurrent": spec.recurrent,
        "ignore_action": spec.ignore_action,
    }
