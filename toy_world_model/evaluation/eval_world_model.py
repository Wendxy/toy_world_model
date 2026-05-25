from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from torch.utils.data import DataLoader

from toy_world_model.data.dataset import SequenceDataset
from toy_world_model.evaluation.metrics import binary_accuracy, binary_f1, mae, masked_position_error, mse, psnr, ssim
from toy_world_model.evaluation.visualization import (
    save_counterfactual_gif,
    save_counterfactual_panel,
    save_image_grid,
    save_prediction_rollout_gif,
    save_rollout_grid,
    save_rollout_side_by_side_gif,
)
from toy_world_model.models import CopyFrameBaseline
from toy_world_model.models.probes import load_probe_bundle
from toy_world_model.training.utils import load_model_checkpoint, save_metrics, select_device
from toy_world_model.utils import tensor_to_image, tensor_to_numpy


def evaluate_world_model(config: dict[str, Any]) -> dict[str, Any]:
    device = select_device(config.get("device"))
    horizons = config.get("horizons", [1, 3, 5, 10])
    max_horizon = max(horizons)
    batch_size = int(config.get("batch_size", 16))
    split = config.get("split", "test")
    data_root = Path(config["data_root"])
    output_dir = Path(config["output_dir"])
    if config.get("model_type") == "copy":
        model = CopyFrameBaseline().to(device)
        checkpoint_meta = {"model_config": {"name": "copy", "frame_stack": int(config.get("frame_stack", 1))}}
    else:
        model, checkpoint_meta = load_model_checkpoint(config["checkpoint_path"], device=device)
    frame_stack = int(config.get("frame_stack", checkpoint_meta["model_config"]["frame_stack"]))
    dataset = SequenceDataset(
        data_root=data_root,
        split=split,
        sequence_length=max_horizon,
        frame_stack=frame_stack,
        include_hidden_state=True,
        image_size=int(config.get("image_size", 64)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probe_bundle = load_probe_bundle(config["probe_path"]) if config.get("probe_path") else None

    aggregated: dict[str, list[float]] = {}
    qualitative_batch = None
    model.eval()
    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device)
            actions = batch["actions"].to(device)
            predicted_frames, predicted_latents = model.rollout(frames[:, : dataset.frame_stack], actions)
            target_frames = frames[:, dataset.frame_stack :]
            states = batch["states"]
            if qualitative_batch is None:
                qualitative_batch = (frames.cpu(), target_frames.cpu(), predicted_frames.cpu(), actions.cpu())
            _accumulate_image_metrics(aggregated, predicted_frames, target_frames, states, horizons)
            if probe_bundle is not None and predicted_latents.shape[-1] > 1:
                _accumulate_probe_metrics(aggregated, probe_bundle, predicted_latents, states, horizons)

    summary = {metric_name: float(np.mean(values)) for metric_name, values in aggregated.items()}
    summary["model_config"] = checkpoint_meta["model_config"]
    save_metrics(output_dir / "metrics.json", summary)
    if qualitative_batch is not None:
        _save_qualitative_artifacts(output_dir, qualitative_batch, model, dataset.frame_stack, device, config)
    return summary


def _accumulate_image_metrics(
    aggregated: dict[str, list[float]],
    predicted_frames: torch.Tensor,
    target_frames: torch.Tensor,
    states: dict[str, torch.Tensor],
    horizons: list[int],
) -> None:
    object_masks = states["object_mask"][:, 1:]
    for horizon in horizons:
        prediction = predicted_frames[:, horizon - 1]
        target = target_frames[:, horizon - 1]
        mask = object_masks[:, horizon - 1]
        for metric_name, fn in {"mse": mse, "mae": mae, "psnr": psnr, "ssim": ssim}.items():
            aggregated.setdefault(f"{metric_name}@{horizon}", []).append(fn(prediction, target))
        for metric_name, fn in {"object_mse": mse, "object_mae": mae, "object_psnr": psnr, "object_ssim": ssim}.items():
            aggregated.setdefault(f"{metric_name}@{horizon}", []).append(fn(prediction, target, mask))


def _accumulate_probe_metrics(
    aggregated: dict[str, list[float]],
    probe_bundle: dict[str, Any],
    predicted_latents: torch.Tensor,
    states: dict[str, torch.Tensor],
    horizons: list[int],
) -> None:
    positions_model = probe_bundle["position_probe"]
    angles_model = probe_bundle["angle_probe"]
    collisions_model = probe_bundle["collision_probe"]
    for horizon in horizons:
        latent_np = tensor_to_numpy(predicted_latents[:, horizon - 1])
        predicted_positions = positions_model.predict(latent_np).reshape(latent_np.shape[0], -1, 2)
        predicted_angles = angles_model.predict(latent_np).reshape(latent_np.shape[0], -1, 2)
        predicted_collisions = collisions_model.predict(latent_np).reshape(latent_np.shape[0], -1)
        target_positions = tensor_to_numpy(states["block_positions"][:, horizon])
        target_angles = tensor_to_numpy(states["block_angles"][:, horizon])
        target_collisions = tensor_to_numpy(states["collision_flags"][:, horizon])
        presence_mask = tensor_to_numpy(states["presence_mask"][:, horizon])
        aggregated.setdefault(f"object_position_error@{horizon}", []).append(
            masked_position_error(predicted_positions, target_positions, presence_mask)
        )
        aggregated.setdefault(f"angle_error@{horizon}", []).append(
            masked_position_error(predicted_angles, target_angles, presence_mask)
        )
        aggregated.setdefault(f"collision_accuracy@{horizon}", []).append(
            binary_accuracy(predicted_collisions, target_collisions, presence_mask)
        )
        aggregated.setdefault(f"collision_f1@{horizon}", []).append(
            binary_f1(predicted_collisions, target_collisions, presence_mask)
        )


def _save_qualitative_artifacts(
    output_dir: Path,
    qualitative_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    model: torch.nn.Module,
    frame_stack: int,
    device: torch.device,
    config: dict[str, Any],
) -> None:
    initial_frames, target_frames, predicted_frames, actions = qualitative_batch
    recon_grid = []
    for index in range(min(8, initial_frames.shape[0])):
        recon_grid.append(tensor_to_image(initial_frames[index, frame_stack - 1]))
        recon_grid.append(tensor_to_image(target_frames[index, 0]))
        recon_grid.append(tensor_to_image(predicted_frames[index, 0]))
    save_image_grid(recon_grid, output_dir / "one_step_predictions.png", columns=3)

    rollout_grid_steps = min(int(config.get("rollout_grid_steps", 5)), target_frames.shape[1], predicted_frames.shape[1])
    rollout_gt = [tensor_to_image(target_frames[0, step]) for step in range(rollout_grid_steps)]
    rollout_pred = [tensor_to_image(predicted_frames[0, step]) for step in range(rollout_grid_steps)]
    save_rollout_grid(rollout_gt, rollout_pred, output_dir / "rollout_grid.png")

    rollout_gif_steps = min(
        int(config.get("rollout_gif_steps", target_frames.shape[1])),
        target_frames.shape[1],
        predicted_frames.shape[1],
    )
    rollout_gif_gt = [tensor_to_image(target_frames[0, step]) for step in range(rollout_gif_steps)]
    rollout_gif_pred = [tensor_to_image(predicted_frames[0, step]) for step in range(rollout_gif_steps)]
    gif_duration_ms = int(config.get("gif_frame_duration_ms", 250))
    save_rollout_side_by_side_gif(
        rollout_gif_gt,
        rollout_gif_pred,
        output_dir / "rollout_side_by_side.gif",
        duration_ms=gif_duration_ms,
    )
    save_prediction_rollout_gif(
        rollout_gif_pred,
        output_dir / "rollout_prediction_only.gif",
        duration_ms=gif_duration_ms,
    )

    initial_stack = initial_frames[:1, :frame_stack].to(device)
    counterfactuals = []
    with torch.no_grad():
        for action_id, action_name in enumerate(["no_op", "up", "down", "left", "right"]):
            action_tensor = torch.zeros(1, 1, 5, device=device)
            action_tensor[0, 0, action_id] = 1.0
            predictions, _ = model.rollout(initial_stack, action_tensor)
            counterfactuals.append((action_name, tensor_to_image(predictions[0, 0].cpu())))
    save_counterfactual_panel(
        tensor_to_image(initial_frames[0, frame_stack - 1]),
        counterfactuals,
        output_dir / "counterfactuals.png",
    )
    save_counterfactual_gif(
        tensor_to_image(initial_frames[0, frame_stack - 1]),
        counterfactuals,
        output_dir / "counterfactuals.gif",
        duration_ms=int(config.get("counterfactual_gif_duration_ms", 450)),
    )
