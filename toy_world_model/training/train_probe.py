from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from sklearn.linear_model import LogisticRegression, Ridge
from torch.utils.data import DataLoader

from toy_world_model.data.dataset import SequenceDataset
from toy_world_model.evaluation.metrics import binary_accuracy, masked_position_error
from toy_world_model.models.probes import ConstantBinaryPredictor, MultiBinaryProbe, save_probe_bundle
from toy_world_model.progress import tqdm
from toy_world_model.training.utils import load_model_checkpoint, save_metrics, select_device, training_run_dir
from toy_world_model.utils import set_global_seed, tensor_to_numpy


def train_probe(config: dict[str, Any]) -> dict[str, Any]:
    set_global_seed(int(config.get("seed", 7)))
    device = select_device(config.get("device"))
    run_dir = training_run_dir(config["output_dir"], config["run_name"])
    model, checkpoint = load_model_checkpoint(config["checkpoint_path"], device=device)
    frame_stack = checkpoint["model_config"]["frame_stack"]
    include_velocity = bool(config.get("include_velocity", frame_stack > 1))

    train_features, train_targets = _extract_probe_data(
        model,
        config["data_root"],
        split="train",
        frame_stack=frame_stack,
        device=device,
        include_velocity=include_velocity,
        show_progress=bool(config.get("progress", True)),
    )
    val_features, val_targets = _extract_probe_data(
        model,
        config["data_root"],
        split="val",
        frame_stack=frame_stack,
        device=device,
        include_velocity=include_velocity,
        show_progress=bool(config.get("progress", True)),
    )
    agent_position_probe = Ridge(alpha=1.0)
    agent_position_probe.fit(train_features, train_targets["agent_position"])
    position_probe = Ridge(alpha=1.0)
    position_probe.fit(train_features, train_targets["block_positions"].reshape(train_features.shape[0], -1))
    angle_probe = Ridge(alpha=1.0)
    angle_probe.fit(train_features, train_targets["block_angles"].reshape(train_features.shape[0], -1))
    collision_estimators = []
    for column in range(train_targets["collision_flags"].shape[1]):
        labels = train_targets["collision_flags"][:, column].astype(np.int64)
        unique = np.unique(labels)
        if unique.size < 2:
            collision_estimators.append(ConstantBinaryPredictor(int(unique[0])))
        else:
            estimator = LogisticRegression(max_iter=500, class_weight="balanced")
            estimator.fit(train_features, labels)
            collision_estimators.append(estimator)
    collision_probe = MultiBinaryProbe(collision_estimators)
    velocity_probe = None
    agent_velocity_probe = None
    if include_velocity:
        velocity_probe = Ridge(alpha=1.0)
        velocity_probe.fit(train_features, train_targets["block_velocities"].reshape(train_features.shape[0], -1))
        agent_velocity_probe = Ridge(alpha=1.0)
        agent_velocity_probe.fit(train_features, train_targets["agent_velocity"])

    predicted_agent_position = agent_position_probe.predict(val_features)
    predicted_block_positions = position_probe.predict(val_features).reshape(val_features.shape[0], -1, 2)
    predicted_angles = angle_probe.predict(val_features).reshape(val_features.shape[0], -1, 2)
    predicted_collisions = collision_probe.predict(val_features).reshape(val_features.shape[0], -1)
    metrics = {
        "agent_position_mae": float(np.abs(predicted_agent_position - val_targets["agent_position"]).mean()),
        "position_mae": masked_position_error(
            predicted_block_positions,
            val_targets["block_positions"],
            val_targets["presence_mask"],
        ),
        "angle_mae": masked_position_error(predicted_angles, val_targets["block_angles"], val_targets["presence_mask"]),
        "collision_accuracy": binary_accuracy(
            predicted_collisions,
            val_targets["collision_flags"],
            val_targets["presence_mask"],
        ),
    }
    if include_velocity and velocity_probe is not None and agent_velocity_probe is not None:
        metrics["velocity_mae"] = masked_position_error(
            velocity_probe.predict(val_features).reshape(val_features.shape[0], -1, 2),
            val_targets["block_velocities"],
            val_targets["presence_mask"],
        )
        metrics["agent_velocity_mae"] = float(
            np.abs(agent_velocity_probe.predict(val_features) - val_targets["agent_velocity"]).mean()
        )
    bundle = {
        "agent_position_probe": agent_position_probe,
        "position_probe": position_probe,
        "angle_probe": angle_probe,
        "collision_probe": collision_probe,
        "include_velocity": include_velocity,
        "model_config": checkpoint["model_config"],
    }
    if velocity_probe is not None and agent_velocity_probe is not None:
        bundle["velocity_probe"] = velocity_probe
        bundle["agent_velocity_probe"] = agent_velocity_probe
    save_probe_bundle(run_dir / "probes.pkl", bundle)
    save_metrics(run_dir / "metrics" / "probe_metrics.json", metrics)
    return metrics


def _extract_probe_data(
    model: torch.nn.Module,
    data_root: str,
    split: str,
    frame_stack: int,
    device: torch.device,
    include_velocity: bool,
    show_progress: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    dataset = SequenceDataset(
        data_root=data_root,
        split=split,
        sequence_length=1,
        frame_stack=frame_stack,
        include_hidden_state=True,
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    features = []
    targets = {
        "agent_position": [],
        "block_positions": [],
        "block_angles": [],
        "collision_flags": [],
        "presence_mask": [],
    }
    if include_velocity:
        targets["agent_velocity"] = []
        targets["block_velocities"] = []

    model.eval()
    with torch.no_grad():
        progress = tqdm(loader, desc=f"probe features {split}", leave=False, disable=not show_progress)
        sample_count = 0
        for batch in progress:
            frames = batch["frames"].to(device)
            encoded = model.encode(frames[:, :frame_stack], sample=False)
            if getattr(model, "variational", False):
                latent = encoded[1]
            else:
                latent = encoded
            features.append(tensor_to_numpy(latent))
            sample_count += latent.shape[0]
            states = batch["states"]
            targets["agent_position"].append(tensor_to_numpy(states["agent_position"][:, 0]))
            targets["block_positions"].append(tensor_to_numpy(states["block_positions"][:, 0]))
            targets["block_angles"].append(tensor_to_numpy(states["block_angles"][:, 0]))
            targets["collision_flags"].append(tensor_to_numpy(states["collision_flags"][:, 0]))
            targets["presence_mask"].append(tensor_to_numpy(states["presence_mask"][:, 0]))
            if include_velocity:
                targets["agent_velocity"].append(tensor_to_numpy(states["agent_velocity"][:, 0]))
                targets["block_velocities"].append(tensor_to_numpy(states["block_velocities"][:, 0]))
            progress.set_postfix(samples=sample_count)
        progress.close()

    stacked_features = np.concatenate(features, axis=0)
    stacked_targets = {key: np.concatenate(value, axis=0) for key, value in targets.items()}
    return stacked_features, stacked_targets
