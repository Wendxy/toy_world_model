from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from toy_world_model.data.policies import sample_mixed_action
from toy_world_model.data.trajectory_io import allocate_trajectory_dir, save_trajectory
from toy_world_model.envs import ACTION_NAMES, ToyBlockWorld, ToyBlockWorldConfig
from toy_world_model.progress import tqdm
from toy_world_model.utils import ensure_dir, save_json


def generate_dataset(
    output_dir: str | Path,
    num_trajectories: int = 1000,
    split_counts: dict[str, int] | None = None,
    seed: int = 7,
    env_config: ToyBlockWorldConfig | None = None,
    source_name: str | None = "scripted",
) -> dict[str, Any]:
    env_config = env_config or ToyBlockWorldConfig()
    split_counts = split_counts or {"train": 800, "val": 100, "test": 100}
    if sum(split_counts.values()) != num_trajectories:
        raise ValueError("split_counts must sum to num_trajectories.")
    output_path = ensure_dir(output_dir)
    env = ToyBlockWorld(env_config, seed=seed)
    trajectory_index = 0
    progress = tqdm(total=num_trajectories, desc=f"generate {source_name or 'default'}", leave=True)
    try:
        for split_name, count in split_counts.items():
            progress.set_description(f"generate {source_name or 'default'} {split_name}")
            for local_index in range(count):
                traj_seed = seed + trajectory_index
                trajectory_dir = allocate_trajectory_dir(output_path, split_name, source_name=source_name)
                _generate_trajectory(env, trajectory_dir, traj_seed, split_name, source_name=source_name)
                trajectory_index += 1
                progress.update(1)
                progress.set_postfix(trajectory=local_index + 1, seed=traj_seed)
    finally:
        progress.close()
    summary = {
        "output_dir": str(output_path),
        "num_trajectories": num_trajectories,
        "split_counts": split_counts,
        "seed": seed,
        "source_name": source_name,
        "env_config": asdict(env_config),
    }
    summary_suffix = source_name or "default"
    save_json(output_path / f"dataset_summary_{summary_suffix}.json", summary)
    return summary


def _generate_trajectory(
    env: ToyBlockWorld,
    trajectory_dir: Path,
    seed: int,
    split_name: str,
    source_name: str | None = "scripted",
) -> None:
    observation = env.reset(seed=seed)
    frame_records = [observation]
    state_records = [env.get_hidden_state()]
    action_records = []

    for t in range(env.config.max_steps):
        action_id = sample_mixed_action(env, env.rng)
        observation, _, _, _, info = env.step(action_id)
        action_records.append({"t": t, "action_id": action_id, "action_name": ACTION_NAMES[action_id]})
        state_records.append(info["hidden_state"])
        frame_records.append(observation)

    metadata = {
        "seed": seed,
        "split": split_name,
        "source_name": source_name,
        "control_mode": "scripted_policy",
        "trajectory_length": env.config.max_steps,
        "num_frames": env.config.max_steps + 1,
        "num_blocks": len(state_records[0]["objects"]),
        "policy": {"random_motion": 0.70, "targeted_motion": 0.20, "no_op": 0.10},
        "env_config": asdict(env.config),
    }
    save_trajectory(trajectory_dir, frame_records, action_records, state_records, metadata)
