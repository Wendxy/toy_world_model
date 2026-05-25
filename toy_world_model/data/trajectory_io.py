from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from toy_world_model.utils import ensure_dir, save_image, save_json


def split_source_dir(data_root: str | Path, split: str, source_name: str | None = None) -> Path:
    base = Path(data_root) / split
    if source_name:
        base = base / source_name
    return base


def discover_trajectory_dirs(
    data_root: str | Path,
    split: str,
    source_names: Iterable[str] | None = None,
) -> list[Path]:
    split_root = Path(data_root) / split
    if not split_root.exists():
        return []
    roots = [split_root / source for source in source_names] if source_names else [split_root]
    directories: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        directories.extend(sorted(path for path in root.rglob("traj_*") if path.is_dir()))
    return sorted(directories)


def allocate_trajectory_dir(
    data_root: str | Path,
    split: str,
    source_name: str | None = None,
    trajectory_prefix: str = "traj",
) -> Path:
    destination_root = ensure_dir(split_source_dir(data_root, split, source_name=source_name))
    indices = []
    for existing in destination_root.glob(f"{trajectory_prefix}_*"):
        if not existing.is_dir():
            continue
        suffix = existing.name.removeprefix(f"{trajectory_prefix}_")
        if suffix.isdigit():
            indices.append(int(suffix))
    next_index = (max(indices) + 1) if indices else 0
    return destination_root / f"{trajectory_prefix}_{next_index:06d}"


def save_trajectory(
    trajectory_dir: str | Path,
    frames: list[np.ndarray],
    actions: list[dict[str, Any]],
    states: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> Path:
    if len(frames) != len(actions) + 1:
        raise ValueError("Trajectory must contain exactly one more frame than actions.")
    if len(states) != len(actions) + 1:
        raise ValueError("Trajectory must contain exactly one more state than actions.")

    trajectory_path = ensure_dir(trajectory_dir)
    frames_dir = ensure_dir(trajectory_path / "frames")
    for frame_index, frame in enumerate(frames):
        save_image(frames_dir / f"{frame_index:03d}.png", frame)

    save_json(trajectory_path / "actions.json", {"actions": actions})
    save_json(trajectory_path / "states.json", {"states": states})
    save_json(trajectory_path / "metadata.json", metadata)
    return trajectory_path
