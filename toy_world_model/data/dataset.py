from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from PIL import Image
from torch.utils.data import Dataset

from toy_world_model.data.state_utils import state_to_probe_targets
from toy_world_model.data.trajectory_io import discover_trajectory_dirs
from toy_world_model.utils import image_to_tensor, load_json, one_hot


@dataclass
class TrajectoryRecord:
    trajectory_dir: Path
    frame_paths: list[Path]
    actions: list[dict[str, Any]]
    states: list[dict[str, Any]]
    metadata: dict[str, Any]


class FrameDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, data_root: str | Path, split: str = "train", source_names: list[str] | None = None) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.source_names = source_names
        self.frame_paths = self._load_frame_paths()
        if not self.frame_paths:
            raise FileNotFoundError(f"No frames found under {(self.data_root / split)!s}")

    def __len__(self) -> int:
        return len(self.frame_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        frame = Image.open(self.frame_paths[index]).convert("RGB")
        tensor = image_to_tensor(np.array(frame, dtype=np.uint8))
        return {"image": tensor}

    def _load_frame_paths(self) -> list[Path]:
        frame_paths: list[Path] = []
        for trajectory_dir in discover_trajectory_dirs(self.data_root, self.split, source_names=self.source_names):
            frame_paths.extend(sorted((trajectory_dir / "frames").glob("*.png")))
        return frame_paths


class SequenceDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        sequence_length: int = 1,
        frame_stack: int = 1,
        include_hidden_state: bool = False,
        image_size: int = 64,
        source_names: list[str] | None = None,
    ) -> None:
        if sequence_length < 1:
            raise ValueError("sequence_length must be at least 1.")
        if frame_stack < 1:
            raise ValueError("frame_stack must be at least 1.")
        self.data_root = Path(data_root)
        self.split = split
        self.sequence_length = sequence_length
        self.frame_stack = frame_stack
        self.include_hidden_state = include_hidden_state
        self.image_size = image_size
        self.source_names = source_names
        self.records = self._load_trajectories()
        self.sample_index: list[tuple[int, int]] = []
        for record_index, record in enumerate(self.records):
            num_actions = len(record.actions)
            for start in range(0, num_actions - sequence_length + 1):
                self.sample_index.append((record_index, start))
        if not self.sample_index:
            raise FileNotFoundError(f"No valid sequence samples found in {(self.data_root / split)!s}")

    def __len__(self) -> int:
        return len(self.sample_index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record_index, start = self.sample_index[index]
        record = self.records[record_index]
        start_frame = start - self.frame_stack + 1
        frame_indices = [min(max(frame_idx, 0), len(record.frame_paths) - 1) for frame_idx in range(start_frame, start + self.sequence_length + 1)]
        frames = [self._load_image(record.frame_paths[frame_idx]) for frame_idx in frame_indices]
        frame_tensor = torch.stack(frames, dim=0)
        action_ids = torch.tensor(
            [record.actions[action_idx]["action_id"] for action_idx in range(start, start + self.sequence_length)],
            dtype=torch.long,
        )
        action_tensor = one_hot(action_ids, num_classes=5)
        sample: dict[str, Any] = {
            "frames": frame_tensor,
            "actions": action_tensor,
            "action_ids": action_ids,
        }
        if self.include_hidden_state:
            states = [
                state_to_probe_targets(record.states[state_idx], image_size=self.image_size)
                for state_idx in range(start, start + self.sequence_length + 1)
            ]
            sample["states"] = {
                key: torch.stack([torch.tensor(state[key].tolist(), dtype=torch.float32) for state in states], dim=0)
                for key in states[0]
            }
        return sample

    def _load_trajectories(self) -> list[TrajectoryRecord]:
        trajectory_dirs = discover_trajectory_dirs(self.data_root, self.split, source_names=self.source_names)
        records = []
        for trajectory_dir in trajectory_dirs:
            frames = sorted((trajectory_dir / "frames").glob("*.png"))
            actions = load_json(trajectory_dir / "actions.json")["actions"]
            states = load_json(trajectory_dir / "states.json")["states"]
            metadata = load_json(trajectory_dir / "metadata.json")
            if len(frames) != len(actions) + 1 or len(states) != len(actions) + 1:
                raise ValueError(f"Trajectory alignment mismatch in {trajectory_dir!s}")
            records.append(
                TrajectoryRecord(
                    trajectory_dir=trajectory_dir,
                    frame_paths=frames,
                    actions=actions,
                    states=states,
                    metadata=metadata,
                )
            )
        if not records:
            raise FileNotFoundError(f"No trajectories found under {(self.data_root / self.split)!s}")
        return records

    def _load_image(self, path: Path) -> torch.Tensor:
        frame = Image.open(path).convert("RGB")
        return image_to_tensor(np.array(frame, dtype=np.uint8))
