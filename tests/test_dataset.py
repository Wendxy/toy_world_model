from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import pymunk  # noqa: F401
except ImportError:
    HAS_PYMUNK = False
else:
    HAS_PYMUNK = True

from toy_world_model.data.dataset import FrameDataset, SequenceDataset
from toy_world_model.data.generate_dataset import generate_dataset
from toy_world_model.envs import ToyBlockWorldConfig


@unittest.skipUnless(HAS_PYMUNK, "pymunk is required for dataset tests")
class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory(dir="/private/tmp")
        self.data_root = Path(self.temp_dir.name) / "data"
        generate_dataset(
            self.data_root,
            num_trajectories=3,
            split_counts={"train": 2, "val": 1},
            seed=21,
            env_config=ToyBlockWorldConfig(max_steps=4),
            source_name="scripted",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_frame_dataset_returns_normalized_image_tensor(self) -> None:
        dataset = FrameDataset(self.data_root, split="train")
        sample = dataset[0]
        self.assertEqual(tuple(sample["image"].shape), (3, 64, 64))
        self.assertGreaterEqual(float(sample["image"].min()), 0.0)
        self.assertLessEqual(float(sample["image"].max()), 1.0)

    def test_sequence_dataset_builds_frame_stack_and_action_one_hot(self) -> None:
        dataset = SequenceDataset(self.data_root, split="train", sequence_length=2, frame_stack=3)
        sample = dataset[0]
        self.assertEqual(tuple(sample["frames"].shape), (5, 3, 64, 64))
        self.assertEqual(tuple(sample["actions"].shape), (2, 5))
        self.assertNotIn("states", sample)

    def test_sequence_dataset_can_include_probe_targets(self) -> None:
        dataset = SequenceDataset(self.data_root, split="train", sequence_length=1, frame_stack=1, include_hidden_state=True)
        sample = dataset[0]
        self.assertIn("states", sample)
        self.assertEqual(tuple(sample["states"]["block_positions"].shape), (2, 4, 2))
        self.assertEqual(tuple(sample["states"]["object_mask"].shape), (2, 64, 64))

    def test_recursive_loader_picks_up_multiple_sources(self) -> None:
        generate_dataset(
            self.data_root,
            num_trajectories=1,
            split_counts={"train": 1},
            seed=22,
            env_config=ToyBlockWorldConfig(max_steps=4),
            source_name="human",
        )
        dataset = SequenceDataset(self.data_root, split="train", sequence_length=1, frame_stack=1)
        trajectory_dirs = {record.trajectory_dir.parent.name for record in dataset.records}
        self.assertIn("scripted", trajectory_dirs)
        self.assertIn("human", trajectory_dirs)
