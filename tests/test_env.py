from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import pymunk  # noqa: F401
except ImportError:
    HAS_PYMUNK = False
else:
    HAS_PYMUNK = True

from toy_world_model.data.generate_dataset import generate_dataset
from toy_world_model.envs import ToyBlockWorld, ToyBlockWorldConfig


@unittest.skipUnless(HAS_PYMUNK, "pymunk is required for environment tests")
class ToyBlockWorldEnvironmentTests(unittest.TestCase):
    def test_reset_and_step_are_deterministic_for_the_same_seed(self) -> None:
        config = ToyBlockWorldConfig(max_steps=4)
        env_a = ToyBlockWorld(config, seed=11)
        env_b = ToyBlockWorld(config, seed=11)
        obs_a = env_a.reset(seed=11)
        obs_b = env_b.reset(seed=11)
        self.assertTrue((obs_a == obs_b).all())
        actions = [4, 4, 2]
        for action in actions:
            obs_a, _, _, _, info_a = env_a.step(action)
            obs_b, _, _, _, info_b = env_b.step(action)
            self.assertTrue((obs_a == obs_b).all())
            self.assertEqual(info_a["hidden_state"]["objects"], info_b["hidden_state"]["objects"])

    def test_blocks_are_initialised_without_overlap(self) -> None:
        env = ToyBlockWorld(ToyBlockWorldConfig(), seed=13)
        env.reset(seed=13)
        state = env.get_hidden_state()
        boxes = []
        for obj in state["objects"]:
            half_w = obj["width"] / 2.0
            half_h = obj["height"] / 2.0
            boxes.append((obj["x"] - half_w, obj["y"] - half_h, obj["x"] + half_w, obj["y"] + half_h))
        for left_index, left in enumerate(boxes):
            for right in boxes[left_index + 1 :]:
                self.assertTrue(
                    left[2] <= right[0] or left[0] >= right[2] or left[3] <= right[1] or left[1] >= right[3]
                )

    def test_agent_stays_inside_world_bounds(self) -> None:
        env = ToyBlockWorld(ToyBlockWorldConfig(max_steps=4), seed=17)
        env.reset(seed=17)
        for _ in range(20):
            env.step(3)
        state = env.get_hidden_state()
        self.assertGreaterEqual(state["agent"]["x"], env.config.agent_radius)
        self.assertGreaterEqual(state["agent"]["y"], env.config.agent_radius)

    def test_generated_trajectory_has_aligned_frames_actions_and_states(self) -> None:
        with TemporaryDirectory(dir="/private/tmp") as tmp_dir:
            output_dir = Path(tmp_dir) / "data"
            config = ToyBlockWorldConfig(max_steps=4)
            generate_dataset(
                output_dir,
                num_trajectories=1,
                split_counts={"train": 1},
                seed=5,
                env_config=config,
                source_name="scripted",
            )
            traj_dir = output_dir / "train" / "scripted" / "traj_000000"
            frames = sorted((traj_dir / "frames").glob("*.png"))
            actions = json.loads((traj_dir / "actions.json").read_text(encoding="utf-8"))["actions"]
            states = json.loads((traj_dir / "states.json").read_text(encoding="utf-8"))["states"]
            self.assertEqual(len(frames), len(actions) + 1)
            self.assertEqual(len(states), len(actions) + 1)
