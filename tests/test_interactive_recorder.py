from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from toy_world_model.interactive.play import EpisodeRecorder, PlayConfig


class InteractiveRecorderTests(unittest.TestCase):
    def test_episode_recorder_writes_human_trajectory_layout(self) -> None:
        with TemporaryDirectory(dir="/private/tmp") as tmp_dir:
            config = PlayConfig(
                data_root=str(Path(tmp_dir) / "data"),
                split="train",
                source_name="human",
            )
            recorder = EpisodeRecorder(config)
            first_frame = np.zeros((64, 64, 3), dtype=np.uint8)
            second_frame = np.ones((64, 64, 3), dtype=np.uint8) * 255
            initial_state = {
                "t": 0,
                "agent": {"x": 0.1, "y": 0.2, "vx": 0.0, "vy": 0.0},
                "objects": [],
            }
            next_state = {
                "t": 1,
                "agent": {"x": 0.2, "y": 0.2, "vx": 0.1, "vy": 0.0},
                "objects": [],
            }
            recorder.start_episode(first_frame, initial_state, seed=101)
            recorder.append_step(4, second_frame, next_state)
            saved_path = recorder.save_current_episode("manual_reset")

            self.assertIsNotNone(saved_path)
            trajectory_dir = Path(saved_path)
            self.assertEqual(trajectory_dir.parent.name, "human")
            self.assertTrue((trajectory_dir / "frames" / "000.png").exists())
            self.assertTrue((trajectory_dir / "frames" / "001.png").exists())
            preview_gif = trajectory_dir / "preview.gif"
            self.assertTrue(preview_gif.exists())
            with Image.open(preview_gif) as image:
                self.assertTrue(getattr(image, "is_animated", False))
                self.assertEqual(image.n_frames, 2)
            metadata = json.loads(
                (trajectory_dir / "metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["control_mode"], "human_interactive")
            self.assertEqual(metadata["source_name"], "human")
            self.assertEqual(metadata["preview_gif"], "preview.gif")
