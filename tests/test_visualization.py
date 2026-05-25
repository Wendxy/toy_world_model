from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from toy_world_model.evaluation.visualization import (
    save_counterfactual_gif,
    save_prediction_rollout_gif,
    save_rollout_side_by_side_gif,
)


class VisualizationGifTests(unittest.TestCase):
    def test_gif_exports_are_animated_with_expected_frame_counts(self) -> None:
        with TemporaryDirectory(dir="/private/tmp") as tmp_dir:
            output_dir = Path(tmp_dir)
            ground_truth = [np.full((16, 16, 3), fill_value=index * 20, dtype=np.uint8) for index in range(3)]
            prediction = [np.full((16, 16, 3), fill_value=index * 30, dtype=np.uint8) for index in range(3)]
            initial = np.zeros((16, 16, 3), dtype=np.uint8)
            counterfactuals = [
                ("no_op", np.full((16, 16, 3), fill_value=32, dtype=np.uint8)),
                ("up", np.full((16, 16, 3), fill_value=64, dtype=np.uint8)),
                ("down", np.full((16, 16, 3), fill_value=96, dtype=np.uint8)),
                ("left", np.full((16, 16, 3), fill_value=128, dtype=np.uint8)),
                ("right", np.full((16, 16, 3), fill_value=160, dtype=np.uint8)),
            ]

            side_by_side_path = output_dir / "rollout_side_by_side.gif"
            prediction_only_path = output_dir / "rollout_prediction_only.gif"
            counterfactual_path = output_dir / "counterfactuals.gif"

            save_rollout_side_by_side_gif(ground_truth, prediction, side_by_side_path, duration_ms=120)
            save_prediction_rollout_gif(prediction, prediction_only_path, duration_ms=120)
            save_counterfactual_gif(initial, counterfactuals, counterfactual_path, duration_ms=180)

            self._assert_gif_frame_count(side_by_side_path, 3)
            self._assert_gif_frame_count(prediction_only_path, 3)
            self._assert_gif_frame_count(counterfactual_path, 5)

    def _assert_gif_frame_count(self, path: Path, expected_frames: int) -> None:
        self.assertTrue(path.exists())
        with Image.open(path) as image:
            self.assertTrue(getattr(image, "is_animated", False))
            self.assertEqual(image.n_frames, expected_frames)
