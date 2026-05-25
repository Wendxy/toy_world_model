from __future__ import annotations

import unittest

import numpy as np
import torch

from toy_world_model.interactive.play import (
    LiveWorldModelPreviewer,
    _normalize_prediction_mode,
    _normalize_step_mode,
)
from toy_world_model.models import CopyFrameBaseline


class InteractivePredictionTests(unittest.TestCase):
    def test_live_previewer_pads_frame_stack_and_generates_rollout_frames(self) -> None:
        frame = np.full((64, 64, 3), fill_value=127, dtype=np.uint8)
        previewer = LiveWorldModelPreviewer(
            model=CopyFrameBaseline(),
            frame_stack=3,
            device=torch.device("cpu"),
            horizon=4,
            model_label="copy",
        )

        stacked = previewer.build_stack([frame])
        self.assertEqual(tuple(stacked.shape), (1, 3, 3, 64, 64))

        rollout = previewer.predict_rollout([frame], action_id=4)
        self.assertEqual(len(rollout), 4)
        for predicted in rollout:
            self.assertTrue(np.array_equal(predicted, frame))

    def test_counterfactual_preview_covers_all_actions(self) -> None:
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        previewer = LiveWorldModelPreviewer(
            model=CopyFrameBaseline(),
            frame_stack=1,
            device=torch.device("cpu"),
            horizon=2,
            model_label="copy",
        )

        counterfactuals = previewer.predict_counterfactuals([frame])
        self.assertEqual([name for name, _ in counterfactuals], ["no_op", "up", "down", "left", "right"])
        for _, predicted in counterfactuals:
            self.assertTrue(np.array_equal(predicted, frame))

    def test_prediction_mode_normalization_defaults_to_rollout(self) -> None:
        self.assertEqual(_normalize_prediction_mode("counterfactual"), "counterfactual")
        self.assertEqual(_normalize_prediction_mode("bad-mode"), "rollout")

    def test_step_mode_normalization_defaults_to_discrete(self) -> None:
        self.assertEqual(_normalize_step_mode("continuous"), "continuous")
        self.assertEqual(_normalize_step_mode("bad-mode"), "discrete")
