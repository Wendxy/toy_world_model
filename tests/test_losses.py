from __future__ import annotations

import unittest

import torch

from toy_world_model.training.losses import (
    DEFAULT_BACKGROUND_RGB,
    foreground_mask_from_target,
    image_reconstruction_loss,
    l1_loss,
)


class ForegroundWeightedLossTests(unittest.TestCase):
    def test_foreground_mask_detects_non_background_pixels(self) -> None:
        background = torch.tensor(DEFAULT_BACKGROUND_RGB, dtype=torch.float32).view(1, 3, 1, 1)
        target = background.repeat(1, 1, 8, 8)
        target[:, :, 2:4, 2:4] = 0.1

        mask = foreground_mask_from_target(target)

        self.assertEqual(float(mask[:, :, 0, 0].item()), 0.0)
        self.assertEqual(float(mask[:, :, 2, 2].item()), 1.0)

    def test_foreground_errors_cost_more_than_equal_background_errors(self) -> None:
        background = torch.tensor(DEFAULT_BACKGROUND_RGB, dtype=torch.float32).view(1, 3, 1, 1)
        target = background.repeat(1, 1, 8, 8)
        target[:, :, 2:4, 2:4] = 0.0

        foreground_miss = target.clone()
        foreground_miss[:, :, 2:4, 2:4] = background

        background_error = target.clone()
        background_error[:, :, 0:2, 0:2] = 0.0

        l1_foreground = l1_loss(foreground_miss, target)
        l1_background = l1_loss(background_error, target)
        weighted_foreground = image_reconstruction_loss(foreground_miss, target)
        weighted_background = image_reconstruction_loss(background_error, target)

        self.assertAlmostEqual(float(l1_foreground.item()), float(l1_background.item()), places=5)
        self.assertGreater(float(weighted_foreground.item()), float(weighted_background.item()))
