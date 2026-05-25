from __future__ import annotations

import unittest

import torch

from toy_world_model.evaluation.metrics import mae, mse, ssim


class MetricsDeviceTests(unittest.TestCase):
    def test_masked_image_metrics_accept_cpu_mask_for_non_cpu_predictions(self) -> None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        prediction = torch.ones(2, 3, 8, 8, device=device)
        target = torch.zeros(2, 3, 8, 8, device=device)
        mask = torch.ones(2, 8, 8)

        self.assertGreaterEqual(mse(prediction, target, mask), 0.0)
        self.assertGreaterEqual(mae(prediction, target, mask), 0.0)
        self.assertLessEqual(ssim(prediction, target, mask), 1.0)
