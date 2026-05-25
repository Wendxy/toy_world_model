from __future__ import annotations

import unittest

import torch

from toy_world_model.models import CopyFrameBaseline, PixelDynamicsPredictor, build_world_model


class ModelShapeTests(unittest.TestCase):
    def test_mvp_world_model_rollout_shape(self) -> None:
        model = build_world_model("mvp")
        frames = torch.rand(2, 1, 3, 64, 64)
        actions = torch.nn.functional.one_hot(torch.tensor([[1, 2], [3, 4]]), num_classes=5).float()
        predictions, latents = model.rollout(frames, actions)
        self.assertEqual(tuple(predictions.shape), (2, 2, 3, 64, 64))
        self.assertEqual(tuple(latents.shape), (2, 2, 128))

    def test_research_world_model_returns_latent_distribution(self) -> None:
        model = build_world_model("research")
        frames = torch.rand(2, 3, 3, 64, 64)
        z, mu, logvar = model.encode(frames, sample=True)
        self.assertEqual(tuple(z.shape), (2, 128))
        self.assertEqual(tuple(mu.shape), (2, 128))
        self.assertEqual(tuple(logvar.shape), (2, 128))

    def test_pixel_predictor_rollout_shape(self) -> None:
        model = PixelDynamicsPredictor(frame_stack=1)
        frames = torch.rand(2, 1, 3, 64, 64)
        actions = torch.nn.functional.one_hot(torch.tensor([[1, 2], [3, 4]]), num_classes=5).float()
        predictions, _ = model.rollout(frames, actions)
        self.assertEqual(tuple(predictions.shape), (2, 2, 3, 64, 64))

    def test_copy_frame_baseline_repeats_last_observation(self) -> None:
        model = CopyFrameBaseline()
        frames = torch.rand(1, 3, 3, 64, 64)
        actions = torch.nn.functional.one_hot(torch.tensor([[0, 1, 2]]), num_classes=5).float()
        predictions, _ = model.rollout(frames, actions)
        for step in range(predictions.shape[1]):
            self.assertTrue(torch.allclose(predictions[0, step], frames[0, -1]))

    def test_tiny_world_model_can_overfit_a_single_batch(self) -> None:
        model = build_world_model("mvp")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        frames = torch.rand(4, 2, 3, 64, 64)
        actions = torch.nn.functional.one_hot(torch.tensor([[1], [2], [3], [4]]), num_classes=5).float()

        def batch_loss() -> torch.Tensor:
            predictions, _ = model.rollout(frames[:, :1], actions)
            return torch.nn.functional.l1_loss(predictions[:, 0], frames[:, 1])

        initial_loss = float(batch_loss().item())
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss()
            loss.backward()
            optimizer.step()
        final_loss = float(batch_loss().item())
        self.assertLess(final_loss, initial_loss)
