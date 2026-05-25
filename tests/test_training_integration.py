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

import torch

from toy_world_model.data.generate_dataset import generate_dataset
from toy_world_model.envs import ToyBlockWorldConfig
from toy_world_model.evaluation.eval_world_model import evaluate_world_model
from toy_world_model.training.train_autoencoder import train_autoencoder
from toy_world_model.training.train_probe import train_probe
from toy_world_model.training.train_world_model import train_world_model


@unittest.skipUnless(HAS_PYMUNK, "pymunk is required for integration tests")
class TrainingIntegrationTests(unittest.TestCase):
    def test_autoencoder_overfit_mode_saves_epoch_reconstructions(self) -> None:
        with TemporaryDirectory(dir="/private/tmp") as tmp_dir:
            root = Path(tmp_dir)
            data_root = root / "data"
            outputs_root = root / "outputs"
            generate_dataset(
                data_root,
                num_trajectories=3,
                split_counts={"train": 2, "val": 1},
                seed=19,
                env_config=ToyBlockWorldConfig(max_steps=2),
                source_name="scripted",
            )
            auto_metrics = train_autoencoder(
                {
                    "data_root": str(data_root),
                    "output_dir": str(outputs_root),
                    "run_name": "auto_overfit",
                    "model_name": "mvp",
                    "batch_size": 4,
                    "num_epochs": 2,
                    "learning_rate": 1e-3,
                    "seed": 19,
                    "device": "cpu",
                    "overfit_num_samples": 4,
                    "overfit_use_train_for_val": True,
                    "save_reconstructions_every_epoch": True,
                }
            )
            self.assertTrue(auto_metrics["overfit_mode"])
            self.assertEqual(auto_metrics["train_dataset_size"], 4)
            self.assertEqual(auto_metrics["val_dataset_size"], 4)
            self.assertTrue((outputs_root / "auto_overfit" / "artifacts" / "reconstructions_epoch_001.png").exists())
            self.assertTrue((outputs_root / "auto_overfit" / "artifacts" / "reconstructions_epoch_002.png").exists())

    def test_small_pipeline_run_produces_artifacts(self) -> None:
        with TemporaryDirectory(dir="/private/tmp") as tmp_dir:
            root = Path(tmp_dir)
            data_root = root / "data"
            outputs_root = root / "outputs"
            generate_dataset(
                data_root,
                num_trajectories=10,
                split_counts={"train": 8, "val": 1, "test": 1},
                seed=31,
                env_config=ToyBlockWorldConfig(max_steps=4),
                source_name="scripted",
            )
            generate_dataset(
                data_root,
                num_trajectories=2,
                split_counts={"train": 2},
                seed=41,
                env_config=ToyBlockWorldConfig(max_steps=4),
                source_name="human",
            )
            auto_metrics = train_autoencoder(
                {
                    "data_root": str(data_root),
                    "output_dir": str(outputs_root),
                    "run_name": "auto",
                    "model_name": "mvp",
                    "batch_size": 4,
                    "num_epochs": 1,
                    "learning_rate": 1e-3,
                    "seed": 31,
                    "device": "cpu",
                }
            )
            self.assertIn("best_val_loss", auto_metrics)

            world_metrics = train_world_model(
                {
                    "data_root": str(data_root),
                    "output_dir": str(outputs_root),
                    "run_name": "world",
                    "model_name": "mvp",
                    "batch_size": 4,
                    "seed": 31,
                    "device": "cpu",
                    "autoencoder_checkpoint": str(outputs_root / "auto" / "checkpoints" / "autoencoder_best.pt"),
                    "stages": [
                        {
                            "name": "dynamics",
                            "epochs": 1,
                            "sequence_length": 1,
                            "freeze_autoencoder": True,
                            "learning_rate": 1e-3,
                            "lambda_recon": 0.0,
                            "lambda_pred": 1.0,
                            "lambda_latent": 1.0,
                            "lambda_rollout": 0.0,
                        }
                    ],
                }
            )
            self.assertIn("dynamics_train_loss", world_metrics)

            probe_metrics = train_probe(
                {
                    "data_root": str(data_root),
                    "output_dir": str(outputs_root),
                    "run_name": "probe",
                    "checkpoint_path": str(outputs_root / "world" / "checkpoints" / "world_model_final.pt"),
                    "seed": 31,
                    "device": "cpu",
                }
            )
            self.assertIn("position_mae", probe_metrics)

            eval_metrics = evaluate_world_model(
                {
                    "data_root": str(data_root),
                    "output_dir": str(outputs_root / "eval"),
                    "checkpoint_path": str(outputs_root / "world" / "checkpoints" / "world_model_final.pt"),
                    "probe_path": str(outputs_root / "probe" / "probes.pkl"),
                    "split": "test",
                    "batch_size": 1,
                    "device": "cpu",
                    "horizons": [1, 3],
                    "image_size": 64,
                }
            )
            self.assertIn("mse@1", eval_metrics)
            self.assertTrue((outputs_root / "eval" / "metrics.json").exists())
            self.assertTrue((outputs_root / "eval" / "one_step_predictions.png").exists())
            self.assertTrue((outputs_root / "eval" / "rollout_grid.png").exists())
            self.assertTrue((outputs_root / "eval" / "rollout_side_by_side.gif").exists())
            self.assertTrue((outputs_root / "eval" / "rollout_prediction_only.gif").exists())
            self.assertTrue((outputs_root / "eval" / "counterfactuals.gif").exists())
