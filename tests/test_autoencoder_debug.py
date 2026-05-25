from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from toy_world_model.training.train_autoencoder import train_autoencoder


class AutoencoderDebugModeTests(unittest.TestCase):
    def test_overfit_mode_uses_tiny_subset_and_saves_epoch_reconstructions(self) -> None:
        with TemporaryDirectory(dir="/private/tmp") as tmp_dir:
            root = Path(tmp_dir)
            data_root = root / "data"
            outputs_root = root / "outputs"
            self._write_frame_split(data_root, "train", frame_count=6)
            self._write_frame_split(data_root, "val", frame_count=3)

            metrics = train_autoencoder(
                {
                    "data_root": str(data_root),
                    "output_dir": str(outputs_root),
                    "run_name": "auto_overfit",
                    "model_name": "mvp",
                    "batch_size": 4,
                    "num_epochs": 2,
                    "learning_rate": 1e-3,
                    "seed": 13,
                    "device": "cpu",
                    "overfit_num_samples": 4,
                    "overfit_use_train_for_val": True,
                    "save_reconstructions_every_epoch": True,
                }
            )

            self.assertTrue(metrics["overfit_mode"])
            self.assertEqual(metrics["train_dataset_size"], 4)
            self.assertEqual(metrics["val_dataset_size"], 4)
            self.assertTrue((outputs_root / "auto_overfit" / "artifacts" / "reconstructions_epoch_001.png").exists())
            self.assertTrue((outputs_root / "auto_overfit" / "artifacts" / "reconstructions_epoch_002.png").exists())

    def _write_frame_split(self, data_root: Path, split: str, frame_count: int) -> None:
        frames_dir = data_root / split / "scripted" / "traj_000000" / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for index in range(frame_count):
            image = np.full((64, 64, 3), fill_value=248, dtype=np.uint8)
            image[8 + index : 16 + index, 12:20] = np.array([40, 90, 240], dtype=np.uint8)
            image[36:44, 24 + index : 32 + index] = np.array([150, 190, 120], dtype=np.uint8)
            Image.fromarray(image).save(frames_dir / f"{index:03d}.png")
