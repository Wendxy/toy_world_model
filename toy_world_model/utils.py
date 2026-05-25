from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
import yaml
from PIL import Image


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    array = image.astype(np.float32) / 255.0
    return torch.tensor(array.tolist(), dtype=torch.float32).permute(2, 0, 1)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    if tensor.ndim == 4:
        raise ValueError("tensor_to_image expects a single image tensor.")
    array = np.asarray(
        tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).to(torch.float32).tolist(),
        dtype=np.float32,
    )
    return (array * 255.0).round().astype(np.uint8)


def tensor_to_numpy(tensor: torch.Tensor, dtype: np.dtype = np.float32) -> np.ndarray:
    return np.asarray(tensor.detach().cpu().tolist(), dtype=dtype)


def save_image(path: str | Path, image: np.ndarray) -> None:
    Image.fromarray(image).save(path)


def one_hot(index: int | np.ndarray | torch.Tensor, num_classes: int) -> np.ndarray | torch.Tensor:
    if isinstance(index, torch.Tensor):
        return torch.nn.functional.one_hot(index.long(), num_classes=num_classes).float()
    indices = np.asarray(index, dtype=np.int64)
    if indices.ndim == 0:
        vector = np.zeros(num_classes, dtype=np.float32)
        vector[int(indices)] = 1.0
        return vector
    output = np.zeros((*indices.shape, num_classes), dtype=np.float32)
    np.put_along_axis(output, indices[..., None], 1.0, axis=-1)
    return output


def write_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    torch.save(payload, path, _use_new_zipfile_serialization=False)


def read_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location)


def cosine_sine(angle_radians: float) -> tuple[float, float]:
    return math.sin(angle_radians), math.cos(angle_radians)
