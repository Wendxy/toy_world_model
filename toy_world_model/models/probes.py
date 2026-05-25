from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np


def save_probe_bundle(path: str | Path, bundle: dict[str, Any]) -> None:
    with Path(path).open("wb") as handle:
        pickle.dump(bundle, handle)


def load_probe_bundle(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


class ConstantBinaryPredictor:
    def __init__(self, constant: int) -> None:
        self.constant = int(constant)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full((features.shape[0],), self.constant, dtype=np.int64)


class MultiBinaryProbe:
    def __init__(self, estimators: list[Any]) -> None:
        self.estimators = estimators

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.stack([estimator.predict(features) for estimator in self.estimators], axis=1)
