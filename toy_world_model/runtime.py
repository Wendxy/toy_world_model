from __future__ import annotations

import os
import tempfile
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def prepare_runtime_environment() -> dict[str, str]:
    root = _project_root()
    runtime_root = root / ".runtime"
    tmp_dir = runtime_root / "tmp"
    cache_dir = runtime_root / "cache"
    torchinductor_dir = runtime_root / "torchinductor"
    torch_home_dir = runtime_root / "torch"
    for directory in (runtime_root, tmp_dir, cache_dir, torchinductor_dir, torch_home_dir):
        directory.mkdir(parents=True, exist_ok=True)

    assignments = {
        "TMPDIR": str(tmp_dir),
        "TMP": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "XDG_CACHE_HOME": str(cache_dir),
        "TORCHINDUCTOR_CACHE_DIR": str(torchinductor_dir),
        "TORCH_HOME": str(torch_home_dir),
        "TORCH_COMPILE_DISABLE": "1",
    }
    for key, value in assignments.items():
        os.environ[key] = value
    tempfile.tempdir = os.environ["TMPDIR"]
    return assignments
