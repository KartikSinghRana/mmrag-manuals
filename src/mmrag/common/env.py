"""Process environment setup. Call `setup()` first in every entry point.

Keeps every large cache and temp file on D: (C: has little free space, see
docs/DECISIONS.md D-002) and fixes random seeds.
"""

from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path

# Defaults only: a value already set in the environment wins.
CACHE_DEFAULTS: dict[str, str] = {
    "HF_HOME": r"D:\hf_cache",
    "UV_CACHE_DIR": r"D:\uv_cache",
    "UV_PYTHON_INSTALL_DIR": r"D:\uv_python",
    "PIP_CACHE_DIR": r"D:\pip_cache",
    "TORCH_HOME": r"D:\torch_cache",
    "TRITON_CACHE_DIR": r"D:\triton_cache",
    "OLLAMA_MODELS": r"D:\ollama_models",
    "CUDA_CACHE_PATH": r"D:\cuda_cache",  # CUDA JIT cache (default is %APPDATA%\NVIDIA\ComputeCache)
}
TEMP_DIR = r"D:\tmp"

_DONE = False


def repo_root() -> Path:
    """Return the repository root (the folder that holds pyproject.toml)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("pyproject.toml not found above " + str(here))


def setup(seed: int = 1234, set_temp: bool = True) -> None:
    """Apply cache/temp defaults and seeds. Safe to call more than once."""
    global _DONE
    import sys

    # The Windows console defaults to cp1252; manuals contain characters it can't print.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (getattr(stream, "encoding", "") or "").lower() != "utf-8":
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for key, value in CACHE_DEFAULTS.items():
        os.environ.setdefault(key, value)
    # transformers >= 5 fetches optimised "Hub kernels" (liger etc.) by default; they
    # need triton, which has no Windows build here, and they run downloaded code.
    # Plain PyTorch SDPA is used instead (docs/DECISIONS.md D-009).
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    # Silence noisy, harmless warnings on Windows.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if set_temp:
        Path(TEMP_DIR).mkdir(parents=True, exist_ok=True)
        os.environ["TEMP"] = TEMP_DIR
        os.environ["TMP"] = TEMP_DIR
        tempfile.tempdir = TEMP_DIR
    for key in ("HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    if not _DONE:
        seed_everything(seed)
        _DONE = True


def seed_everything(seed: int, include_torch: bool | None = None) -> None:
    """Fix Python, NumPy and torch seeds.

    torch is seeded only if it is already imported (or include_torch=True), so
    light CLI commands don't pay for importing it. Model loaders call this again
    with include_torch=True.
    """
    import sys

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    if include_torch is None:
        include_torch = "torch" in sys.modules
    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
