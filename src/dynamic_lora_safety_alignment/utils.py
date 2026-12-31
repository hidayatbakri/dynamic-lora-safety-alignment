"""Utility helpers for reproducibility and runtime device inspection."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU and CUDA) random number generators."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device_info() -> dict[str, object]:
    """Return runtime compute device and PyTorch/CUDA version metadata."""
    cuda_available = torch.cuda.is_available()
    return {
        "cuda_available": cuda_available,
        "device": "cuda" if cuda_available else "cpu",
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "cpu",
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    }
