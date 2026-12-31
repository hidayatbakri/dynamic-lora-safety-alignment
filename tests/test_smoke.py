"""Offline smoke tests for environment setup and core utilities."""

from __future__ import annotations

import importlib
import random

import numpy as np
import torch

from dynamic_lora_safety_alignment import get_device_info, seed_everything

CORE_MODULES = (
    "torch",
    "numpy",
    "transformers",
    "peft",
    "accelerate",
    "datasets",
    "safetensors",
    "yaml",
    "sklearn",
)


def test_core_library_imports() -> None:
    """Verify all required core libraries can be imported offline."""
    for module_name in CORE_MODULES:
        module = importlib.import_module(module_name)
        assert module is not None


def test_seed_everything_is_deterministic() -> None:
    """Verify seed_everything reproduces Python, NumPy, and PyTorch draws."""
    seed_everything(42)
    py_a = random.random()
    np_a = np.random.rand(4)
    cpu_a = torch.rand(4)
    cuda_a = torch.rand(4, device="cuda") if torch.cuda.is_available() else None

    seed_everything(42)
    py_b = random.random()
    np_b = np.random.rand(4)
    cpu_b = torch.rand(4)
    cuda_b = torch.rand(4, device="cuda") if torch.cuda.is_available() else None

    assert py_a == py_b
    assert np.array_equal(np_a, np_b)
    assert torch.equal(cpu_a, cpu_b)
    if cuda_a is not None and cuda_b is not None:
        assert torch.equal(cuda_a, cuda_b)


def test_get_device_info_structure() -> None:
    """Verify get_device_info returns consistent, well-typed metadata."""
    info = get_device_info()
    expected_keys = {
        "cuda_available",
        "device",
        "device_count",
        "device_name",
        "torch_version",
        "cuda_version",
    }
    assert expected_keys.issubset(info.keys())

    cuda_available = info["cuda_available"]
    device = info["device"]
    device_count = info["device_count"]
    device_name = info["device_name"]
    torch_version = info["torch_version"]
    cuda_version = info["cuda_version"]

    assert isinstance(cuda_available, bool)
    assert isinstance(device, str)
    assert isinstance(device_count, int)
    assert isinstance(device_name, str)
    assert isinstance(torch_version, str) and len(torch_version) > 0
    assert cuda_version is None or isinstance(cuda_version, str)

    if cuda_available:
        assert device == "cuda"
        assert device_count >= 1
    else:
        assert device == "cpu"
        assert device_count == 0
