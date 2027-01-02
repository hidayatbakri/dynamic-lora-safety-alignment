"""Heterogeneous in-place dynamic LoRA rank expansion without pre-allocation."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
from peft.tuners.lora.layer import LoraLayer
from torch.optim import Optimizer

ExpAvgSqInitMode = Literal["mean", "zero"]

_PEFT_PREFIX = "base_model.model."
_SECOND_MOMENT_KEYS: frozenset[str] = frozenset({"exp_avg_sq", "max_exp_avg_sq"})


@dataclass(frozen=True)
class MutationMetrics:
    """Runtime telemetry returned after an in-place rank mutation pass."""

    mutated_count: int
    mutation_latency_ms: float
    peak_vram_mb: float | None
    peak_vram_reserved_mb: float | None = None


def _strip_peft_prefix(module_name: str) -> str:
    """Strip the leading PEFT wrapper prefix so pattern keys match reload lookups."""
    if module_name.startswith(_PEFT_PREFIX):
        return module_name[len(_PEFT_PREFIX) :]
    return module_name


def _resolve_target_rank(module_name: str, target_ranks: Mapping[str, int]) -> int | None:
    """Look up target rank using either the full module path or prefix-stripped path."""
    if module_name in target_ranks:
        return target_ranks[module_name]
    stripped = _strip_peft_prefix(module_name)
    if stripped in target_ranks:
        return target_ranks[stripped]
    return None


def _migrate_adamw_param_state(
    optimizer: Optimizer,
    old_param: nn.Parameter,
    new_param: nn.Parameter,
    *,
    current_r: int,
    is_lora_a: bool | None,
    exp_avg_sq_init_mode: ExpAvgSqInitMode,
) -> None:
    """Migrate AdamW state from an old LoRA parameter to its expanded replacement."""
    old_state: dict[str, Any] | None = optimizer.state.pop(old_param, None)
    if not old_state:
        return

    new_state: dict[str, Any] = {}
    for key, value in old_state.items():
        if key == "step":
            new_state[key] = value.clone() if isinstance(value, torch.Tensor) else value
            continue

        if not isinstance(value, torch.Tensor):
            new_state[key] = value
            continue

        if is_lora_a is None:
            # Non-rank-expanding parameter (e.g., optional lora_B bias).
            new_state[key] = value.clone()
            continue

        if key == "exp_avg":
            new_buf = torch.zeros_like(new_param.data)
        elif key in _SECOND_MOMENT_KEYS:
            if exp_avg_sq_init_mode == "mean":
                new_buf = torch.empty_like(new_param.data)
                new_buf.fill_(value.mean())
            else:
                new_buf = torch.zeros_like(new_param.data)
        else:
            new_buf = torch.zeros_like(new_param.data)

        if is_lora_a:
            new_buf[:current_r, :].copy_(value)
        else:
            new_buf[:, :current_r].copy_(value)
        new_state[key] = new_buf

    optimizer.state[new_param] = new_state
    del old_state


def _get_adapter_peft_config(model: nn.Module, adapter_name: str) -> Any:
    """Retrieve the PEFT LoraConfig object for an adapter if attached to the model."""
    peft_configs = getattr(model, "peft_config", None)
    if isinstance(peft_configs, dict):
        return peft_configs.get(adapter_name)
    return None


def _normalize_alpha(raw_alpha: float) -> int | float:
    """Return int when raw_alpha is mathematically integral to keep config clean."""
    rounded = round(raw_alpha)
    if math.isclose(raw_alpha, rounded, rel_tol=0.0, abs_tol=1e-9):
        return int(rounded)
    return raw_alpha


def execute_heterogeneous_in_place_mutation(
    model: nn.Module,
    target_ranks: Mapping[str, int],
    optimizer: Optimizer | None = None,
    *,
    adapter_name: str = "default",
    exp_avg_sq_init_mode: ExpAvgSqInitMode = "mean",
) -> MutationMetrics:
    """Expand LoRA layer ranks in-place without pre-allocation.

    Performs function-preserving expansion:
      - Copies old weights into ``A[:current_r, :]`` and ``B[:, :current_r]``.
      - Initializes ``A[current_r:, :]`` with ``kaiming_uniform_(a=math.sqrt(5))``.
      - Initializes ``B[:, current_r:]`` with zeros.
      - Rescales ``lora_alpha`` proportionally so effective scaling remains constant
        across repeated mutations, updating ``peft_config.rank_pattern`` and
        ``peft_config.alpha_pattern`` for exact ``save_pretrained``/reload parity.
      - Migrates AdamW state safely with ``exp_avg`` zero-padding and configurable
        ``exp_avg_sq`` initialization (``"mean"`` or ``"zero"``) without keeping stale
        parameter references.
    """
    if exp_avg_sq_init_mode not in ("mean", "zero"):
        raise ValueError(
            f"exp_avg_sq_init_mode must be 'mean' or 'zero', got {exp_avg_sq_init_mode!r}."
        )

    model_has_cuda = any(p.is_cuda for p in model.parameters())
    cuda_active = torch.cuda.is_available() and model_has_cuda
    if cuda_active:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()

    peft_config = _get_adapter_peft_config(model, adapter_name)
    use_rslora = (
        bool(getattr(peft_config, "use_rslora", False)) if peft_config is not None else False
    )
    if peft_config is not None:
        if peft_config.rank_pattern is None:
            peft_config.rank_pattern = {}
        if peft_config.alpha_pattern is None:
            peft_config.alpha_pattern = {}

    param_map: dict[int, nn.Parameter] = {}
    mutated_count = 0

    for module_name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
            continue

        target_r = _resolve_target_rank(module_name, target_ranks)
        if target_r is None:
            continue

        current_r = int(module.r[adapter_name])
        if target_r == current_r:
            continue
        if target_r < current_r:
            raise ValueError(
                f"In-place mutation only supports expansion: module {module_name!r} "
                f"has current_r={current_r} > target_r={target_r}."
            )

        old_a = module.lora_A[adapter_name]
        old_b = module.lora_B[adapter_name]
        if not isinstance(old_a, nn.Linear) or not isinstance(old_b, nn.Linear):
            raise TypeError(
                f"Expected nn.Linear LoRA factors for {module_name!r}, "
                f"got {type(old_a).__name__} and {type(old_b).__name__}."
            )
        device = old_a.weight.device
        dtype = old_a.weight.dtype
        has_bias = old_b.bias is not None
        req_grad_a = old_a.weight.requires_grad
        req_grad_b = old_b.weight.requires_grad
        req_grad_bias = old_b.bias.requires_grad if old_b.bias is not None else False

        new_a = nn.Linear(old_a.in_features, target_r, bias=False, device=device, dtype=dtype)
        new_b = nn.Linear(target_r, old_b.out_features, bias=has_bias, device=device, dtype=dtype)

        with torch.no_grad():
            new_a.weight[:current_r, :].copy_(old_a.weight)
            nn.init.kaiming_uniform_(new_a.weight[current_r:, :], a=math.sqrt(5))
            new_b.weight.zero_()
            new_b.weight[:, :current_r].copy_(old_b.weight)
            if old_b.bias is not None and new_b.bias is not None:
                new_b.bias.copy_(old_b.bias)

        new_a.weight.requires_grad_(req_grad_a)
        new_b.weight.requires_grad_(req_grad_b)
        if new_b.bias is not None:
            new_b.bias.requires_grad_(req_grad_bias)

        old_alpha = float(module.lora_alpha[adapter_name])
        if use_rslora:
            raw_alpha = old_alpha * math.sqrt(target_r / current_r)
            new_alpha = _normalize_alpha(raw_alpha)
            new_scaling = float(new_alpha) / math.sqrt(target_r)
        else:
            raw_alpha = old_alpha * (target_r / current_r)
            new_alpha = _normalize_alpha(raw_alpha)
            new_scaling = float(new_alpha) / target_r

        module.r[adapter_name] = target_r
        module.lora_alpha[adapter_name] = new_alpha
        module.scaling[adapter_name] = new_scaling

        if peft_config is not None:
            pattern_key = _strip_peft_prefix(module_name)
            peft_config.rank_pattern[pattern_key] = target_r
            peft_config.alpha_pattern[pattern_key] = new_alpha

        module.lora_A[adapter_name] = new_a
        module.lora_B[adapter_name] = new_b

        old_a_weight = old_a.weight
        old_b_weight = old_b.weight
        old_b_bias = old_b.bias
        new_a_weight = new_a.weight
        new_b_weight = new_b.weight
        new_b_bias = new_b.bias
        if (
            not isinstance(old_a_weight, nn.Parameter)
            or not isinstance(old_b_weight, nn.Parameter)
            or not isinstance(new_a_weight, nn.Parameter)
            or not isinstance(new_b_weight, nn.Parameter)
        ):
            raise TypeError(f"Expected nn.Parameter weights on LoRA layer {module_name!r}.")

        param_map[id(old_a_weight)] = new_a_weight
        param_map[id(old_b_weight)] = new_b_weight
        if isinstance(old_b_bias, nn.Parameter) and isinstance(new_b_bias, nn.Parameter):
            param_map[id(old_b_bias)] = new_b_bias

        if optimizer is not None:
            _migrate_adamw_param_state(
                optimizer,
                old_a_weight,
                new_a_weight,
                current_r=current_r,
                is_lora_a=True,
                exp_avg_sq_init_mode=exp_avg_sq_init_mode,
            )
            _migrate_adamw_param_state(
                optimizer,
                old_b_weight,
                new_b_weight,
                current_r=current_r,
                is_lora_a=False,
                exp_avg_sq_init_mode=exp_avg_sq_init_mode,
            )
            if isinstance(old_b_bias, nn.Parameter) and isinstance(new_b_bias, nn.Parameter):
                _migrate_adamw_param_state(
                    optimizer,
                    old_b_bias,
                    new_b_bias,
                    current_r=current_r,
                    is_lora_a=None,
                    exp_avg_sq_init_mode=exp_avg_sq_init_mode,
                )

        old_a_weight.grad = None
        old_b_weight.grad = None
        if isinstance(old_b_bias, nn.Parameter):
            old_b_bias.grad = None
        del old_a, old_b, old_a_weight, old_b_weight, old_b_bias
        mutated_count += 1

    if optimizer is not None and param_map:
        for group in optimizer.param_groups:
            group["params"] = [param_map.get(id(p), p) for p in group["params"]]
    param_map.clear()

    if cuda_active:
        torch.cuda.synchronize()
        peak_vram_mb: float | None = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        peak_vram_reserved_mb: float | None = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
    else:
        peak_vram_mb = None
        peak_vram_reserved_mb = None

    latency_ms = (time.perf_counter() - start_time) * 1000.0
    return MutationMetrics(
        mutated_count=mutated_count,
        mutation_latency_ms=latency_ms,
        peak_vram_mb=peak_vram_mb,
        peak_vram_reserved_mb=peak_vram_reserved_mb,
    )
