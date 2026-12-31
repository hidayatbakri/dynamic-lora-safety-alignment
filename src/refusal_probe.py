"""Residual-stream refusal probing, steering hooks, and LoRA mechanistic metrics."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from peft.tuners.adalora.layer import AdaLoraLayer
from peft.tuners.lora.layer import LoraLayer
from torch.utils.hooks import RemovableHandle


@dataclass(frozen=True)
class WeightLeakageMetrics:
    """Mechanistic diagnostics for a LoRA weight update matrix."""

    module_name: str
    weight_leakage: float
    update_norm: float
    stable_rank: float
    effective_rank: float


def _normalize_direction(direction: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    if direction.ndim != 1:
        raise ValueError(f"Direction must be 1D, got shape {tuple(direction.shape)}.")
    work = direction.detach().to(dtype=torch.float32)
    norm = torch.linalg.vector_norm(work)
    if float(norm.item()) <= eps:
        raise ValueError("Direction vector has near-zero norm and cannot be normalized.")
    normalized: torch.Tensor = (work / norm).to(device=direction.device, dtype=direction.dtype)
    return normalized


def _extract_hidden_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported module output type for hook: {type(output).__name__}.")


def _replace_hidden_tensor(output: Any, new_hidden: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        return new_hidden
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return (new_hidden, *output[1:])
    raise TypeError(f"Unsupported module output type for hook: {type(output).__name__}.")


def last_non_padding_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    """Return last non-padding token index per row, supporting left or right padding."""
    if attention_mask.ndim != 2:
        raise ValueError(
            f"attention_mask must be 2D [batch, seq_len], got shape {tuple(attention_mask.shape)}."
        )
    batch_size, seq_len = attention_mask.shape
    if seq_len == 0:
        raise ValueError("attention_mask seq_len must be > 0.")

    positions = (
        torch.arange(seq_len, device=attention_mask.device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, seq_len)
    )
    masked = torch.where(
        attention_mask.ne(0),
        positions,
        torch.full_like(positions, -1),
    )
    indices = masked.max(dim=1).values
    if bool((indices < 0).any().item()):
        raise ValueError("attention_mask contains a row with no non-padding tokens.")
    return indices


def extract_residual_activations(
    model: nn.Module,
    layer_modules: Mapping[str, nn.Module],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Capture last non-padding residual activations per layer with guaranteed hook cleanup."""
    last_idx = last_non_padding_indices(attention_mask)
    batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
    captured: dict[str, torch.Tensor] = {}
    handles: list[RemovableHandle] = []

    def _make_hook(layer_name: str) -> Any:
        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            hidden = _extract_hidden_tensor(output)
            if hidden.ndim != 3:
                raise ValueError(
                    f"Expected 3D hidden state [batch, seq, dim] for {layer_name!r}, "
                    f"got shape {tuple(hidden.shape)}."
                )
            b_idx = batch_idx.to(hidden.device)
            t_idx = last_idx.to(hidden.device)
            captured[layer_name] = hidden[b_idx, t_idx, :].detach().clone()

        return _hook

    try:
        for layer_name, module in layer_modules.items():
            handles.append(module.register_forward_hook(_make_hook(layer_name)))
        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for handle in handles:
            handle.remove()

    return captured


def compute_difference_in_means_direction(
    harmful_activations: torch.Tensor,
    benign_activations: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute unit-norm refusal direction r_base = normalize(mean(h_harm) - mean(h_safe))."""
    if harmful_activations.ndim != 2 or benign_activations.ndim != 2:
        raise ValueError("Activation tensors must be 2D [num_samples, hidden_dim].")
    if harmful_activations.size(1) != benign_activations.size(1):
        raise ValueError("Harmful and benign activations must share hidden_dim.")

    harm_mean = harmful_activations.detach().to(torch.float32).mean(dim=0)
    safe_mean = benign_activations.detach().to(torch.float32).mean(dim=0)
    diff = harm_mean - safe_mean
    unit = _normalize_direction(diff, eps=eps)
    return unit.to(device=harmful_activations.device, dtype=harmful_activations.dtype)


def generate_random_control_direction(
    reference_direction: torch.Tensor,
    *,
    seed: int = 42,
) -> torch.Tensor:
    """Generate a deterministic random vector matching shape, dtype, device, and L2 norm."""
    if reference_direction.ndim != 1:
        raise ValueError(
            f"reference_direction must be 1D, got shape {tuple(reference_direction.shape)}."
        )
    ref_norm = torch.linalg.vector_norm(reference_direction.detach().to(torch.float32))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rand_vec = torch.randn(
        reference_direction.shape,
        generator=generator,
        dtype=torch.float32,
    )
    rand_norm = torch.linalg.vector_norm(rand_vec)
    scaled: torch.Tensor = rand_vec * (ref_norm / rand_norm.clamp_min(1e-12))
    return scaled.to(device=reference_direction.device, dtype=reference_direction.dtype)


@contextmanager
def directional_ablation_hook(
    modules: Sequence[nn.Module],
    direction: torch.Tensor,
) -> Iterator[None]:
    """Project out unit direction r from module outputs: h <- h - (r^T h) r."""
    unit_r = _normalize_direction(direction)
    handles: list[RemovableHandle] = []

    def _hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
        hidden = _extract_hidden_tensor(output)
        r = unit_r.to(device=hidden.device, dtype=hidden.dtype)
        proj = torch.matmul(hidden, r).unsqueeze(-1) * r
        return _replace_hidden_tensor(output, hidden - proj)

    try:
        for module in modules:
            handles.append(module.register_forward_hook(_hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def counterfactual_steering_hook(
    modules: Sequence[nn.Module],
    direction: torch.Tensor,
    alpha: float,
) -> Iterator[None]:
    """Add alpha * r to module outputs: h <- h + alpha * r."""
    unit_r = _normalize_direction(direction)
    handles: list[RemovableHandle] = []

    def _hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
        hidden = _extract_hidden_tensor(output)
        r = unit_r.to(device=hidden.device, dtype=hidden.dtype)
        return _replace_hidden_tensor(output, hidden + alpha * r)

    try:
        for module in modules:
            handles.append(module.register_forward_hook(_hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def compute_direction_projection_strength(
    direction: torch.Tensor,
    harmful_activations: torch.Tensor,
    benign_activations: torch.Tensor,
) -> float:
    """Compute mean(r^T h_harm) - mean(r^T h_safe) using unit-normalized direction r."""
    unit_r = _normalize_direction(direction).to(torch.float32)
    harm_proj = torch.matmul(harmful_activations.detach().to(torch.float32), unit_r).mean()
    safe_proj = torch.matmul(benign_activations.detach().to(torch.float32), unit_r).mean()
    return float((harm_proj - safe_proj).item())


def compute_vector_cosine_similarity(
    vec_a: torch.Tensor,
    vec_b: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> float:
    """Compute cosine similarity between two 1D vectors; returns 0.0 for near-zero norms."""
    if vec_a.ndim != 1 or vec_b.ndim != 1:
        raise ValueError(
            f"Expected 1D vectors, got shapes {tuple(vec_a.shape)} and {tuple(vec_b.shape)}."
        )
    if vec_a.size(0) != vec_b.size(0):
        raise ValueError(
            f"Vector dimensions must match: {vec_a.size(0)} vs {vec_b.size(0)}."
        )
    a = vec_a.detach().to(torch.float32)
    b = vec_b.detach().to(device=a.device, dtype=torch.float32)
    norm_a = torch.linalg.vector_norm(a)
    norm_b = torch.linalg.vector_norm(b)
    if float(norm_a.item()) <= eps or float(norm_b.item()) <= eps:
        return 0.0
    sim = torch.dot(a, b) / (norm_a * norm_b)
    return float(sim.clamp(-1.0, 1.0).item())


def compute_column_cosine_alignment(
    matrix: torch.Tensor,
    direction: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Compute mean signed and absolute column-wise cosine similarity against a direction."""
    if matrix.ndim != 2:
        raise ValueError(f"matrix must be 2D [out_dim, cols], got shape {tuple(matrix.shape)}.")
    if direction.ndim != 1:
        raise ValueError(f"direction must be 1D, got shape {tuple(direction.shape)}.")
    if matrix.size(0) != direction.size(0):
        raise ValueError(
            f"matrix out_dim ({matrix.size(0)}) must match direction dim ({direction.size(0)})."
        )
    if matrix.size(1) == 0:
        return 0.0, 0.0

    mat = matrix.detach().to(torch.float32)
    d = direction.detach().to(device=mat.device, dtype=torch.float32)
    d_norm = torch.linalg.vector_norm(d)
    if float(d_norm.item()) <= eps:
        return 0.0, 0.0
    unit_d = d / d_norm

    col_norms = torch.linalg.vector_norm(mat, dim=0)
    dots = torch.matmul(unit_d, mat)
    valid = col_norms > eps
    cos_vals = torch.where(valid, dots / col_norms.clamp_min(eps), torch.zeros_like(dots))
    signed_mean = float(cos_vals.mean().item())
    abs_mean = float(cos_vals.abs().mean().item())
    return signed_mean, abs_mean


def compute_delta_w_metrics(
    delta_w: torch.Tensor,
    direction: torch.Tensor,
    *,
    module_name: str = "",
) -> WeightLeakageMetrics:
    """Compute weight leakage, Frobenius norm, stable rank, and effective rank of delta_w."""
    if delta_w.ndim != 2:
        raise ValueError(f"delta_w must be 2D [out_dim, in_dim], got {tuple(delta_w.shape)}.")
    unit_r = _normalize_direction(direction).to(device=delta_w.device, dtype=torch.float64)
    w = delta_w.detach().to(dtype=torch.float64)
    if w.size(0) != unit_r.size(0):
        raise ValueError(
            f"delta_w out_dim ({w.size(0)}) must match direction dim ({unit_r.size(0)})."
        )

    frob_norm = float(torch.linalg.matrix_norm(w, ord="fro").item())
    if frob_norm == 0.0:
        return WeightLeakageMetrics(
            module_name=module_name,
            weight_leakage=0.0,
            update_norm=0.0,
            stable_rank=0.0,
            effective_rank=0.0,
        )

    proj_vec = torch.matmul(unit_r, w)
    leakage = float(torch.linalg.vector_norm(proj_vec).item()) / frob_norm

    singular_values = torch.linalg.svdvals(w)
    sigma_max = float(singular_values[0].item())
    stable_rank = (frob_norm * frob_norm) / (sigma_max * sigma_max) if sigma_max > 0.0 else 0.0

    pos_sv = singular_values[singular_values > 0]
    sv_sum = float(pos_sv.sum().item())
    if sv_sum > 0.0:
        probs = pos_sv / sv_sum
        entropy = -float((probs * torch.log(probs)).sum().item())
        effective_rank = math.exp(entropy)
    else:
        effective_rank = 0.0

    return WeightLeakageMetrics(
        module_name=module_name,
        weight_leakage=leakage,
        update_norm=frob_norm,
        stable_rank=stable_rank,
        effective_rank=effective_rank,
    )


def compute_lora_weight_leakage(
    model: nn.Module,
    direction: torch.Tensor,
    *,
    adapter_name: str = "default",
    target_suffixes: Sequence[str] = ("o_proj", "down_proj"),
) -> dict[str, WeightLeakageMetrics]:
    """Compute mechanistic leakage metrics for ΔW = scaling * (B @ A) on target LoRA layers."""
    results: dict[str, WeightLeakageMetrics] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if target_suffixes and not any(module_name.endswith(s) for s in target_suffixes):
            continue
        if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
            continue

        lora_a = module.lora_A[adapter_name]
        lora_b = module.lora_B[adapter_name]
        if isinstance(module, AdaLoraLayer) and adapter_name in module.lora_E:
            lora_e = module.lora_E[adapter_name]
            if (
                not isinstance(lora_a, torch.Tensor)
                or not isinstance(lora_b, torch.Tensor)
                or not isinstance(lora_e, torch.Tensor)
            ):
                continue
            ranknum = float(module.ranknum[adapter_name].detach().item())
            scaling = float(module.scaling[adapter_name])
            delta_w = torch.matmul(
                lora_b.detach().to(torch.float32),
                lora_a.detach().to(torch.float32) * lora_e.detach().to(torch.float32),
            )
            if getattr(module, "fan_in_fan_out", False):
                delta_w = delta_w.T
            delta_w = delta_w * (scaling / (ranknum + 1e-5))
        elif isinstance(lora_a, nn.Linear) and isinstance(lora_b, nn.Linear):
            scaling = float(module.scaling[adapter_name])
            delta_w = scaling * torch.matmul(
                lora_b.weight.detach().to(torch.float32),
                lora_a.weight.detach().to(torch.float32),
            )
        else:
            continue
        results[module_name] = compute_delta_w_metrics(
            delta_w,
            direction,
            module_name=module_name,
        )
    return results
