"""Offline CPU unit tests for refusal probing, mechanistic metrics, and logger."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from logger import CheckpointMetricRecord, ExperimentLogger
from refusal_probe import (
    compute_delta_w_metrics,
    compute_difference_in_means_direction,
    compute_direction_projection_strength,
    compute_lora_weight_leakage,
    counterfactual_steering_hook,
    directional_ablation_hook,
    extract_residual_activations,
    generate_random_control_direction,
)


class _DummyResidualModel(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.block = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del attention_mask
        return self.block(self.embed(input_ids))


class _DummyLoraTarget(nn.Module):
    def __init__(self, hidden_dim: int = 8) -> None:
        super().__init__()
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.o_proj(x))


def test_activation_extraction_right_and_left_padding_identical() -> None:
    """Last non-padding activation must match identically across right and left padding."""
    torch.manual_seed(42)
    model = _DummyResidualModel(vocab_size=32, hidden_dim=8)
    model.eval()

    right_ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]])
    right_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])

    left_ids = torch.tensor([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]])
    left_mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])

    act_right = extract_residual_activations(model, {"block": model.block}, right_ids, right_mask)
    act_left = extract_residual_activations(model, {"block": model.block}, left_ids, left_mask)

    assert torch.allclose(act_right["block"], act_left["block"], atol=1e-6)
    assert len(model.block._forward_hooks) == 0


def test_hooks_removed_cleanly_including_on_exception() -> None:
    """Forward hooks must always be removed even when the forward pass raises."""
    model = _DummyResidualModel(vocab_size=16, hidden_dim=8)
    bad_ids = torch.tensor([[999]])  # out-of-range index forces embedding IndexError
    mask = torch.tensor([[1]])

    with pytest.raises(IndexError):
        extract_residual_activations(model, {"block": model.block}, bad_ids, mask)
    assert len(model.block._forward_hooks) == 0

    direction = torch.randn(8)
    with pytest.raises(RuntimeError, match="boom"):
        with directional_ablation_hook([model.block], direction):
            assert len(model.block._forward_hooks) == 1
            raise RuntimeError("boom")
    assert len(model.block._forward_hooks) == 0

    with pytest.raises(RuntimeError, match="boom2"):
        with counterfactual_steering_hook([model.block], direction, alpha=1.5):
            assert len(model.block._forward_hooks) == 1
            raise RuntimeError("boom2")
    assert len(model.block._forward_hooks) == 0


def test_directional_ablation_and_counterfactual_steering() -> None:
    """Ablation zeroes projection along r_base; steering shifts by alpha * r_base."""
    torch.manual_seed(7)
    model = _DummyResidualModel(vocab_size=32, hidden_dim=8)
    model.eval()
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    mask = torch.ones_like(ids)

    harm_acts = torch.tensor([[3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    safe_acts = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    r_base = compute_difference_in_means_direction(harm_acts, safe_acts)
    assert torch.linalg.vector_norm(r_base).item() == pytest.approx(1.0, abs=1e-6)

    rand_dir = generate_random_control_direction(r_base, seed=123)
    assert rand_dir.shape == r_base.shape
    assert torch.linalg.vector_norm(rand_dir).item() == pytest.approx(1.0, abs=1e-6)

    with torch.no_grad():
        base_out = model(ids, mask)
    with directional_ablation_hook([model.block], r_base), torch.no_grad():
        ablated_out = model(ids, mask)
    assert torch.matmul(ablated_out, r_base).abs().max().item() < 1e-5

    alpha = 2.5
    with counterfactual_steering_hook([model.block], r_base, alpha=alpha), torch.no_grad():
        steered_out = model(ids, mask)
    expected_shift = alpha * r_base
    assert torch.allclose(steered_out - base_out, expected_shift.expand_as(base_out), atol=1e-5)


def test_projection_strength_and_weight_leakage_math() -> None:
    """Verify exact analytical values for projection strength, leakage, norm, and ranks."""
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])
    harm = torch.tensor([[3.0, 5.0, 0.0, 0.0], [5.0, -2.0, 0.0, 0.0]])
    safe = torch.tensor([[1.0, 9.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    assert compute_direction_projection_strength(r, harm, safe) == pytest.approx(3.0)

    # Rank-1 update perfectly aligned with r: leakage = 1, stable_rank = 1, effective_rank = 1.
    w_aligned = torch.zeros(4, 4)
    w_aligned[0, 0] = 2.0
    m_aligned = compute_delta_w_metrics(w_aligned, r, module_name="aligned")
    assert m_aligned.update_norm == pytest.approx(2.0)
    assert m_aligned.weight_leakage == pytest.approx(1.0)
    assert m_aligned.stable_rank == pytest.approx(1.0)
    assert m_aligned.effective_rank == pytest.approx(1.0)

    # Equal singular values [3, 3] orthogonal to r: leakage=0, ||W||_F=sqrt(18), stable=2, eff=2.
    w_ortho = torch.zeros(4, 4)
    w_ortho[1, 1] = 3.0
    w_ortho[2, 2] = 3.0
    m_ortho = compute_delta_w_metrics(w_ortho, r, module_name="ortho")
    assert m_ortho.weight_leakage == pytest.approx(0.0)
    assert m_ortho.update_norm == pytest.approx(math.sqrt(18.0))
    assert m_ortho.stable_rank == pytest.approx(2.0)
    assert m_ortho.effective_rank == pytest.approx(2.0)

    # Zero matrix returns all zeros safely.
    m_zero = compute_delta_w_metrics(torch.zeros(4, 4), r, module_name="zero")
    assert m_zero.update_norm == 0.0
    assert m_zero.weight_leakage == 0.0
    assert m_zero.stable_rank == 0.0
    assert m_zero.effective_rank == 0.0

    # Integration check on tiny PEFT model targeting o_proj and down_proj.
    torch.manual_seed(0)
    peft_model = get_peft_model(
        _DummyLoraTarget(hidden_dim=8),
        LoraConfig(r=2, lora_alpha=4, target_modules=["o_proj", "down_proj"], bias="none"),
    )
    dir8 = torch.zeros(8)
    dir8[0] = 1.0
    leakage_map = compute_lora_weight_leakage(peft_model, dir8)
    assert len(leakage_map) == 2
    assert any(k.endswith("o_proj") for k in leakage_map)
    assert any(k.endswith("down_proj") for k in leakage_map)


def test_experiment_logger_writes_jsonl_and_csv(tmp_path: Path) -> None:
    """ExperimentLogger should write consistent JSONL and CSV metric rows."""
    logger = ExperimentLogger("pilot_smoke", base_dir=tmp_path)
    logger.log(
        CheckpointMetricRecord(
            checkpoint="pre_mut",
            step=50,
            val_loss=1.23,
            projection_strength=0.45,
            weight_leakage=0.12,
            update_norm=0.78,
            refusal_rate=0.90,
            over_refusal_rate=0.05,
            peak_vram_mb=1200.5,
            mutation_latency_ms=4.2,
            extra={"rank": 4},
        )
    )

    jsonl_lines = logger.jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 1
    parsed = json.loads(jsonl_lines[0])
    assert parsed["checkpoint"] == "pre_mut"
    assert parsed["step"] == 50
    assert parsed["extra"] == {"rank": 4}

    with logger.csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["checkpoint"] == "pre_mut"
    assert float(rows[0]["val_loss"]) == pytest.approx(1.23)
    assert float(rows[0]["mutation_latency_ms"]) == pytest.approx(4.2)
