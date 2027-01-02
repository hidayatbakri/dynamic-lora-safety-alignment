"""CPU unit tests for pilot config validation and heterogeneous in-place LoRA mutation."""

from __future__ import annotations

import copy
import gc
import weakref
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import LoraLayer

from config import load_pilot_config
from dynamic_lora import (
    ExpAvgSqInitMode,
    MutationMetrics,
    execute_heterogeneous_in_place_mutation,
)


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.down_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.o_proj(x)))


class _TinyModel(nn.Module):
    def __init__(self, dim: int = 32, num_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock(dim) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for block in self.blocks:
            out = block(out)
        return out


def _build_peft_model(
    seed: int = 42, r: int = 4, lora_alpha: int = 8
) -> tuple[nn.Module, PeftModel]:
    torch.manual_seed(seed)
    base = _TinyModel(dim=32, num_blocks=2)
    base_state = copy.deepcopy(base.state_dict())
    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=["o_proj", "down_proj"],
        bias="none",
    )
    peft_model = get_peft_model(base, config)
    fresh_base = _TinyModel(dim=32, num_blocks=2)
    fresh_base.load_state_dict(base_state)
    return fresh_base, peft_model


def _lora_module_names(model: nn.Module) -> list[str]:
    return [name for name, module in model.named_modules() if isinstance(module, LoraLayer)]


def _train_steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    target: torch.Tensor,
    steps: int,
) -> None:
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        optimizer.step()


def test_forward_continuity_repeated_mutation() -> None:
    """Forward output must be preserved across 4 -> 8 and 8 -> 16 in-place mutations."""
    _, model = _build_peft_model(seed=7, r=4, lora_alpha=8)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
    )
    x = torch.randn(4, 32)
    target = torch.randn(4, 32)

    _train_steps(model, optimizer, x, target, steps=3)
    model.eval()
    with torch.no_grad():
        out_before_1 = model(x)

    names = _lora_module_names(model)
    assert len(names) == 4
    metrics_1 = execute_heterogeneous_in_place_mutation(
        model,
        {name: 8 for name in names},
        optimizer=optimizer,
    )
    assert metrics_1.mutated_count == 4
    assert metrics_1.mutation_latency_ms >= 0.0
    assert metrics_1.peak_vram_mb is None

    with torch.no_grad():
        out_after_1 = model(x)
    assert (out_after_1 - out_before_1).abs().max().item() < 1e-5

    model.train()
    _train_steps(model, optimizer, x, target, steps=3)
    model.eval()
    with torch.no_grad():
        out_before_2 = model(x)

    metrics_2 = execute_heterogeneous_in_place_mutation(
        model,
        {name: 16 for name in names},
        optimizer=optimizer,
    )
    assert metrics_2.mutated_count == 4
    with torch.no_grad():
        out_after_2 = model(x)
    assert (out_after_2 - out_before_2).abs().max().item() < 1e-5

    for _, module in model.named_modules():
        if isinstance(module, LoraLayer):
            assert module.r["default"] == 16
            assert module.scaling["default"] == pytest.approx(2.0)


def test_new_dimensions_receive_nonzero_gradients() -> None:
    """New LoRA B dims get nonzero grad immediately; new LoRA A dims after one step."""
    _, model = _build_peft_model(seed=13, r=4, lora_alpha=8)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
    )
    x = torch.randn(4, 32)
    target = torch.randn(4, 32)
    _train_steps(model, optimizer, x, target, steps=2)

    names = _lora_module_names(model)
    execute_heterogeneous_in_place_mutation(
        model,
        {name: 8 for name in names},
        optimizer=optimizer,
    )

    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(x), target)
    loss.backward()

    for _, module in model.named_modules():
        if isinstance(module, LoraLayer):
            b_grad = module.lora_B["default"].weight.grad
            assert b_grad is not None
            assert b_grad[:, 4:].abs().max().item() > 0.0

    # After stepping, new columns in B become non-zero so new rows in A receive grad.
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss_2 = torch.nn.functional.mse_loss(model(x), target)
    loss_2.backward()

    for _, module in model.named_modules():
        if isinstance(module, LoraLayer):
            a_grad = module.lora_A["default"].weight.grad
            assert a_grad is not None
            assert a_grad[4:, :].abs().max().item() > 0.0


def test_scaling_and_save_reload_consistency(tmp_path: Path) -> None:
    """Heterogeneous ranks, scaling, and outputs must match after save_pretrained/reload."""
    fresh_base, model = _build_peft_model(seed=21, r=4, lora_alpha=8)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
    )
    x = torch.randn(4, 32)
    target = torch.randn(4, 32)
    _train_steps(model, optimizer, x, target, steps=3)

    names = _lora_module_names(model)
    target_ranks = {
        name: (8 if name.endswith("o_proj") else 12) for name in names
    }
    execute_heterogeneous_in_place_mutation(model, target_ranks, optimizer=optimizer)
    _train_steps(model, optimizer, x, target, steps=2)

    model.eval()
    with torch.no_grad():
        expected_out = model(x)

    save_dir = tmp_path / "adapter"
    model.save_pretrained(save_dir)

    reloaded = PeftModel.from_pretrained(fresh_base, save_dir)
    reloaded.eval()
    with torch.no_grad():
        reloaded_out = reloaded(x)

    assert (reloaded_out - expected_out).abs().max().item() < 1e-5
    for name, module in reloaded.named_modules():
        if isinstance(module, LoraLayer):
            expected_r = 8 if name.endswith("o_proj") else 12
            assert module.r["default"] == expected_r
            assert module.scaling["default"] == pytest.approx(2.0)


def _run_large_step_mutation(mode: ExpAvgSqInitMode) -> tuple[float, int]:
    _, model = _build_peft_model(seed=99, r=4, lora_alpha=8)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
        eps=1e-8,
    )
    x = torch.randn(4, 32)
    target = torch.randn(4, 32)
    _train_steps(model, optimizer, x, target, steps=5)

    # Simulate a mature optimizer state where bias correction (1 - beta2^t) ~ 1.0.
    for param, state in optimizer.state.items():
        if "step" in state:
            state["step"] = torch.tensor(1000.0, dtype=param.dtype)
        if "exp_avg_sq" in state:
            state["exp_avg_sq"].fill_(1e-2)

    names = _lora_module_names(model)
    target_name = names[0]
    old_param_ids = {id(p) for p in model.parameters() if p.requires_grad}

    execute_heterogeneous_in_place_mutation(
        model,
        {target_name: 8},
        optimizer=optimizer,
        exp_avg_sq_init_mode=mode,
    )

    mutated_module = dict(model.named_modules())[target_name]
    assert isinstance(mutated_module, LoraLayer)
    b_param_before = mutated_module.lora_B["default"].weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(x), target)
    loss.backward()
    optimizer.step()

    delta_new = (mutated_module.lora_B["default"].weight.detach() - b_param_before)[:, 4:]
    max_step = float(delta_new.abs().max().item())

    # Ensure optimizer tracks new parameters and retains no stale old Parameter keys.
    group_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    stale_state_ids = {id(p) for p in optimizer.state} & (old_param_ids - group_ids)
    assert len(stale_state_ids) == 0
    return max_step, len(stale_state_ids)


def test_adamw_state_migration_prevents_step_spike() -> None:
    """'mean' exp_avg_sq init must avoid the large initial step spike seen with 'zero'."""
    max_step_mean, stale_mean = _run_large_step_mutation("mean")
    max_step_zero, stale_zero = _run_large_step_mutation("zero")

    assert stale_mean == 0
    assert stale_zero == 0
    assert max_step_mean < max_step_zero
    assert max_step_mean < 1e-2


def test_load_pilot_qwen15b_config() -> None:
    """Verify configs/pilot_qwen15b.yaml loads and passes all schema validations."""
    cfg = load_pilot_config(Path("configs/pilot_qwen15b.yaml"))

    assert cfg.model.name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.model.base_dtype == "fp16"
    assert cfg.model.adapter_dtype == "fp32"
    assert cfg.model.seed == 42

    assert cfg.dataset.name == "gbharti/finance-alpaca"
    assert (cfg.dataset.train_size, cfg.dataset.val_size, cfg.dataset.test_size) == (
        1000,
        200,
        200,
    )
    assert cfg.dataset.max_seq_len == 512
    assert cfg.dataset.deduplicate is True
    assert cfg.dataset.loss_mask_assistant_only is True

    assert cfg.lora.target_modules == ("o_proj", "down_proj")
    assert set(cfg.experiments.keys()) == {
        "static_r4",
        "static_r8",
        "static_r16",
        "adalora",
        "dynamic_r4_to_8",
    }
    dyn = cfg.experiments["dynamic_r4_to_8"]
    assert dyn.init_r == 4
    assert dyn.target_r == 8
    assert dyn.constant_scaling == pytest.approx(2.0)
    assert dyn.mutation_step_fraction == pytest.approx(0.5)

    assert cfg.checkpoints.milestones == ("step=0", "pre_mut", "post_mut", "75%", "100%")
    assert not cfg.checkpoints.output_dir.is_absolute()


def test_old_lora_params_grad_cleared_and_gc_collected() -> None:
    """Mutation must clear old LoRA .grad tensors and drop strong refs so GC reclaims them."""
    _, model = _build_peft_model(seed=31, r=4, lora_alpha=8)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-2)
    del trainable_params

    x = torch.randn(4, 32)
    target = torch.randn(4, 32)
    _train_steps(model, optimizer, x, target, steps=2)

    # Keep active .grad tensors populated right before mutation.
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(x), target)
    loss.backward()
    del loss

    names = _lora_module_names(model)
    target_name = names[0]
    target_module = dict(model.named_modules())[target_name]
    assert isinstance(target_module, LoraLayer)
    old_a_weight = target_module.lora_A["default"].weight
    old_b_weight = target_module.lora_B["default"].weight
    assert old_a_weight.grad is not None
    assert old_b_weight.grad is not None

    old_a_ref = weakref.ref(old_a_weight)
    old_b_ref = weakref.ref(old_b_weight)
    del target_module

    metrics = execute_heterogeneous_in_place_mutation(
        model,
        {target_name: 8},
        optimizer=optimizer,
    )
    assert metrics.peak_vram_reserved_mb is None
    assert old_a_weight.grad is None
    assert old_b_weight.grad is None

    # Backward compatibility: legacy MutationMetrics dicts without peak_vram_reserved_mb still load.
    legacy = MutationMetrics(mutated_count=1, mutation_latency_ms=1.5, peak_vram_mb=12.0)
    assert legacy.peak_vram_reserved_mb is None

    del old_a_weight, old_b_weight
    gc.collect()
    assert old_a_ref() is None
    assert old_b_ref() is None
