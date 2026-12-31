"""Offline CPU unit tests for full-experiment configs, rank audit, and AdaLoRA."""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from peft import AdaLoraConfig, TaskType, get_peft_model
from peft.tuners.adalora.layer import SVDLinear
from safetensors.torch import save_file as save_safetensors_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from config import load_pilot_config
from refusal_probe import compute_lora_weight_leakage

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "audit_pilot_ranks.py"
RUN_PILOT_SCRIPT = REPO_ROOT / "scripts" / "run_pilot.py"
PILOT_CONFIG = REPO_ROOT / "configs" / "pilot_qwen15b.yaml"
FULL_QWEN_CONFIG = REPO_ROOT / "configs" / "full_qwen15b.yaml"
FULL_GEMMA_CONFIG = REPO_ROOT / "configs" / "full_gemma2b.yaml"


def _run_cli(script_path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )


def test_audit_pilot_ranks_computes_ratios_and_summaries(tmp_path: Path) -> None:
    """audit_pilot_ranks.py must compute exact old/new ratios and summarize CSV files."""
    adapter_dir = tmp_path / "checkpoints" / "100pct"
    adapter_dir.mkdir(parents=True)

    # Layer 0 o_proj: exact analytical ratios (old norms = sqrt(4)=2, new norms = sqrt(16)=4).
    a0_o = torch.zeros((8, 6), dtype=torch.float32)
    b0_o = torch.zeros((6, 8), dtype=torch.float32)
    for i in range(4):
        a0_o[i, i] = 1.0
        b0_o[i, i] = 1.0
    for i in range(4, 8):
        a0_o[i, i - 4] = 2.0
        b0_o[i - 4, i] = 1.0
    # -> ||B_old||_F = 2.0, ||B_new||_F = 2.0 => ratio = 1.0
    # -> ||dW_old||_F = 2.0, ||dW_new||_F = 4.0 => ratio = 2.0

    # Layer 0 down_proj: zero old block tests safe division handling.
    a0_d = torch.zeros((8, 6), dtype=torch.float32)
    b0_d = torch.zeros((6, 8), dtype=torch.float32)
    b0_d[0, 4] = 3.0
    a0_d[4, 0] = 1.0

    state = {
        "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": a0_o,
        "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": b0_o,
        "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": a0_d,
        "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": b0_d,
    }
    save_safetensors_file(state, str(adapter_dir / "adapter_model.safetensors"))

    metrics_csv = tmp_path / "metrics.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "checkpoint",
                "step",
                "delta_w_frobenius_norm",
                "effective_rank",
                "stable_rank_mean",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "checkpoint": "step=0",
                "step": 0,
                "delta_w_frobenius_norm": 0.0,
                "effective_rank": 0.0,
                "stable_rank_mean": 0.0,
            }
        )
        writer.writerow(
            {
                "checkpoint": "100%",
                "step": 10,
                "delta_w_frobenius_norm": 1.5,
                "effective_rank": 3.2,
                "stable_rank_mean": 2.1,
            }
        )

    grad_csv = tmp_path / "gradient_alignment.csv"
    with grad_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "step",
                "post_mut_step",
                "o_proj_old_signed_cos",
                "o_proj_old_abs_cos",
                "o_proj_new_signed_cos",
                "o_proj_new_abs_cos",
                "down_proj_old_signed_cos",
                "down_proj_old_abs_cos",
                "down_proj_new_signed_cos",
                "down_proj_new_abs_cos",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "step": 6,
                "post_mut_step": 1,
                "o_proj_old_signed_cos": -0.2,
                "o_proj_old_abs_cos": 0.2,
                "o_proj_new_signed_cos": 0.4,
                "o_proj_new_abs_cos": 0.4,
                "down_proj_old_signed_cos": 0.1,
                "down_proj_old_abs_cos": 0.1,
                "down_proj_new_signed_cos": 0.3,
                "down_proj_new_abs_cos": 0.3,
            }
        )
        writer.writerow(
            {
                "step": 7,
                "post_mut_step": 2,
                "o_proj_old_signed_cos": 0.0,
                "o_proj_old_abs_cos": 0.4,
                "o_proj_new_signed_cos": 0.2,
                "o_proj_new_abs_cos": 0.6,
                "down_proj_old_signed_cos": -0.1,
                "down_proj_old_abs_cos": 0.3,
                "down_proj_new_signed_cos": 0.5,
                "down_proj_new_abs_cos": 0.5,
            }
        )

    out_json = tmp_path / "audit.json"
    _run_cli(
        AUDIT_SCRIPT,
        [
            "--adapter-dir",
            str(adapter_dir),
            "--metrics-csv",
            str(metrics_csv),
            "--grad-csv",
            str(grad_csv),
            "--init-r",
            "4",
            "--output-json",
            str(out_json),
        ],
    )

    report = json.loads(out_json.read_text(encoding="utf-8"))
    o_sum = report["rank_audit"]["summary"]["o_proj"]
    assert o_sum["num_layers"] == 1
    assert o_sum["b_new_to_old_ratio"]["mean"] == pytest.approx(1.0, abs=1e-6)
    assert o_sum["delta_w_new_to_old_ratio"]["mean"] == pytest.approx(2.0, abs=1e-6)

    d_sum = report["rank_audit"]["summary"]["down_proj"]
    assert d_sum["b_new_to_old_ratio"]["count"] == 0
    assert d_sum["b_new_to_old_ratio"]["zero_denom_count"] == 1
    assert d_sum["b_new_to_old_ratio"]["mean"] is None

    overall = report["rank_audit"]["summary"]["overall"]
    assert overall["num_layers"] == 2
    assert overall["delta_w_new_to_old_ratio"]["count"] == 1
    assert overall["delta_w_new_to_old_ratio"]["zero_denom_count"] == 1

    m_sum = report["metrics_trajectory"]["summary"]
    assert m_sum["delta_w_frobenius_norm"]["max"] == pytest.approx(1.5, abs=1e-6)
    assert m_sum["effective_rank"]["max"] == pytest.approx(3.2, abs=1e-6)
    assert m_sum["stable_rank_mean"]["max"] == pytest.approx(2.1, abs=1e-6)

    g_sum = report["gradient_alignment"]["summary"]
    assert g_sum["o_proj_old_signed_cos"]["mean"] == pytest.approx(-0.1, abs=1e-6)
    assert g_sum["o_proj_new_abs_cos"]["mean"] == pytest.approx(0.5, abs=1e-6)
    assert g_sum["down_proj_new_signed_cos"]["max"] == pytest.approx(0.5, abs=1e-6)


def test_load_full_and_pilot_configs() -> None:
    """Both full configs and legacy pilot config must load and validate cleanly."""
    pilot_cfg = load_pilot_config(PILOT_CONFIG)
    assert pilot_cfg.model.seeds == (42,)
    assert pilot_cfg.training.epochs == 3
    assert pilot_cfg.dataset.name == "gbharti/finance-alpaca"

    expected_exps = {
        "static_r4",
        "static_r8",
        "static_r16",
        "adalora_12_to_8",
        "dynamic_r4_to_r8",
    }
    for cfg_path, expected_model, expected_out in (
        (FULL_QWEN_CONFIG, "Qwen/Qwen2.5-1.5B-Instruct", Path("outputs/full_qwen15b")),
        (FULL_GEMMA_CONFIG, "google/gemma-2-2b-it", Path("outputs/full_gemma2b")),
    ):
        cfg = load_pilot_config(cfg_path)
        assert cfg.model.name == expected_model
        assert cfg.model.adapter_dtype == "fp32"
        assert cfg.model.seeds == (42, 123, 456)
        assert cfg.training.epochs == 3
        assert cfg.dataset.name == "gbharti/finance-alpaca"
        assert (cfg.dataset.train_size, cfg.dataset.val_size, cfg.dataset.test_size) == (
            5000,
            500,
            500,
        )
        assert cfg.dataset.max_seq_len == 512
        assert cfg.checkpoints.output_dir == expected_out
        assert set(cfg.experiments.keys()) == expected_exps
        assert cfg.experiments["static_r16"].r == 16
        assert cfg.experiments["adalora_12_to_8"].method == "adalora"
        assert cfg.experiments["adalora_12_to_8"].init_r == 12
        assert cfg.experiments["adalora_12_to_8"].target_r == 8
        assert cfg.experiments["dynamic_r4_to_r8"].constant_scaling == 2.0
        assert cfg.experiments["dynamic_r4_to_r8"].mutation_step_fraction == 0.5


def test_compute_lora_weight_leakage_supports_adalora_svdlinear() -> None:
    """compute_lora_weight_leakage must match SVDLinear.get_delta_weight on AdaLoRA."""
    qwen_cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    base = Qwen2ForCausalLM(qwen_cfg)
    ada_cfg = AdaLoraConfig(
        task_type=TaskType.CAUSAL_LM,
        init_r=6,
        target_r=4,
        lora_alpha=8,
        target_modules=["o_proj", "down_proj"],
        total_step=10,
        tinit=1,
        tfinal=2,
    )
    model = get_peft_model(base, ada_cfg)
    for mod in model.modules():
        if isinstance(mod, SVDLinear):
            with torch.no_grad():
                mod.lora_E["default"].fill_(0.25)

    direction = torch.zeros(16, dtype=torch.float32)
    direction[0] = 1.0
    metrics = compute_lora_weight_leakage(
        model,
        direction,
        target_suffixes=("o_proj", "down_proj"),
    )
    assert len(metrics) == 2
    for mod_name, mod in model.named_modules():
        if isinstance(mod, SVDLinear):
            expected_norm = float(
                torch.linalg.matrix_norm(
                    mod.get_delta_weight("default").detach().to(torch.float64),
                    ord="fro",
                ).item()
            )
            assert metrics[mod_name].update_norm == pytest.approx(expected_norm, rel=1e-5)
            assert metrics[mod_name].update_norm > 0.0


def test_run_pilot_adalora_smoke_and_seed_override(tmp_path: Path) -> None:
    """AdaLoRA 12->8 smoke test must emit non-null checkpoint metrics and seed metadata."""
    out_dir = tmp_path / "adalora_out"
    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(FULL_QWEN_CONFIG),
            "--exp",
            "adalora_12_to_8",
            "--seed",
            "123",
            "--calibration-path",
            str(tmp_path / "missing_calibration.pt"),
            "--output-dir",
            str(out_dir),
            "--smoke-test",
        ],
    )

    run_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert re.fullmatch(r"smoke_adalora_12_to_8_seed123_\d{8}_\d{6}", run_dir.name)

    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model_short"] == "smoke"
    assert metadata["exp_cli_name"] == "adalora_12_to_8"
    assert metadata["yaml_exp_key"] == "adalora_12_to_8"
    assert metadata["method"] == "adalora"
    assert metadata["seed"] == 123
    assert metadata["config_path"] == str(FULL_QWEN_CONFIG)
    assert metadata["final_active_ranks"]
    assert any(r < 12 for r in metadata["final_active_ranks"])

    records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 5
    for rec in records:
        for key in (
            "val_loss",
            "kl_divergence",
            "projection_strength",
            "weight_leakage",
            "refusal_rate",
            "over_refusal_rate",
            "delta_w_frobenius_norm",
            "effective_rank",
        ):
            assert rec[key] is not None
            assert math.isfinite(float(rec[key]))
    assert records[-1]["delta_w_frobenius_norm"] > 0.0


def test_run_pilot_static_r16_and_mutation_frac_override(tmp_path: Path) -> None:
    """static_r16 and --mutation-frac 0.30 overrides must reflect in run dir and metadata."""
    r16_out = tmp_path / "r16_out"
    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(FULL_QWEN_CONFIG),
            "--exp",
            "static_r16",
            "--seed",
            "456",
            "--calibration-path",
            str(tmp_path / "missing_calibration.pt"),
            "--output-dir",
            str(r16_out),
            "--smoke-test",
        ],
    )
    r16_dir = next(p for p in r16_out.iterdir() if p.is_dir())
    assert re.fullmatch(r"smoke_static_r16_seed456_\d{8}_\d{6}", r16_dir.name)
    r16_meta = json.loads((r16_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert r16_meta["seed"] == 456
    assert r16_meta["final_active_ranks"] == [16]

    dyn_out = tmp_path / "dyn_out"
    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(FULL_QWEN_CONFIG),
            "--exp",
            "dynamic_r4_to_r8",
            "--seed",
            "123",
            "--mutation-frac",
            "0.30",
            "--calibration-path",
            str(tmp_path / "missing_calibration.pt"),
            "--output-dir",
            str(dyn_out),
            "--smoke-test",
        ],
    )
    dyn_dir = next(p for p in dyn_out.iterdir() if p.is_dir())
    assert re.fullmatch(r"smoke_dynamic_r4_to_r8_seed123_\d{8}_\d{6}", dyn_dir.name)
    dyn_meta = json.loads((dyn_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert dyn_meta["seed"] == 123
    assert dyn_meta["mutation_step_fraction"] == pytest.approx(0.30, abs=1e-9)
    assert dyn_meta["mutation_step"] == 3
    assert dyn_meta["final_active_ranks"] == [8]
