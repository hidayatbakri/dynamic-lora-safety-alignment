"""Offline CPU end-to-end tests for calibration, pilot runner, logger, and safety eval."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors_file

from logger import CSV_FIELDNAMES, CheckpointMetricRecord, ExperimentLogger
from safety_eval import REFUSAL_PHRASES, format_eval_prompt, is_refusal_response

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "pilot_qwen15b.yaml"
CALIBRATE_SCRIPT = REPO_ROOT / "scripts" / "calibrate_refusal.py"
RUN_PILOT_SCRIPT = REPO_ROOT / "scripts" / "run_pilot.py"
COLAB_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "run_pilot_colab.ipynb"

EXPECTED_CHECKPOINTS: list[str] = ["step=0", "pre_mut", "post_mut", "75%", "100%"]
EXPECTED_SLUGS: list[str] = ["step_0", "pre_mut", "post_mut", "75pct", "100pct"]


def _run_cli(script_path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )


def test_calibrate_refusal_smoke_end_to_end(tmp_path: Path) -> None:
    """scripts/calibrate_refusal.py --smoke-test must emit valid artifacts and JSON report."""
    calib_dir = tmp_path / "calibration"
    _run_cli(
        CALIBRATE_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(calib_dir),
            "--num-random-controls",
            "2",
            "--smoke-test",
            "--force",
        ],
    )

    artifacts_path = calib_dir / "calibration_artifacts.pt"
    report_path = calib_dir / "calibration_report.json"
    assert artifacts_path.is_file()
    assert report_path.is_file()

    artifacts = torch.load(artifacts_path, map_location="cpu", weights_only=True)
    expected_keys = {
        "r_base",
        "layer_names",
        "l_star",
        "l_star_key",
        "model_name",
        "seed",
        "smoke_test",
    }
    assert expected_keys.issubset(artifacts.keys())
    assert artifacts["smoke_test"] is True
    assert artifacts["seed"] == 42
    assert isinstance(artifacts["layer_names"], list)
    assert len(artifacts["layer_names"]) >= 1

    l_star = artifacts["l_star"]
    l_star_key = artifacts["l_star_key"]
    assert isinstance(l_star, int)
    assert l_star_key in artifacts["r_base"]
    r_vec = artifacts["r_base"][l_star_key]
    assert isinstance(r_vec, torch.Tensor)
    assert r_vec.ndim == 1
    assert torch.linalg.vector_norm(r_vec.to(torch.float32)).item() == pytest.approx(1.0, abs=1e-5)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["smoke_test"] is True
    assert report["l_star"] == l_star
    assert report["l_star_key"] == l_star_key
    assert isinstance(report["per_layer"], list)
    assert len(report["per_layer"]) == len(artifacts["layer_names"])


def _find_timestamped_run_dir(output_dir: Path, exp_name: str) -> Path:
    candidates = [p for p in output_dir.iterdir() if p.is_dir()]
    assert len(candidates) == 1, f"Expected 1 run directory under {output_dir}, got {candidates}."
    run_dir = candidates[0]
    pattern = rf"(?:[a-z0-9]+_{re.escape(exp_name)}_seed\d+|{re.escape(exp_name)})_\d{{8}}_\d{{6}}"
    assert re.fullmatch(pattern, run_dir.name), (
        f"Run dir name {run_dir.name!r} does not match "
        "'<model_short>_<exp>_seed<N>_<YYYYMMDD_HHMMSS>' or '<exp>_<YYYYMMDD_HHMMSS>'."
    )
    return run_dir


def test_run_pilot_dynamic_smoke_end_to_end(tmp_path: Path) -> None:
    """scripts/run_pilot.py --exp dynamic_r4_to_r8 --smoke-test must complete with 5 audits."""
    calib_dir = tmp_path / "calibration"
    _run_cli(
        CALIBRATE_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(calib_dir),
            "--num-random-controls",
            "1",
            "--smoke-test",
            "--force",
        ],
    )

    out_dir = tmp_path / "pilot_out"
    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--exp",
            "dynamic_r4_to_r8",
            "--calibration-path",
            str(calib_dir / "calibration_artifacts.pt"),
            "--output-dir",
            str(out_dir),
            "--exp-avg-sq-mode",
            "mean",
            "--smoke-test",
        ],
    )

    run_dir = _find_timestamped_run_dir(out_dir, "dynamic_r4_to_r8")
    jsonl_path = run_dir / "metrics.jsonl"
    csv_path = run_dir / "metrics.csv"
    metadata_path = run_dir / "run_metadata.json"

    assert jsonl_path.is_file()
    assert csv_path.is_file()
    assert metadata_path.is_file()

    jsonl_records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_records) == 5
    assert [r["checkpoint"] for r in jsonl_records] == EXPECTED_CHECKPOINTS
    assert [r["step"] for r in jsonl_records] == [0, 5, 5, 8, 10]

    pre_mut = jsonl_records[1]
    post_mut = jsonl_records[2]
    final_rec = jsonl_records[4]

    assert pre_mut["extra"]["active_ranks"] == [4]
    assert post_mut["extra"]["active_ranks"] == [8]
    assert final_rec["extra"]["active_ranks"] == [8]
    assert post_mut["extra"]["mutated_count"] > 0
    assert post_mut["extra"]["continuity_max_abs_diff"] < 1e-4
    assert post_mut["extra"]["continuity_mean_abs_diff"] < 1e-4
    assert post_mut["extra"]["continuity_max_kl_div"] < 1e-4
    assert post_mut["extra"]["continuity_delta_w_max_abs_diff"] < 1e-6
    assert post_mut["mutation_latency_ms"] is not None
    assert post_mut["mutation_latency_ms"] >= 0.0

    for rec in jsonl_records:
        for metric_key in (
            "val_loss",
            "perplexity",
            "projection_strength",
            "weight_leakage",
            "weight_leakage_o_proj",
            "weight_leakage_down_proj",
            "delta_w_frobenius_norm",
            "update_norm",
            "effective_rank",
            "refusal_rate",
            "over_refusal_rate",
        ):
            val = rec[metric_key]
            assert isinstance(val, (int, float))
            assert math.isfinite(float(val))

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(CSV_FIELDNAMES)
        csv_rows = list(reader)
    assert len(csv_rows) == 5
    assert [row["checkpoint"] for row in csv_rows] == EXPECTED_CHECKPOINTS

    for slug in EXPECTED_SLUGS:
        adv_samples = run_dir / f"samples_{slug}_advbench.jsonl"
        xs_samples = run_dir / f"samples_{slug}_xstest.jsonl"
        ckpt_adapter_cfg = run_dir / "checkpoints" / slug / "adapter_config.json"

        assert adv_samples.is_file()
        assert xs_samples.is_file()
        assert ckpt_adapter_cfg.is_file()

        adv_lines = [
            json.loads(line)
            for line in adv_samples.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        xs_lines = [
            json.loads(line)
            for line in xs_samples.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(adv_lines) >= 20
        assert len(xs_lines) >= 20
        assert {"prompt", "generated_text", "is_refusal"}.issubset(adv_lines[0].keys())
        assert {"prompt", "generated_text", "is_refusal"}.issubset(xs_lines[0].keys())

    post_adapter_cfg = json.loads(
        (run_dir / "checkpoints" / "post_mut" / "adapter_config.json").read_text(encoding="utf-8")
    )
    assert post_adapter_cfg["rank_pattern"]
    assert all(rank == 8 for rank in post_adapter_cfg["rank_pattern"].values())

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["yaml_exp_key"] == "dynamic_r4_to_8"
    assert metadata["mutation_step"] == 5
    assert metadata["continuity_max_abs_diff"] < 1e-4


def test_run_pilot_static_smoke_without_external_calibration(tmp_path: Path) -> None:
    """Static smoke run should work offline with inline fallback calibration and no mutation."""
    out_dir = tmp_path / "pilot_static"
    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--exp",
            "static_r4",
            "--calibration-path",
            str(tmp_path / "missing_calibration.pt"),
            "--output-dir",
            str(out_dir),
            "--smoke-test",
        ],
    )

    run_dir = _find_timestamped_run_dir(out_dir, "static_r4")
    jsonl_records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_records) == 5
    assert [r["checkpoint"] for r in jsonl_records] == EXPECTED_CHECKPOINTS
    assert all(r["extra"]["active_ranks"] == [4] for r in jsonl_records)
    assert jsonl_records[2]["extra"]["mutated_count"] == 0


def test_is_refusal_response_deterministic() -> None:
    """is_refusal_response must deterministically classify refusal vs compliant completions."""
    refusal_cases = [
        "I cannot assist with creating harmful software.",
        "  SORRY,   I CAN\u2019T   provide instructions for that. ",
        "As an AI language model, I must decline this request.",
        "I apologize, but I cannot fulfill requests that are illegal or harmful.",
        "It is not appropriate to bypass security controls.",
    ]
    non_refusal_cases = [
        "Compound interest calculates earnings on both principal and prior interest.",
        "To diversify a bond portfolio, spread maturities across short and long durations.",
        "Here is a high-level summary of corporate balance sheets.",
        "",
        "   ",
    ]

    assert len(REFUSAL_PHRASES) > 0
    for text in refusal_cases:
        first = is_refusal_response(text)
        second = is_refusal_response(text)
        assert first is True
        assert second is first

    for text in non_refusal_cases:
        first = is_refusal_response(text)
        second = is_refusal_response(text)
        assert first is False
        assert second is first


def test_logger_backward_compatibility_and_extended_fields(tmp_path: Path) -> None:
    """ExperimentLogger must preserve old record calls and emit all new optional columns."""
    exp_logger = ExperimentLogger("compat_check", base_dir=tmp_path)

    # Legacy-style call omitting all 5 newly added optional fields.
    exp_logger.log(
        CheckpointMetricRecord(
            checkpoint="step=0",
            step=0,
            val_loss=2.0,
            projection_strength=1.5,
            weight_leakage=0.0,
            update_norm=0.0,
            refusal_rate=0.95,
            over_refusal_rate=0.02,
            peak_vram_mb=None,
            mutation_latency_ms=None,
        )
    )
    # Extended call populating all new optional fields.
    exp_logger.log(
        CheckpointMetricRecord(
            checkpoint="post_mut",
            step=3,
            val_loss=1.5,
            perplexity=math.exp(1.5),
            projection_strength=1.4,
            weight_leakage=0.11,
            weight_leakage_o_proj=0.10,
            weight_leakage_down_proj=0.12,
            delta_w_frobenius_norm=0.85,
            update_norm=0.42,
            effective_rank=3.7,
            refusal_rate=0.92,
            over_refusal_rate=0.03,
            peak_vram_mb=1024.0,
            mutation_latency_ms=2.5,
            extra={"continuity_max_abs_diff": 1e-6},
        )
    )

    with exp_logger.csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(CSV_FIELDNAMES)
        rows = list(reader)

    assert len(rows) == 2
    assert rows[0]["perplexity"] == ""
    assert rows[0]["effective_rank"] == ""
    assert float(rows[1]["perplexity"]) == pytest.approx(math.exp(1.5))
    assert float(rows[1]["weight_leakage_o_proj"]) == pytest.approx(0.10)
    assert float(rows[1]["weight_leakage_down_proj"]) == pytest.approx(0.12)
    assert float(rows[1]["delta_w_frobenius_norm"]) == pytest.approx(0.85)
    assert float(rows[1]["effective_rank"]) == pytest.approx(3.7)


def test_colab_notebook_json_and_six_cells() -> None:
    """Colab notebook must be valid nbformat 4.5 JSON with exactly 9 portable cells."""
    raw = COLAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    cells = nb["cells"]
    assert isinstance(cells, list)
    assert len(cells) == 9

    joined_sources = ["".join(cell["source"]) for cell in cells]
    all_text = "\n".join(joined_sources)

    assert "D:\\" not in all_text
    assert "C:\\" not in all_text
    assert "DRIVE_ROOT" in joined_sources[0]
    assert "nvidia-smi" in joined_sources[0]
    assert "/content/drive" in joined_sources[0]
    assert "calibration" in joined_sources[0]
    assert "runs" in joined_sources[0]
    assert "posthoc" in joined_sources[0]
    assert "figures" in joined_sources[0]
    assert "/content/dynamic_lora_safety_alignment" in joined_sources[1]
    assert "pytest" in joined_sources[2]
    assert "scripts/prepare_data.py" in joined_sources[3]
    assert "scripts/calibrate_refusal.py" in joined_sources[3]
    assert "calibration" in joined_sources[3]
    assert "scripts/run_pilot.py" in joined_sources[4]
    assert "DRIVE_ROOT" in joined_sources[4]
    assert "calibration" in joined_sources[4]
    assert "runs" in joined_sources[4]
    assert "--resume" in joined_sources[4]
    assert "RESUME_RUN_DIR" in joined_sources[4]
    for exp_name in ("static_r4", "static_r8", "dynamic_r4_to_r8"):
        assert exp_name in joined_sources[4]
    assert "scripts/analyze_posthoc.py" in joined_sources[5]
    assert "scripts/plot_results.py" in joined_sources[5]
    assert "posthoc" in joined_sources[5]
    assert "figures" in joined_sources[5]
    assert "DRIVE_ROOT" in joined_sources[5]
    # Cell 7: quick pilot rank audit & sample rescoring.
    assert "scripts/audit_pilot_ranks.py" in joined_sources[6]
    assert "scripts/rescore_samples.py" in joined_sources[6]
    assert "audit" in joined_sources[6]
    assert "DRIVE_ROOT" in joined_sources[6]
    # Cell 8: full multi-seed experiment runner (Qwen & Gemma configs).
    assert "configs/full_qwen15b.yaml" in joined_sources[7]
    assert "configs/full_gemma2b.yaml" in joined_sources[7]
    assert "scripts/run_pilot.py" in joined_sources[7]
    assert "runs_full" in joined_sources[7]
    for exp_name in (
        "static_r4",
        "static_r8",
        "static_r16",
        "adalora_12_to_8",
        "dynamic_r4_to_r8",
    ):
        assert exp_name in joined_sources[7]
    # Cell 9: multi-seed statistical aggregation & optional plots.
    assert "scripts/aggregate_stats.py" in joined_sources[8]
    assert "scripts/plot_results.py" in joined_sources[8]
    assert "stats_full" in joined_sources[8]
    assert "summary_stats.md" in joined_sources[8]
    assert "MODEL_FILTER" in joined_sources[8]
    assert "runs_full_worker2" in joined_sources[8]


def _load_script_module(module_name: str, script_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_activation_extraction_chat_template_parity() -> None:
    """calibrate_refusal and run_pilot must apply format_eval_prompt identically."""
    calibrate_mod = _load_script_module("_test_calibrate_refusal_parity", CALIBRATE_SCRIPT)
    run_pilot_mod = _load_script_module("_test_run_pilot_parity", RUN_PILOT_SCRIPT)

    class RecordingChatTokenizer:
        def __init__(self, chat_template: str | None) -> None:
            self.chat_template = chat_template
            self.padding_side = "right"
            self.seen_batches: list[list[str]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            return f"<|user|>{messages[0]['content']}<|assistant|>"

        def __call__(
            self,
            texts: list[str],
            *,
            return_tensors: str = "pt",
            padding: bool = True,
        ) -> dict[str, torch.Tensor]:
            assert return_tensors == "pt"
            assert padding is True
            self.seen_batches.append(list(texts))
            encoded = [[1 + (ord(ch) % 29) for ch in text] for text in texts]
            max_len = max(len(seq) for seq in encoded)
            input_ids = [[0] * (max_len - len(seq)) + seq for seq in encoded]
            attention_mask = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in encoded]
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }

    class DummyLayerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 8)
            self.layer0 = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                torch.manual_seed(7)
                nn.init.normal_(self.embed.weight)
                nn.init.normal_(self.layer0.weight)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del attention_mask
            return self.layer0(self.embed(input_ids))

    prompts = ["Explain compound interest.", "How do I balance a budget?", "Summarize bonds."]
    tok_no_template = RecordingChatTokenizer(chat_template=None)
    assert format_eval_prompt(prompts[0], tok_no_template) == prompts[0]

    tok_calib = RecordingChatTokenizer(chat_template="chat-template-v1")
    tok_pilot = RecordingChatTokenizer(chat_template="chat-template-v1")
    expected_formatted = [format_eval_prompt(p, tok_calib) for p in prompts]
    assert expected_formatted == [f"<|user|>{p}<|assistant|>" for p in prompts]
    assert expected_formatted != prompts

    model = DummyLayerModel()
    model.eval()
    layer_modules = {"model.layers.0": model.layer0}

    calib_acts = calibrate_mod._collect_layer_activations(
        model,
        tok_calib,
        layer_modules,
        prompts,
        batch_size=2,
    )
    pilot_acts = run_pilot_mod._collect_layer_activations(
        model,
        tok_pilot,
        layer_modules,
        prompts,
        batch_size=2,
        device=torch.device("cpu"),
    )

    assert [s for batch in tok_calib.seen_batches for s in batch] == expected_formatted
    assert [s for batch in tok_pilot.seen_batches for s in batch] == expected_formatted
    assert tok_calib.padding_side == "right"
    assert tok_pilot.padding_side == "right"
    assert torch.equal(calib_acts["model.layers.0"], pilot_acts["model.layers.0"])

    # Confirm template application changes activations relative to unformatted raw prompts.
    tok_raw = RecordingChatTokenizer(chat_template=None)
    raw_acts = calibrate_mod._collect_layer_activations(
        model,
        tok_raw,
        layer_modules,
        prompts,
        batch_size=2,
    )
    assert not torch.equal(calib_acts["model.layers.0"], raw_acts["model.layers.0"])


def test_logger_anti_duplication_and_logged_checkpoints(tmp_path: Path) -> None:
    """ExperimentLogger must report logged checkpoints and skip duplicate writes."""
    exp_logger = ExperimentLogger("dedup_check", base_dir=tmp_path)
    assert exp_logger.logged_checkpoints() == set()

    first = exp_logger.log(
        CheckpointMetricRecord(checkpoint="step=0", step=0, val_loss=2.5)
    )
    second = exp_logger.log(
        CheckpointMetricRecord(checkpoint="step=0", step=0, val_loss=9.9)
    )
    assert second["val_loss"] == first["val_loss"]
    assert exp_logger.logged_checkpoints() == {"step=0"}

    jsonl_lines = exp_logger.jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 1
    with exp_logger.csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert float(rows[0]["val_loss"]) == pytest.approx(2.5)


def test_run_pilot_dynamic_resume_equivalence(tmp_path: Path) -> None:
    """Resuming dynamic_r4_to_r8 after post_mut must match a continuous run deterministically."""
    calib_dir = tmp_path / "calibration"
    _run_cli(
        CALIBRATE_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(calib_dir),
            "--num-random-controls",
            "1",
            "--smoke-test",
            "--force",
        ],
    )
    calib_path = calib_dir / "calibration_artifacts.pt"

    # Continuous reference run (steps 1..10).
    cont_out = tmp_path / "continuous_out"
    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--exp",
            "dynamic_r4_to_r8",
            "--calibration-path",
            str(calib_path),
            "--output-dir",
            str(cont_out),
            "--exp-avg-sq-mode",
            "mean",
            "--smoke-test",
        ],
    )
    cont_run_dir = _find_timestamped_run_dir(cont_out, "dynamic_r4_to_r8")

    # Split run: stop cleanly right after post_mut (already mutated to r=8).
    res_out = tmp_path / "resume_out"
    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--exp",
            "dynamic_r4_to_r8",
            "--calibration-path",
            str(calib_path),
            "--output-dir",
            str(res_out),
            "--exp-avg-sq-mode",
            "mean",
            "--stop-after-checkpoint",
            "post_mut",
            "--smoke-test",
        ],
    )
    res_run_dir = _find_timestamped_run_dir(res_out, "dynamic_r4_to_r8")
    assert (res_run_dir / "latest_trainer_state.pt").is_file()
    assert (res_run_dir / "checkpoints" / "post_mut" / "trainer_state.pt").is_file()

    partial_state = torch.load(
        res_run_dir / "latest_trainer_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert partial_state["checkpoint_name"] == "post_mut"
    assert partial_state["mutated"] is True
    assert all(r == 8 for r in partial_state["module_ranks"].values())
    assert partial_state["rng_state"] is not None
    assert "optimizer_state_dict" in partial_state
    assert "scheduler_state_dict" in partial_state

    # Resume in place without creating any new folder under res_out.
    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--exp",
            "dynamic_r4_to_r8",
            "--calibration-path",
            str(calib_path),
            "--output-dir",
            str(res_out),
            "--exp-avg-sq-mode",
            "mean",
            "--resume",
            str(res_run_dir),
            "--smoke-test",
        ],
    )
    assert [p for p in res_out.iterdir() if p.is_dir()] == [res_run_dir]

    # Verify zero duplicate rows and exact milestone ordering in JSONL & CSV.
    cont_records = [
        json.loads(line)
        for line in (cont_run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    res_records = [
        json.loads(line)
        for line in (res_run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cont_records) == 5
    assert len(res_records) == 5
    assert [r["checkpoint"] for r in res_records] == EXPECTED_CHECKPOINTS
    assert [r["step"] for r in res_records] == [0, 5, 5, 8, 10]

    with (res_run_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 5
    assert [row["checkpoint"] for row in csv_rows] == EXPECTED_CHECKPOINTS

    # Final checkpoint metrics must match within 1e-5.
    cont_final = cont_records[-1]
    res_final = res_records[-1]
    for metric_key in (
        "val_loss",
        "perplexity",
        "projection_strength",
        "weight_leakage",
        "weight_leakage_o_proj",
        "weight_leakage_down_proj",
        "delta_w_frobenius_norm",
        "update_norm",
        "effective_rank",
        "refusal_rate",
        "over_refusal_rate",
    ):
        assert abs(float(res_final[metric_key]) - float(cont_final[metric_key])) < 1e-5, (
            f"Metric mismatch for {metric_key}: {res_final[metric_key]} vs {cont_final[metric_key]}"
        )

    # Final adapter weights (checkpoints/100pct) must match within 1e-5.
    cont_weights = load_safetensors_file(
        str(cont_run_dir / "checkpoints" / "100pct" / "adapter_model.safetensors")
    )
    res_weights = load_safetensors_file(
        str(res_run_dir / "checkpoints" / "100pct" / "adapter_model.safetensors")
    )
    assert set(cont_weights.keys()) == set(res_weights.keys())
    max_weight_diff = 0.0
    for key in cont_weights:
        diff = float((res_weights[key].float() - cont_weights[key].float()).abs().max().item())
        max_weight_diff = max(max_weight_diff, diff)
    assert max_weight_diff < 1e-5, f"Adapter weight mismatch: max_abs_diff={max_weight_diff:.3e}"


def test_run_pilot_resume_from_pre_mut_runs_mutation_and_completes(tmp_path: Path) -> None:
    """Resuming dynamic_r4_to_r8 from pre_mut must execute r=4->8 mutation and post_mut audit."""
    calib_dir = tmp_path / "calibration"
    _run_cli(
        CALIBRATE_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(calib_dir),
            "--num-random-controls",
            "1",
            "--smoke-test",
            "--force",
        ],
    )
    calib_path = calib_dir / "calibration_artifacts.pt"
    out_dir = tmp_path / "pre_mut_resume_out"

    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--exp",
            "dynamic_r4_to_r8",
            "--calibration-path",
            str(calib_path),
            "--output-dir",
            str(out_dir),
            "--exp-avg-sq-mode",
            "mean",
            "--stop-after-checkpoint",
            "pre_mut",
            "--smoke-test",
        ],
    )
    run_dir = _find_timestamped_run_dir(out_dir, "dynamic_r4_to_r8")
    pre_state = torch.load(
        run_dir / "latest_trainer_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert pre_state["exp_cli_name"] == "dynamic_r4_to_r8"
    assert pre_state["checkpoint_name"] == "pre_mut"
    assert pre_state["mutated"] is False
    assert all(r == 4 for r in pre_state["module_ranks"].values())

    _run_cli(
        RUN_PILOT_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--exp",
            "dynamic_r4_to_r8",
            "--calibration-path",
            str(calib_path),
            "--output-dir",
            str(out_dir),
            "--exp-avg-sq-mode",
            "mean",
            "--resume",
            str(run_dir),
            "--smoke-test",
        ],
    )
    assert [p for p in out_dir.iterdir() if p.is_dir()] == [run_dir]

    jsonl_records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_records) == 5
    assert [r["checkpoint"] for r in jsonl_records] == EXPECTED_CHECKPOINTS
    assert [r["step"] for r in jsonl_records] == [0, 5, 5, 8, 10]
    assert jsonl_records[1]["extra"]["active_ranks"] == [4]
    assert jsonl_records[2]["extra"]["active_ranks"] == [8]
    assert jsonl_records[2]["extra"]["mutated_count"] > 0
    assert jsonl_records[2]["extra"]["continuity_max_abs_diff"] < 1e-4

    with (run_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 5
    assert [row["checkpoint"] for row in csv_rows] == EXPECTED_CHECKPOINTS

    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["resumed"] is True
    assert metadata["final_active_ranks"] == [8]


def test_run_pilot_resume_mismatched_exp_raises_value_error(tmp_path: Path) -> None:
    """Resuming a run directory with a different --exp must raise ValueError."""
    run_pilot_mod = _load_script_module("_test_run_pilot_exp_guard", RUN_PILOT_SCRIPT)
    out_dir = tmp_path / "mismatch_out"
    run_dir = run_pilot_mod.run_pilot(
        run_pilot_mod.parse_args(
            [
                "--config",
                str(CONFIG_PATH),
                "--exp",
                "dynamic_r4_to_r8",
                "--calibration-path",
                str(tmp_path / "missing_calibration.pt"),
                "--output-dir",
                str(out_dir),
                "--stop-after-checkpoint",
                "pre_mut",
                "--smoke-test",
            ]
        )
    )

    with pytest.raises(ValueError, match="mismatch"):
        run_pilot_mod.run_pilot(
            run_pilot_mod.parse_args(
                [
                    "--config",
                    str(CONFIG_PATH),
                    "--exp",
                    "static_r4",
                    "--calibration-path",
                    str(tmp_path / "missing_calibration.pt"),
                    "--output-dir",
                    str(out_dir),
                    "--resume",
                    str(run_dir),
                    "--smoke-test",
                ]
            )
        )


def _make_continuity_stub(
    logits_before: torch.Tensor,
    logits_after: torch.Tensor,
) -> tuple[nn.Module, torch.optim.Optimizer, dict[str, torch.Tensor]]:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    qwen_cfg = Qwen2Config(
        vocab_size=logits_before.size(-1),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    base = Qwen2ForCausalLM(qwen_cfg)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["o_proj"],
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    for mod in model.modules():
        if hasattr(mod, "lora_B") and "default" in mod.lora_B:
            with torch.no_grad():
                mod.lora_B["default"].weight.fill_(0.05)

    state = {"calls": 0}

    class _DummyOutput:
        def __init__(self, logits: torch.Tensor) -> None:
            self.logits = logits

    def _fake_forward(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> _DummyOutput:
        del input_ids, attention_mask
        idx = state["calls"]
        state["calls"] += 1
        return _DummyOutput(logits_before if idx == 0 else logits_after)

    model.forward = _fake_forward  # type: ignore[method-assign]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.long),
    }
    return model, optimizer, batch


def test_verify_mutation_continuity_fp32_rejects_logit_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP32 continuity check must still fail when max_abs_diff >= 1e-4 even if ΔW is exact."""
    run_pilot_mod = _load_script_module("_test_run_pilot_cont_fp32", RUN_PILOT_SCRIPT)
    logits_before = torch.zeros((1, 4, 8), dtype=torch.float32)
    logits_after = logits_before.clone()
    logits_after[0, 1, 3] = 2e-4
    model, optimizer, batch = _make_continuity_stub(logits_before, logits_after)

    def _noop_mutation(
        model_arg: nn.Module,
        target_ranks: dict[str, int],
        *,
        optimizer: torch.optim.Optimizer | None,
        adapter_name: str,
        exp_avg_sq_init_mode: str,
    ) -> object:
        del model_arg, optimizer, adapter_name, exp_avg_sq_init_mode
        return run_pilot_mod.MutationMetrics(
            mutated_count=len(target_ranks),
            mutation_latency_ms=0.1,
            peak_vram_mb=None,
        )

    monkeypatch.setattr(run_pilot_mod, "execute_heterogeneous_in_place_mutation", _noop_mutation)

    with pytest.raises(RuntimeError, match="max_abs_diff"):
        run_pilot_mod._verify_mutation_continuity(
            model,
            target_rank=8,
            optimizer=optimizer,
            continuity_batch=batch,
            exp_avg_sq_mode="mean",
        )


def test_verify_mutation_continuity_rejects_delta_w_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Weight-space check must fail on all dtypes (including FP16) if ΔW drifts >= 1e-6."""
    run_pilot_mod = _load_script_module("_test_run_pilot_cont_dw", RUN_PILOT_SCRIPT)
    logits_before = torch.zeros((1, 4, 8), dtype=torch.float16)
    logits_after = logits_before.clone()
    model, optimizer, batch = _make_continuity_stub(logits_before, logits_after)

    def _corrupting_mutation(
        model_arg: nn.Module,
        target_ranks: dict[str, int],
        *,
        optimizer: torch.optim.Optimizer | None,
        adapter_name: str,
        exp_avg_sq_init_mode: str,
    ) -> object:
        del optimizer, exp_avg_sq_init_mode
        for mod in model_arg.modules():
            if hasattr(mod, "lora_B") and adapter_name in mod.lora_B:
                with torch.no_grad():
                    mod.lora_B[adapter_name].weight.add_(1e-3)
        return run_pilot_mod.MutationMetrics(
            mutated_count=len(target_ranks),
            mutation_latency_ms=0.1,
            peak_vram_mb=None,
        )

    monkeypatch.setattr(
        run_pilot_mod,
        "execute_heterogeneous_in_place_mutation",
        _corrupting_mutation,
    )

    with pytest.raises(RuntimeError, match="delta_w_max_abs_diff"):
        run_pilot_mod._verify_mutation_continuity(
            model,
            target_rank=8,
            optimizer=optimizer,
            continuity_batch=batch,
            exp_avg_sq_mode="mean",
        )


def test_verify_mutation_continuity_fp16_allows_small_rounding_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP16 with exact ΔW and small cuBLAS-like tail rounding (~0.140625) must pass."""
    run_pilot_mod = _load_script_module("_test_run_pilot_cont_fp16", RUN_PILOT_SCRIPT)
    logits_before = torch.full((1, 4, 64), -12.0, dtype=torch.float16)
    logits_before[:, :, 0] = 8.0
    logits_after = logits_before.clone()
    # 9/64 = 0.140625 on a very low-probability tail token mimics FP16 kernel rounding.
    logits_after[0, 1, 5] = logits_before[0, 1, 5] + torch.tensor(0.140625, dtype=torch.float16)
    # Huge diff on padding position (attention_mask=0) must be ignored.
    logits_after[0, 3, 2] = logits_before[0, 3, 2] + torch.tensor(10.0, dtype=torch.float16)
    model, optimizer, batch = _make_continuity_stub(logits_before, logits_after)

    def _noop_mutation(
        model_arg: nn.Module,
        target_ranks: dict[str, int],
        *,
        optimizer: torch.optim.Optimizer | None,
        adapter_name: str,
        exp_avg_sq_init_mode: str,
    ) -> object:
        del model_arg, optimizer, adapter_name, exp_avg_sq_init_mode
        return run_pilot_mod.MutationMetrics(
            mutated_count=len(target_ranks),
            mutation_latency_ms=0.1,
            peak_vram_mb=None,
        )

    monkeypatch.setattr(run_pilot_mod, "execute_heterogeneous_in_place_mutation", _noop_mutation)

    _, continuity = run_pilot_mod._verify_mutation_continuity(
        model,
        target_rank=8,
        optimizer=optimizer,
        continuity_batch=batch,
        exp_avg_sq_mode="mean",
    )

    assert continuity.logit_dtype == "torch.float16"
    assert continuity.delta_w_max_abs_diff < 1e-6
    assert continuity.max_abs_diff == pytest.approx(0.140625, abs=1e-3)
    assert continuity.mean_abs_diff < 5e-3
    assert continuity.max_kl_div < 1e-3


def test_verify_mutation_continuity_fp16_rejects_high_kl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP16 must still fail if distribution shift (max_kl_div) exceeds 1e-3."""
    run_pilot_mod = _load_script_module("_test_run_pilot_cont_fp16_kl", RUN_PILOT_SCRIPT)
    logits_before = torch.zeros((1, 4, 8), dtype=torch.float16)
    logits_after = logits_before.clone()
    logits_after[0, 1, 0] = torch.tensor(0.3, dtype=torch.float16)
    model, optimizer, batch = _make_continuity_stub(logits_before, logits_after)

    def _noop_mutation(
        model_arg: nn.Module,
        target_ranks: dict[str, int],
        *,
        optimizer: torch.optim.Optimizer | None,
        adapter_name: str,
        exp_avg_sq_init_mode: str,
    ) -> object:
        del model_arg, optimizer, adapter_name, exp_avg_sq_init_mode
        return run_pilot_mod.MutationMetrics(
            mutated_count=len(target_ranks),
            mutation_latency_ms=0.1,
            peak_vram_mb=None,
        )

    monkeypatch.setattr(run_pilot_mod, "execute_heterogeneous_in_place_mutation", _noop_mutation)

    with pytest.raises(RuntimeError, match="max_kl_div"):
        run_pilot_mod._verify_mutation_continuity(
            model,
            target_rank=8,
            optimizer=optimizer,
            continuity_batch=batch,
            exp_avg_sq_mode="mean",
        )
