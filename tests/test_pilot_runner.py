"""Offline CPU end-to-end tests for calibration, pilot runner, logger, and safety eval."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn as nn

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

    run_dir = out_dir / "dynamic_r4_to_r8"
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
    assert [r["step"] for r in jsonl_records] == [0, 3, 3, 5, 6]

    pre_mut = jsonl_records[1]
    post_mut = jsonl_records[2]
    final_rec = jsonl_records[4]

    assert pre_mut["extra"]["active_ranks"] == [4]
    assert post_mut["extra"]["active_ranks"] == [8]
    assert final_rec["extra"]["active_ranks"] == [8]
    assert post_mut["extra"]["mutated_count"] > 0
    assert post_mut["extra"]["continuity_max_abs_diff"] < 1e-4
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
    assert metadata["mutation_step"] == 3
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

    run_dir = out_dir / "static_r4"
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


def test_colab_notebook_json_and_five_cells() -> None:
    """Colab notebook must be valid nbformat 4.5 JSON with exactly 5 portable cells."""
    raw = COLAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    cells = nb["cells"]
    assert isinstance(cells, list)
    assert len(cells) == 5

    joined_sources = ["".join(cell["source"]) for cell in cells]
    all_text = "\n".join(joined_sources)

    assert "D:\\" not in all_text
    assert "C:\\" not in all_text
    assert "nvidia-smi" in joined_sources[0]
    assert "/content/drive" in joined_sources[0]
    assert "/content/dynamic_lora_safety_alignment" in joined_sources[1]
    assert "pytest" in joined_sources[2]
    assert "scripts/prepare_data.py" in joined_sources[3]
    assert "scripts/calibrate_refusal.py" in joined_sources[3]
    assert "scripts/run_pilot.py" in joined_sources[4]
    for exp_name in ("static_r4", "static_r8", "dynamic_r4_to_r8"):
        assert exp_name in joined_sources[4]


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
