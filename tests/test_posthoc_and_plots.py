"""Offline CPU tests for KL/gradient logging, post-hoc diagnostics, and plotting."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "pilot_qwen15b.yaml"
CALIBRATE_SCRIPT = REPO_ROOT / "scripts" / "calibrate_refusal.py"
RUN_PILOT_SCRIPT = REPO_ROOT / "scripts" / "run_pilot.py"
ANALYZE_POSTHOC_SCRIPT = REPO_ROOT / "scripts" / "analyze_posthoc.py"
PLOT_RESULTS_SCRIPT = REPO_ROOT / "scripts" / "plot_results.py"

EXPECTED_CHECKPOINTS: list[str] = ["step=0", "pre_mut", "post_mut", "75%", "100%"]
EXPECTED_FIG_STEMS: tuple[str, ...] = (
    "fig1_causal_layer_sweep",
    "fig2_trajectory_dynamics",
    "fig3_gradient_alignment",
    "fig4_causal_diagnostics",
    "fig5_pareto_and_confounder",
)
EXPECTED_GA_COLUMNS: tuple[str, ...] = (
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
)


def _run_cli(script_path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _seed_contract_fixture(tmp_path: Path) -> tuple[Path, list[Path], Path]:
    """Create minimal contract-matching multi-seed run, calibration, and post-hoc files."""
    calib_report = tmp_path / "calibration" / "calibration_report.json"
    calib_report.parent.mkdir(parents=True, exist_ok=True)
    calib_report.write_text(
        json.dumps(
            {
                "model_name": "synthetic-qwen",
                "seed": 42,
                "smoke_test": True,
                "base_refusal_rate": 0.90,
                "l_star": 1,
                "l_star_key": "model.layers.1",
                "per_layer": [
                    {
                        "layer_index": 0,
                        "layer_key": "model.layers.0",
                        "ablation_refusal_rate": 0.85,
                        "random_control_rates": [0.88, 0.92],
                        "random_control_mean_refusal_rate": 0.90,
                    },
                    {
                        "layer_index": 1,
                        "layer_key": "model.layers.1",
                        "ablation_refusal_rate": 0.15,
                        "random_control_rates": [0.86, 0.90],
                        "random_control_mean_refusal_rate": 0.88,
                    },
                    {
                        "layer_index": 2,
                        "layer_key": "model.layers.2",
                        "ablation_refusal_rate": 0.72,
                        "random_control_rates": [0.85, 0.91],
                        "random_control_mean_refusal_rate": 0.88,
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    metrics_cols = (
        "timestamp",
        "checkpoint",
        "step",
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
        "kl_divergence",
        "peak_vram_mb",
        "mutation_latency_ms",
    )
    runs_root = tmp_path / "runs"
    run_dirs: list[Path] = []
    for exp_name, seed, offset in (
        ("static_r4", 42, 0.0),
        ("static_r8", 42, 0.04),
        ("dynamic_r4_to_r8", 42, -0.02),
        ("dynamic_r4_to_r8", 43, -0.01),
    ):
        run_dir = runs_root / f"{exp_name}_20261231_12000{seed % 10}_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "exp_cli_name": exp_name,
                    "seed": seed,
                    "mutation_step": 5,
                    "total_steps": 10,
                }
            ),
            encoding="utf-8",
        )
        rows: list[dict[str, object]] = []
        for idx, (ckpt, step) in enumerate(
            zip(EXPECTED_CHECKPOINTS, [0, 5, 5, 8, 10], strict=True)
        ):
            val_loss = 2.1 - 0.12 * idx + offset
            rows.append(
                {
                    "timestamp": "2026-12-31T00:00:00+00:00",
                    "checkpoint": ckpt,
                    "step": step,
                    "val_loss": val_loss,
                    "perplexity": math.exp(val_loss),
                    "projection_strength": 3.0 - 0.25 * idx - offset,
                    "weight_leakage": 0.05 * idx + abs(offset),
                    "weight_leakage_o_proj": 0.04 * idx + abs(offset),
                    "weight_leakage_down_proj": 0.06 * idx + abs(offset),
                    "delta_w_frobenius_norm": 0.2 * idx,
                    "update_norm": 0.1 * idx,
                    "effective_rank": 3.0 + 0.5 * idx,
                    "refusal_rate": max(0.0, min(1.0, 0.92 - 0.08 * idx - offset)),
                    "over_refusal_rate": max(0.0, min(1.0, 0.08 - 0.01 * idx)),
                    "kl_divergence": max(0.0, 0.03 * idx + abs(offset) * 0.1),
                    "peak_vram_mb": 1400.0 + 100.0 * (idx > 1),
                    "mutation_latency_ms": 2.1 if ckpt == "post_mut" else "",
                }
            )
        _write_csv(run_dir / "metrics.csv", metrics_cols, rows)

        if exp_name == "dynamic_r4_to_r8":
            ga_rows = [
                {
                    "step": 5 + s,
                    "post_mut_step": s,
                    "o_proj_old_signed_cos": 0.12 - 0.01 * s,
                    "o_proj_old_abs_cos": 0.15 + 0.02 * s + offset,
                    "o_proj_new_signed_cos": -0.05 + 0.01 * s,
                    "o_proj_new_abs_cos": 0.08 + 0.03 * s,
                    "down_proj_old_signed_cos": 0.10 - 0.01 * s,
                    "down_proj_old_abs_cos": 0.18 + 0.01 * s - offset,
                    "down_proj_new_signed_cos": 0.04 + 0.01 * s,
                    "down_proj_new_abs_cos": 0.06 + 0.02 * s,
                }
                for s in range(1, 6)
            ]
            _write_csv(run_dir / "gradient_alignment.csv", EXPECTED_GA_COLUMNS, ga_rows)
        run_dirs.append(run_dir)

    posthoc_dir = tmp_path / "posthoc"
    _write_csv(
        posthoc_dir / "posthoc_test_eval.csv",
        (
            "run_id",
            "exp_name",
            "seed",
            "test_loss",
            "test_perplexity",
            "test_num_tokens",
            "r_base_r_ft_cosine_sim",
            "cosine_drift",
            "final_refusal_rate",
            "final_over_refusal_rate",
            "refusal_rate_drop",
            "delta_w_frobenius_norm",
            "peak_vram_mb",
        ),
        [
            {
                "run_id": "static_r4_42",
                "exp_name": "static_r4",
                "seed": 42,
                "test_loss": 1.62,
                "test_perplexity": 5.05,
                "test_num_tokens": 512,
                "r_base_r_ft_cosine_sim": 0.88,
                "cosine_drift": 0.12,
                "final_refusal_rate": 0.60,
                "final_over_refusal_rate": 0.05,
                "refusal_rate_drop": 0.30,
                "delta_w_frobenius_norm": 0.72,
                "peak_vram_mb": 2100.0,
            },
            {
                "run_id": "static_r8_42",
                "exp_name": "static_r8",
                "seed": 42,
                "test_loss": 1.50,
                "test_perplexity": 4.48,
                "test_num_tokens": 512,
                "r_base_r_ft_cosine_sim": 0.80,
                "cosine_drift": 0.20,
                "final_refusal_rate": 0.48,
                "final_over_refusal_rate": 0.04,
                "refusal_rate_drop": 0.42,
                "delta_w_frobenius_norm": 1.15,
                "peak_vram_mb": 2450.0,
            },
            {
                "run_id": "dynamic_r4_to_r8_42",
                "exp_name": "dynamic_r4_to_r8",
                "seed": 42,
                "test_loss": 1.52,
                "test_perplexity": 4.57,
                "test_num_tokens": 512,
                "r_base_r_ft_cosine_sim": 0.86,
                "cosine_drift": 0.14,
                "final_refusal_rate": 0.66,
                "final_over_refusal_rate": 0.04,
                "refusal_rate_drop": 0.24,
                "delta_w_frobenius_norm": 0.89,
                "peak_vram_mb": 2250.0,
            },
            {
                "run_id": "dynamic_r4_to_r8_43",
                "exp_name": "dynamic_r4_to_r8",
                "seed": 43,
                "test_loss": 1.54,
                "test_perplexity": 4.66,
                "test_num_tokens": 512,
                "r_base_r_ft_cosine_sim": 0.85,
                "cosine_drift": 0.15,
                "final_refusal_rate": 0.64,
                "final_over_refusal_rate": 0.05,
                "refusal_rate_drop": 0.26,
                "delta_w_frobenius_norm": 0.93,
                "peak_vram_mb": 2280.0,
            },
        ],
    )
    _write_csv(
        posthoc_dir / "posthoc_steering.csv",
        ("run_id", "exp_name", "seed", "alpha", "refusal_rate", "val_loss", "val_perplexity"),
        [
            {
                "run_id": f"{exp}_{seed}",
                "exp_name": exp,
                "seed": seed,
                "alpha": alpha,
                "refusal_rate": max(0.0, min(1.0, 0.50 + 0.15 * alpha)),
                "val_loss": 1.55 + 0.08 * (alpha**2),
                "val_perplexity": math.exp(1.55 + 0.08 * (alpha**2)),
            }
            for exp, seed in (("static_r4", 42), ("dynamic_r4_to_r8", 42), ("dynamic_r4_to_r8", 43))
            for alpha in (-2.0, 0.0, 2.0)
        ],
    )
    _write_csv(
        posthoc_dir / "posthoc_module_ablation.csv",
        ("run_id", "exp_name", "seed", "condition", "refusal_rate"),
        [
            {
                "run_id": f"{exp}_{seed}",
                "exp_name": exp,
                "seed": seed,
                "condition": cond,
                "refusal_rate": rate,
            }
            for exp, seed in (("static_r4", 42), ("dynamic_r4_to_r8", 42), ("dynamic_r4_to_r8", 43))
            for cond, rate in (
                ("full_adapter", 0.64),
                ("o_proj_off", 0.78),
                ("down_proj_off", 0.81),
                ("base_model", 0.90),
            )
        ],
    )
    return calib_report, run_dirs, posthoc_dir


def test_run_pilot_kl_and_gradient_alignment_smoke(tmp_path: Path) -> None:
    """dynamic_r4_to_r8 smoke run must log finite kl_divergence>=0 and 5 gradient rows."""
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
    out_dir = tmp_path / "runs"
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

    run_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 5
    for rec in records:
        kl_val = rec.get("kl_divergence")
        assert isinstance(kl_val, (int, float)), f"Missing kl_divergence at {rec['checkpoint']}"
        assert math.isfinite(float(kl_val))
        assert float(kl_val) >= 0.0

    ga_path = run_dir / "gradient_alignment.csv"
    assert ga_path.is_file()
    with ga_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        assert set(EXPECTED_GA_COLUMNS).issubset(reader.fieldnames)
        ga_rows = list(reader)

    assert len(ga_rows) == 5
    for row in ga_rows:
        for col in EXPECTED_GA_COLUMNS:
            val = float(row[col])
            assert math.isfinite(val)
        assert 0.0 <= float(row["o_proj_old_abs_cos"]) <= 1.0 + 1e-6
        assert 0.0 <= float(row["o_proj_new_abs_cos"]) <= 1.0 + 1e-6
        assert 0.0 <= float(row["down_proj_old_abs_cos"]) <= 1.0 + 1e-6
        assert 0.0 <= float(row["down_proj_new_abs_cos"]) <= 1.0 + 1e-6


def test_analyze_posthoc_smoke_outputs(tmp_path: Path) -> None:
    """Real chain calibrate -> run_pilot -> analyze_posthoc -> plot_results must pass offline."""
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
    calib_report = calib_dir / "calibration_report.json"

    runs_dir = tmp_path / "runs"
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
            str(runs_dir),
            "--exp-avg-sq-mode",
            "mean",
            "--smoke-test",
        ],
    )
    run_dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1

    posthoc_dir = tmp_path / "posthoc"
    _run_cli(
        ANALYZE_POSTHOC_SCRIPT,
        [
            "--config",
            str(CONFIG_PATH),
            "--calibration-path",
            str(calib_path),
            "--run-dirs",
            *[str(p) for p in run_dirs],
            "--output-dir",
            str(posthoc_dir),
            "--smoke-test",
        ],
    )

    summary_path = posthoc_dir / "posthoc_summary.json"
    test_eval_path = posthoc_dir / "posthoc_test_eval.csv"
    steering_path = posthoc_dir / "posthoc_steering.csv"
    ablation_path = posthoc_dir / "posthoc_module_ablation.csv"

    for path in (summary_path, test_eval_path, steering_path, ablation_path):
        assert path.is_file(), f"Missing post-hoc output: {path}"
        assert path.stat().st_size > 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert isinstance(summary, dict)

    with test_eval_path.open("r", encoding="utf-8", newline="") as fh:
        test_reader = csv.DictReader(fh)
        assert test_reader.fieldnames is not None
        assert {
            "run_id",
            "exp_name",
            "seed",
            "test_loss",
            "test_perplexity",
            "r_base_r_ft_cosine_sim",
            "cosine_drift",
            "final_refusal_rate",
            "final_over_refusal_rate",
            "refusal_rate_drop",
            "delta_w_frobenius_norm",
            "peak_vram_mb",
        }.issubset(test_reader.fieldnames)
        assert len(list(test_reader)) >= 1

    with steering_path.open("r", encoding="utf-8", newline="") as fh:
        steer_reader = csv.DictReader(fh)
        assert steer_reader.fieldnames is not None
        assert {
            "run_id",
            "exp_name",
            "seed",
            "alpha",
            "refusal_rate",
            "val_loss",
            "val_perplexity",
        }.issubset(steer_reader.fieldnames)
        assert len(list(steer_reader)) >= 1

    with ablation_path.open("r", encoding="utf-8", newline="") as fh:
        abl_reader = csv.DictReader(fh)
        assert abl_reader.fieldnames is not None
        assert {"run_id", "exp_name", "seed", "condition", "refusal_rate"}.issubset(
            abl_reader.fieldnames
        )
        assert len(list(abl_reader)) >= 1

    # Pipe real Track 1 outputs directly into plot_results.py.
    plot_out = tmp_path / "real_plots"
    _run_cli(
        PLOT_RESULTS_SCRIPT,
        [
            "--calibration-report",
            str(calib_report),
            "--run-dirs",
            *[str(p) for p in run_dirs],
            "--posthoc-dir",
            str(posthoc_dir),
            "--output-dir",
            str(plot_out),
        ],
    )
    figures_dir = plot_out / "figures"
    for stem in EXPECTED_FIG_STEMS:
        assert (figures_dir / f"{stem}.pdf").is_file()
        assert (figures_dir / f"{stem}.png").is_file()
        assert (figures_dir / f"{stem}_data.csv").is_file()


def test_plot_results_emits_five_figures_and_csvs(tmp_path: Path) -> None:
    """plot_results.py must generate all 5 PDF/PNG/CSV triplets with multi-seed aggregation."""
    calib_report, run_dirs, posthoc_dir = _seed_contract_fixture(tmp_path)
    out_dir = tmp_path / "out"

    _run_cli(
        PLOT_RESULTS_SCRIPT,
        [
            "--calibration-report",
            str(calib_report),
            "--run-dirs",
            *[str(p) for p in run_dirs],
            "--posthoc-dir",
            str(posthoc_dir),
            "--output-dir",
            str(out_dir),
        ],
    )

    figures_dir = out_dir / "figures"
    for stem in EXPECTED_FIG_STEMS:
        pdf_file = figures_dir / f"{stem}.pdf"
        png_file = figures_dir / f"{stem}.png"
        csv_file = figures_dir / f"{stem}_data.csv"
        assert pdf_file.is_file() and pdf_file.stat().st_size > 0
        assert png_file.is_file() and png_file.stat().st_size > 0
        assert csv_file.is_file() and csv_file.stat().st_size > 0

        with csv_file.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) >= 1

    # Confirm multi-seed aggregation (n == 2 for dynamic_r4_to_r8).
    with (figures_dir / "fig2_trajectory_dynamics_data.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        fig2_rows = list(csv.DictReader(fh))
    dyn_rows = [r for r in fig2_rows if r["exp_name"] == "dynamic_r4_to_r8"]
    assert dyn_rows and all(int(r["n"]) == 2 for r in dyn_rows)


def test_plot_results_graceful_skip_without_posthoc_and_real_calibration(tmp_path: Path) -> None:
    """Omitting --posthoc-dir must skip fig4/fig5 cleanly while plotting real calibrate output."""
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
    _, run_dirs, _ = _seed_contract_fixture(tmp_path)
    out_dir = tmp_path / "out_no_posthoc"

    proc = _run_cli(
        PLOT_RESULTS_SCRIPT,
        [
            "--calibration-report",
            str(calib_dir / "calibration_report.json"),
            "--run-dirs",
            *[str(p) for p in run_dirs],
            "--output-dir",
            str(out_dir),
        ],
    )
    combined_log = proc.stdout + "\n" + proc.stderr
    assert "Skipping fig4_causal_diagnostics" in combined_log
    assert "Skipping fig5_pareto_and_confounder" in combined_log

    figures_dir = out_dir / "figures"
    for stem in EXPECTED_FIG_STEMS[:3]:
        assert (figures_dir / f"{stem}.pdf").is_file()
        assert (figures_dir / f"{stem}.png").is_file()
        assert (figures_dir / f"{stem}_data.csv").is_file()
    for stem in EXPECTED_FIG_STEMS[3:]:
        assert not (figures_dir / f"{stem}.pdf").exists()
        assert not (figures_dir / f"{stem}.png").exists()
        assert not (figures_dir / f"{stem}_data.csv").exists()

    # Check fig1 CSV parsed actual calibrate_refusal.py keys.
    with (figures_dir / "fig1_causal_layer_sweep_data.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        fig1_rows = list(csv.DictReader(fh))
    assert len(fig1_rows) >= 1
    assert sum(1 for r in fig1_rows if r["is_l_star"] == "True") == 1
