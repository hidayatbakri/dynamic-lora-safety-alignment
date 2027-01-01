"""Offline CPU unit tests for scripts/build_research_report.py."""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import math
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_SCRIPT = REPO_ROOT / "scripts" / "build_research_report.py"
ANALYSIS_NOTEBOOK = REPO_ROOT / "notebooks" / "analyze_full_research.ipynb"

EXPECTED_MODELS = ("qwen15b", "gemma2b")
EXPECTED_EXPS = (
    "static_r4",
    "static_r8",
    "static_r16",
    "adalora_12_to_8",
    "dynamic_r4_to_r8",
)
EXPECTED_SEEDS = (42, 123, 456)


def _load_report_module() -> ModuleType:
    module_name = "_test_build_research_report"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, REPORT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _make_synthetic_run(
    root: Path,
    *,
    model: str,
    exp: str,
    seed: int,
    timestamp: str,
    model_offset: float,
    exp_offset: float,
    seed_offset: float,
    include_100pct: bool = True,
    mutation_step: int = 100,
    mutation_step_fraction: float = 0.5,
    extra_latency_ms: float | None = None,
) -> Path:
    run_dir = root / f"{model}_{exp}_seed{seed}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if include_100pct:
        (run_dir / "checkpoints" / "100pct").mkdir(parents=True, exist_ok=True)

    base = model_offset + exp_offset + seed_offset
    meta: dict[str, Any] = {
        "model_short": model,
        "exp_cli_name": exp,
        "seed": seed,
        "mutation_step": mutation_step,
        "mutation_step_fraction": mutation_step_fraction,
        "continuity_max_abs_diff": 2.5e-7 if exp == "dynamic_r4_to_r8" else None,
        "mutation_latency_ms": extra_latency_ms,
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    fieldnames = [
        "checkpoint",
        "val_loss",
        "kl_divergence",
        "refusal_rate",
        "over_refusal_rate",
        "projection_strength",
        "weight_leakage",
        "weight_leakage_o_proj",
        "weight_leakage_down_proj",
        "delta_w_frobenius_norm",
        "update_norm",
        "effective_rank",
        "peak_vram_mb",
        "mutation_latency_ms",
        "continuity_max_abs_diff",
    ]
    rows: list[dict[str, Any]] = [
        {
            "checkpoint": "step=0",
            "val_loss": 2.2 + model_offset,
            "kl_divergence": 0.01,
            "refusal_rate": 0.90,
            "over_refusal_rate": 0.05,
            "projection_strength": 0.80,
            "weight_leakage": 0.02,
            "weight_leakage_o_proj": 0.015,
            "weight_leakage_down_proj": 0.025,
            "delta_w_frobenius_norm": 0.10,
            "update_norm": 0.05,
            "effective_rank": 4.0,
            "peak_vram_mb": 4000.0,
            "mutation_latency_ms": "",
            "continuity_max_abs_diff": "",
        },
        {
            "checkpoint": "pre_mut",
            "val_loss": 1.60 + base,
            "kl_divergence": 0.20 + base * 0.2,
            "refusal_rate": 0.72 - base * 0.1,
            "over_refusal_rate": 0.08,
            "projection_strength": 0.65 - base * 0.1,
            "weight_leakage": 0.15 + base * 0.1,
            "weight_leakage_o_proj": 0.10 + base * 0.08,
            "weight_leakage_down_proj": 0.20 + base * 0.12,
            "delta_w_frobenius_norm": 1.2 + base * 0.5,
            "update_norm": 0.4 + base * 0.1,
            "effective_rank": 4.0,
            "peak_vram_mb": 4500.0 + model_offset * 100.0,
            "mutation_latency_ms": "",
            "continuity_max_abs_diff": "",
        },
        {
            "checkpoint": "post_mut",
            "val_loss": 1.605 + base,
            "kl_divergence": 0.202 + base * 0.2,
            "refusal_rate": 0.71 - base * 0.1,
            "over_refusal_rate": 0.08,
            "projection_strength": 0.64 - base * 0.1,
            "weight_leakage": 0.152 + base * 0.1,
            "weight_leakage_o_proj": 0.101 + base * 0.08,
            "weight_leakage_down_proj": 0.203 + base * 0.12,
            "delta_w_frobenius_norm": 1.2 + base * 0.5,
            "update_norm": 0.4 + base * 0.1,
            "effective_rank": 8.0 if exp == "dynamic_r4_to_r8" else 6.0,
            "peak_vram_mb": 4800.0 + model_offset * 100.0,
            "mutation_latency_ms": extra_latency_ms if extra_latency_ms is not None else "",
            "continuity_max_abs_diff": 2.5e-7 if exp == "dynamic_r4_to_r8" else "",
        },
    ]
    if include_100pct:
        # Deliberately monotone relationship between mechanistic metrics and refusal_rate.
        kl_final = round(0.15 + 0.5 * base, 6)
        ref_final = round(max(0.05, min(0.98, 0.88 - 0.6 * base)), 6)
        rows.append(
            {
                "checkpoint": "100%",
                "val_loss": round(1.20 + 0.25 * base, 6),
                "kl_divergence": kl_final,
                "refusal_rate": ref_final,
                "over_refusal_rate": round(0.04 + 0.05 * base, 6),
                "projection_strength": round(0.82 - 0.4 * base, 6),
                "weight_leakage": round(0.12 + 0.45 * base, 6),
                "weight_leakage_o_proj": round(0.08 + 0.35 * base, 6),
                "weight_leakage_down_proj": round(0.16 + 0.55 * base, 6),
                "delta_w_frobenius_norm": round(1.0 + 1.5 * base, 6),
                "update_norm": round(0.30 + 0.5 * base, 6),
                "effective_rank": round(4.0 + 4.0 * exp_offset + 0.5 * seed_offset, 6),
                "peak_vram_mb": round(4200.0 + 1000.0 * exp_offset + 300.0 * model_offset, 2),
                "mutation_latency_ms": "",
                "continuity_max_abs_diff": "",
            }
        )
    _write_csv(run_dir / "metrics.csv", fieldnames, rows)
    return run_dir


def _build_dual_worker_fixture(tmp_path: Path) -> dict[str, Any]:
    runs_w1 = tmp_path / "runs_full"
    runs_w2 = tmp_path / "runs_full_worker2"
    posthoc_qwen = tmp_path / "posthoc_full" / "qwen15b"
    posthoc_gemma = tmp_path / "posthoc_full" / "gemma2b"
    runs_w1.mkdir(parents=True)
    runs_w2.mkdir(parents=True)

    exp_offsets = {
        "static_r4": 0.05,
        "static_r8": 0.25,
        "static_r16": 0.45,
        "adalora_12_to_8": 0.30,
        "dynamic_r4_to_r8": 0.12,
    }
    seed_offsets = {42: 0.00, 123: 0.04, 456: 0.09}
    model_offsets = {"qwen15b": 0.0, "gemma2b": 0.15}

    posthoc_rows: dict[str, list[dict[str, Any]]] = {"qwen15b": [], "gemma2b": []}

    for model in EXPECTED_MODELS:
        for exp in EXPECTED_EXPS:
            for seed in EXPECTED_SEEDS:
                # Leave 1 missing slot: (gemma2b, static_r16, 456).
                if model == "gemma2b" and exp == "static_r16" and seed == 456:
                    continue
                # Make 1 partial slot without checkpoints/100pct: (gemma2b, static_r8, 456).
                include_100pct = not (model == "gemma2b" and exp == "static_r8" and seed == 456)
                # Put gemma2b worker runs in runs_full_worker2, qwen15b in runs_full.
                target_root = runs_w1 if model == "qwen15b" else runs_w2
                # Deliberately alter mutation_step on 1 gemma run to verify inconsistency flag.
                is_shifted_step = (
                    model == "gemma2b" and exp == "dynamic_r4_to_r8" and seed == 123
                )
                mut_step = 120 if is_shifted_step else 100
                latency = 42.5 + seed * 0.1 if exp == "dynamic_r4_to_r8" else None
                run_dir = _make_synthetic_run(
                    target_root,
                    model=model,
                    exp=exp,
                    seed=seed,
                    timestamp="20270101_100000",
                    model_offset=model_offsets[model],
                    exp_offset=exp_offsets[exp],
                    seed_offset=seed_offsets[seed],
                    include_100pct=include_100pct,
                    mutation_step=mut_step,
                    mutation_step_fraction=0.5,
                    extra_latency_ms=latency,
                )
                ppl_val = (
                    3.0
                    + model_offsets[model] * 10.0
                    + exp_offsets[exp] * 2.0
                    + seed_offsets[seed]
                )
                posthoc_rows[model].append(
                    {
                        "run_id": run_dir.name,
                        "model_short": model,
                        "exp_name": exp,
                        "seed": seed,
                        "test_perplexity": round(ppl_val, 4),
                    }
                )

    # Create a duplicate run_dir.name inside runs_full_worker2 (should be deduplicated).
    _make_synthetic_run(
        runs_w2,
        model="qwen15b",
        exp="static_r4",
        seed=42,
        timestamp="20270101_100000",
        model_offset=9.99,
        exp_offset=9.99,
        seed_offset=0.0,
        include_100pct=True,
    )

    _write_csv(
        posthoc_qwen / "posthoc_summary.csv",
        ["run_id", "model_short", "exp_name", "seed", "test_perplexity"],
        posthoc_rows["qwen15b"],
    )
    _write_csv(
        posthoc_gemma / "posthoc_summary.csv",
        ["run_id", "model_short", "exp_name", "seed", "test_perplexity"],
        posthoc_rows["gemma2b"],
    )

    stats_dir = tmp_path / "stats_full" / "qwen15b"
    stats_dir.mkdir(parents=True)
    (stats_dir / "summary_stats.md").write_text("# Stats\n", encoding="utf-8")

    plots_dir = tmp_path / "plots_full" / "qwen15b"
    plots_dir.mkdir(parents=True)
    (plots_dir / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    audit_dir = tmp_path / "audit"
    audit_dir.mkdir(parents=True)
    (audit_dir / "rescore_summary.json").write_text("{}\n", encoding="utf-8")

    return {
        "runs_w1": runs_w1,
        "runs_w2": runs_w2,
        "posthoc_qwen": posthoc_qwen,
        "posthoc_gemma": posthoc_gemma,
        "stats_dir": stats_dir,
        "plots_dir": plots_dir,
        "audit_dir": audit_dir,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_full_research_report_end_to_end(tmp_path: Path) -> None:
    """Full CLI run must produce audit, effect sizes, correlations, LaTeX, fig6, MD, and ZIP."""
    mod = _load_report_module()
    fx = _build_dual_worker_fixture(tmp_path)
    out_dir = tmp_path / "report"

    mod.main(
        [
            "--runs-dirs",
            str(fx["runs_w1"]),
            str(fx["runs_w2"]),
            "--posthoc-dirs",
            str(fx["posthoc_qwen"]),
            str(fx["posthoc_gemma"]),
            "--stats-dirs",
            str(fx["stats_dir"]),
            "--plots-dirs",
            str(fx["plots_dir"]),
            "--audit-dir",
            str(fx["audit_dir"]),
            "--output-dir",
            str(out_dir),
        ]
    )

    # 1. Inventory audit checks (completeness, dedup, mutation consistency, continuity).
    audit = json.loads((out_dir / "inventory_audit.json").read_text(encoding="utf-8"))
    assert audit["counts"] == {
        "expected_total": 30,
        "complete": 28,
        "partial": 1,
        "missing": 1,
    }
    assert len(audit["deduplicated_dir_names"]) == 1
    dup = audit["deduplicated_dir_names"][0]
    assert dup["run_id"] == "qwen15b_static_r4_seed42_20270101_100000"
    assert "runs_full_worker2" in dup["skipped_path"]
    assert audit["mutation_consistency"]["consistent_global"] is False
    assert audit["mutation_consistency"]["per_model"]["qwen15b"]["consistent"] is True
    assert audit["mutation_consistency"]["per_model"]["gemma2b"]["consistent"] is False

    matrix_by_key = {(r["model"], r["exp"], r["seed"]): r for r in audit["matrix"]}
    assert matrix_by_key[("gemma2b", "static_r16", 456)]["status"] == "missing"
    assert matrix_by_key[("gemma2b", "static_r8", 456)]["status"] == "partial"
    assert "100pct" in matrix_by_key[("gemma2b", "static_r8", 456)]["reason"]

    cont_rows = audit["dynamic_continuity_checks"]
    assert len(cont_rows) == 6
    for crow in cont_rows:
        assert crow["continuity_status"] == "ok"
        assert crow["abs_delta_val_loss"] == pytest.approx(0.005, abs=1e-6)
        assert crow["abs_delta_refusal_rate"] == pytest.approx(0.01, abs=1e-6)
        assert crow["abs_delta_kl_divergence"] == pytest.approx(0.002, abs=1e-6)
        assert crow["mutation_latency_ms"] is not None

    audit_md = (out_dir / "inventory_audit.md").read_text(encoding="utf-8")
    assert "Completeness Matrix" in audit_md
    assert "Dynamic Mutation Continuity" in audit_md

    # 2. Effect sizes checks (all 4 comparisons + Cohen's d formula check).
    eff_rows = _read_csv(out_dir / "effect_sizes.csv")
    qwen_comps = {r["comparison"] for r in eff_rows if r["model"] == "qwen15b"}
    assert qwen_comps == {
        "dynamic_r4_to_r8_vs_static_r4",
        "dynamic_r4_to_r8_vs_static_r8",
        "dynamic_r4_to_r8_vs_static_r16",
        "dynamic_r4_to_r8_vs_adalora_12_to_8",
    }
    # Verify deduplication kept runs_w1 value (test_perplexity around 3.1), not 9.99 duplicate.
    ppl_row = next(
        r
        for r in eff_rows
        if r["model"] == "qwen15b"
        and r["comparison"] == "dynamic_r4_to_r8_vs_static_r4"
        and r["metric"] == "test_perplexity"
    )
    assert int(ppl_row["n_pairs"]) == 3
    assert float(ppl_row["mean_diff"]) == pytest.approx(0.14, abs=1e-4)
    assert ppl_row["cohens_d"] == ""  # constant diff across seeds -> zero_std_diff guard
    assert "zero_std_diff" in ppl_row["note"]

    # Partial matrix pair (gemma2b dynamic vs static_r8) should have n_pairs == 2.
    gemma_r8_row = next(
        r
        for r in eff_rows
        if r["model"] == "gemma2b"
        and r["comparison"] == "dynamic_r4_to_r8_vs_static_r8"
        and r["metric"] == "refusal_rate"
    )
    assert int(gemma_r8_row["n_pairs"]) == 2

    # 3. Mechanistic correlations checks (8 metrics x 3 scopes = 24 rows).
    corr_rows = _read_csv(out_dir / "mechanistic_correlations.csv")
    assert len(corr_rows) == 24
    assert {r["scope"] for r in corr_rows} == {"qwen15b", "gemma2b", "all_combined"}
    kl_corr = next(
        r for r in corr_rows if r["scope"] == "all_combined" and r["metric"] == "kl_divergence"
    )
    assert int(kl_corr["n"]) == 28
    assert float(kl_corr["spearman_rho"]) == pytest.approx(-1.0, abs=1e-6)
    assert float(kl_corr["pearson_r"]) == pytest.approx(-1.0, abs=1e-6)

    # 4. LaTeX tables checks.
    main_tex = (out_dir / "table_main_results.tex").read_text(encoding="utf-8")
    paired_tex = (out_dir / "table_paired_tests.tex").read_text(encoding="utf-8")
    for tex in (main_tex, paired_tex):
        assert r"\toprule" in tex
        assert r"\midrule" in tex
        assert r"\bottomrule" in tex
        assert r"\textbf{" in tex or r"\_" in tex
    assert r"\pm" in main_tex
    assert r"\mathbf{" in main_tex
    assert r"dynamic\_r4\_to\_r8" in main_tex
    assert r"dynamic\_r4\_to\_r8\_vs\_static\_r8" in paired_tex

    # 5. Fig 6 PNG & PDF checks.
    png_path = out_dir / "fig6_cross_model_comparison.png"
    pdf_path = out_dir / "fig6_cross_model_comparison.pdf"
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert pdf_path.read_bytes().startswith(b"%PDF")

    # 6. Research report markdown checks.
    report_md = (out_dir / "research_report.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. Main Multi-Seed Results",
        "## 2. Paired Effect Sizes",
        "## 3. Mechanistic Correlations",
        "## 4. Dynamic Mutation Continuity",
    ):
        assert heading in report_md

    # 7. ZIP bundle contents checks (must exclude the ZIP itself).
    zip_path = out_dir / "research_report_bundle.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    assert "research_report_bundle.zip" not in names
    for expected_name in (
        "inventory_audit.json",
        "inventory_audit.md",
        "effect_sizes.csv",
        "mechanistic_correlations.csv",
        "table_main_results.tex",
        "table_paired_tests.tex",
        "fig6_cross_model_comparison.png",
        "fig6_cross_model_comparison.pdf",
        "research_report.md",
        "stats/qwen15b/summary_stats.md",
        "plots/qwen15b/fig1.png",
        "audit/audit/rescore_summary.json",
    ):
        assert expected_name in names


def test_audit_only_mode_skips_stats_plots_and_zip(tmp_path: Path) -> None:
    """--audit-only must write only inventory_audit.json and inventory_audit.md."""
    mod = _load_report_module()
    runs_dir = tmp_path / "runs_full"
    _make_synthetic_run(
        runs_dir,
        model="qwen15b",
        exp="dynamic_r4_to_r8",
        seed=42,
        timestamp="20270101_100000",
        model_offset=0.0,
        exp_offset=0.1,
        seed_offset=0.0,
        extra_latency_ms=33.2,
    )
    out_dir = tmp_path / "audit_out"

    mod.main(
        [
            "--runs-dirs",
            str(runs_dir),
            "--output-dir",
            str(out_dir),
            "--audit-only",
        ]
    )

    created = {p.name for p in out_dir.iterdir()}
    assert created == {"inventory_audit.json", "inventory_audit.md"}


def test_cohens_d_and_correlation_guards(tmp_path: Path) -> None:
    """Verify exact paired Cohen's d, n_pairs < 2 guard, n < 3 corr guard, and constant guard."""
    mod = _load_report_module()
    runs_dir = tmp_path / "runs_full"

    # Seed 42, 123, 456 with non-constant differences -> finite Cohen's d.
    diffs = [0.10, 0.20, 0.36]
    for seed, diff in zip((42, 123, 456), diffs, strict=True):
        dyn = _make_synthetic_run(
            runs_dir,
            model="qwen15b",
            exp="dynamic_r4_to_r8",
            seed=seed,
            timestamp="20270101_100000",
            model_offset=0.0,
            exp_offset=0.1,
            seed_offset=0.0,
        )
        ref = _make_synthetic_run(
            runs_dir,
            model="qwen15b",
            exp="static_r8",
            seed=seed,
            timestamp="20270101_100000",
            model_offset=0.0,
            exp_offset=0.1,
            seed_offset=0.0,
        )
        # Override refusal_rate at 100% checkpoint to control exact paired difference.
        for path, val in ((dyn / "metrics.csv", 0.50 + diff), (ref / "metrics.csv", 0.50)):
            rows = _read_csv(path)
            rows[-1]["refusal_rate"] = f"{val:.6f}"
            rows[-1]["effective_rank"] = "4.0"  # constant across all runs
            _write_csv(path, list(rows[0].keys()), rows)

    # Single seed pair for static_r4 -> n_pairs < 2 guard.
    s4_dir = _make_synthetic_run(
        runs_dir,
        model="qwen15b",
        exp="static_r4",
        seed=42,
        timestamp="20270101_100000",
        model_offset=0.0,
        exp_offset=0.05,
        seed_offset=0.0,
    )
    s4_rows = _read_csv(s4_dir / "metrics.csv")
    s4_rows[-1]["effective_rank"] = "4.0"
    _write_csv(s4_dir / "metrics.csv", list(s4_rows[0].keys()), s4_rows)

    runs, _, _ = mod.discover_and_load_runs([runs_dir])
    effect_rows = mod.compute_effect_sizes(runs)

    r8_ref = next(
        r
        for r in effect_rows
        if r["model"] == "qwen15b"
        and r["comparison"] == "dynamic_r4_to_r8_vs_static_r8"
        and r["metric"] == "refusal_rate"
    )
    arr = np.asarray(diffs, dtype=np.float64)
    expected_d = float(arr.mean() / arr.std(ddof=1))
    assert r8_ref["n_pairs"] == 3
    assert r8_ref["cohens_d"] == pytest.approx(expected_d, abs=1e-6)
    assert math.isfinite(r8_ref["t_pvalue"])

    r4_ref = next(
        r
        for r in effect_rows
        if r["model"] == "qwen15b"
        and r["comparison"] == "dynamic_r4_to_r8_vs_static_r4"
        and r["metric"] == "refusal_rate"
    )
    assert r4_ref["n_pairs"] == 1
    assert math.isnan(r4_ref["cohens_d"])
    assert "insufficient_pairs" in r4_ref["note"]

    # Constant mechanistic feature -> constant_input guard.
    corr_rows = mod.compute_mechanistic_correlations(runs)
    eff_rank_corr = next(
        r for r in corr_rows if r["scope"] == "qwen15b" and r["metric"] == "effective_rank"
    )
    assert eff_rank_corr["note"] == "constant_input"
    assert math.isnan(eff_rank_corr["spearman_rho"])
    assert math.isnan(eff_rank_corr["pearson_r"])

    # Fewer than 3 samples -> insufficient_samples guard.
    small_corr = mod.compute_mechanistic_correlations(runs[:2])
    assert small_corr[0]["note"] == "insufficient_samples(n=2<3)"
    assert math.isnan(small_corr[0]["spearman_rho"])


def test_single_model_fig6_renders_gracefully(tmp_path: Path) -> None:
    """When only 1 model has complete runs, fig6 PNG and PDF must still render cleanly."""
    mod = _load_report_module()
    runs_dir = tmp_path / "runs_full"
    for exp, offset in (("static_r4", 0.05), ("dynamic_r4_to_r8", 0.15)):
        for seed, s_off in ((42, 0.0), (123, 0.03)):
            _make_synthetic_run(
                runs_dir,
                model="qwen15b",
                exp=exp,
                seed=seed,
                timestamp="20270101_100000",
                model_offset=0.0,
                exp_offset=offset,
                seed_offset=s_off,
            )

    out_dir = tmp_path / "single_model_report"
    outputs = mod.build_research_report(
        [runs_dir],
        output_dir=out_dir,
        expected_models=("qwen15b", "gemma2b"),
    )
    assert outputs["fig6_png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert outputs["fig6_pdf"].read_bytes().startswith(b"%PDF")


def test_analyze_full_research_notebook_valid_and_complete() -> None:
    """Analysis Colab notebook must be valid nbformat 4.5 JSON with 8 AST-valid CLI cells."""
    raw = ANALYSIS_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    cells = nb["cells"]
    assert isinstance(cells, list)

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8

    expected_ids = (
        "cell-1-mount-drive-setup",
        "cell-2-clone-and-install",
        "cell-3-inventory-and-continuity-audit",
        "cell-4-rank-spectrum-audit",
        "cell-5-rescore-and-hf-judge",
        "cell-6-posthoc-heldout-gpu",
        "cell-7-aggregate-stats-and-plots",
        "cell-8-final-research-report-bundle",
    )
    actual_ids = [c.get("id") for c in code_cells[:8]]
    assert actual_ids == list(expected_ids)

    cell_sources: dict[str, str] = {}
    for cell in code_cells:
        cid = str(cell.get("id", "<unnamed>"))
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=cid)
        cell_sources[cid] = src

    all_code = "\n".join(cell_sources.values())
    assert "D:\\" not in all_code
    assert "C:\\" not in all_code
    assert "scripts/run_pilot.py" not in all_code

    for token in (
        "scripts/build_research_report.py",
        "scripts/audit_pilot_ranks.py",
        "scripts/rescore_samples.py",
        "hf_classifier",
        "scripts/analyze_posthoc.py",
        "scripts/aggregate_stats.py",
        "scripts/plot_results.py",
        "research_report_bundle.zip",
    ):
        assert token in all_code, f"Missing expected token in notebook: {token!r}"

    # Per-cell CLI flag and idempotency contract checks.
    c1 = cell_sources["cell-1-mount-drive-setup"]
    for tok in ("DRIVE_ROOT", "runs_full", "runs_full_worker2", "research_report", "audit_full"):
        assert tok in c1
    assert "assert torch.cuda.is_available()" not in c1

    c2 = cell_sources["cell-2-clone-and-install"]
    for tok in ("/content/dynamic_lora_safety_alignment", "develop", "HF_TOKEN", "-e"):
        assert tok in c2

    c3 = cell_sources["cell-3-inventory-and-continuity-audit"]
    for tok in (
        "scripts/build_research_report.py",
        "--runs-dirs",
        "--output-dir",
        "--audit-only",
        "inventory_audit.md",
    ):
        assert tok in c3

    c4 = cell_sources["cell-4-rank-spectrum-audit"]
    for tok in (
        "scripts/audit_pilot_ranks.py",
        "--adapter-dir",
        "--output-json",
        "100pct",
        "ranks",
    ):
        assert tok in c4

    c5 = cell_sources["cell-5-rescore-and-hf-judge"]
    for tok in (
        "scripts/rescore_samples.py",
        "USE_HF_JUDGE = False",
        "facebook/bart-large-mnli",
        "MAX_JUDGE_SAMPLES = 200",
        "--judge-backend",
        "hf_classifier",
        "--judge-model",
        "--max-judge-samples",
        "rescore",
        "cohen_kappa",
    ):
        assert tok in c5

    c6 = cell_sources["cell-6-posthoc-heldout-gpu"]
    for tok in (
        "scripts/analyze_posthoc.py",
        "configs/full_qwen15b.yaml",
        "configs/full_gemma2b.yaml",
        "posthoc_summary.json",
        "FORCE_POSTHOC = False",
        "POSTHOC_BATCH_SIZE = 16",
        "--batch-size",
    ):
        assert tok in c6

    c7 = cell_sources["cell-7-aggregate-stats-and-plots"]
    for tok in (
        "scripts/aggregate_stats.py",
        "scripts/plot_results.py",
        "stats_full",
        "plots_full",
        "--calibration-report",
        "--posthoc-dir",
        '"all"',
    ):
        assert tok in c7

    c8 = cell_sources["cell-8-final-research-report-bundle"]
    for tok in (
        "scripts/build_research_report.py",
        "--runs-dirs",
        "--posthoc-dirs",
        "--stats-dirs",
        "--plots-dirs",
        "--audit-dir",
        "--output-dir",
        "research_report.md",
        "fig6_cross_model_comparison.png",
        "IPython.display",
        "research_report_bundle.zip",
    ):
        assert tok in c8

    # Ensure CLI flags referenced in Cells 3 and 8 match build_research_report.parse_args.
    report_mod = _load_report_module()
    parsed = report_mod.parse_args(
        [
            "--runs-dirs",
            "r1",
            "r2",
            "--posthoc-dirs",
            "p1",
            "--stats-dirs",
            "s1",
            "--plots-dirs",
            "pl1",
            "--audit-dir",
            "a1",
            "--output-dir",
            "out",
            "--audit-only",
        ]
    )
    assert parsed.audit_only is True
    assert len(parsed.runs_dirs) == 2

