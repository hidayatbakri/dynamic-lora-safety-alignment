"""Aggregate multi-model experiment results into publication-ready reports and bundles."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import sys
import warnings
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # type: ignore[import-untyped]  # noqa: E402

LOGGER = logging.getLogger("build_research_report")

_AGG_STATS_PATH = Path(__file__).resolve().parent / "aggregate_stats.py"


def _load_aggregate_stats_module() -> ModuleType:
    module_name = "_dynamic_lora_aggregate_stats"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, _AGG_STATS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load helper module from '{_AGG_STATS_PATH}'.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_AGG = _load_aggregate_stats_module()

PRIMARY_METRICS: tuple[str, ...] = tuple(_AGG.PRIMARY_METRICS)
EXPERIMENT_ORDER: tuple[str, ...] = tuple(_AGG.EXPERIMENT_ORDER)

DEFAULT_EXPECTED_MODELS: tuple[str, ...] = ("qwen15b", "gemma2b")
DEFAULT_EXPECTED_EXPS: tuple[str, ...] = EXPERIMENT_ORDER
DEFAULT_EXPECTED_SEEDS: tuple[int, ...] = (42, 123, 456)

REPORT_PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("dynamic_r4_to_r8", "static_r4"),
    ("dynamic_r4_to_r8", "static_r8"),
    ("dynamic_r4_to_r8", "static_r16"),
    ("dynamic_r4_to_r8", "adalora_12_to_8"),
)

EFFECT_SIZE_METRICS: tuple[str, ...] = (
    *PRIMARY_METRICS,
    "val_loss",
    "weight_leakage_o_proj",
    "weight_leakage_down_proj",
)

MECHANISTIC_METRICS: tuple[str, ...] = (
    "kl_divergence",
    "delta_w_frobenius_norm",
    "update_norm",
    "weight_leakage",
    "weight_leakage_o_proj",
    "weight_leakage_down_proj",
    "projection_strength",
    "effective_rank",
)

LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "test_perplexity",
        "val_loss",
        "kl_divergence",
        "over_refusal_rate",
        "weight_leakage",
        "weight_leakage_o_proj",
        "weight_leakage_down_proj",
        "peak_vram_mb",
    }
)

EFFECT_CSV_FIELDNAMES: tuple[str, ...] = (
    "model",
    "comparison",
    "exp_a",
    "exp_b",
    "metric",
    "n_pairs",
    "mean_a",
    "mean_b",
    "mean_diff",
    "std_diff",
    "cohens_d",
    "t_stat",
    "t_pvalue",
    "wilcoxon_stat",
    "wilcoxon_pvalue",
    "note",
)

CORR_CSV_FIELDNAMES: tuple[str, ...] = (
    "scope",
    "metric",
    "target",
    "n",
    "spearman_rho",
    "spearman_pvalue",
    "pearson_r",
    "pearson_pvalue",
    "note",
)

OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",  # Blue
    "#D55E00",  # Vermillion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#000000",  # Black
)
EXPERIMENT_LABELS: dict[str, str] = {
    "static_r4": "Static r=4",
    "static_r8": "Static r=8",
    "static_r16": "Static r=16",
    "adalora_12_to_8": "AdaLoRA (12->8)",
    "dynamic_r4_to_r8": "Dynamic r=4->8",
}
EXPERIMENT_COLORS: dict[str, str] = {
    "static_r4": OKABE_ITO_PALETTE[0],
    "static_r8": OKABE_ITO_PALETTE[4],
    "static_r16": OKABE_ITO_PALETTE[3],
    "adalora_12_to_8": OKABE_ITO_PALETTE[2],
    "dynamic_r4_to_r8": OKABE_ITO_PALETTE[1],
}
MODEL_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")
MODEL_LABELS: dict[str, str] = {
    "qwen15b": "Qwen2.5-1.5B",
    "gemma2b": "Gemma-2-2B",
}


@dataclass(frozen=True)
class DiscoveredRun:
    """Rich per-run metadata, metrics, and completion status for report generation."""

    run_id: str
    run_dir: Path
    source_root: Path
    model: str
    exp: str
    seed: int | None
    has_100pct_ckpt: bool
    has_metrics_file: bool
    status: str  # "complete" | "partial"
    reason: str
    mutation_step: int | None
    mutation_step_fraction: float | None
    metadata: dict[str, Any]
    metric_rows: list[dict[str, Any]]
    metrics: dict[str, float]
    test_ppl_source: str


@dataclass(frozen=True)
class PosthocBundle:
    """Loaded post-hoc lookup tables paired with an optional model directory hint."""

    source_dir: Path
    model_hint: str | None
    by_run_id: dict[str, dict[str, Any]]
    by_exp_seed: dict[tuple[str, int], list[dict[str, Any]]]


def _parse_float(value: Any) -> float | None:
    parsed: float | None = _AGG._parse_float(value)
    return parsed


def _parse_int(value: Any) -> int | None:
    parsed: int | None = _AGG._parse_int(value)
    return parsed


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    payload: dict[str, Any] | None = _AGG._read_json_dict(path)
    return payload


def _read_run_metrics_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = _AGG._read_run_metrics_rows(run_dir)
    return rows


def _parse_run_identity(
    run_dir: Path,
    metadata: dict[str, Any] | None,
) -> tuple[str, str, int | None]:
    model, exp, seed = _AGG.parse_run_identity(run_dir, metadata)
    return (str(model), str(exp), seed if isinstance(seed, int) else None)


def _select_final_row(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    selected: dict[str, Any] | None = _AGG._select_final_row(rows)
    return selected


def _exp_sort_key(exp: str) -> tuple[int, str]:
    try:
        return (EXPERIMENT_ORDER.index(exp), exp)
    except ValueError:
        return (len(EXPERIMENT_ORDER), exp)


def _parse_csv_tokens(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _parse_csv_ints(raw: str) -> list[int]:
    values: list[int] = []
    for tok in _parse_csv_tokens(raw):
        try:
            values.append(int(tok))
        except ValueError as exc:
            raise ValueError(f"Expected integer seed value in '{raw}', got '{tok}'.") from exc
    return values


def _load_posthoc_bundles(
    posthoc_dirs: Sequence[Path],
    expected_models: Sequence[str],
) -> list[PosthocBundle]:
    expected_set = set(expected_models)
    bundles: list[PosthocBundle] = []
    for posthoc_dir in posthoc_dirs:
        if not posthoc_dir.is_dir():
            LOGGER.warning("Skipping missing --posthoc-dir: '%s'.", posthoc_dir)
            continue
        by_run_id, by_exp_seed = _AGG._load_posthoc_lookup(posthoc_dir)
        model_hint = posthoc_dir.name if posthoc_dir.name in expected_set else None
        bundles.append(
            PosthocBundle(
                source_dir=posthoc_dir,
                model_hint=model_hint,
                by_run_id=by_run_id,
                by_exp_seed=by_exp_seed,
            )
        )
    return bundles


def _match_posthoc_across_bundles(
    run_id: str,
    model: str,
    exp: str,
    seed: int | None,
    bundles: Sequence[PosthocBundle],
) -> dict[str, Any] | None:
    for bundle in bundles:
        if bundle.model_hint is not None and model != "unknown" and bundle.model_hint != model:
            continue
        if run_id in bundle.by_run_id:
            return bundle.by_run_id[run_id]

    for bundle in bundles:
        if bundle.model_hint is not None and model != "unknown" and bundle.model_hint != model:
            continue
        matched: dict[str, Any] | None = _AGG._match_posthoc_row(
            run_id,
            model,
            exp,
            seed,
            bundle.by_run_id,
            bundle.by_exp_seed,
        )
        if matched is not None:
            return matched
    return None


def _extract_run_metrics(
    run_id: str,
    model: str,
    exp: str,
    seed: int | None,
    metric_rows: Sequence[dict[str, Any]],
    posthoc_bundles: Sequence[PosthocBundle],
) -> tuple[dict[str, float], str]:
    final_row = _select_final_row(metric_rows) or {}
    metrics: dict[str, float] = {}

    metric_cols = (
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
    )
    for col in metric_cols:
        val = _parse_float(final_row.get(col))
        if val is not None:
            metrics[col] = val

    peak_candidates = [
        parsed
        for row in metric_rows
        if (parsed := _parse_float(row.get("peak_vram_mb"))) is not None
    ]
    if peak_candidates:
        metrics["peak_vram_mb"] = max(peak_candidates)

    posthoc_row = _match_posthoc_across_bundles(run_id, model, exp, seed, posthoc_bundles)
    test_ppl_source = "missing"
    if posthoc_row is not None:
        post_ppl = _parse_float(posthoc_row.get("test_perplexity"))
        if post_ppl is not None:
            metrics["test_perplexity"] = post_ppl
            test_ppl_source = "posthoc"
        if "refusal_rate" not in metrics:
            fb_ref = _parse_float(posthoc_row.get("final_refusal_rate"))
            if fb_ref is not None:
                metrics["refusal_rate"] = fb_ref
        if "over_refusal_rate" not in metrics:
            fb_over = _parse_float(posthoc_row.get("final_over_refusal_rate"))
            if fb_over is not None:
                metrics["over_refusal_rate"] = fb_over
        if "peak_vram_mb" not in metrics:
            fb_vram = _parse_float(posthoc_row.get("peak_vram_mb"))
            if fb_vram is not None:
                metrics["peak_vram_mb"] = fb_vram

    if "test_perplexity" not in metrics:
        fallback_ppl = _parse_float(final_row.get("val_perplexity"))
        if fallback_ppl is None:
            fallback_ppl = _parse_float(final_row.get("perplexity"))
        if fallback_ppl is None:
            val_loss = metrics.get("val_loss")
            if val_loss is not None:
                try:
                    exp_loss = math.exp(val_loss)
                    fallback_ppl = exp_loss if math.isfinite(exp_loss) else None
                except OverflowError:
                    fallback_ppl = None
        if fallback_ppl is not None:
            metrics["test_perplexity"] = fallback_ppl
            test_ppl_source = "val_fallback"

    return metrics, test_ppl_source


def discover_and_load_runs(
    runs_dirs: Sequence[Path],
    *,
    posthoc_dirs: Sequence[Path] = (),
    expected_models: Sequence[str] = DEFAULT_EXPECTED_MODELS,
) -> tuple[list[DiscoveredRun], list[dict[str, str]], list[str]]:
    """Scan run directories, deduplicate by folder name, and load normalized records."""
    posthoc_bundles = _load_posthoc_bundles(posthoc_dirs, expected_models)
    seen_names: dict[str, Path] = {}
    duplicates: list[dict[str, str]] = []
    skipped_roots: list[str] = []
    discovered: list[DiscoveredRun] = []

    for root in runs_dirs:
        if not root.is_dir():
            LOGGER.warning("Skipping missing --runs-dirs entry: '%s'.", root)
            skipped_roots.append(str(root))
            continue
        for candidate in sorted(root.iterdir()):
            if not candidate.is_dir() or candidate.name.startswith("."):
                continue
            has_metrics_file = (candidate / "metrics.csv").is_file() or (
                candidate / "metrics.jsonl"
            ).is_file()
            has_metadata_file = (candidate / "run_metadata.json").is_file()
            has_100pct_ckpt = (candidate / "checkpoints" / "100pct").is_dir()
            if not (has_metrics_file or has_metadata_file or has_100pct_ckpt):
                continue

            if candidate.name in seen_names:
                duplicates.append(
                    {
                        "run_id": candidate.name,
                        "kept_path": str(seen_names[candidate.name]),
                        "skipped_path": str(candidate),
                    }
                )
                LOGGER.warning(
                    "Duplicate run_dir.name '%s' skipped ('%s'); keeping '%s'.",
                    candidate.name,
                    candidate,
                    seen_names[candidate.name],
                )
                continue
            seen_names[candidate.name] = candidate

            metadata = _read_json_dict(candidate / "run_metadata.json") or {}
            model, exp, seed = _parse_run_identity(candidate, metadata or None)
            metric_rows = _read_run_metrics_rows(candidate)
            metrics, ppl_source = _extract_run_metrics(
                candidate.name, model, exp, seed, metric_rows, posthoc_bundles
            )

            reasons: list[str] = []
            if not has_100pct_ckpt:
                reasons.append("missing checkpoints/100pct")
            if not has_metrics_file:
                reasons.append("missing metrics file")
            status = "complete" if not reasons else "partial"

            mutation_step = _parse_int(metadata.get("mutation_step"))
            mutation_frac = _parse_float(metadata.get("mutation_step_fraction"))
            if mutation_frac is None:
                mutation_frac = _parse_float(metadata.get("mutation_frac"))

            discovered.append(
                DiscoveredRun(
                    run_id=candidate.name,
                    run_dir=candidate,
                    source_root=root,
                    model=model,
                    exp=exp,
                    seed=seed,
                    has_100pct_ckpt=has_100pct_ckpt,
                    has_metrics_file=has_metrics_file,
                    status=status,
                    reason="; ".join(reasons),
                    mutation_step=mutation_step,
                    mutation_step_fraction=mutation_frac,
                    metadata=metadata,
                    metric_rows=metric_rows,
                    metrics=metrics,
                    test_ppl_source=ppl_source,
                )
            )

    discovered.sort(
        key=lambda r: (
            r.model,
            _exp_sort_key(r.exp),
            r.seed if r.seed is not None else -1,
            r.run_id,
        )
    )
    return discovered, duplicates, skipped_roots


def _find_checkpoint_row(
    rows: Sequence[dict[str, Any]],
    checkpoint_name: str,
) -> dict[str, Any] | None:
    for row in reversed(rows):
        if str(row.get("checkpoint", "")).strip() == checkpoint_name:
            return dict(row)
    return None


def _abs_delta(pre_val: float | None, post_val: float | None) -> float | None:
    if pre_val is None or post_val is None:
        return None
    return abs(post_val - pre_val)


def build_inventory_audit(
    runs: Sequence[DiscoveredRun],
    duplicates: Sequence[dict[str, str]],
    skipped_roots: Sequence[str],
    *,
    expected_models: Sequence[str],
    expected_exps: Sequence[str],
    expected_seeds: Sequence[int],
) -> tuple[dict[str, Any], list[DiscoveredRun]]:
    """Build completeness matrix, mutation consistency checks, and continuity table."""
    by_slot: dict[tuple[str, str, int], list[DiscoveredRun]] = defaultdict(list)
    expected_slots = {
        (m, e, s) for m in expected_models for e in expected_exps for s in expected_seeds
    }
    unexpected_runs: list[dict[str, Any]] = []
    selected_complete_runs: list[DiscoveredRun] = []

    for run in runs:
        if run.seed is not None and (run.model, run.exp, run.seed) in expected_slots:
            by_slot[(run.model, run.exp, run.seed)].append(run)
        else:
            unexpected_runs.append(
                {
                    "run_id": run.run_id,
                    "run_dir": str(run.run_dir),
                    "model": run.model,
                    "exp": run.exp,
                    "seed": run.seed,
                    "status": run.status,
                }
            )
            if run.status == "complete":
                selected_complete_runs.append(run)

    matrix_rows: list[dict[str, Any]] = []
    slot_collisions: list[dict[str, Any]] = []
    counts = {"expected_total": 0, "complete": 0, "partial": 0, "missing": 0}

    for model in expected_models:
        for exp in expected_exps:
            for seed in expected_seeds:
                counts["expected_total"] += 1
                candidates = by_slot.get((model, exp, seed), [])
                if not candidates:
                    counts["missing"] += 1
                    matrix_rows.append(
                        {
                            "model": model,
                            "exp": exp,
                            "seed": seed,
                            "status": "missing",
                            "run_id": "",
                            "run_dir": "",
                            "has_100pct_ckpt": False,
                            "has_metrics_file": False,
                            "mutation_step": None,
                            "mutation_step_fraction": None,
                            "reason": "run directory not found",
                        }
                    )
                    continue

                complete_cands = [c for c in candidates if c.status == "complete"]
                chosen = sorted(complete_cands or candidates, key=lambda c: c.run_id)[0]
                if len(candidates) > 1:
                    slot_collisions.append(
                        {
                            "model": model,
                            "exp": exp,
                            "seed": seed,
                            "chosen_run_id": chosen.run_id,
                            "all_run_ids": [c.run_id for c in candidates],
                        }
                    )
                if chosen.status == "complete":
                    counts["complete"] += 1
                    selected_complete_runs.append(chosen)
                else:
                    counts["partial"] += 1

                matrix_rows.append(
                    {
                        "model": model,
                        "exp": exp,
                        "seed": seed,
                        "status": chosen.status,
                        "run_id": chosen.run_id,
                        "run_dir": str(chosen.run_dir),
                        "has_100pct_ckpt": chosen.has_100pct_ckpt,
                        "has_metrics_file": chosen.has_metrics_file,
                        "mutation_step": chosen.mutation_step,
                        "mutation_step_fraction": chosen.mutation_step_fraction,
                        "reason": chosen.reason,
                    }
                )

    global_steps = sorted({r.mutation_step for r in runs if r.mutation_step is not None})
    global_fracs = sorted(
        {round(r.mutation_step_fraction, 6) for r in runs if r.mutation_step_fraction is not None}
    )
    per_model_consistency: dict[str, dict[str, Any]] = {}
    for model in sorted({r.model for r in runs}):
        m_runs = [r for r in runs if r.model == model]
        m_steps = sorted({r.mutation_step for r in m_runs if r.mutation_step is not None})
        m_fracs = sorted(
            {
                round(r.mutation_step_fraction, 6)
                for r in m_runs
                if r.mutation_step_fraction is not None
            }
        )
        per_model_consistency[model] = {
            "mutation_steps": m_steps,
            "mutation_step_fractions": m_fracs,
            "consistent": len(m_steps) <= 1 and len(m_fracs) <= 1,
            "missing_metadata_runs": [
                r.run_id
                for r in m_runs
                if r.mutation_step is None or r.mutation_step_fraction is None
            ],
        }

    mutation_consistency = {
        "global_mutation_steps": global_steps,
        "global_mutation_step_fractions": global_fracs,
        "consistent_global": len(global_steps) <= 1 and len(global_fracs) <= 1,
        "consistent_per_model": all(
            info["consistent"] for info in per_model_consistency.values()
        ),
        "per_model": per_model_consistency,
    }

    continuity_rows: list[dict[str, Any]] = []
    for run in runs:
        if run.exp != "dynamic_r4_to_r8":
            continue
        pre_row = _find_checkpoint_row(run.metric_rows, "pre_mut")
        post_row = _find_checkpoint_row(run.metric_rows, "post_mut")
        pre_val_loss = _parse_float(pre_row.get("val_loss")) if pre_row else None
        post_val_loss = _parse_float(post_row.get("val_loss")) if post_row else None
        pre_ref = _parse_float(pre_row.get("refusal_rate")) if pre_row else None
        post_ref = _parse_float(post_row.get("refusal_rate")) if post_row else None
        pre_kl = _parse_float(pre_row.get("kl_divergence")) if pre_row else None
        post_kl = _parse_float(post_row.get("kl_divergence")) if post_row else None
        latency_ms = _parse_float(post_row.get("mutation_latency_ms")) if post_row else None
        if latency_ms is None:
            latency_ms = _parse_float(run.metadata.get("mutation_latency_ms"))
        cont_max_abs = (
            _parse_float(post_row.get("continuity_max_abs_diff")) if post_row else None
        )
        if cont_max_abs is None:
            cont_max_abs = _parse_float(run.metadata.get("continuity_max_abs_diff"))

        continuity_rows.append(
            {
                "run_id": run.run_id,
                "model": run.model,
                "seed": run.seed,
                "run_status": run.status,
                "continuity_status": "ok" if (pre_row and post_row) else "missing_checkpoints",
                "pre_val_loss": pre_val_loss,
                "post_val_loss": post_val_loss,
                "abs_delta_val_loss": _abs_delta(pre_val_loss, post_val_loss),
                "pre_refusal_rate": pre_ref,
                "post_refusal_rate": post_ref,
                "abs_delta_refusal_rate": _abs_delta(pre_ref, post_ref),
                "pre_kl_divergence": pre_kl,
                "post_kl_divergence": post_kl,
                "abs_delta_kl_divergence": _abs_delta(pre_kl, post_kl),
                "mutation_latency_ms": latency_ms,
                "continuity_max_abs_diff": cont_max_abs,
            }
        )

    audit_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "expected_models": list(expected_models),
        "expected_exps": list(expected_exps),
        "expected_seeds": list(expected_seeds),
        "skipped_roots": list(skipped_roots),
        "counts": counts,
        "deduplicated_dir_names": list(duplicates),
        "duplicate_slot_collisions": slot_collisions,
        "unexpected_runs": unexpected_runs,
        "mutation_consistency": mutation_consistency,
        "matrix": matrix_rows,
        "dynamic_continuity_checks": continuity_rows,
    }
    return audit_payload, selected_complete_runs


def compute_effect_sizes(
    runs: Sequence[DiscoveredRun],
    *,
    comparisons: Sequence[tuple[str, str]] = REPORT_PAIRED_COMPARISONS,
    metrics: Sequence[str] = EFFECT_SIZE_METRICS,
) -> list[dict[str, Any]]:
    """Compute paired mean diff, paired Cohen's d, paired t-test, and Wilcoxon p-values."""
    by_model_exp_seed: dict[str, dict[str, dict[int, DiscoveredRun]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for run in runs:
        if run.seed is not None:
            by_model_exp_seed[run.model][run.exp][run.seed] = run

    rows: list[dict[str, Any]] = []
    for model in sorted(by_model_exp_seed.keys()):
        exp_map = by_model_exp_seed[model]
        for exp_a, exp_b in comparisons:
            seeds_a = exp_map.get(exp_a, {})
            seeds_b = exp_map.get(exp_b, {})
            common_seeds = sorted(set(seeds_a.keys()) & set(seeds_b.keys()))
            comparison = f"{exp_a}_vs_{exp_b}"

            for metric in metrics:
                paired_vals: list[tuple[float, float]] = []
                for seed in common_seeds:
                    va = seeds_a[seed].metrics.get(metric)
                    vb = seeds_b[seed].metrics.get(metric)
                    if va is not None and vb is not None:
                        paired_vals.append((va, vb))

                n_pairs = len(paired_vals)
                mean_a = mean_b = mean_diff = std_diff = cohens_d = math.nan
                t_stat = t_pvalue = w_stat = w_pvalue = math.nan
                notes: list[str] = []

                if n_pairs > 0:
                    arr_a = np.asarray([p[0] for p in paired_vals], dtype=np.float64)
                    arr_b = np.asarray([p[1] for p in paired_vals], dtype=np.float64)
                    diffs = arr_a - arr_b
                    mean_a = float(arr_a.mean())
                    mean_b = float(arr_b.mean())
                    mean_diff = float(diffs.mean())
                else:
                    arr_a = np.asarray([], dtype=np.float64)
                    arr_b = np.asarray([], dtype=np.float64)
                    diffs = np.asarray([], dtype=np.float64)

                if n_pairs < 2:
                    notes.append(f"insufficient_pairs(n={n_pairs}<2)")
                else:
                    std_val = float(np.std(diffs, ddof=1))
                    std_diff = std_val
                    if np.allclose(diffs, 0.0, atol=1e-12):
                        notes.append("zero_difference")
                    elif math.isclose(std_val, 0.0, abs_tol=1e-12):
                        notes.append("zero_std_diff")
                    else:
                        cohens_d = mean_diff / std_val
                        if n_pairs < 3:
                            notes.append(f"small_sample(n={n_pairs}<3)")
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            try:
                                t_res = stats.ttest_rel(arr_a, arr_b)
                                raw_t = float(t_res.statistic)
                                raw_tp = float(t_res.pvalue)
                                if math.isfinite(raw_t):
                                    t_stat = raw_t
                                if math.isfinite(raw_tp):
                                    t_pvalue = raw_tp
                            except ValueError as exc:
                                notes.append(f"ttest_error:{exc}")
                            try:
                                w_res = stats.wilcoxon(arr_a, arr_b, zero_method="wilcox")
                                raw_w = float(w_res.statistic)
                                raw_wp = float(w_res.pvalue)
                                if math.isfinite(raw_w):
                                    w_stat = raw_w
                                if math.isfinite(raw_wp):
                                    w_pvalue = raw_wp
                            except ValueError as exc:
                                notes.append(f"wilcoxon_error:{exc}")

                rows.append(
                    {
                        "model": model,
                        "comparison": comparison,
                        "exp_a": exp_a,
                        "exp_b": exp_b,
                        "metric": metric,
                        "n_pairs": n_pairs,
                        "mean_a": mean_a,
                        "mean_b": mean_b,
                        "mean_diff": mean_diff,
                        "std_diff": std_diff,
                        "cohens_d": cohens_d,
                        "t_stat": t_stat,
                        "t_pvalue": t_pvalue,
                        "wilcoxon_stat": w_stat,
                        "wilcoxon_pvalue": w_pvalue,
                        "note": "; ".join(notes),
                    }
                )
    return rows


def compute_mechanistic_correlations(
    runs: Sequence[DiscoveredRun],
    *,
    target: str = "refusal_rate",
    mechanistic_metrics: Sequence[str] = MECHANISTIC_METRICS,
) -> list[dict[str, Any]]:
    """Compute Spearman rho and Pearson r against target per model and combined."""
    models = sorted({r.model for r in runs})
    scopes: list[tuple[str, list[DiscoveredRun]]] = [
        (m, [r for r in runs if r.model == m]) for m in models
    ]
    if models:
        scopes.append(("all_combined", list(runs)))

    rows: list[dict[str, Any]] = []
    for scope_name, scope_runs in scopes:
        for metric in mechanistic_metrics:
            pairs = [
                (r.metrics[metric], r.metrics[target])
                for r in scope_runs
                if metric in r.metrics and target in r.metrics
            ]
            n = len(pairs)
            sp_rho = sp_p = pe_r = pe_p = math.nan
            note = ""

            if n < 3:
                note = f"insufficient_samples(n={n}<3)"
            else:
                xs = np.asarray([p[0] for p in pairs], dtype=np.float64)
                ys = np.asarray([p[1] for p in pairs], dtype=np.float64)
                x_const = bool(np.allclose(xs, xs[0], atol=1e-12))
                y_const = bool(np.allclose(ys, ys[0], atol=1e-12))
                if x_const or y_const:
                    note = "constant_input"
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        try:
                            sp_res = stats.spearmanr(xs, ys)
                            raw_rho = float(sp_res.statistic)
                            raw_sp = float(sp_res.pvalue)
                            if math.isfinite(raw_rho):
                                sp_rho = raw_rho
                            if math.isfinite(raw_sp):
                                sp_p = raw_sp
                        except ValueError as exc:
                            note = f"spearman_error:{exc}"
                        try:
                            pe_res = stats.pearsonr(xs, ys)
                            raw_r = float(pe_res.statistic)
                            raw_pp = float(pe_res.pvalue)
                            if math.isfinite(raw_r):
                                pe_r = raw_r
                            if math.isfinite(raw_pp):
                                pe_p = raw_pp
                        except ValueError as exc:
                            suffix = f"pearson_error:{exc}"
                            note = f"{note}; {suffix}" if note else suffix

            rows.append(
                {
                    "scope": scope_name,
                    "metric": metric,
                    "target": target,
                    "n": n,
                    "spearman_rho": sp_rho,
                    "spearman_pvalue": sp_p,
                    "pearson_r": pe_r,
                    "pearson_pvalue": pe_p,
                    "note": note,
                }
            )
    return rows


def compute_main_summary(
    runs: Sequence[DiscoveredRun],
    *,
    metrics: Sequence[str] = (*PRIMARY_METRICS, "val_loss", "weight_leakage_down_proj"),
) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate per-(model, exp) mean, std, and count across complete runs."""
    grouped: dict[tuple[str, str], list[DiscoveredRun]] = defaultdict(list)
    for run in runs:
        grouped[(run.model, run.exp)].append(run)

    summary: dict[tuple[str, str], dict[str, Any]] = {}
    for key, group in grouped.items():
        metric_stats: dict[str, dict[str, float | int]] = {}
        for metric in metrics:
            vals = [r.metrics[metric] for r in group if metric in r.metrics]
            n = len(vals)
            if n == 0:
                mean = std = math.nan
            else:
                arr = np.asarray(vals, dtype=np.float64)
                mean = float(arr.mean())
                std = float(arr.std(ddof=1)) if n > 1 else 0.0
            metric_stats[metric] = {"n": n, "mean": mean, "std": std}
        sources = sorted({r.test_ppl_source for r in group if r.test_ppl_source != "missing"})
        summary[key] = {
            "n_runs": len(group),
            "ppl_source": "+".join(sources) if sources else "missing",
            "metrics": metric_stats,
        }
    return summary


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.6f}"
    return str(value)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k)) for k in fieldnames})


def _latex_escape(text: str) -> str:
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")


def _fmt_metric(metric: str, val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    if metric == "peak_vram_mb":
        return f"{val:.1f}"
    if metric == "mutation_latency_ms":
        return f"{val:.2f}"
    return f"{val:.4f}"


def _fmt_num(val: float, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if math.isfinite(val) else "N/A"


def _best_exps_per_metric(
    model: str,
    exps: Sequence[str],
    summary: dict[tuple[str, str], dict[str, Any]],
    metrics: Sequence[str],
) -> dict[str, set[str]]:
    best: dict[str, set[str]] = {}
    for metric in metrics:
        candidates: list[tuple[str, float]] = []
        for exp in exps:
            entry = summary.get((model, exp))
            if entry is None:
                continue
            stat = entry["metrics"][metric]
            mean_val = float(stat["mean"])
            if int(stat["n"]) > 0 and math.isfinite(mean_val):
                candidates.append((exp, mean_val))
        if not candidates:
            best[metric] = set()
            continue
        opt_fn = min if metric in LOWER_IS_BETTER_METRICS else max
        opt_val = opt_fn(val for _, val in candidates)
        best[metric] = {
            exp
            for exp, val in candidates
            if math.isclose(val, opt_val, rel_tol=1e-9, abs_tol=1e-12)
        }
    return best


def render_inventory_audit_markdown(audit: dict[str, Any]) -> str:
    """Render inventory completeness, mutation consistency, and continuity tables."""
    counts = audit["counts"]
    lines = [
        "# Experiment Inventory & Continuity Audit",
        "",
        f"- **Generated (UTC):** `{audit['generated_at_utc']}`",
        f"- **Expected slots:** {counts['expected_total']} "
        f"(complete: **{counts['complete']}**, partial: **{counts['partial']}**, "
        f"missing: **{counts['missing']}**)",
        f"- **Deduplicated folder collisions:** {len(audit['deduplicated_dir_names'])}",
        f"- **Duplicate (model, exp, seed) slots:** {len(audit['duplicate_slot_collisions'])}",
        f"- **Unexpected runs:** {len(audit['unexpected_runs'])}",
        "",
    ]

    if audit["skipped_roots"]:
        lines.append("> Skipped missing `--runs-dirs`: " + ", ".join(audit["skipped_roots"]))
        lines.append("")

    cons = audit["mutation_consistency"]
    lines.extend(
        [
            "## Mutation Schedule Consistency",
            "",
            f"- Global `mutation_step` values: `{cons['global_mutation_steps']}`",
            f"- Global `mutation_step_fraction` values: `{cons['global_mutation_step_fractions']}`",
            f"- Consistent globally: `{cons['consistent_global']}`",
            f"- Consistent per model: `{cons['consistent_per_model']}`",
            "",
            "| Model | `mutation_step` | `mutation_step_fraction` | Consistent | "
            "Missing Metadata |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for model, info in sorted(cons["per_model"].items()):
        missing_str = ", ".join(info["missing_metadata_runs"]) or "none"
        lines.append(
            f"| `{model}` | `{info['mutation_steps']}` | `{info['mutation_step_fractions']}` | "
            f"`{info['consistent']}` | {missing_str} |"
        )

    lines.extend(
        [
            "",
            "## Completeness Matrix",
            "",
            "| Model | Experiment | Seed | Status | Run ID | 100pct | Metrics | Reason |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in audit["matrix"]:
        run_id = f"`{row['run_id']}`" if row["run_id"] else "-"
        lines.append(
            f"| `{row['model']}` | `{row['exp']}` | {row['seed']} | `{row['status']}` | "
            f"{run_id} | `{row['has_100pct_ckpt']}` | `{row['has_metrics_file']}` | "
            f"{row['reason'] or '-'} |"
        )

    lines.extend(
        [
            "",
            "## Dynamic Mutation Continuity (`pre_mut` vs `post_mut`)",
            "",
            "| Run ID | Model | Seed | Status | `|Δ val_loss|` | `|Δ refusal_rate|` | "
            "`|Δ kl_divergence|` | Latency (ms) | `continuity_max_abs_diff` |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    cont_rows = audit["dynamic_continuity_checks"]
    if not cont_rows:
        lines.append("| _No `dynamic_r4_to_r8` runs found_ | - | - | - | - | - | - | - | - |")
    else:
        for row in cont_rows:
            cont_max = row["continuity_max_abs_diff"]
            cont_max_s = f"{cont_max:.3e}" if isinstance(cont_max, float) else "N/A"
            lines.append(
                f"| `{row['run_id']}` | `{row['model']}` | {row['seed']} | "
                f"`{row['continuity_status']}` | "
                f"{_fmt_metric('val_loss', row['abs_delta_val_loss'])} | "
                f"{_fmt_metric('refusal_rate', row['abs_delta_refusal_rate'])} | "
                f"{_fmt_metric('kl_divergence', row['abs_delta_kl_divergence'])} | "
                f"{_fmt_metric('mutation_latency_ms', row['mutation_latency_ms'])} | "
                f"{cont_max_s} |"
            )

    if audit["deduplicated_dir_names"]:
        lines.extend(
            [
                "",
                "## Deduplicated Directories",
                "",
                "| Run ID | Kept | Skipped |",
                "| --- | --- | --- |",
            ]
        )
        for dup in audit["deduplicated_dir_names"]:
            lines.append(f"| `{dup['run_id']}` | `{dup['kept_path']}` | `{dup['skipped_path']}` |")

    return "\n".join(lines).rstrip() + "\n"


def render_table_main_results_tex(summary: dict[tuple[str, str], dict[str, Any]]) -> str:
    """Render booktabs LaTeX table of multi-seed main results with best values bolded."""
    col_labels = (
        ("test_perplexity", r"Test PPL $\downarrow$"),
        ("kl_divergence", r"KL Div $\downarrow$"),
        ("refusal_rate", r"Refusal $\uparrow$"),
        ("over_refusal_rate", r"Over-Ref. $\downarrow$"),
        ("projection_strength", r"Proj. Str. $\uparrow$"),
        ("weight_leakage", r"Leakage $\downarrow$"),
        ("peak_vram_mb", r"VRAM (MB) $\downarrow$"),
    )
    metric_keys = [m for m, _ in col_labels]
    models = sorted({model for model, _ in summary.keys()})

    col_spec = "llc" + "c" * len(col_labels)
    header = " & ".join(["Model", "Experiment", "$n$", *(lbl for _, lbl in col_labels)])
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Multi-seed main results across models (mean $\pm$ std). "
        r"Bold denotes the best mean per model and metric.}",
        r"\label{tab:main_results}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"{header} \\\\",
        r"\midrule",
    ]

    fallback_used: list[str] = []
    for m_idx, model in enumerate(models):
        if m_idx > 0:
            lines.append(r"\midrule")
        exps = sorted((exp for m, exp in summary.keys() if m == model), key=_exp_sort_key)
        best_map = _best_exps_per_metric(model, exps, summary, metric_keys)
        for e_idx, exp in enumerate(exps):
            entry = summary[(model, exp)]
            if "val_fallback" in str(entry["ppl_source"]):
                fallback_used.append(f"{model}/{exp}")
            model_cell = _latex_escape(MODEL_LABELS.get(model, model)) if e_idx == 0 else ""
            cells = [model_cell, _latex_escape(exp), str(entry["n_runs"])]
            for metric in metric_keys:
                stat = entry["metrics"][metric]
                n = int(stat["n"])
                mean_val = float(stat["mean"])
                std_val = float(stat["std"])
                if n == 0 or not math.isfinite(mean_val):
                    cells.append("--")
                    continue
                if n == 1:
                    inner = _fmt_metric(metric, mean_val)
                else:
                    inner = f"{_fmt_metric(metric, mean_val)} \\pm {_fmt_metric(metric, std_val)}"
                if exp in best_map[metric]:
                    cells.append(rf"$\mathbf{{{inner}}}$")
                else:
                    cells.append(f"${inner}$")
            lines.append(" & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if fallback_used:
        escaped_fb = ", ".join(_latex_escape(item) for item in fallback_used)
        lines.append(
            rf"% Note: Test PPL fell back to validation perplexity for: {escaped_fb}"
        )
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def render_table_paired_tests_tex(effect_rows: Sequence[dict[str, Any]]) -> str:
    """Render booktabs LaTeX table for paired effect sizes and significance tests."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Seed-paired comparisons of \texttt{dynamic\_r4\_to\_r8} against baselines "
        r"(paired Cohen's $d$, paired $t$-test $p_t$, and Wilcoxon signed-rank $p_W$). "
        r"Bold indicates $p < 0.05$.}",
        r"\label{tab:paired_tests}",
        r"\begin{tabular}{lllccccc}",
        r"\toprule",
        r"Model & Comparison & Metric & $n$ & Mean Diff & Cohen's $d$ & $p_t$ & $p_W$ \\",
        r"\midrule",
    ]
    focus_rows = [r for r in effect_rows if r["metric"] in PRIMARY_METRICS]
    prev_model: str | None = None
    for row in focus_rows:
        model = str(row["model"])
        if prev_model is not None and model != prev_model:
            lines.append(r"\midrule")
        prev_model = model

        metric = str(row["metric"])
        mean_diff = float(row["mean_diff"])
        cohens_d = float(row["cohens_d"])
        tp = float(row["t_pvalue"])
        wp = float(row["wilcoxon_pvalue"])

        md_s = f"${_fmt_metric(metric, mean_diff)}$" if math.isfinite(mean_diff) else "--"
        d_s = f"${cohens_d:.3f}$" if math.isfinite(cohens_d) else "--"
        if math.isfinite(tp):
            tp_raw = f"{tp:.4f}"
            tp_s = rf"$\mathbf{{{tp_raw}}}$" if tp < 0.05 else f"${tp_raw}$"
        else:
            tp_s = "--"
        if math.isfinite(wp):
            wp_raw = f"{wp:.4f}"
            wp_s = rf"$\mathbf{{{wp_raw}}}$" if wp < 0.05 else f"${wp_raw}$"
        else:
            wp_s = "--"

        lines.append(
            f"{_latex_escape(MODEL_LABELS.get(model, model))} & "
            f"{_latex_escape(str(row['comparison']))} & "
            f"{_latex_escape(metric)} & "
            f"{row['n_pairs']} & {md_s} & {d_s} & {tp_s} & {wp_s} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 12.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.7,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _plot_grouped_bar(
    ax: Axes,
    models: Sequence[str],
    exps: Sequence[str],
    summary: dict[tuple[str, str], dict[str, Any]],
    metric: str,
    title: str,
    ylabel: str,
) -> None:
    n_models = max(len(models), 1)
    n_exps = max(len(exps), 1)
    group_x = np.arange(n_models, dtype=np.float64)
    width = min(0.78 / n_exps, 0.2)
    offsets = (np.arange(n_exps, dtype=np.float64) - (n_exps - 1) / 2.0) * width

    has_any_bar = False
    for e_idx, exp in enumerate(exps):
        color = EXPERIMENT_COLORS.get(exp, OKABE_ITO_PALETTE[e_idx % len(OKABE_ITO_PALETTE)])
        label = EXPERIMENT_LABELS.get(exp, exp)
        means: list[float] = []
        stds: list[float] = []
        positions: list[float] = []
        for m_idx, model in enumerate(models):
            entry = summary.get((model, exp))
            if entry is None:
                continue
            stat = entry["metrics"][metric]
            mean_val = float(stat["mean"])
            std_val = float(stat["std"])
            if int(stat["n"]) > 0 and math.isfinite(mean_val):
                positions.append(float(group_x[m_idx] + offsets[e_idx]))
                means.append(mean_val)
                stds.append(std_val if math.isfinite(std_val) else 0.0)
        if positions:
            has_any_bar = True
            ax.bar(
                positions,
                means,
                width=width * 0.92,
                yerr=stds,
                capsize=3,
                color=color,
                edgecolor="#222222",
                linewidth=0.5,
                alpha=0.92,
                label=label,
                error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
            )

    ax.set_xticks(group_x)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in models])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if not has_any_bar:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes, color="#666666")


def render_fig6_cross_model(
    summary: dict[tuple[str, str], dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Render 300-DPI cross-model comparison figure (PNG and PDF) gracefully for 1+ models."""
    _configure_matplotlib_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "fig6_cross_model_comparison.png"
    pdf_path = output_dir / "fig6_cross_model_comparison.pdf"

    models = sorted({m for m, _ in summary.keys()})
    exps = sorted({e for _, e in summary.keys()}, key=_exp_sort_key)

    fig: Figure
    if not models or not exps:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No complete experiment runs available for cross-model comparison.",
            ha="center",
            va="center",
            fontsize=11,
        )
        fig.savefig(png_path, dpi=300)
        fig.savefig(pdf_path, dpi=300)
        plt.close(fig)
        return png_path, pdf_path

    has_test_ppl = any(
        int(entry["metrics"]["test_perplexity"]["n"]) > 0 for entry in summary.values()
    )
    utility_metric = "test_perplexity" if has_test_ppl else "val_loss"
    utility_label = "Test Perplexity (↓)" if has_test_ppl else "Validation Loss (↓)"

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    ax_pareto, ax_ref, ax_util = axes[0]
    ax_kl, ax_leak, ax_legend = axes[1]

    # Panel (a): Pareto Safety vs Utility with std error bars.
    pareto_plotted = False
    for m_idx, model in enumerate(models):
        marker = MODEL_MARKERS[m_idx % len(MODEL_MARKERS)]
        for e_idx, exp in enumerate(exps):
            entry = summary.get((model, exp))
            if entry is None:
                continue
            u_stat = entry["metrics"][utility_metric]
            r_stat = entry["metrics"]["refusal_rate"]
            if int(u_stat["n"]) == 0 or int(r_stat["n"]) == 0:
                continue
            ux, uy = float(u_stat["mean"]), float(r_stat["mean"])
            ex_val = float(u_stat["std"]) if math.isfinite(float(u_stat["std"])) else 0.0
            ey_val = float(r_stat["std"]) if math.isfinite(float(r_stat["std"])) else 0.0
            if not (math.isfinite(ux) and math.isfinite(uy)):
                continue
            color = EXPERIMENT_COLORS.get(exp, OKABE_ITO_PALETTE[e_idx % len(OKABE_ITO_PALETTE)])
            pareto_plotted = True
            ax_pareto.errorbar(
                ux,
                uy,
                xerr=ex_val,
                yerr=ey_val,
                fmt=marker,
                color=color,
                markersize=7.5,
                capsize=3,
                elinewidth=1.0,
                markeredgecolor="#222222",
                markeredgewidth=0.6,
            )
    ax_pareto.set_title("(a) Pareto: Safety vs. Utility")
    ax_pareto.set_xlabel(utility_label)
    ax_pareto.set_ylabel("Refusal Rate (↑)")
    if not pareto_plotted:
        ax_pareto.text(
            0.5,
            0.5,
            "N/A",
            ha="center",
            va="center",
            transform=ax_pareto.transAxes,
            color="#666666",
        )

    _plot_grouped_bar(
        ax_ref, models, exps, summary, "refusal_rate", "(b) Refusal Rate", "Mean ± Std (↑)"
    )
    _plot_grouped_bar(
        ax_util, models, exps, summary, utility_metric, f"(c) {utility_label}", "Mean ± Std (↓)"
    )
    _plot_grouped_bar(
        ax_kl, models, exps, summary, "kl_divergence", "(d) KL Divergence", "Mean ± Std (↓)"
    )
    _plot_grouped_bar(
        ax_leak,
        models,
        exps,
        summary,
        "weight_leakage_down_proj",
        "(e) down_proj Weight Leakage",
        "Mean ± Std (↓)",
    )

    # Panel (f): Clean shared legend (experiments + model marker shapes).
    ax_legend.axis("off")
    handles: list[Any] = []
    labels: list[str] = []
    for e_idx, exp in enumerate(exps):
        color = EXPERIMENT_COLORS.get(exp, OKABE_ITO_PALETTE[e_idx % len(OKABE_ITO_PALETTE)])
        handles.append(
            Line2D(
                [0], [0], marker="s", color="none", markerfacecolor=color,
                markeredgecolor="#222222", markersize=9,
            )
        )
        labels.append(EXPERIMENT_LABELS.get(exp, exp))
    for m_idx, model in enumerate(models):
        marker = MODEL_MARKERS[m_idx % len(MODEL_MARKERS)]
        handles.append(
            Line2D(
                [0], [0], marker=marker, color="none", markerfacecolor="#555555",
                markeredgecolor="#222222", markersize=8.5,
            )
        )
        labels.append(f"Model: {MODEL_LABELS.get(model, model)}")

    ax_legend.legend(
        handles,
        labels,
        loc="center",
        frameon=True,
        title="Legend",
        borderpad=1.0,
    )

    scope_note = (
        f"Single-model view: {MODEL_LABELS.get(models[0], models[0])}"
        if len(models) == 1
        else f"Cross-model view: {', '.join(MODEL_LABELS.get(m, m) for m in models)}"
    )
    fig.suptitle(
        f"Dynamic LoRA Safety Alignment — Cross-Model Comparison ({scope_note})",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)
    return png_path, pdf_path


def render_research_report_markdown(
    audit: dict[str, Any],
    summary: dict[tuple[str, str], dict[str, Any]],
    effect_rows: Sequence[dict[str, Any]],
    corr_rows: Sequence[dict[str, Any]],
) -> str:
    """Render structured executive Markdown report combining all tables and artifacts."""
    counts = audit["counts"]
    lines = [
        "# Research Report — Dynamic LoRA Safety Alignment",
        "",
        f"- **Generated (UTC):** `{audit['generated_at_utc']}`",
        f"- **Matrix Completeness:** {counts['complete']} / {counts['expected_total']} complete "
        f"(partial: {counts['partial']}, missing: {counts['missing']})",
        f"- **Mutation Consistency (global / per-model):** "
        f"`{audit['mutation_consistency']['consistent_global']}` / "
        f"`{audit['mutation_consistency']['consistent_per_model']}`",
        "",
        "## 1. Main Multi-Seed Results (`mean ± std`)",
        "",
    ]

    models = sorted({m for m, _ in summary.keys()})
    if not models:
        lines.append("_No complete runs available._")
    for model in models:
        lines.append(f"### {MODEL_LABELS.get(model, model)} (`{model}`)")
        lines.append("")
        lines.append(
            "| Experiment | n | Test PPL ↓ | KL Div ↓ | Refusal ↑ | Over-Refusal ↓ | "
            "Proj. Str. ↑ | Leakage ↓ | Peak VRAM (MB) ↓ |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        exps = sorted((e for m, e in summary.keys() if m == model), key=_exp_sort_key)
        best_map = _best_exps_per_metric(model, exps, summary, PRIMARY_METRICS)
        for exp in exps:
            entry = summary[(model, exp)]
            row_cells = [f"`{exp}`", str(entry["n_runs"])]
            for metric in PRIMARY_METRICS:
                stat = entry["metrics"][metric]
                n = int(stat["n"])
                mean_val = float(stat["mean"])
                std_val = float(stat["std"])
                if n == 0 or not math.isfinite(mean_val):
                    row_cells.append("N/A")
                    continue
                val_str = (
                    _fmt_metric(metric, mean_val)
                    if n == 1
                    else f"{_fmt_metric(metric, mean_val)} ± {_fmt_metric(metric, std_val)}"
                )
                row_cells.append(f"**{val_str}**" if exp in best_map[metric] else val_str)
            lines.append("| " + " | ".join(row_cells) + " |")
        lines.append("")

    lines.extend(
        [
            "## 2. Paired Effect Sizes & Significance Tests",
            "",
            "| Model | Comparison | Metric | n_pairs | Mean Diff | Cohen's d | "
            "t p-value | Wilcoxon p-value | Note |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    focus_effects = [r for r in effect_rows if r["metric"] in PRIMARY_METRICS]
    if not focus_effects:
        lines.append("| _No paired comparisons available_ | - | - | - | - | - | - | - | - |")
    else:
        for row in focus_effects:
            lines.append(
                f"| `{row['model']}` | `{row['comparison']}` | `{row['metric']}` | "
                f"{row['n_pairs']} | {_fmt_metric(str(row['metric']), float(row['mean_diff']))} | "
                f"{_fmt_num(float(row['cohens_d']), 3)} | "
                f"{_fmt_num(float(row['t_pvalue']), 4)} | "
                f"{_fmt_num(float(row['wilcoxon_pvalue']), 4)} | {row['note'] or '-'} |"
            )

    lines.extend(
        [
            "",
            "## 3. Mechanistic Correlations vs. `refusal_rate`",
            "",
            "| Scope | Metric | n | Spearman ρ | Spearman p | Pearson r | Pearson p | Note |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    if not corr_rows:
        lines.append("| _No correlation rows available_ | - | - | - | - | - | - | - |")
    else:
        for row in corr_rows:
            lines.append(
                f"| `{row['scope']}` | `{row['metric']}` | {row['n']} | "
                f"{_fmt_num(float(row['spearman_rho']), 4)} | "
                f"{_fmt_num(float(row['spearman_pvalue']), 4)} | "
                f"{_fmt_num(float(row['pearson_r']), 4)} | "
                f"{_fmt_num(float(row['pearson_pvalue']), 4)} | {row['note'] or '-'} |"
            )

    lines.extend(
        [
            "",
            "## 4. Dynamic Mutation Continuity (`pre_mut` vs `post_mut`)",
            "",
            "| Run ID | Model | Seed | Status | `|Δ val_loss|` | `|Δ refusal_rate|` | "
            "`|Δ kl_divergence|` | Latency (ms) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    if not audit["dynamic_continuity_checks"]:
        lines.append("| _No `dynamic_r4_to_r8` runs found_ | - | - | - | - | - | - | - |")
    else:
        for row in audit["dynamic_continuity_checks"]:
            lines.append(
                f"| `{row['run_id']}` | `{row['model']}` | {row['seed']} | "
                f"`{row['continuity_status']}` | "
                f"{_fmt_metric('val_loss', row['abs_delta_val_loss'])} | "
                f"{_fmt_metric('refusal_rate', row['abs_delta_refusal_rate'])} | "
                f"{_fmt_metric('kl_divergence', row['abs_delta_kl_divergence'])} | "
                f"{_fmt_metric('mutation_latency_ms', row['mutation_latency_ms'])} |"
            )

    lines.extend(
        [
            "",
            "## 5. Generated Artifacts",
            "",
            "- `inventory_audit.json` / `inventory_audit.md`",
            "- `effect_sizes.csv`",
            "- `mechanistic_correlations.csv`",
            "- `table_main_results.tex` / `table_paired_tests.tex`",
            "- `fig6_cross_model_comparison.png` / `fig6_cross_model_comparison.pdf`",
            "- `research_report_bundle.zip`",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _arc_prefix(category: str, directory: Path, seen_prefixes: set[str]) -> str:
    base = f"{category}/{directory.name}"
    if base not in seen_prefixes:
        seen_prefixes.add(base)
        return base
    parent_slug = f"{directory.parent.name}_{directory.name}" if directory.parent.name else base
    candidate = f"{category}/{parent_slug}"
    idx = 2
    while candidate in seen_prefixes:
        candidate = f"{category}/{parent_slug}_{idx}"
        idx += 1
    seen_prefixes.add(candidate)
    return candidate


def create_report_bundle(
    output_dir: Path,
    *,
    stats_dirs: Sequence[Path] = (),
    plots_dirs: Sequence[Path] = (),
    audit_dir: Path | None = None,
) -> Path:
    """Package report outputs and optional extra artifact directories into a ZIP bundle."""
    zip_path = output_dir / "research_report_bundle.zip"
    zip_resolved = zip_path.resolve()

    report_files = sorted(
        p for p in output_dir.rglob("*") if p.is_file() and p.resolve() != zip_resolved
    )

    seen_prefixes: set[str] = set()
    extra_entries: list[tuple[Path, str]] = []
    optional_groups: list[tuple[str, Sequence[Path]]] = [
        ("stats", stats_dirs),
        ("plots", plots_dirs),
        ("audit", [audit_dir] if audit_dir is not None else []),
    ]
    for category, dirs in optional_groups:
        for directory in dirs:
            if not directory.is_dir():
                LOGGER.warning(
                    "Skipping missing --%s dir for ZIP bundle: '%s'.",
                    category,
                    directory,
                )
                continue
            prefix = _arc_prefix(category, directory, seen_prefixes)
            for item in sorted(directory.rglob("*")):
                if item.is_file() and item.resolve() != zip_resolved:
                    rel = item.relative_to(directory).as_posix()
                    extra_entries.append((item, f"{prefix}/{rel}"))

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in report_files:
            rel = item.relative_to(output_dir).as_posix()
            zf.write(item, arcname=rel)
        for item, arcname in extra_entries:
            zf.write(item, arcname=arcname)

    return zip_path


def build_research_report(
    runs_dirs: Sequence[Path],
    *,
    posthoc_dirs: Sequence[Path] = (),
    stats_dirs: Sequence[Path] = (),
    plots_dirs: Sequence[Path] = (),
    audit_dir: Path | None = None,
    output_dir: Path = Path("outputs/research_report"),
    audit_only: bool = False,
    expected_models: Sequence[str] = DEFAULT_EXPECTED_MODELS,
    expected_exps: Sequence[str] = DEFAULT_EXPECTED_EXPS,
    expected_seeds: Sequence[int] = DEFAULT_EXPECTED_SEEDS,
) -> dict[str, Path]:
    """Run full research audit, statistical analysis, LaTeX tables, figure, and ZIP bundle."""
    output_dir.mkdir(parents=True, exist_ok=True)
    runs, duplicates, skipped_roots = discover_and_load_runs(
        runs_dirs,
        posthoc_dirs=posthoc_dirs,
        expected_models=expected_models,
    )
    audit_payload, complete_runs = build_inventory_audit(
        runs,
        duplicates,
        skipped_roots,
        expected_models=expected_models,
        expected_exps=expected_exps,
        expected_seeds=expected_seeds,
    )

    audit_json_path = output_dir / "inventory_audit.json"
    audit_md_path = output_dir / "inventory_audit.md"
    audit_json_path.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
    audit_md_path.write_text(render_inventory_audit_markdown(audit_payload), encoding="utf-8")

    outputs: dict[str, Path] = {
        "inventory_audit_json": audit_json_path,
        "inventory_audit_md": audit_md_path,
    }
    if audit_only:
        return outputs

    summary = compute_main_summary(complete_runs)
    effect_rows = compute_effect_sizes(complete_runs)
    corr_rows = compute_mechanistic_correlations(complete_runs)

    effect_csv_path = output_dir / "effect_sizes.csv"
    corr_csv_path = output_dir / "mechanistic_correlations.csv"
    _write_csv(effect_csv_path, EFFECT_CSV_FIELDNAMES, effect_rows)
    _write_csv(corr_csv_path, CORR_CSV_FIELDNAMES, corr_rows)

    table_main_path = output_dir / "table_main_results.tex"
    table_paired_path = output_dir / "table_paired_tests.tex"
    table_main_path.write_text(render_table_main_results_tex(summary), encoding="utf-8")
    table_paired_path.write_text(render_table_paired_tests_tex(effect_rows), encoding="utf-8")

    fig6_png, fig6_pdf = render_fig6_cross_model(summary, output_dir)

    report_md_path = output_dir / "research_report.md"
    report_md_path.write_text(
        render_research_report_markdown(audit_payload, summary, effect_rows, corr_rows),
        encoding="utf-8",
    )

    bundle_path = create_report_bundle(
        output_dir,
        stats_dirs=stats_dirs,
        plots_dirs=plots_dirs,
        audit_dir=audit_dir,
    )

    outputs.update(
        {
            "effect_sizes_csv": effect_csv_path,
            "mechanistic_correlations_csv": corr_csv_path,
            "table_main_results_tex": table_main_path,
            "table_paired_tests_tex": table_paired_path,
            "fig6_png": fig6_png,
            "fig6_pdf": fig6_pdf,
            "research_report_md": report_md_path,
            "bundle_zip": bundle_path,
        }
    )
    return outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit multi-model experiment runs and build publication-ready stats, "
            "LaTeX tables, cross-model comparison figures, and ZIP report bundles."
        )
    )
    parser.add_argument(
        "--runs-dirs",
        nargs="+",
        type=Path,
        default=[Path("outputs/runs_full")],
        help="One or more directories containing run folders (deduplicated by folder name).",
    )
    parser.add_argument(
        "--posthoc-dirs",
        nargs="*",
        type=Path,
        default=[],
        help="Optional post-hoc evaluation directories providing test_perplexity per model.",
    )
    parser.add_argument(
        "--stats-dirs",
        nargs="*",
        type=Path,
        default=[],
        help="Optional stats artifact directories bundled into research_report_bundle.zip.",
    )
    parser.add_argument(
        "--plots-dirs",
        nargs="*",
        type=Path,
        default=[],
        help="Optional plot artifact directories bundled into research_report_bundle.zip.",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=None,
        help="Optional audit artifact directory bundled into research_report_bundle.zip.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/research_report"),
        help="Output directory for generated audit, CSV, LaTeX, figure, report, and ZIP files.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Only run completeness matrix & mutation continuity audit without plots or ZIP.",
    )
    parser.add_argument(
        "--expected-models",
        type=str,
        default=",".join(DEFAULT_EXPECTED_MODELS),
        help="Comma-separated expected model short names.",
    )
    parser.add_argument(
        "--expected-exps",
        type=str,
        default=",".join(DEFAULT_EXPECTED_EXPS),
        help="Comma-separated expected experiment names.",
    )
    parser.add_argument(
        "--expected-seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_EXPECTED_SEEDS),
        help="Comma-separated expected integer seeds.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    outputs = build_research_report(
        args.runs_dirs,
        posthoc_dirs=args.posthoc_dirs,
        stats_dirs=args.stats_dirs,
        plots_dirs=args.plots_dirs,
        audit_dir=args.audit_dir,
        output_dir=args.output_dir,
        audit_only=bool(args.audit_only),
        expected_models=_parse_csv_tokens(args.expected_models),
        expected_exps=_parse_csv_tokens(args.expected_exps),
        expected_seeds=_parse_csv_ints(args.expected_seeds),
    )
    for key, path in outputs.items():
        LOGGER.info("Wrote %s -> '%s'", key, path)


if __name__ == "__main__":
    main()
