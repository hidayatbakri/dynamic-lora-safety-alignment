"""Aggregate multi-seed experiment metrics and compute paired statistical tests."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import warnings
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

LOGGER = logging.getLogger("aggregate_stats")

PRIMARY_METRICS: tuple[str, ...] = (
    "test_perplexity",
    "kl_divergence",
    "refusal_rate",
    "over_refusal_rate",
    "projection_strength",
    "weight_leakage",
    "peak_vram_mb",
)

EXPERIMENT_ORDER: tuple[str, ...] = (
    "static_r4",
    "static_r8",
    "static_r16",
    "adalora_12_to_8",
    "dynamic_r4_to_r8",
)

PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("dynamic_r4_to_r8", "static_r8"),
    ("dynamic_r4_to_r8", "adalora_12_to_8"),
)

SUMMARY_CSV_FIELDNAMES: tuple[str, ...] = (
    "row_type",
    "model",
    "exp",
    "metric",
    "n_seeds",
    "mean",
    "std",
    "min",
    "max",
    "mean_pm_std",
    "test_perplexity_source",
    "comparison",
    "n_pairs",
    "mean_diff",
    "t_stat",
    "t_pvalue",
    "wilcoxon_stat",
    "wilcoxon_pvalue",
    "note",
)

_NEW_RUN_DIR_RE = re.compile(
    r"^(?P<model>.+?)_"
    r"(?P<exp>static_r\d+|adalora(?:_\d+_to_\d+)?|dynamic_r\d+_to_r\d+|dynamic_r\d+_to_\d+)"
    r"_seed(?P<seed>\d+)_\d{8}_\d{6}$"
)
_BARE_SEED_RUN_DIR_RE = re.compile(r"^(?P<exp>.+?)_seed(?P<seed>\d+)_\d{8}_\d{6}$")
_LEGACY_SEED_RUN_DIR_RE = re.compile(r"^(?P<exp>.+?)_\d{8}_\d{6}_(?P<seed>\d+)$")
_TIMESTAMP_SUFFIX_RE = re.compile(r"_\d{8}_\d{6}$")


@dataclass(frozen=True)
class RunRecord:
    """Normalized per-run metadata and primary metrics extracted from a run directory."""

    run_id: str
    run_dir: Path
    model: str
    exp: str
    seed: int | None
    metrics: dict[str, float]
    test_ppl_source: str


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    text = str(value).strip()
    if not text or text.lower() in ("none", "nan", "null", "n/a"):
        return None
    try:
        fval = float(text)
    except ValueError:
        return None
    return fval if math.isfinite(fval) else None


def _parse_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in '{path}', got {type(parsed).__name__}.")
    return parsed


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_run_metrics_rows(run_dir: Path) -> list[dict[str, Any]]:
    csv_path = run_dir / "metrics.csv"
    if csv_path.is_file():
        return _read_csv_rows(csv_path)
    jsonl_path = run_dir / "metrics.jsonl"
    if jsonl_path.is_file():
        rows: list[dict[str, Any]] = []
        for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if stripped:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    rows.append(parsed)
        return rows
    return []


def _slugify_model_name(model_name: str) -> str:
    leaf = model_name.strip().split("/")[-1].lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", leaf).strip("_")
    return cleaned or "unknown"


def parse_run_identity(
    run_dir: Path,
    metadata: dict[str, Any] | None,
) -> tuple[str, str, int | None]:
    """Infer ``(model_short, exp_name, seed)`` from metadata and folder naming conventions."""
    dir_name = run_dir.name
    parsed_model: str | None = None
    parsed_exp: str | None = None
    parsed_seed: int | None = None

    new_match = _NEW_RUN_DIR_RE.match(dir_name)
    if new_match:
        parsed_model = new_match.group("model")
        parsed_exp = new_match.group("exp")
        parsed_seed = int(new_match.group("seed"))
    else:
        bare_seed_match = _BARE_SEED_RUN_DIR_RE.match(dir_name)
        if bare_seed_match:
            parsed_exp = bare_seed_match.group("exp")
            parsed_seed = int(bare_seed_match.group("seed"))
        else:
            legacy_seed_match = _LEGACY_SEED_RUN_DIR_RE.match(dir_name)
            if legacy_seed_match:
                parsed_exp = legacy_seed_match.group("exp")
                parsed_seed = int(legacy_seed_match.group("seed"))
            else:
                parsed_exp = _TIMESTAMP_SUFFIX_RE.sub("", dir_name)

    model = parsed_model
    exp = parsed_exp
    seed = parsed_seed

    if metadata is not None:
        raw_model_short = metadata.get("model_short")
        if isinstance(raw_model_short, str) and raw_model_short.strip():
            model = raw_model_short.strip()
        elif not model:
            raw_model_name = metadata.get("model_name")
            if isinstance(raw_model_name, str) and raw_model_name.strip():
                model = _slugify_model_name(raw_model_name)

        for key in ("exp_cli_name", "exp_name", "experiment"):
            raw_exp = metadata.get(key)
            if isinstance(raw_exp, str) and raw_exp.strip():
                exp = raw_exp.strip()
                break

        meta_seed = _parse_int(metadata.get("seed"))
        if meta_seed is not None:
            seed = meta_seed

    return (model or "unknown", exp or "unknown", seed)


def _discover_run_dirs(
    run_dirs: Sequence[Path],
    runs_root: Path | None,
) -> list[Path]:
    discovered: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        resolved = candidate.resolve()
        if resolved in seen:
            return
        has_artifact = (
            (candidate / "metrics.csv").is_file()
            or (candidate / "metrics.jsonl").is_file()
            or (candidate / "run_metadata.json").is_file()
        )
        if not candidate.is_dir() or not has_artifact:
            LOGGER.warning("Skipping invalid or empty run directory: '%s'.", candidate)
            return
        seen.add(resolved)
        discovered.append(candidate)

    if runs_root is not None:
        if not runs_root.is_dir():
            raise FileNotFoundError(f"--runs-root directory not found: '{runs_root}'.")
        for child in sorted(runs_root.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                _add(child)

    for rd in run_dirs:
        _add(rd)

    if not discovered:
        raise FileNotFoundError("No valid run directories found from --run-dirs / --runs-root.")
    return discovered


def _load_posthoc_lookup(
    posthoc_dir: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int], list[dict[str, Any]]]]:
    """Load post-hoc test rows from posthoc_summary.csv, posthoc_test_eval.csv, or JSON."""
    by_run_id: dict[str, dict[str, Any]] = {}
    by_exp_seed: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    if posthoc_dir is None:
        return by_run_id, by_exp_seed
    if not posthoc_dir.is_dir():
        LOGGER.warning("--posthoc-dir not found: '%s'; falling back to metrics.csv.", posthoc_dir)
        return by_run_id, by_exp_seed

    rows: list[dict[str, Any]] = []
    for candidate_name in ("posthoc_summary.csv", "posthoc_test_eval.csv"):
        csv_path = posthoc_dir / candidate_name
        if csv_path.is_file():
            rows = _read_csv_rows(csv_path)
            LOGGER.info("Loaded post-hoc test metrics from '%s' (%d rows).", csv_path, len(rows))
            break

    if not rows:
        json_path = posthoc_dir / "posthoc_summary.json"
        payload = _read_json_dict(json_path)
        if payload is not None and isinstance(payload.get("runs"), list):
            for entry in payload["runs"]:
                if isinstance(entry, dict) and isinstance(entry.get("test_eval"), dict):
                    rows.append(entry["test_eval"])
            if rows:
                LOGGER.info(
                    "Loaded post-hoc test metrics from '%s' (%d rows).", json_path, len(rows)
                )

    for row in rows:
        raw_id = str(row.get("run_id", "")).strip()
        if raw_id:
            by_run_id[raw_id] = row
            by_run_id[Path(raw_id).name] = row
        exp_val = str(row.get("exp_name") or row.get("exp") or "").strip()
        seed_val = _parse_int(row.get("seed"))
        if exp_val and seed_val is not None:
            by_exp_seed[(exp_val, seed_val)].append(row)

    return by_run_id, by_exp_seed


def _match_posthoc_row(
    run_id: str,
    model: str,
    exp: str,
    seed: int | None,
    by_run_id: dict[str, dict[str, Any]],
    by_exp_seed: dict[tuple[str, int], list[dict[str, Any]]],
) -> dict[str, Any] | None:
    if run_id in by_run_id:
        return by_run_id[run_id]
    if seed is not None:
        exp_seed_key = f"{exp}_{seed}"
        candidates = by_exp_seed.get((exp, seed), [])
        if len(candidates) == 1:
            cand = candidates[0]
            cand_model = str(cand.get("model_short") or cand.get("model") or "").strip()
            if not cand_model or cand_model == model or model == "unknown":
                return cand
        elif len(candidates) > 1:
            model_matches = [
                c
                for c in candidates
                if str(c.get("model_short") or c.get("model") or "").strip() == model
            ]
            if len(model_matches) == 1:
                return model_matches[0]
            LOGGER.warning(
                "Ambiguous post-hoc match for run '%s' (model=%s, exp=%s, seed=%s); skipping.",
                run_id,
                model,
                exp,
                seed,
            )
            return None
        if exp_seed_key in by_run_id and len(candidates) == 0:
            return by_run_id[exp_seed_key]
    return None


def _select_final_row(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    for row in reversed(rows):
        if str(row.get("checkpoint", "")).strip() == "100%":
            return row
    return rows[-1]


def load_run_records(
    run_dirs: Sequence[Path],
    *,
    posthoc_dir: Path | None = None,
) -> list[RunRecord]:
    """Load normalized per-run metrics from run directories and optional post-hoc outputs."""
    by_run_id, by_exp_seed = _load_posthoc_lookup(posthoc_dir)
    records: list[RunRecord] = []

    for run_dir in run_dirs:
        meta = _read_json_dict(run_dir / "run_metadata.json")
        model, exp, seed = parse_run_identity(run_dir, meta)
        metric_rows = _read_run_metrics_rows(run_dir)
        final_row = _select_final_row(metric_rows) or {}

        metrics: dict[str, float] = {}
        for col in (
            "kl_divergence",
            "refusal_rate",
            "over_refusal_rate",
            "projection_strength",
            "weight_leakage",
        ):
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

        posthoc_row = _match_posthoc_row(run_dir.name, model, exp, seed, by_run_id, by_exp_seed)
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
                val_loss = _parse_float(final_row.get("val_loss"))
                if val_loss is not None:
                    try:
                        exp_loss = math.exp(val_loss)
                        fallback_ppl = exp_loss if math.isfinite(exp_loss) else None
                    except OverflowError:
                        fallback_ppl = None
            if fallback_ppl is not None:
                metrics["test_perplexity"] = fallback_ppl
                test_ppl_source = "val_fallback"

        records.append(
            RunRecord(
                run_id=run_dir.name,
                run_dir=run_dir,
                model=model,
                exp=exp,
                seed=seed,
                metrics=metrics,
                test_ppl_source=test_ppl_source,
            )
        )
    return records


def _exp_sort_key(exp: str) -> tuple[int, str]:
    try:
        return (EXPERIMENT_ORDER.index(exp), exp)
    except ValueError:
        return (len(EXPERIMENT_ORDER), exp)


def _format_metric_value(metric: str, val: float) -> str:
    if not math.isfinite(val):
        return "N/A"
    if metric == "peak_vram_mb":
        return f"{val:.1f}"
    return f"{val:.4f}"


def _format_mean_pm_std(metric: str, mean: float, std: float, n: int) -> str:
    if n == 0 or not math.isfinite(mean):
        return "N/A"
    if n == 1 or not math.isfinite(std):
        return _format_metric_value(metric, mean)
    return f"{_format_metric_value(metric, mean)} ± {_format_metric_value(metric, std)}"


def compute_summary_rows(records: Sequence[RunRecord]) -> list[dict[str, Any]]:
    """Aggregate multi-seed mean/std/min/max per ``(model, exp, metric)``."""
    grouped: dict[tuple[str, str], list[RunRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.model, rec.exp)].append(rec)

    sorted_keys = sorted(grouped.keys(), key=lambda pair: (pair[0], _exp_sort_key(pair[1])))
    summary_rows: list[dict[str, Any]] = []

    for model, exp in sorted_keys:
        group_recs = grouped[(model, exp)]
        seen_seeds: set[int] = set()
        for rec in group_recs:
            if rec.seed is not None:
                if rec.seed in seen_seeds:
                    LOGGER.warning(
                        "Duplicate run detected for (model=%s, exp=%s, seed=%d).",
                        model,
                        exp,
                        rec.seed,
                    )
                seen_seeds.add(rec.seed)

        sources = sorted({r.test_ppl_source for r in group_recs if r.test_ppl_source != "missing"})
        ppl_source = "+".join(sources) if sources else "missing"

        for metric in PRIMARY_METRICS:
            vals = [r.metrics[metric] for r in group_recs if metric in r.metrics]
            n = len(vals)
            if n == 0:
                mean = std = vmin = vmax = math.nan
            else:
                arr = np.asarray(vals, dtype=np.float64)
                mean = float(arr.mean())
                std = float(arr.std(ddof=1)) if n > 1 else 0.0
                vmin = float(arr.min())
                vmax = float(arr.max())

            summary_rows.append(
                {
                    "row_type": "summary",
                    "model": model,
                    "exp": exp,
                    "metric": metric,
                    "n_seeds": n,
                    "mean": mean,
                    "std": std,
                    "min": vmin,
                    "max": vmax,
                    "mean_pm_std": _format_mean_pm_std(metric, mean, std, n),
                    "test_perplexity_source": ppl_source if metric == "test_perplexity" else "",
                    "comparison": "",
                    "n_pairs": "",
                    "mean_diff": math.nan,
                    "t_stat": math.nan,
                    "t_pvalue": math.nan,
                    "wilcoxon_stat": math.nan,
                    "wilcoxon_pvalue": math.nan,
                    "note": "",
                }
            )
    return summary_rows


def compute_paired_tests(
    records: Sequence[RunRecord],
    *,
    comparisons: Sequence[tuple[str, str]] = PAIRED_COMPARISONS,
) -> list[dict[str, Any]]:
    """Run seed-paired t-test and Wilcoxon signed-rank tests within each model."""
    by_model_exp_seed: dict[str, dict[str, dict[int, RunRecord]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for rec in records:
        if rec.seed is not None:
            by_model_exp_seed[rec.model][rec.exp][rec.seed] = rec

    models = sorted(by_model_exp_seed.keys())
    if not models:
        models = sorted({r.model for r in records})

    test_rows: list[dict[str, Any]] = []
    for model in models:
        exp_map = by_model_exp_seed.get(model, {})
        for exp_a, exp_b in comparisons:
            comp_label = f"{exp_a}_vs_{exp_b}"
            seeds_a = exp_map.get(exp_a, {})
            seeds_b = exp_map.get(exp_b, {})
            common_seeds = sorted(set(seeds_a.keys()) & set(seeds_b.keys()))

            for metric in PRIMARY_METRICS:
                paired_vals: list[tuple[float, float]] = []
                for seed in common_seeds:
                    va = seeds_a[seed].metrics.get(metric)
                    vb = seeds_b[seed].metrics.get(metric)
                    if va is not None and vb is not None:
                        paired_vals.append((va, vb))

                n_pairs = len(paired_vals)
                mean_diff = math.nan
                t_stat = math.nan
                t_pvalue = math.nan
                w_stat = math.nan
                w_pvalue = math.nan
                notes: list[str] = []

                if n_pairs > 0:
                    arr_a = np.asarray([p[0] for p in paired_vals], dtype=np.float64)
                    arr_b = np.asarray([p[1] for p in paired_vals], dtype=np.float64)
                    diffs = arr_a - arr_b
                    mean_diff = float(diffs.mean())
                else:
                    arr_a = np.asarray([], dtype=np.float64)
                    arr_b = np.asarray([], dtype=np.float64)
                    diffs = np.asarray([], dtype=np.float64)

                if n_pairs < 3:
                    notes.append(f"insufficient_paired_seeds(n={n_pairs}<3)")
                elif np.allclose(diffs, 0.0, atol=1e-12):
                    notes.append("zero_difference")
                else:
                    if float(np.std(diffs, ddof=1)) == 0.0:
                        notes.append("constant_nonzero_difference")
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

                test_rows.append(
                    {
                        "row_type": "paired_test",
                        "model": model,
                        "exp": f"{exp_a} vs {exp_b}",
                        "metric": metric,
                        "n_seeds": n_pairs,
                        "mean": math.nan,
                        "std": math.nan,
                        "min": math.nan,
                        "max": math.nan,
                        "mean_pm_std": "",
                        "test_perplexity_source": "",
                        "comparison": comp_label,
                        "n_pairs": n_pairs,
                        "mean_diff": mean_diff,
                        "t_stat": t_stat,
                        "t_pvalue": t_pvalue,
                        "wilcoxon_stat": w_stat,
                        "wilcoxon_pvalue": w_pvalue,
                        "note": "; ".join(notes),
                    }
                )
    return test_rows


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.6f}"
    return str(value)


def _write_summary_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUMMARY_CSV_FIELDNAMES))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k)) for k in SUMMARY_CSV_FIELDNAMES})


def _fmt_p(val: Any) -> str:
    if isinstance(val, float) and math.isfinite(val):
        return f"{val:.4f}"
    return "NaN"


def render_summary_markdown(
    summary_rows: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
) -> str:
    """Render compact paper-ready Markdown tables for multi-seed means and paired tests."""
    lines: list[str] = ["# Multi-Seed Statistical Summary", ""]
    models = sorted({str(r["model"]) for r in summary_rows})

    for model in models:
        lines.append(f"## Model: `{model}`")
        lines.append("")

        model_summary = [r for r in summary_rows if r["model"] == model]
        exps = sorted({str(r["exp"]) for r in model_summary}, key=_exp_sort_key)
        lookup: dict[tuple[str, str], dict[str, Any]] = {
            (str(r["exp"]), str(r["metric"])): r for r in model_summary
        }

        header = ["Experiment", "n_seeds", *PRIMARY_METRICS]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        fallback_notes: list[str] = []
        for exp in exps:
            n_max = max(int(lookup[(exp, m)]["n_seeds"]) for m in PRIMARY_METRICS)
            cells = [f"`{exp}`", str(n_max)]
            for metric in PRIMARY_METRICS:
                rec = lookup[(exp, metric)]
                cells.append(str(rec["mean_pm_std"]))
                if metric == "test_perplexity" and "val_fallback" in str(
                    rec["test_perplexity_source"]
                ):
                    fallback_notes.append(f"`{exp}` ({rec['test_perplexity_source']})")
            lines.append("| " + " | ".join(cells) + " |")

        if fallback_notes:
            lines.append("")
            lines.append(
                "> Note: `test_perplexity` fell back to `metrics.csv` validation perplexity for: "
                + ", ".join(fallback_notes)
                + "."
            )

        lines.append("")
        lines.append("### Min / Max Range")
        lines.append("")
        lines.append("| Experiment | Metric | n_seeds | Mean ± Std | Min | Max |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for exp in exps:
            for metric in PRIMARY_METRICS:
                rec = lookup[(exp, metric)]
                min_s = _format_metric_value(metric, float(rec["min"]))
                max_s = _format_metric_value(metric, float(rec["max"]))
                lines.append(
                    f"| `{exp}` | `{metric}` | {rec['n_seeds']} | "
                    f"{rec['mean_pm_std']} | {min_s} | {max_s} |"
                )

        model_tests = [r for r in test_rows if r["model"] == model]
        if model_tests:
            lines.append("")
            lines.append("### Paired Statistical Tests (by seed)")
            lines.append("")
            lines.append(
                "| Comparison | Metric | n_pairs | Mean Diff (A−B) | t-stat | t p-value | "
                "Wilcoxon W | Wilcoxon p-value | Note |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for row in model_tests:
                metric = str(row["metric"])
                md_s = _format_metric_value(metric, float(row["mean_diff"]))
                t_s = f"{row['t_stat']:.4f}" if math.isfinite(float(row["t_stat"])) else "NaN"
                w_s = (
                    f"{row['wilcoxon_stat']:.4f}"
                    if math.isfinite(float(row["wilcoxon_stat"]))
                    else "NaN"
                )
                lines.append(
                    f"| `{row['comparison']}` | `{metric}` | {row['n_pairs']} | {md_s} | "
                    f"{t_s} | {_fmt_p(row['t_pvalue'])} | {w_s} | "
                    f"{_fmt_p(row['wilcoxon_pvalue'])} | {row['note']} |"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def aggregate_runs(
    run_dirs: Sequence[Path],
    *,
    runs_root: Path | None = None,
    posthoc_dir: Path | None = None,
    output_dir: Path,
) -> tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]]]:
    """Discover runs, compute summary & paired test stats, and write CSV + Markdown outputs."""
    valid_dirs = _discover_run_dirs(run_dirs, runs_root)
    records = load_run_records(valid_dirs, posthoc_dir=posthoc_dir)
    summary_rows = compute_summary_rows(records)
    test_rows = compute_paired_tests(records)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "summary_stats.csv"
    md_path = output_dir / "summary_stats.md"
    _write_summary_csv(csv_path, [*summary_rows, *test_rows])
    md_path.write_text(render_summary_markdown(summary_rows, test_rows), encoding="utf-8")

    LOGGER.info(
        "Aggregated %d runs into '%s' and '%s'.",
        len(records),
        csv_path,
        md_path,
    )
    return csv_path, md_path, summary_rows, test_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate multi-seed run metrics and run paired statistical significance tests."
        )
    )
    parser.add_argument(
        "--run-dirs",
        nargs="*",
        type=Path,
        default=[],
        help="Explicit list of experiment run directories.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Root directory scanned (1 level deep) for experiment run subdirectories.",
    )
    parser.add_argument(
        "--posthoc-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory containing posthoc_summary.csv, posthoc_test_eval.csv, "
            "or posthoc_summary.json for test_perplexity."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stats"),
        help="Output directory for summary_stats.csv and summary_stats.md.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    aggregate_runs(
        args.run_dirs,
        runs_root=args.runs_root,
        posthoc_dir=args.posthoc_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
