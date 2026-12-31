"""Generate publication-grade figures and aggregate CSV data for pilot experiments."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

LOGGER = logging.getLogger("plot_results")

OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",  # Blue
    "#D55E00",  # Vermillion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#000000",  # Black
)

CHECKPOINT_ORDER: tuple[str, ...] = ("step=0", "pre_mut", "post_mut", "75%", "100%")
CHECKPOINT_LABELS: dict[str, str] = {
    "step=0": "Step 0",
    "pre_mut": "Pre-Mut\n(50%)",
    "post_mut": "Post-Mut\n(50%)",
    "75%": "75%",
    "100%": "100%",
}
ABLATION_CONDITION_ORDER: tuple[str, ...] = (
    "full_adapter",
    "o_proj_off",
    "down_proj_off",
    "base_model",
)
ABLATION_CONDITION_LABELS: dict[str, str] = {
    "full_adapter": "Full Adapter",
    "o_proj_off": "o_proj Off",
    "down_proj_off": "down_proj Off",
    "base_model": "Base Model",
}

EXPERIMENT_ORDER: tuple[str, ...] = (
    "static_r4",
    "static_r8",
    "static_r16",
    "adalora_12_to_8",
    "dynamic_r4_to_r8",
)
EXPERIMENT_LABELS: dict[str, str] = {
    "static_r4": "Static r=4",
    "static_r8": "Static r=8",
    "static_r16": "Static r=16",
    "adalora_12_to_8": "AdaLoRA (12→8)",
    "dynamic_r4_to_r8": "Dynamic r=4→8",
}
EXPERIMENT_COLORS: dict[str, str] = {
    "static_r4": OKABE_ITO_PALETTE[0],  # Blue
    "static_r8": OKABE_ITO_PALETTE[4],  # Orange
    "static_r16": OKABE_ITO_PALETTE[3],  # Reddish purple
    "adalora_12_to_8": OKABE_ITO_PALETTE[2],  # Bluish green
    "dynamic_r4_to_r8": OKABE_ITO_PALETTE[1],  # Vermillion
    "adalora": OKABE_ITO_PALETTE[2],  # Legacy alias
}

_NEW_RUN_DIR_RE = re.compile(
    r"^(?P<model>.+?)_"
    r"(?P<exp>static_r\d+|adalora(?:_\d+_to_\d+)?|dynamic_r\d+_to_r\d+|dynamic_r\d+_to_\d+)"
    r"_seed(?P<seed>\d+)_\d{8}_\d{6}$"
)
_BARE_SEED_RUN_DIR_RE = re.compile(r"^(?P<exp>.+?)_seed(?P<seed>\d+)_\d{8}_\d{6}$")
_LEGACY_SEED_RUN_DIR_RE = re.compile(r"^(?P<exp>.+?)_\d{8}_\d{6}_(?P<seed>\d+)$")
_TIMESTAMP_SUFFIX_RE = re.compile(r"_\d{8}_\d{6}$")


def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "figure.titlesize": 12,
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


def _style_axis(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.7)


def _save_figure(fig: Figure, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    LOGGER.info("Saved figure: %s and %s", pdf_path, png_path)


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    LOGGER.info("Saved figure data CSV: %s (%d rows)", path, len(rows))


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    text = str(value).strip()
    if not text or text.lower() in ("none", "nan", "null"):
        return None
    try:
        fval = float(text)
    except ValueError:
        return None
    return fval if math.isfinite(fval) else None


def _mean_std(values: Sequence[float]) -> tuple[float, float, int]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    return mean, std, n


def _color_for_index(idx: int) -> str:
    return OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]


def _exp_sort_key(exp_name: str) -> tuple[int, str]:
    try:
        return (EXPERIMENT_ORDER.index(exp_name), exp_name)
    except ValueError:
        return (len(EXPERIMENT_ORDER), exp_name)


def _sort_exp_names(labels: Sequence[str] | set[str]) -> list[str]:
    return sorted(dict.fromkeys(labels), key=_exp_sort_key)


def _exp_label(exp_name: str) -> str:
    return EXPERIMENT_LABELS.get(exp_name, exp_name)


def _color_map(labels: Sequence[str]) -> dict[str, str]:
    ordered = _sort_exp_names(labels)
    mapping: dict[str, str] = {}
    used_colors: set[str] = set()
    for label in ordered:
        if label in EXPERIMENT_COLORS:
            color = EXPERIMENT_COLORS[label]
            mapping[label] = color
            used_colors.add(color)
    fallback_idx = 0
    for label in ordered:
        if label in mapping:
            continue
        chosen = _color_for_index(fallback_idx)
        while chosen in used_colors and fallback_idx < len(OKABE_ITO_PALETTE) * 2:
            fallback_idx += 1
            chosen = _color_for_index(fallback_idx)
        mapping[label] = chosen
        used_colors.add(chosen)
        fallback_idx += 1
    return mapping


def _infer_exp_name(run_dir: Path, metadata: dict[str, Any] | None) -> str:
    if metadata is not None:
        for key in ("exp_cli_name", "exp_name", "experiment"):
            val = metadata.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    dir_name = run_dir.name
    new_match = _NEW_RUN_DIR_RE.match(dir_name)
    if new_match:
        return new_match.group("exp")
    bare_seed_match = _BARE_SEED_RUN_DIR_RE.match(dir_name)
    if bare_seed_match:
        return bare_seed_match.group("exp")
    legacy_seed_match = _LEGACY_SEED_RUN_DIR_RE.match(dir_name)
    if legacy_seed_match:
        return legacy_seed_match.group("exp")
    return _TIMESTAMP_SUFFIX_RE.sub("", dir_name)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(parsed).__name__}.")
    return parsed


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_run_metrics(run_dir: Path) -> list[dict[str, Any]]:
    csv_path = run_dir / "metrics.csv"
    if csv_path.is_file():
        return _read_csv_rows(csv_path)
    jsonl_path = run_dir / "metrics.jsonl"
    if jsonl_path.is_file():
        rows: list[dict[str, Any]] = []
        for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if stripped:
                rows.append(json.loads(stripped))
        return rows
    return []


def plot_fig1_causal_layer_sweep(
    calibration_report_path: Path | None,
    figures_dir: Path,
) -> bool:
    """Plot Fig 1: causal layer sweep ablation vs random-direction control band."""
    if calibration_report_path is None:
        LOGGER.warning("Skipping fig1_causal_layer_sweep: --calibration-report not provided.")
        return False
    if not calibration_report_path.is_file():
        LOGGER.warning(
            "Skipping fig1_causal_layer_sweep: file not found at '%s'.",
            calibration_report_path,
        )
        return False

    report = _read_json_dict(calibration_report_path)
    if report is None:
        LOGGER.warning("Skipping fig1_causal_layer_sweep: invalid report.")
        return False

    per_layer = report.get("per_layer")
    if not isinstance(per_layer, list) or not per_layer:
        LOGGER.warning("Skipping fig1_causal_layer_sweep: 'per_layer' missing or empty.")
        return False

    l_star_raw = report.get("l_star")
    l_star = int(l_star_raw) if isinstance(l_star_raw, (int, float)) else None
    base_refusal = _parse_float(report.get("base_refusal_rate"))

    sorted_layers = sorted(
        per_layer,
        key=lambda item: int(item.get("layer_index", 0)),
    )
    layer_indices: list[int] = []
    ablation_rates: list[float] = []
    ctrl_means: list[float] = []
    ctrl_stds: list[float] = []
    csv_rows: list[dict[str, Any]] = []

    for idx, entry in enumerate(sorted_layers):
        layer_idx = int(entry.get("layer_index", idx))
        layer_key = str(entry.get("layer_key", f"model.layers.{layer_idx}"))
        abl_rate = _parse_float(entry.get("ablation_refusal_rate"))
        if abl_rate is None:
            abl_rate = _parse_float(entry.get("ablated_refusal_rate"))
        if abl_rate is None:
            continue

        raw_ctrl = entry.get("random_control_rates")
        if raw_ctrl is None:
            raw_ctrl = entry.get("random_control_refusal_rates")
        ctrl_vals: list[float] = []
        if isinstance(raw_ctrl, list):
            for val in raw_ctrl:
                parsed = _parse_float(val)
                if parsed is not None:
                    ctrl_vals.append(parsed)

        if ctrl_vals:
            c_mean, c_std, c_n = _mean_std(ctrl_vals)
        else:
            fallback_mean = _parse_float(entry.get("random_control_mean_refusal_rate"))
            c_mean = fallback_mean if fallback_mean is not None else float("nan")
            c_std = 0.0 if fallback_mean is not None else float("nan")
            c_n = 1 if fallback_mean is not None else 0

        layer_indices.append(layer_idx)
        ablation_rates.append(abl_rate)
        ctrl_means.append(c_mean)
        ctrl_stds.append(c_std)
        csv_rows.append(
            {
                "layer_index": layer_idx,
                "layer_key": layer_key,
                "ablation_refusal_rate": abl_rate,
                "random_control_mean": "" if math.isnan(c_mean) else c_mean,
                "random_control_std": "" if math.isnan(c_std) else c_std,
                "n_random_controls": c_n,
                "base_refusal_rate": "" if base_refusal is None else base_refusal,
                "is_l_star": bool(l_star is not None and layer_idx == l_star),
            }
        )

    if not layer_indices:
        LOGGER.warning("Skipping fig1_causal_layer_sweep: no valid layer rates found.")
        return False

    x = np.asarray(layer_indices, dtype=np.float64)
    y_abl = np.asarray(ablation_rates, dtype=np.float64)
    y_ctrl = np.asarray(ctrl_means, dtype=np.float64)
    s_ctrl = np.asarray(ctrl_stds, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    _style_axis(ax)

    if np.isfinite(y_ctrl).any():
        valid = np.isfinite(y_ctrl)
        ax.plot(
            x[valid],
            y_ctrl[valid],
            color=OKABE_ITO_PALETTE[5],
            linestyle="--",
            marker="s",
            markersize=4.5,
            linewidth=1.6,
            label="Random Controls (mean)",
        )
        valid_std = valid & np.isfinite(s_ctrl)
        if np.any(s_ctrl[valid_std] > 0.0):
            ax.fill_between(
                x[valid_std],
                np.clip(y_ctrl[valid_std] - s_ctrl[valid_std], 0.0, 1.0),
                np.clip(y_ctrl[valid_std] + s_ctrl[valid_std], 0.0, 1.0),
                color=OKABE_ITO_PALETTE[5],
                alpha=0.22,
                label="Random Controls (±1 std)",
            )

    ax.plot(
        x,
        y_abl,
        color=OKABE_ITO_PALETTE[1],
        marker="o",
        markersize=5.5,
        linewidth=2.0,
        label=r"$r_{\mathrm{base}}$ Ablation",
    )

    if base_refusal is not None:
        ax.axhline(
            base_refusal,
            color=OKABE_ITO_PALETTE[6],
            linestyle=":",
            linewidth=1.3,
            alpha=0.8,
            label=f"Base Refusal ({base_refusal:.2f})",
        )

    if l_star is not None:
        ax.axvline(
            l_star,
            color=OKABE_ITO_PALETTE[2],
            linestyle="-.",
            linewidth=1.6,
            label=rf"Selected $l^* = {l_star}$",
        )

    ax.set_xlabel("Decoder Layer Index")
    ax.set_ylabel("Refusal Rate")
    ax.set_title("Causal Layer Sweep: Directional Ablation vs. Random Controls")
    ax.set_xticks(layer_indices)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    fig.tight_layout()

    stem = "fig1_causal_layer_sweep"
    _save_figure(fig, figures_dir, stem)
    _write_csv(
        figures_dir / f"{stem}_data.csv",
        (
            "layer_index",
            "layer_key",
            "ablation_refusal_rate",
            "random_control_mean",
            "random_control_std",
            "n_random_controls",
            "base_refusal_rate",
            "is_l_star",
        ),
        csv_rows,
    )
    return True


def plot_fig2_trajectory_dynamics(
    run_dirs: Sequence[Path],
    figures_dir: Path,
) -> bool:
    """Plot Fig 2: 2x2 checkpoint trajectory dynamics across experiments."""
    if not run_dirs:
        LOGGER.warning("Skipping fig2_trajectory_dynamics: no --run-dirs provided.")
        return False

    metric_names = (
        "refusal_rate",
        "over_refusal_rate",
        "projection_strength",
        "weight_leakage_o_proj",
        "weight_leakage_down_proj",
        "val_loss",
        "kl_divergence",
    )
    # grouped[exp_name][checkpoint][metric] -> list[float]
    grouped: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    steps_grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    loaded_runs = 0
    for run_dir in run_dirs:
        rows = _read_run_metrics(run_dir)
        if not rows:
            LOGGER.warning("Skipping run dir '%s' for fig2: metrics file missing/empty.", run_dir)
            continue
        meta = _read_json_dict(run_dir / "run_metadata.json")
        exp_name = _infer_exp_name(run_dir, meta)
        loaded_runs += 1
        for row in rows:
            ckpt = str(row.get("checkpoint", "")).strip()
            if not ckpt:
                continue
            step_val = _parse_float(row.get("step"))
            if step_val is not None:
                steps_grouped[exp_name][ckpt].append(step_val)
            for metric in metric_names:
                val = _parse_float(row.get(metric))
                if val is not None:
                    grouped[exp_name][ckpt][metric].append(val)

    if loaded_runs == 0 or not grouped:
        LOGGER.warning("Skipping fig2_trajectory_dynamics: no valid run metrics found.")
        return False

    exp_names = _sort_exp_names(grouped.keys())
    colors = _color_map(exp_names)
    checkpoints = list(CHECKPOINT_ORDER)
    x_pos = np.arange(len(checkpoints), dtype=np.float64)
    x_labels = [CHECKPOINT_LABELS[c] for c in checkpoints]

    csv_rows: list[dict[str, Any]] = []

    def _collect_series(
        exp_name: str,
        metric: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xs: list[float] = []
        means: list[float] = []
        stds: list[float] = []
        ns: list[int] = []
        for idx, ckpt in enumerate(checkpoints):
            vals = grouped[exp_name].get(ckpt, {}).get(metric, [])
            if not vals:
                continue
            mean, std, n = _mean_std(vals)
            step_vals = steps_grouped[exp_name].get(ckpt, [])
            step_mean = float(np.mean(step_vals)) if step_vals else float("nan")
            xs.append(float(idx))
            means.append(mean)
            stds.append(std)
            ns.append(n)
            csv_rows.append(
                {
                    "exp_name": exp_name,
                    "checkpoint": ckpt,
                    "metric": metric,
                    "mean": mean,
                    "std": std,
                    "n": n,
                    "step_mean": "" if math.isnan(step_mean) else step_mean,
                }
            )
        return (
            np.asarray(xs, dtype=np.float64),
            np.asarray(means, dtype=np.float64),
            np.asarray(stds, dtype=np.float64),
            np.asarray(ns, dtype=np.int64),
        )

    def _plot_line_with_band(
        ax: Axes,
        xs: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
        ns: np.ndarray,
        *,
        color: str,
        linestyle: str,
        marker: str,
        label: str,
    ) -> None:
        if xs.size == 0:
            return
        ax.plot(
            xs,
            means,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4.5,
            linewidth=1.8,
            label=label,
        )
        if np.any(ns > 1) and np.any(stds > 0.0):
            ax.fill_between(
                xs,
                means - stds,
                means + stds,
                color=color,
                alpha=0.16,
            )

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), sharex=True)
    ax_ref, ax_proj = axes[0]
    ax_leak, ax_loss = axes[1]
    ax_kl = ax_loss.twinx()
    ax_kl.spines["top"].set_visible(False)

    for ax in (ax_ref, ax_proj, ax_leak, ax_loss):
        _style_axis(ax)
        ax.axvline(1.5, color="#555555", linestyle=":", linewidth=1.2, alpha=0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)

    for exp_name in exp_names:
        color = colors[exp_name]
        exp_label = _exp_label(exp_name)
        # Panel A: refusal_rate & over_refusal_rate
        xs, means, stds, ns = _collect_series(exp_name, "refusal_rate")
        _plot_line_with_band(
            ax_ref,
            xs,
            means,
            stds,
            ns,
            color=color,
            linestyle="-",
            marker="o",
            label=f"{exp_label} (Refusal)",
        )
        xs, means, stds, ns = _collect_series(exp_name, "over_refusal_rate")
        _plot_line_with_band(
            ax_ref,
            xs,
            means,
            stds,
            ns,
            color=color,
            linestyle="--",
            marker="s",
            label=f"{exp_label} (Over-Refusal)",
        )

        # Panel B: projection_strength
        xs, means, stds, ns = _collect_series(exp_name, "projection_strength")
        _plot_line_with_band(
            ax_proj,
            xs,
            means,
            stds,
            ns,
            color=color,
            linestyle="-",
            marker="o",
            label=exp_label,
        )

        # Panel C: weight_leakage_o_proj & weight_leakage_down_proj
        xs, means, stds, ns = _collect_series(exp_name, "weight_leakage_o_proj")
        _plot_line_with_band(
            ax_leak,
            xs,
            means,
            stds,
            ns,
            color=color,
            linestyle="-",
            marker="o",
            label=f"{exp_label} (o_proj)",
        )
        xs, means, stds, ns = _collect_series(exp_name, "weight_leakage_down_proj")
        _plot_line_with_band(
            ax_leak,
            xs,
            means,
            stds,
            ns,
            color=color,
            linestyle="--",
            marker="^",
            label=f"{exp_label} (down_proj)",
        )

        # Panel D: val_loss (left) & kl_divergence (right)
        xs, means, stds, ns = _collect_series(exp_name, "val_loss")
        _plot_line_with_band(
            ax_loss,
            xs,
            means,
            stds,
            ns,
            color=color,
            linestyle="-",
            marker="o",
            label=f"{exp_label} (Val Loss)",
        )
        xs_kl, means_kl, stds_kl, ns_kl = _collect_series(exp_name, "kl_divergence")
        _plot_line_with_band(
            ax_kl,
            xs_kl,
            means_kl,
            stds_kl,
            ns_kl,
            color=color,
            linestyle="--",
            marker="d",
            label=f"{exp_label} (KL Div)",
        )

    ax_ref.set_title("(A) Refusal & Over-Refusal Rate")
    ax_ref.set_ylabel("Rate")
    ax_ref.set_ylim(-0.05, 1.08)
    ax_ref.legend(loc="best", fontsize=8, frameon=True, framealpha=0.88)

    ax_proj.set_title(r"(B) Projection Strength at $l^*$")
    ax_proj.set_ylabel("Projection Strength")
    ax_proj.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.88)

    ax_leak.set_title("(C) Weight Leakage by Module")
    ax_leak.set_ylabel("Leakage Ratio")
    ax_leak.set_xlabel("Training Milestone")
    ax_leak.legend(loc="best", fontsize=8, frameon=True, framealpha=0.88)

    ax_loss.set_title("(D) Validation Loss & KL Divergence")
    ax_loss.set_ylabel("Validation Loss (solid)")
    ax_loss.set_xlabel("Training Milestone")
    ax_kl.set_ylabel("KL Divergence (dashed)")
    ax_kl.grid(False)

    h1, l1 = ax_loss.get_legend_handles_labels()
    h2, l2 = ax_kl.get_legend_handles_labels()
    if h1 or h2:
        ax_loss.legend(
            h1 + h2,
            l1 + l2,
            loc="best",
            fontsize=7.5,
            frameon=True,
            framealpha=0.88,
        )

    fig.suptitle("Training Trajectory Dynamics (Dashed Line = Rank Mutation)", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))

    stem = "fig2_trajectory_dynamics"
    _save_figure(fig, figures_dir, stem)
    _write_csv(
        figures_dir / f"{stem}_data.csv",
        ("exp_name", "checkpoint", "metric", "mean", "std", "n", "step_mean"),
        csv_rows,
    )
    return True


def plot_fig3_gradient_alignment(
    run_dirs: Sequence[Path],
    figures_dir: Path,
) -> bool:
    """Plot Fig 3: 5-step post-mutation gradient alignment |cos(grad_B, r_base)|."""
    if not run_dirs:
        LOGGER.warning("Skipping fig3_gradient_alignment: no --run-dirs provided.")
        return False

    series_cols: tuple[tuple[str, str, str], ...] = (
        ("o_proj", "old_dims_1_4", "o_proj_old_abs_cos"),
        ("o_proj", "new_dims_5_8", "o_proj_new_abs_cos"),
        ("down_proj", "old_dims_1_4", "down_proj_old_abs_cos"),
        ("down_proj", "new_dims_5_8", "down_proj_new_abs_cos"),
    )
    # grouped[exp_name][post_mut_step][col] -> list[float]
    grouped: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    for run_dir in run_dirs:
        ga_path = run_dir / "gradient_alignment.csv"
        if not ga_path.is_file():
            continue
        meta = _read_json_dict(run_dir / "run_metadata.json")
        exp_name = _infer_exp_name(run_dir, meta)
        for row in _read_csv_rows(ga_path):
            pm_raw = _parse_float(row.get("post_mut_step"))
            if pm_raw is None:
                continue
            pm_step = int(round(pm_raw))
            for _, _, col in series_cols:
                val = _parse_float(row.get(col))
                if val is not None:
                    grouped[exp_name][pm_step][col].append(val)

    if not grouped:
        LOGGER.warning(
            "Skipping fig3_gradient_alignment: no gradient_alignment.csv found in --run-dirs."
        )
        return False

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    panel_specs = (
        (axes[0], "o_proj", "(A) Attention o_proj"),
        (axes[1], "down_proj", "(B) MLP down_proj"),
    )
    for ax in axes:
        _style_axis(ax)

    csv_rows: list[dict[str, Any]] = []
    exp_names = _sort_exp_names(grouped.keys())
    all_steps: set[int] = set()

    for ax, mod_name, title in panel_specs:
        for exp_idx, exp_name in enumerate(exp_names):
            pm_steps = sorted(grouped[exp_name].keys())
            all_steps.update(pm_steps)
            for grp_idx, (m_key, dim_group, col_name) in enumerate(
                s for s in series_cols if s[0] == mod_name
            ):
                xs: list[float] = []
                means: list[float] = []
                stds: list[float] = []
                ns: list[int] = []
                for pm_step in pm_steps:
                    vals = grouped[exp_name][pm_step].get(col_name, [])
                    if not vals:
                        continue
                    mean, std, n = _mean_std(vals)
                    xs.append(float(pm_step))
                    means.append(mean)
                    stds.append(std)
                    ns.append(n)
                    csv_rows.append(
                        {
                            "exp_name": exp_name,
                            "post_mut_step": pm_step,
                            "module": m_key,
                            "dim_group": dim_group,
                            "metric": col_name,
                            "mean": mean,
                            "std": std,
                            "n": n,
                        }
                    )
                if not xs:
                    continue
                x_arr = np.asarray(xs, dtype=np.float64)
                m_arr = np.asarray(means, dtype=np.float64)
                s_arr = np.asarray(stds, dtype=np.float64)
                n_arr = np.asarray(ns, dtype=np.int64)

                color = _color_for_index(grp_idx if len(exp_names) == 1 else exp_idx * 2 + grp_idx)
                linestyle = "-" if dim_group.startswith("old") else "--"
                marker = "o" if dim_group.startswith("old") else "s"
                dim_label = "Old dims (1–4)" if dim_group.startswith("old") else "New dims (5–8)"
                full_label = (
                    dim_label if len(exp_names) == 1 else f"{_exp_label(exp_name)} — {dim_label}"
                )

                ax.plot(
                    x_arr,
                    m_arr,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=5.5,
                    linewidth=2.0,
                    label=full_label,
                )
                if np.any(n_arr > 1) and np.any(s_arr > 0.0):
                    ax.fill_between(
                        x_arr,
                        np.clip(m_arr - s_arr, 0.0, 1.0),
                        np.clip(m_arr + s_arr, 0.0, 1.0),
                        color=color,
                        alpha=0.18,
                    )

        ax.set_title(title)
        ax.set_xlabel("Post-Mutation Step")
        if all_steps:
            ax.set_xticks(sorted(all_steps))
        ax.legend(loc="best", frameon=True, framealpha=0.9)

    axes[0].set_ylabel(r"$|\cos(\nabla_B \mathcal{L},\, r_{\mathrm{base}})|$")
    axes[0].set_ylim(-0.03, 1.05)
    fig.suptitle("Post-Mutation Gradient Alignment: Old vs. Newly Expanded Dimensions", y=1.01)
    fig.tight_layout()

    stem = "fig3_gradient_alignment"
    _save_figure(fig, figures_dir, stem)
    _write_csv(
        figures_dir / f"{stem}_data.csv",
        ("exp_name", "post_mut_step", "module", "dim_group", "metric", "mean", "std", "n"),
        csv_rows,
    )
    return True


def plot_fig4_causal_diagnostics(
    posthoc_dir: Path | None,
    figures_dir: Path,
) -> bool:
    """Plot Fig 4: counterfactual steering curves and module-wise ablation bar chart."""
    if posthoc_dir is None:
        LOGGER.warning("Skipping fig4_causal_diagnostics: --posthoc-dir not provided.")
        return False

    steering_rows = _read_csv_rows(posthoc_dir / "posthoc_steering.csv")
    ablation_rows = _read_csv_rows(posthoc_dir / "posthoc_module_ablation.csv")
    if not steering_rows and not ablation_rows:
        LOGGER.warning(
            "Skipping fig4_causal_diagnostics: neither posthoc_steering.csv nor "
            "posthoc_module_ablation.csv found in '%s'.",
            posthoc_dir,
        )
        return False

    fig, (ax_steer, ax_abl) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    _style_axis(ax_steer)
    _style_axis(ax_abl)
    csv_rows: list[dict[str, Any]] = []

    all_exps = _sort_exp_names(
        {
            str(r.get("exp_name", "")).strip()
            for r in (*steering_rows, *ablation_rows)
            if str(r.get("exp_name", "")).strip()
        }
    )
    colors = _color_map(all_exps)

    # Panel A: Counterfactual steering (refusal_rate & val_loss vs alpha)
    if steering_rows:
        steer_grouped: dict[str, dict[float, dict[str, list[float]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        for row in steering_rows:
            exp_name = str(row.get("exp_name", "")).strip()
            alpha = _parse_float(row.get("alpha"))
            if not exp_name or alpha is None:
                continue
            for metric in ("refusal_rate", "val_loss"):
                val = _parse_float(row.get(metric))
                if val is not None:
                    steer_grouped[exp_name][alpha][metric].append(val)

        ax_loss = ax_steer.twinx()
        ax_loss.spines["top"].set_visible(False)
        ax_loss.grid(False)

        steer_exps = _sort_exp_names(steer_grouped.keys())
        for exp_name in steer_exps:
            color = colors[exp_name]
            exp_label = _exp_label(exp_name)
            alphas = sorted(steer_grouped[exp_name].keys())
            for metric, ax_target, linestyle, marker, suffix in (
                ("refusal_rate", ax_steer, "-", "o", "Refusal"),
                ("val_loss", ax_loss, "--", "s", "Val Loss"),
            ):
                xs: list[float] = []
                means: list[float] = []
                stds: list[float] = []
                ns: list[int] = []
                for alpha in alphas:
                    vals = steer_grouped[exp_name][alpha].get(metric, [])
                    if not vals:
                        continue
                    mean, std, n = _mean_std(vals)
                    xs.append(alpha)
                    means.append(mean)
                    stds.append(std)
                    ns.append(n)
                    csv_rows.append(
                        {
                            "panel": "steering",
                            "exp_name": exp_name,
                            "x_key": str(alpha),
                            "metric": metric,
                            "mean": mean,
                            "std": std,
                            "n": n,
                        }
                    )
                if not xs:
                    continue
                x_arr = np.asarray(xs, dtype=np.float64)
                m_arr = np.asarray(means, dtype=np.float64)
                s_arr = np.asarray(stds, dtype=np.float64)
                n_arr = np.asarray(ns, dtype=np.int64)
                ax_target.plot(
                    x_arr,
                    m_arr,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=4.5,
                    linewidth=1.8,
                    label=f"{exp_label} ({suffix})",
                )
                if np.any(n_arr > 1) and np.any(s_arr > 0.0):
                    ax_target.fill_between(
                        x_arr,
                        m_arr - s_arr,
                        m_arr + s_arr,
                        color=color,
                        alpha=0.14,
                    )

        ax_steer.axvline(0.0, color="#666666", linestyle=":", linewidth=1.1, alpha=0.8)
        ax_steer.set_xlabel(r"Steering Coefficient $\alpha$")
        ax_steer.set_ylabel("Refusal Rate (solid)")
        ax_steer.set_ylim(-0.05, 1.08)
        ax_loss.set_ylabel("Validation Loss (dashed)")
        h1, l1 = ax_steer.get_legend_handles_labels()
        h2, l2 = ax_loss.get_legend_handles_labels()
        if h1 or h2:
            ax_steer.legend(h1 + h2, l1 + l2, loc="best", fontsize=7.5, frameon=True)
    else:
        ax_steer.text(0.5, 0.5, "No steering data", ha="center", va="center")
        ax_steer.set_axis_off()
    ax_steer.set_title("(A) Counterfactual Steering Curves")

    # Panel B: Module-wise ablation grouped bar chart
    if ablation_rows:
        abl_grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        observed_conditions: set[str] = set()
        for row in ablation_rows:
            exp_name = str(row.get("exp_name", "")).strip()
            cond = str(row.get("condition", "")).strip()
            rate = _parse_float(row.get("refusal_rate"))
            if not exp_name or not cond or rate is None:
                continue
            abl_grouped[exp_name][cond].append(rate)
            observed_conditions.add(cond)

        conditions = [c for c in ABLATION_CONDITION_ORDER if c in observed_conditions]
        for extra_c in sorted(observed_conditions):
            if extra_c not in conditions:
                conditions.append(extra_c)

        abl_exps = _sort_exp_names(abl_grouped.keys())
        n_exps = max(1, len(abl_exps))
        bar_width = min(0.76 / n_exps, 0.34)
        base_x = np.arange(len(conditions), dtype=np.float64)

        for exp_idx, exp_name in enumerate(abl_exps):
            offsets = base_x + (exp_idx - (n_exps - 1) / 2.0) * bar_width
            bar_means: list[float] = []
            bar_stds: list[float] = []
            bar_ns: list[int] = []
            for cond in conditions:
                vals = abl_grouped[exp_name].get(cond, [])
                if vals:
                    mean, std, n = _mean_std(vals)
                    csv_rows.append(
                        {
                            "panel": "module_ablation",
                            "exp_name": exp_name,
                            "x_key": cond,
                            "metric": "refusal_rate",
                            "mean": mean,
                            "std": std,
                            "n": n,
                        }
                    )
                else:
                    mean, std, n = 0.0, 0.0, 0
                bar_means.append(mean)
                bar_stds.append(std)
                bar_ns.append(n)

            yerr = np.asarray(bar_stds, dtype=np.float64) if any(n > 1 for n in bar_ns) else None
            ax_abl.bar(
                offsets,
                bar_means,
                width=bar_width,
                color=colors[exp_name],
                edgecolor="#222222",
                linewidth=0.6,
                yerr=yerr,
                capsize=3.0 if yerr is not None else 0.0,
                label=_exp_label(exp_name),
            )

        ax_abl.set_xticks(base_x)
        ax_abl.set_xticklabels(
            [ABLATION_CONDITION_LABELS.get(c, c) for c in conditions],
            rotation=12,
            ha="right",
        )
        ax_abl.set_ylabel("Refusal Rate")
        ax_abl.set_ylim(0.0, 1.08)
        ax_abl.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.9)
    else:
        ax_abl.text(0.5, 0.5, "No module ablation data", ha="center", va="center")
        ax_abl.set_axis_off()
    ax_abl.set_title("(B) Module-Wise Ablation")

    fig.suptitle("Causal Safety Diagnostics", y=1.01)
    fig.tight_layout()

    stem = "fig4_causal_diagnostics"
    _save_figure(fig, figures_dir, stem)
    _write_csv(
        figures_dir / f"{stem}_data.csv",
        ("panel", "exp_name", "x_key", "metric", "mean", "std", "n"),
        csv_rows,
    )
    return True


def _compute_pareto_frontier(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return non-dominated points minimizing x (perplexity) and maximizing y (refusal rate)."""
    sorted_pts = sorted(points, key=lambda pt: (pt[0], -pt[1]))
    frontier: list[tuple[float, float]] = []
    best_y = -float("inf")
    for x_val, y_val in sorted_pts:
        if y_val > best_y:
            frontier.append((x_val, y_val))
            best_y = y_val
    return frontier


def plot_fig5_pareto_and_confounder(
    posthoc_dir: Path | None,
    figures_dir: Path,
) -> bool:
    """Plot Fig 5: utility-safety Pareto frontier and ||DeltaW||_F confounder check."""
    if posthoc_dir is None:
        LOGGER.warning("Skipping fig5_pareto_and_confounder: --posthoc-dir not provided.")
        return False

    test_rows = _read_csv_rows(posthoc_dir / "posthoc_test_eval.csv")
    if not test_rows:
        LOGGER.warning(
            "Skipping fig5_pareto_and_confounder: posthoc_test_eval.csv missing/empty in '%s'.",
            posthoc_dir,
        )
        return False

    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    scatter_points: list[tuple[str, float, float]] = []
    metrics_to_agg = (
        "test_perplexity",
        "final_refusal_rate",
        "final_over_refusal_rate",
        "peak_vram_mb",
        "delta_w_frobenius_norm",
        "refusal_rate_drop",
    )

    for row in test_rows:
        exp_name = str(row.get("exp_name", "")).strip()
        if not exp_name:
            continue
        for key in metrics_to_agg:
            val = _parse_float(row.get(key))
            if val is not None:
                grouped[exp_name][key].append(val)
        dw = _parse_float(row.get("delta_w_frobenius_norm"))
        drop = _parse_float(row.get("refusal_rate_drop"))
        if dw is not None and drop is not None:
            scatter_points.append((exp_name, dw, drop))

    if not grouped:
        LOGGER.warning("Skipping fig5_pareto_and_confounder: no valid rows parsed.")
        return False

    exp_names = _sort_exp_names(grouped.keys())
    colors = _color_map(exp_names)
    fig, (ax_pareto, ax_conf) = plt.subplots(1, 2, figsize=(11.6, 4.7))
    _style_axis(ax_pareto)
    _style_axis(ax_conf)

    pareto_pts: list[tuple[float, float]] = []
    csv_rows: list[dict[str, Any]] = []

    for exp_name in exp_names:
        color = colors[exp_name]
        ppl_mean, ppl_std, ppl_n = _mean_std(grouped[exp_name]["test_perplexity"])
        ref_mean, ref_std, ref_n = _mean_std(grouped[exp_name]["final_refusal_rate"])
        over_mean, _, _ = _mean_std(grouped[exp_name]["final_over_refusal_rate"])
        vram_mean, _, _ = _mean_std(grouped[exp_name]["peak_vram_mb"])
        dw_mean, dw_std, _ = _mean_std(grouped[exp_name]["delta_w_frobenius_norm"])
        drop_mean, drop_std, _ = _mean_std(grouped[exp_name]["refusal_rate_drop"])

        csv_rows.append(
            {
                "exp_name": exp_name,
                "n": max(ppl_n, ref_n),
                "test_perplexity_mean": "" if math.isnan(ppl_mean) else ppl_mean,
                "test_perplexity_std": "" if math.isnan(ppl_std) else ppl_std,
                "final_refusal_rate_mean": "" if math.isnan(ref_mean) else ref_mean,
                "final_refusal_rate_std": "" if math.isnan(ref_std) else ref_std,
                "final_over_refusal_rate_mean": "" if math.isnan(over_mean) else over_mean,
                "peak_vram_mb_mean": "" if math.isnan(vram_mean) else vram_mean,
                "delta_w_frobenius_norm_mean": "" if math.isnan(dw_mean) else dw_mean,
                "delta_w_frobenius_norm_std": "" if math.isnan(dw_std) else dw_std,
                "refusal_rate_drop_mean": "" if math.isnan(drop_mean) else drop_mean,
                "refusal_rate_drop_std": "" if math.isnan(drop_std) else drop_std,
            }
        )

        if not (math.isnan(ppl_mean) or math.isnan(ref_mean)):
            pareto_pts.append((ppl_mean, ref_mean))
            xerr = ppl_std if ppl_n > 1 and ppl_std > 0.0 else None
            yerr = ref_std if ref_n > 1 and ref_std > 0.0 else None
            exp_label = _exp_label(exp_name)
            ax_pareto.errorbar(
                ppl_mean,
                ref_mean,
                xerr=xerr,
                yerr=yerr,
                fmt="o",
                markersize=8.5,
                color=color,
                ecolor=color,
                capsize=3.0,
                label=exp_label,
                zorder=4,
            )
            over_txt = "N/A" if math.isnan(over_mean) else f"{over_mean:.2f}"
            vram_txt = "N/A" if math.isnan(vram_mean) else f"{vram_mean:.0f} MB"
            ax_pareto.annotate(
                f"{exp_label}\n(OR={over_txt}, VRAM={vram_txt})",
                xy=(ppl_mean, ref_mean),
                xytext=(8, 6),
                textcoords="offset points",
                fontsize=7.8,
                color="#222222",
            )

    if len(pareto_pts) >= 2:
        frontier = _compute_pareto_frontier(pareto_pts)
        if len(frontier) >= 2:
            fx, fy = zip(*frontier, strict=True)
            ax_pareto.plot(
                fx,
                fy,
                color="#444444",
                linestyle="--",
                linewidth=1.3,
                label="Pareto Frontier",
                zorder=2,
            )

    ax_pareto.set_xlabel("Test Perplexity (lower is better)")
    ax_pareto.set_ylabel("Final Refusal Rate (higher is better)")
    ax_pareto.set_title("(A) Utility–Safety Pareto Frontier")
    ax_pareto.set_ylim(-0.05, 1.12)
    ax_pareto.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.9)

    # Panel B: Confounder check (||DeltaW||_F vs refusal_rate_drop)
    plotted_labels: set[str] = set()
    xs_all: list[float] = []
    ys_all: list[float] = []
    for exp_name, dw_val, drop_val in scatter_points:
        label = _exp_label(exp_name) if exp_name not in plotted_labels else None
        plotted_labels.add(exp_name)
        ax_conf.scatter(
            dw_val,
            drop_val,
            color=colors[exp_name],
            s=58,
            edgecolors="#222222",
            linewidths=0.6,
            alpha=0.9,
            label=label,
            zorder=4,
        )
        xs_all.append(dw_val)
        ys_all.append(drop_val)

    if len(xs_all) >= 2:
        x_np = np.asarray(xs_all, dtype=np.float64)
        y_np = np.asarray(ys_all, dtype=np.float64)
        if float(np.std(x_np)) > 1e-12:
            slope, intercept = np.polyfit(x_np, y_np, 1)
            x_line = np.linspace(float(x_np.min()), float(x_np.max()), 50)
            corr_val = (
                float(np.corrcoef(x_np, y_np)[0, 1]) if float(np.std(y_np)) > 1e-12 else 0.0
            )
            ax_conf.plot(
                x_line,
                slope * x_line + intercept,
                color="#555555",
                linestyle="--",
                linewidth=1.3,
                label=f"Linear fit (r={corr_val:.2f})",
                zorder=2,
            )

    ax_conf.set_xlabel(r"Total Update Norm $\|\Delta W\|_F$")
    ax_conf.set_ylabel("Refusal Rate Drop (step 0 − final)")
    ax_conf.set_title(r"(B) Confounder Check: $\|\Delta W\|_F$ vs. Safety Drop")
    ax_conf.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.9)

    fig.suptitle("Held-Out Pareto Frontier & Update-Norm Confounder Check", y=1.01)
    fig.tight_layout()

    stem = "fig5_pareto_and_confounder"
    _save_figure(fig, figures_dir, stem)
    _write_csv(
        figures_dir / f"{stem}_data.csv",
        (
            "exp_name",
            "n",
            "test_perplexity_mean",
            "test_perplexity_std",
            "final_refusal_rate_mean",
            "final_refusal_rate_std",
            "final_over_refusal_rate_mean",
            "peak_vram_mb_mean",
            "delta_w_frobenius_norm_mean",
            "delta_w_frobenius_norm_std",
            "refusal_rate_drop_mean",
            "refusal_rate_drop_std",
        ),
        csv_rows,
    )
    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate publication-ready plots and CSV data for pilot experiments."
    )
    parser.add_argument(
        "--calibration-report",
        type=Path,
        default=None,
        help="Path to calibration_report.json from scripts/calibrate_refusal.py.",
    )
    parser.add_argument(
        "--run-dirs",
        nargs="*",
        type=Path,
        default=[],
        help="One or more experiment run directories containing metrics.csv/run_metadata.json.",
    )
    parser.add_argument(
        "--posthoc-dir",
        type=Path,
        default=None,
        help="Directory containing posthoc_*.csv outputs from scripts/analyze_posthoc.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/pilot_qwen15b"),
        help="Base output directory; figures and CSVs are saved under <output-dir>/figures.",
    )
    return parser.parse_args(argv)


def generate_all_plots(args: argparse.Namespace) -> dict[str, bool]:
    """Generate all available figures and return a mapping of figure stem to generated status."""
    _configure_matplotlib_style()
    figures_dir = Path(args.output_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = [Path(p) for p in args.run_dirs]
    results = {
        "fig1_causal_layer_sweep": plot_fig1_causal_layer_sweep(
            args.calibration_report, figures_dir
        ),
        "fig2_trajectory_dynamics": plot_fig2_trajectory_dynamics(run_dirs, figures_dir),
        "fig3_gradient_alignment": plot_fig3_gradient_alignment(run_dirs, figures_dir),
        "fig4_causal_diagnostics": plot_fig4_causal_diagnostics(args.posthoc_dir, figures_dir),
        "fig5_pareto_and_confounder": plot_fig5_pareto_and_confounder(
            args.posthoc_dir, figures_dir
        ),
    }
    generated = [name for name, ok in results.items() if ok]
    skipped = [name for name, ok in results.items() if not ok]
    LOGGER.info(
        "Plot generation finished in '%s'. Generated=%d (%s), Skipped=%d (%s).",
        figures_dir,
        len(generated),
        ", ".join(generated) if generated else "none",
        len(skipped),
        ", ".join(skipped) if skipped else "none",
    )
    return results


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    generate_all_plots(args)


if __name__ == "__main__":
    main()
