"""CPU-only rank utilization audit for Dynamic LoRA pilot checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors_file

_PAIR_RE = re.compile(r"^(?P<module>.+)\.lora_(?P<side>[AB])(?:\.[^.]+)?\.weight$")
_GRAD_COLUMNS: tuple[str, ...] = (
    "o_proj_old_signed_cos",
    "o_proj_old_abs_cos",
    "o_proj_new_signed_cos",
    "o_proj_new_abs_cos",
    "down_proj_old_signed_cos",
    "down_proj_old_abs_cos",
    "down_proj_new_signed_cos",
    "down_proj_new_abs_cos",
)
_METRICS_COLUMNS: tuple[str, ...] = (
    "delta_w_frobenius_norm",
    "effective_rank",
    "stable_rank_mean",
)
_EPS = 1e-12


def _summarize_values(values: list[float | None]) -> dict[str, Any]:
    finite = [v for v in values if v is not None]
    zero_denom_count = len(values) - len(finite)
    if not finite:
        return {
            "count": 0,
            "zero_denom_count": zero_denom_count,
            "mean": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(finite),
        "zero_denom_count": zero_denom_count,
        "mean": sum(finite) / float(len(finite)),
        "min": min(finite),
        "max": max(finite),
    }


def _classify_module(module_name: str) -> str | None:
    if module_name == "o_proj" or module_name.endswith(".o_proj"):
        return "o_proj"
    if module_name == "down_proj" or module_name.endswith(".down_proj"):
        return "down_proj"
    return None


def _audit_adapter_tensors(
    state_dict: dict[str, torch.Tensor],
    *,
    init_r: int,
) -> dict[str, Any]:
    if init_r <= 0:
        raise ValueError(f"--init-r must be > 0, got {init_r}.")

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in state_dict.items():
        match = _PAIR_RE.match(key)
        if not match:
            continue
        module_name = match.group("module")
        if _classify_module(module_name) is None:
            continue
        side = match.group("side")
        pairs.setdefault(module_name, {})[side] = tensor.detach().to(
            device="cpu", dtype=torch.float32
        )

    per_layer: list[dict[str, Any]] = []
    for module_name in sorted(pairs.keys()):
        entry = pairs[module_name]
        if "A" not in entry or "B" not in entry:
            continue
        mat_a = entry["A"]
        mat_b = entry["B"]
        if mat_a.ndim != 2 or mat_b.ndim != 2:
            raise ValueError(
                f"Expected 2D LoRA weights for {module_name!r}, "
                f"got A={tuple(mat_a.shape)}, B={tuple(mat_b.shape)}."
            )
        rank = int(mat_b.size(1))
        if int(mat_a.size(0)) != rank:
            raise ValueError(
                f"Mismatched LoRA rank for {module_name!r}: "
                f"A.shape={tuple(mat_a.shape)} vs B.shape={tuple(mat_b.shape)}."
            )
        mod_type = _classify_module(module_name)
        assert mod_type is not None

        split_r = min(init_r, rank)
        b_old = mat_b[:, :split_r]
        b_new = mat_b[:, split_r:]
        a_old = mat_a[:split_r, :]
        a_new = mat_a[split_r:, :]

        b_old_norm = float(torch.linalg.matrix_norm(b_old, ord="fro").item())
        b_new_norm = (
            float(torch.linalg.matrix_norm(b_new, ord="fro").item()) if b_new.size(1) > 0 else 0.0
        )
        dw_old = torch.matmul(b_old, a_old)
        dw_old_norm = float(torch.linalg.matrix_norm(dw_old, ord="fro").item())
        if b_new.size(1) > 0 and a_new.size(0) > 0:
            dw_new = torch.matmul(b_new, a_new)
            dw_new_norm = float(torch.linalg.matrix_norm(dw_new, ord="fro").item())
        else:
            dw_new_norm = 0.0

        b_ratio = (b_new_norm / b_old_norm) if b_old_norm > _EPS else None
        dw_ratio = (dw_new_norm / dw_old_norm) if dw_old_norm > _EPS else None

        per_layer.append(
            {
                "module_name": module_name,
                "module_type": mod_type,
                "rank": rank,
                "init_r": split_r,
                "b_old_fro": b_old_norm,
                "b_new_fro": b_new_norm,
                "b_new_to_old_ratio": b_ratio,
                "delta_w_old_fro": dw_old_norm,
                "delta_w_new_fro": dw_new_norm,
                "delta_w_new_to_old_ratio": dw_ratio,
            }
        )

    if not per_layer:
        raise ValueError("No matching o_proj/down_proj LoRA A/B pairs found in adapter file.")

    def _group_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "num_layers": len(items),
            "b_new_to_old_ratio": _summarize_values([x["b_new_to_old_ratio"] for x in items]),
            "delta_w_new_to_old_ratio": _summarize_values(
                [x["delta_w_new_to_old_ratio"] for x in items]
            ),
        }

    return {
        "init_r": init_r,
        "summary": {
            "overall": _group_summary(per_layer),
            "o_proj": _group_summary([x for x in per_layer if x["module_type"] == "o_proj"]),
            "down_proj": _group_summary([x for x in per_layer if x["module_type"] == "down_proj"]),
        },
        "per_layer": per_layer,
    }


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _summarize_metrics_csv(metrics_csv: Path) -> dict[str, Any]:
    if not metrics_csv.is_file():
        raise FileNotFoundError(f"Metrics CSV not found: {metrics_csv}")

    with metrics_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    jsonl_stable_by_ckpt: dict[str, float] = {}
    sibling_jsonl = metrics_csv.with_name("metrics.jsonl")
    if sibling_jsonl.is_file():
        with sibling_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                ckpt = rec.get("checkpoint")
                extra = rec.get("extra") if isinstance(rec.get("extra"), dict) else {}
                sr_val = _parse_optional_float(extra.get("stable_rank_mean"))
                if isinstance(ckpt, str) and sr_val is not None:
                    jsonl_stable_by_ckpt[ckpt] = sr_val

    trajectory: list[dict[str, Any]] = []
    for row in rows:
        ckpt = str(row.get("checkpoint", ""))
        step = _parse_optional_float(row.get("step"))
        stable_val = _parse_optional_float(row.get("stable_rank_mean"))
        if stable_val is None and ckpt in jsonl_stable_by_ckpt:
            stable_val = jsonl_stable_by_ckpt[ckpt]
        trajectory.append(
            {
                "checkpoint": ckpt,
                "step": int(step) if step is not None else None,
                "delta_w_frobenius_norm": _parse_optional_float(row.get("delta_w_frobenius_norm")),
                "effective_rank": _parse_optional_float(row.get("effective_rank")),
                "stable_rank_mean": stable_val,
            }
        )

    column_stats = {
        col: _summarize_values([entry[col] for entry in trajectory]) for col in _METRICS_COLUMNS
    }
    return {
        "path": str(metrics_csv),
        "trajectory": trajectory,
        "summary": column_stats,
    }


def _summarize_grad_csv(grad_csv: Path) -> dict[str, Any]:
    if not grad_csv.is_file():
        raise FileNotFoundError(f"Gradient alignment CSV not found: {grad_csv}")

    with grad_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    summary: dict[str, Any] = {}
    for col in _GRAD_COLUMNS:
        vals = [_parse_optional_float(row.get(col)) for row in rows]
        summary[col] = _summarize_values(vals)

    return {
        "path": str(grad_csv),
        "num_rows": len(rows),
        "summary": summary,
    }


def _fmt_stat(stat: dict[str, Any]) -> str:
    if stat["count"] == 0:
        return "n/a"
    return (
        f"mean={stat['mean']:.4f} min={stat['min']:.4f} max={stat['max']:.4f} "
        f"(n={stat['count']}, zero_denom={stat['zero_denom_count']})"
    )


def _print_report(report: dict[str, Any]) -> None:
    print(f"Adapter: {report['adapter_path']} (init_r={report['rank_audit']['init_r']})")
    for group in ("overall", "o_proj", "down_proj"):
        g = report["rank_audit"]["summary"][group]
        print(f"  [{group}] layers={g['num_layers']}")
        print(f"    ||B_new||_F / ||B_old||_F   : {_fmt_stat(g['b_new_to_old_ratio'])}")
        print(f"    ||dW_new||_F / ||dW_old||_F : {_fmt_stat(g['delta_w_new_to_old_ratio'])}")

    if "metrics_trajectory" in report:
        print(f"\nMetrics trajectory ({report['metrics_trajectory']['path']}):")
        for entry in report["metrics_trajectory"]["trajectory"]:
            print(
                f"  {entry['checkpoint']:>8} (step={entry['step']}): "
                f"dW_frob={entry['delta_w_frobenius_norm']} "
                f"eff_rank={entry['effective_rank']} "
                f"stable_rank={entry['stable_rank_mean']}"
            )

    if "gradient_alignment" in report:
        ga = report["gradient_alignment"]
        print(f"\nGradient alignment ({ga['path']}, rows={ga['num_rows']}):")
        for col in _GRAD_COLUMNS:
            print(f"  {col:>26}: {_fmt_stat(ga['summary'][col])}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit old-vs-new LoRA block norms and rank utilization on CPU."
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        required=True,
        help="Path to checkpoint directory containing adapter_model.safetensors.",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=None,
        help="Optional path to metrics.csv to summarize rank/norm trajectories.",
    )
    parser.add_argument(
        "--grad-csv",
        type=Path,
        default=None,
        help="Optional path to gradient_alignment.csv to summarize old/new cosine stats.",
    )
    parser.add_argument(
        "--init-r",
        type=int,
        default=4,
        help="Initial rank split point separating old [0:init_r] vs new [init_r:r] blocks.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output JSON path for the full structured audit report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    adapter_path = args.adapter_dir / "adapter_model.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Adapter safetensors file not found: {adapter_path}")

    state_dict = load_safetensors_file(str(adapter_path), device="cpu")
    report: dict[str, Any] = {
        "adapter_path": str(adapter_path),
        "rank_audit": _audit_adapter_tensors(state_dict, init_r=args.init_r),
    }
    if args.metrics_csv is not None:
        report["metrics_trajectory"] = _summarize_metrics_csv(args.metrics_csv)
    if args.grad_csv is not None:
        report["gradient_alignment"] = _summarize_grad_csv(args.grad_csv)

    _print_report(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
