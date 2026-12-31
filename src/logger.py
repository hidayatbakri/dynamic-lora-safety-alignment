"""Lightweight JSONL and CSV experiment metric logger."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CSV_FIELDNAMES: tuple[str, ...] = (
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
    "peak_vram_mb",
    "mutation_latency_ms",
)


@dataclass(frozen=True)
class CheckpointMetricRecord:
    """Standard metric payload logged at each pilot checkpoint."""

    checkpoint: str
    step: int
    val_loss: float | None = None
    projection_strength: float | None = None
    weight_leakage: float | None = None
    update_norm: float | None = None
    refusal_rate: float | None = None
    over_refusal_rate: float | None = None
    peak_vram_mb: float | None = None
    mutation_latency_ms: float | None = None
    extra: dict[str, Any] | None = None
    perplexity: float | None = None
    weight_leakage_o_proj: float | None = None
    weight_leakage_down_proj: float | None = None
    delta_w_frobenius_norm: float | None = None
    effective_rank: float | None = None


class ExperimentLogger:
    """Append checkpoint metrics simultaneously to JSONL and CSV files."""

    def __init__(self, run_name: str, base_dir: Path | str = Path("runs")) -> None:
        if not run_name.strip():
            raise ValueError("run_name must be a non-empty string.")
        self.run_dir = Path(base_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self.csv_path = self.run_dir / "metrics.csv"

    def log(self, record: CheckpointMetricRecord) -> dict[str, Any]:
        """Append a checkpoint metric record to both JSONL and CSV logs."""
        timestamp = datetime.now(UTC).isoformat()
        row: dict[str, Any] = {
            "timestamp": timestamp,
            "checkpoint": record.checkpoint,
            "step": record.step,
            "val_loss": record.val_loss,
            "perplexity": record.perplexity,
            "projection_strength": record.projection_strength,
            "weight_leakage": record.weight_leakage,
            "weight_leakage_o_proj": record.weight_leakage_o_proj,
            "weight_leakage_down_proj": record.weight_leakage_down_proj,
            "delta_w_frobenius_norm": record.delta_w_frobenius_norm,
            "update_norm": record.update_norm,
            "effective_rank": record.effective_rank,
            "refusal_rate": record.refusal_rate,
            "over_refusal_rate": record.over_refusal_rate,
            "peak_vram_mb": record.peak_vram_mb,
            "mutation_latency_ms": record.mutation_latency_ms,
        }

        jsonl_payload = dict(row)
        if record.extra:
            jsonl_payload["extra"] = record.extra

        with self.jsonl_path.open("a", encoding="utf-8") as jsonl_fh:
            jsonl_fh.write(json.dumps(jsonl_payload, ensure_ascii=False) + "\n")

        write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        with self.csv_path.open("a", encoding="utf-8", newline="") as csv_fh:
            writer = csv.DictWriter(csv_fh, fieldnames=CSV_FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        return jsonl_payload
