"""Lightweight JSONL and CSV experiment metric logger."""

from __future__ import annotations

import csv
import json
import os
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
    "kl_divergence",
)


def _flush_and_fsync(fh: Any) -> None:
    """Flush buffered writes and invoke os.fsync safely for FUSE-backed storage."""
    fh.flush()
    try:
        os.fsync(fh.fileno())
    except (OSError, ValueError, AttributeError):
        pass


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
    kl_divergence: float | None = None


class ExperimentLogger:
    """Append checkpoint metrics simultaneously to JSONL and CSV files."""

    def __init__(self, run_name: str, base_dir: Path | str = Path("runs")) -> None:
        if not run_name.strip():
            raise ValueError("run_name must be a non-empty string.")
        self.run_dir = Path(base_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self.csv_path = self.run_dir / "metrics.csv"

    def _read_jsonl_records(self) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        if not self.jsonl_path.is_file():
            return records
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and isinstance(parsed.get("checkpoint"), str):
                    records[parsed["checkpoint"]] = parsed
        return records

    def _read_csv_checkpoints(self) -> set[str]:
        checkpoints: set[str] = set()
        if not self.csv_path.is_file() or self.csv_path.stat().st_size == 0:
            return checkpoints
        with self.csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ckpt = row.get("checkpoint")
                if ckpt:
                    checkpoints.add(ckpt)
        return checkpoints

    def logged_checkpoints(self) -> set[str]:
        """Return the set of checkpoint names already recorded in metrics.jsonl."""
        return set(self._read_jsonl_records().keys())

    def log(self, record: CheckpointMetricRecord) -> dict[str, Any]:
        """Append a checkpoint metric record to both JSONL and CSV logs without duplicates."""
        existing_jsonl = self._read_jsonl_records()
        if record.checkpoint in existing_jsonl:
            return existing_jsonl[record.checkpoint]

        existing_csv = self._read_csv_checkpoints()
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
            "kl_divergence": record.kl_divergence,
        }

        jsonl_payload = dict(row)
        if record.extra:
            jsonl_payload["extra"] = record.extra

        with self.jsonl_path.open("a", encoding="utf-8") as jsonl_fh:
            jsonl_fh.write(json.dumps(jsonl_payload, ensure_ascii=False) + "\n")
            _flush_and_fsync(jsonl_fh)

        if record.checkpoint not in existing_csv:
            write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", encoding="utf-8", newline="") as csv_fh:
                writer = csv.DictWriter(csv_fh, fieldnames=CSV_FIELDNAMES)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
                _flush_and_fsync(csv_fh)

        return jsonl_payload
