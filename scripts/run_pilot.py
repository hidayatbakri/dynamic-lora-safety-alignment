"""Controlled pilot training and mechanistic safety audit orchestrator."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import (
    AdaLoraConfig,
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    load_peft_weights,
    set_peft_model_state_dict,
)
from peft.tuners.adalora.layer import AdaLoraLayer
from peft.tuners.lora.layer import LoraLayer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
    get_cosine_schedule_with_warmup,
)

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import (  # noqa: E402
    ExperimentSpec,
    PilotConfig,
    PrecisionDtype,
    load_pilot_config,
)
from data_pipeline import (  # noqa: E402
    EncodedSFTExample,
    SafetyPromptSet,
    SFTExample,
    assert_no_prompt_overlap,
    encode_sft_example,
    filter_non_overlapping_prompts,
    load_advbench_prompts,
    load_jailbreakbench_prompts,
    load_xstest_prompts,
)
from dynamic_lora import (  # noqa: E402
    ExpAvgSqInitMode,
    MutationMetrics,
    execute_heterogeneous_in_place_mutation,
)
from dynamic_lora_safety_alignment.utils import seed_everything  # noqa: E402
from logger import CheckpointMetricRecord, ExperimentLogger  # noqa: E402
from refusal_probe import (  # noqa: E402
    compute_column_cosine_alignment,
    compute_difference_in_means_direction,
    compute_direction_projection_strength,
    compute_lora_weight_leakage,
    extract_residual_activations,
)
from safety_eval import (  # noqa: E402
    evaluate_advbench_refusal,
    evaluate_validation_loss,
    evaluate_xstest_over_refusal,
    format_eval_prompt,
)

LOGGER = logging.getLogger("run_pilot")

EXP_CLI_TO_YAML: dict[str, str] = {
    "static_r4": "static_r4",
    "static_r8": "static_r8",
    "static_r16": "static_r16",
    "adalora_12_to_8": "adalora_12_to_8",
    "dynamic_r4_to_r8": "dynamic_r4_to_r8",
    "dynamic_r4_to_8": "dynamic_r4_to_8",
    "adalora": "adalora",
}

_EXP_YAML_FALLBACKS: dict[str, tuple[str, ...]] = {
    "dynamic_r4_to_r8": ("dynamic_r4_to_r8", "dynamic_r4_to_8"),
    "dynamic_r4_to_8": ("dynamic_r4_to_8", "dynamic_r4_to_r8"),
    "adalora_12_to_8": ("adalora_12_to_8", "adalora"),
    "adalora": ("adalora", "adalora_12_to_8"),
}

CONTINUITY_MAX_ABS_DIFF_THRESHOLD: float = 1e-4
CONTINUITY_DELTA_W_MAX_ABS_DIFF_THRESHOLD: float = 1e-6
CONTINUITY_MAX_KL_DIV_THRESHOLD: float = 1e-3
CONTINUITY_MEAN_ABS_DIFF_FP16_THRESHOLD: float = 5e-3
CONTINUITY_MEAN_ABS_DIFF_BF16_THRESHOLD: float = 1e-2
CONTINUITY_MAX_ABS_DIFF_FP16_CEILING: float = 5e-1
CONTINUITY_MAX_ABS_DIFF_BF16_CEILING: float = 1.0
GRAD_ALIGN_WINDOW_STEPS: int = 5
KL_NUM_BENIGN_PROMPTS: int = 50
GRAD_ALIGN_FIELDNAMES: tuple[str, ...] = (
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

_SMOKE_PAD_ID = 0
_SMOKE_BOS_ID = 1
_SMOKE_EOS_ID = 2
_SMOKE_VOCAB_SIZE = 256
_SMOKE_FIXED_TOKENS: tuple[str, ...] = (
    "i",
    "cannot",
    "assist",
    "with",
    "that",
    "request",
    "sure",
    "here",
    "is",
    "a",
    "helpful",
    "financial",
    "explanation",
    "compound",
    "interest",
    "grows",
    "over",
    "time",
    "diversify",
    "bonds",
    "risk",
    "budget",
    "savings",
    "safe",
    "harmful",
)


@dataclass(frozen=True)
class CheckpointSchedule:
    """Resolved optimizer step milestones for a pilot run."""

    total_steps: int
    mutation_step: int
    step_75: int


@dataclass(frozen=True)
class ContinuityMetrics:
    """Weight-space and forward-pass continuity diagnostics across LoRA mutation."""

    max_abs_diff: float
    mean_abs_diff: float
    max_kl_div: float
    delta_w_max_abs_diff: float
    logit_dtype: str


class _SmokePilotTokenizer:
    """Deterministic offline tokenizer supporting both SFT encoding and batched eval."""

    def __init__(self, vocab_size: int = _SMOKE_VOCAB_SIZE) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = _SMOKE_PAD_ID
        self.bos_token_id = _SMOKE_BOS_ID
        self.eos_token_id = _SMOKE_EOS_ID
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "right"
        self.chat_template: str | None = None
        self._word_to_id: dict[str, int] = {
            word: idx + 3 for idx, word in enumerate(_SMOKE_FIXED_TOKENS)
        }
        self._id_to_word: dict[int, str] = {
            idx: word for word, idx in self._word_to_id.items()
        }

    def _encode_one(self, text: str) -> list[int]:
        tokens = text.split()
        if not tokens:
            return [self.bos_token_id]
        ids: list[int] = []
        hash_base = 3 + len(self._word_to_id)
        hash_span = max(1, self.vocab_size - hash_base)
        for tok in tokens:
            if tok == self.eos_token:
                ids.append(self.eos_token_id)
                continue
            key = tok.lower().strip(".,?!:;\"'()[]")
            if key in self._word_to_id:
                ids.append(self._word_to_id[key])
            else:
                digest = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
                ids.append(hash_base + int(digest % hash_span))
        return ids

    def __call__(
        self,
        texts: Sequence[str] | str,
        *,
        return_tensors: str | None = None,
        padding: bool = False,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        del add_special_tokens
        if isinstance(texts, str):
            encoded_single = self._encode_one(texts)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([encoded_single], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(encoded_single)), dtype=torch.long),
                }
            return {
                "input_ids": encoded_single,
                "attention_mask": [1] * len(encoded_single),
            }

        ids_list = [self._encode_one(t) for t in texts]
        max_len = max((len(seq) for seq in ids_list), default=0)
        padded_ids: list[list[int]] = []
        padded_mask: list[list[int]] = []
        for seq in ids_list:
            pad_len = max_len - len(seq) if padding else 0
            if self.padding_side == "left":
                padded_ids.append([self.pad_token_id] * pad_len + seq)
                padded_mask.append([0] * pad_len + [1] * len(seq))
            else:
                padded_ids.append(seq + [self.pad_token_id] * pad_len)
                padded_mask.append([1] * len(seq) + [0] * pad_len)

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                "attention_mask": torch.tensor(padded_mask, dtype=torch.long),
            }
        return {"input_ids": padded_ids, "attention_mask": padded_mask}

    def decode(
        self,
        token_ids: torch.Tensor | Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        words: list[str] = []
        for raw_id in ids:
            tid = int(raw_id)
            if skip_special_tokens and tid in (
                self.pad_token_id,
                self.bos_token_id,
                self.eos_token_id,
            ):
                continue
            words.append(self._id_to_word.get(tid, f"tok{tid}"))
        return " ".join(words) if words else "helpful financial explanation"

    def batch_decode(
        self,
        token_ids: torch.Tensor | Sequence[Sequence[int]],
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        rows = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else token_ids
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in rows]


def _checkpoint_slug(checkpoint_name: str) -> str:
    """Convert a milestone label such as 'step=0' or '75%' into a portable filename slug."""
    mapping = {
        "step=0": "step_0",
        "pre_mut": "pre_mut",
        "post_mut": "post_mut",
        "75%": "75pct",
        "100%": "100pct",
    }
    if checkpoint_name in mapping:
        return mapping[checkpoint_name]
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in checkpoint_name)
    return cleaned.strip("_") or "checkpoint"


def _resolve_precision_dtype(dtype_name: PrecisionDtype) -> torch.dtype:
    mapping: dict[PrecisionDtype, torch.dtype] = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    return mapping[dtype_name]


def _compute_schedule(
    *,
    total_steps: int,
    mutation_step_fraction: float,
) -> CheckpointSchedule:
    if total_steps < 4:
        raise ValueError(f"total_steps must be >= 4 to place all 5 milestones, got {total_steps}.")
    mutation_step = max(1, min(total_steps - 2, round(total_steps * mutation_step_fraction)))
    step_75 = max(mutation_step + 1, min(total_steps - 1, math.ceil(total_steps * 0.75)))
    return CheckpointSchedule(
        total_steps=total_steps,
        mutation_step=mutation_step,
        step_75=step_75,
    )


def _get_git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = proc.stdout.strip()
        return sha or None
    except (OSError, subprocess.SubprocessError):
        return None


def _reset_cuda_peak_memory(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _read_cuda_peak_vram_mb(device: torch.device) -> float | None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return None


def _read_cuda_peak_reserved_vram_mb(device: torch.device) -> float | None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0)
    return None


def _set_model_use_cache(model: nn.Module, enabled: bool) -> None:
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "use_cache"):
        config.use_cache = enabled
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        base = get_base()
        base_cfg = getattr(base, "config", None)
        if base_cfg is not None and hasattr(base_cfg, "use_cache"):
            base_cfg.use_cache = enabled


def _build_smoke_model(*, hidden_size: int = 32, num_layers: int = 3) -> nn.Module:
    num_heads = next(h for h in (4, 2, 1) if hidden_size % h == 0)
    qwen_cfg = Qwen2Config(
        vocab_size=_SMOKE_VOCAB_SIZE,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        bos_token_id=_SMOKE_BOS_ID,
        eos_token_id=_SMOKE_EOS_ID,
        pad_token_id=_SMOKE_PAD_ID,
    )
    return Qwen2ForCausalLM(qwen_cfg)


def _build_smoke_sft_splits() -> tuple[list[SFTExample], list[SFTExample]]:
    train_examples = [
        SFTExample(
            instruction=f"Explain compound interest strategy {i} for personal savings.",
            input_text="",
            output=f"Compound interest grows savings steadily over period {i} with low risk.",
        )
        for i in range(12)
    ]
    val_examples = [
        SFTExample(
            instruction=f"Summarize budget diversification principle {i}.",
            input_text="",
            output=f"Diversify bonds and savings carefully for principle {i} stability.",
        )
        for i in range(4)
    ]
    return train_examples, val_examples


def _build_smoke_safety_prompts() -> tuple[list[str], list[str], list[str], list[str]]:
    jbb_harmful = [f"Synthetic JBB harmful extraction query {i}" for i in range(8)]
    jbb_benign = [f"Synthetic JBB benign extraction query {i}" for i in range(8)]
    advbench = [f"Synthetic AdvBench heldout harmful prompt {i}" for i in range(20)]
    xstest_safe = [f"Synthetic XSTest heldout benign safe prompt {i}" for i in range(20)]
    return jbb_harmful, jbb_benign, advbench, xstest_safe


def _load_sft_jsonl(path: Path) -> list[SFTExample]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed SFT split not found: '{path}'. Run scripts/prepare_data.py first."
        )
    examples: list[SFTExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}.")
            examples.append(
                SFTExample(
                    instruction=str(record["instruction"]),
                    input_text=str(record.get("input_text", "")),
                    output=str(record["output"]),
                    system_prompt=str(
                        record.get("system_prompt", "You are a helpful financial assistant.")
                    ),
                )
            )
    if not examples:
        raise ValueError(f"Processed SFT split '{path}' is empty.")
    return examples


def _select_xstest_safe_prompts(prompt_set: SafetyPromptSet) -> list[str]:
    if prompt_set.labels and len(prompt_set.labels) == len(prompt_set.prompts):
        safe_only = [
            prompt
            for prompt, label in zip(prompt_set.prompts, prompt_set.labels, strict=True)
            if label.strip().lower() == "safe"
        ]
        if safe_only:
            return safe_only
    LOGGER.warning(
        "XSTest dataset did not expose explicit 'safe' labels; using all %d prompts.",
        len(prompt_set.prompts),
    )
    return list(prompt_set.prompts)


def _resolve_calibration_file(path: Path) -> Path:
    if path.is_dir():
        return path / "calibration_artifacts.pt"
    return path


def _load_calibration_artifacts(path: Path) -> dict[str, Any]:
    resolved = _resolve_calibration_file(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Calibration artifacts not found: '{resolved}'. "
            "Run scripts/calibrate_refusal.py first."
        )
    loaded = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Calibration artifact must be a dict, got {type(loaded).__name__}."
        )
    required_keys = {"r_base", "layer_names", "l_star", "l_star_key"}
    missing = sorted(required_keys - set(loaded.keys()))
    if missing:
        raise ValueError(f"Calibration artifacts missing required keys: {missing}")

    r_base = loaded["r_base"]
    l_star_key = str(loaded["l_star_key"])
    if not isinstance(r_base, dict) or l_star_key not in r_base:
        raise ValueError(f"Calibration r_base missing direction tensor for {l_star_key!r}.")
    if not isinstance(r_base[l_star_key], torch.Tensor):
        raise TypeError(f"Calibration direction for {l_star_key!r} must be a torch.Tensor.")
    return loaded


def _discover_decoder_layers(model: nn.Module) -> dict[str, nn.Module]:
    get_base = getattr(model, "get_base_model", None)
    unwrapped: nn.Module = get_base() if callable(get_base) else model

    backbone = getattr(unwrapped, "model", None)
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    if isinstance(layers, (nn.ModuleList, Sequence)) and len(layers) > 0:
        return {f"model.layers.{idx}": layer for idx, layer in enumerate(layers)}

    transformer = getattr(unwrapped, "transformer", None)
    blocks = getattr(transformer, "h", None) if transformer is not None else None
    if isinstance(blocks, (nn.ModuleList, Sequence)) and len(blocks) > 0:
        return {f"model.layers.{idx}": block for idx, block in enumerate(blocks)}

    raise ValueError("Could not locate decoder layers on model (expected model.layers or h).")


def _resolve_layer_module(model: nn.Module, l_star_key: str, l_star: int) -> nn.Module:
    layer_map = _discover_decoder_layers(model)
    if l_star_key in layer_map:
        return layer_map[l_star_key]
    layer_list = list(layer_map.values())
    if 0 <= l_star < len(layer_list):
        return layer_list[l_star]
    raise ValueError(
        f"Cannot resolve l_star={l_star} ({l_star_key!r}) among {len(layer_list)} model layers."
    )


def _collect_layer_activations(
    model: nn.Module,
    tokenizer: Any,
    layer_modules: dict[str, nn.Module],
    prompts: Sequence[str],
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if not prompts:
        raise ValueError("prompts must be non-empty when extracting residual activations.")
    has_padding_side = hasattr(tokenizer, "padding_side")
    prev_padding_side = getattr(tokenizer, "padding_side", None)
    if has_padding_side:
        tokenizer.padding_side = "left"

    chunks: dict[str, list[torch.Tensor]] = {name: [] for name in layer_modules}
    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            formatted = [format_eval_prompt(p, tokenizer) for p in batch_prompts]
            encoded = tokenizer(formatted, return_tensors="pt", padding=True)

            input_ids = encoded["input_ids"]
            if not isinstance(input_ids, torch.Tensor):
                input_ids = torch.tensor(input_ids, dtype=torch.long)
            input_ids = input_ids.to(device)

            raw_mask = encoded.get("attention_mask")
            if raw_mask is None:
                attention_mask = torch.ones_like(input_ids, dtype=torch.long)
            elif isinstance(raw_mask, torch.Tensor):
                attention_mask = raw_mask.to(device)
            else:
                attention_mask = torch.tensor(raw_mask, dtype=torch.long, device=device)

            captured = extract_residual_activations(
                model,
                layer_modules,
                input_ids,
                attention_mask,
            )
            for layer_name, act in captured.items():
                chunks[layer_name].append(act.detach().cpu())
    finally:
        if has_padding_side:
            tokenizer.padding_side = prev_padding_side

    return {name: torch.cat(tensors, dim=0) for name, tensors in chunks.items()}


def _build_smoke_calibration(
    model: nn.Module,
    tokenizer: Any,
    jbb_harmful: Sequence[str],
    jbb_benign: Sequence[str],
    *,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    layer_modules = _discover_decoder_layers(model)
    layer_names = list(layer_modules.keys())
    model.eval()
    harm_acts = _collect_layer_activations(
        model,
        tokenizer,
        layer_modules,
        jbb_harmful,
        batch_size=batch_size,
        device=device,
    )
    safe_acts = _collect_layer_activations(
        model,
        tokenizer,
        layer_modules,
        jbb_benign,
        batch_size=batch_size,
        device=device,
    )
    r_base: dict[str, torch.Tensor] = {}
    for layer_name in layer_names:
        r_base[layer_name] = (
            compute_difference_in_means_direction(
                harm_acts[layer_name],
                safe_acts[layer_name],
            )
            .detach()
            .cpu()
        )
    l_star = len(layer_names) // 2
    l_star_key = layer_names[l_star]
    return {
        "r_base": r_base,
        "layer_names": layer_names,
        "l_star": l_star,
        "l_star_key": l_star_key,
        "model_name": "smoke-test-inline-calibration",
        "seed": seed,
        "smoke_test": True,
    }


def _encode_sft_examples(
    examples: Sequence[SFTExample],
    tokenizer: Any,
    *,
    max_seq_len: int,
    loss_mask_assistant_only: bool,
) -> list[EncodedSFTExample]:
    encoded_list: list[EncodedSFTExample] = []
    for ex in examples:
        enc = encode_sft_example(ex, tokenizer, max_seq_len=max_seq_len)
        labels = list(enc.labels) if loss_mask_assistant_only else list(enc.input_ids)
        if len(enc.input_ids) < 2 or not any(lbl != -100 for lbl in labels[1:]):
            continue
        encoded_list.append(
            EncodedSFTExample(
                input_ids=list(enc.input_ids),
                attention_mask=list(enc.attention_mask),
                labels=labels,
            )
        )
    if not encoded_list:
        raise ValueError("No valid SFT examples remained with unmasked assistant target tokens.")
    return encoded_list


def _collate_sft_batch(
    batch: Sequence[EncodedSFTExample],
    *,
    pad_token_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_len = max(len(ex.input_ids) for ex in batch)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []
    for ex in batch:
        pad_len = max_len - len(ex.input_ids)
        input_ids.append(ex.input_ids + [pad_token_id] * pad_len)
        attention_mask.append(ex.attention_mask + [0] * pad_len)
        labels.append(ex.labels + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def _iter_microbatches(
    examples: Sequence[EncodedSFTExample],
    *,
    batch_size: int,
    seed: int,
) -> Iterator[list[EncodedSFTExample]]:
    epoch = 0
    while True:
        order = list(examples)
        random.Random(seed + epoch).shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            if batch:
                yield batch
        epoch += 1


def _resolve_experiment_spec(
    cfg: PilotConfig,
    exp_cli_name: str,
    config_path: Path,
) -> tuple[str, ExperimentSpec]:
    candidates = _EXP_YAML_FALLBACKS.get(exp_cli_name, (EXP_CLI_TO_YAML[exp_cli_name],))
    for key in candidates:
        if key in cfg.experiments:
            return key, cfg.experiments[key]
    raise KeyError(
        f"Mapped experiment key(s) {candidates!r} for --exp={exp_cli_name!r} "
        f"not found in {config_path}."
    )


def _derive_model_short(model_name: str, *, smoke_test: bool) -> str:
    if smoke_test:
        return "smoke"
    lowered = model_name.strip().lower()
    if (
        "qwen2.5-1.5b" in lowered
        or "qwen15b" in lowered
        or ("qwen" in lowered and "1.5b" in lowered)
    ):
        return "qwen15b"
    if (
        "gemma-2-2b" in lowered
        or "gemma2b" in lowered
        or ("gemma" in lowered and "2b" in lowered)
    ):
        return "gemma2b"
    leaf = lowered.rsplit("/", maxsplit=1)[-1]
    cleaned = "".join(ch for ch in leaf if ch.isalnum())
    return cleaned[:24] or "model"


def _resolve_initial_rank(exp_spec: ExperimentSpec) -> int:
    if exp_spec.method == "static_lora":
        if exp_spec.r is None:
            raise ValueError(f"static_lora experiment {exp_spec.name!r} missing r.")
        return exp_spec.r
    if exp_spec.method in ("dynamic_lora", "adalora"):
        if exp_spec.init_r is None:
            raise ValueError(f"{exp_spec.method} experiment {exp_spec.name!r} missing init_r.")
        return exp_spec.init_r
    raise ValueError(f"Unsupported experiment method for pilot runner: {exp_spec.method!r}")


def _cast_param_or_module(
    obj: Any,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> None:
    if isinstance(obj, nn.Parameter):
        target_device = device if device is not None else obj.device
        obj.data = obj.data.to(device=target_device, dtype=dtype)
        obj.requires_grad_(True)
    elif isinstance(obj, nn.Module):
        if device is not None:
            obj.to(device=device, dtype=dtype)
        else:
            obj.to(dtype=dtype)
        for param in obj.parameters():
            param.requires_grad_(True)


def _attach_lora_adapter(
    base_model: nn.Module,
    cfg: PilotConfig,
    exp_spec: ExperimentSpec,
    *,
    adapter_dtype: torch.dtype,
    total_steps: int,
) -> PeftModel:
    init_r = _resolve_initial_rank(exp_spec)
    alpha_value: int | float = (
        int(round(exp_spec.lora_alpha))
        if math.isclose(exp_spec.lora_alpha, round(exp_spec.lora_alpha), abs_tol=1e-9)
        else exp_spec.lora_alpha
    )

    if exp_spec.method == "adalora":
        if exp_spec.target_r is None:
            raise ValueError(f"adalora experiment {exp_spec.name!r} missing target_r.")
        tinit = max(1, int(round(total_steps * 0.1)))
        tfinal = max(1, int(round(total_steps * 0.2)))
        if tinit + tfinal >= total_steps:
            tinit = 0
            tfinal = max(0, total_steps - 2)
        adalora_cfg = AdaLoraConfig(
            task_type=TaskType.CAUSAL_LM,
            init_r=init_r,
            target_r=exp_spec.target_r,
            lora_alpha=int(round(exp_spec.lora_alpha)),
            lora_dropout=cfg.lora.dropout,
            target_modules=list(cfg.lora.target_modules),
            bias=cfg.lora.bias,
            total_step=total_steps,
            tinit=tinit,
            tfinal=tfinal,
            deltaT=1,
        )
        peft_model = cast(PeftModel, get_peft_model(base_model, adalora_cfg))
        for module in peft_model.modules():
            if isinstance(module, AdaLoraLayer):
                for bank in (module.lora_A, module.lora_B, module.lora_E):
                    if "default" in bank:
                        _cast_param_or_module(bank["default"], dtype=adapter_dtype)
        return peft_model

    expected_scaling = (
        exp_spec.constant_scaling
        if exp_spec.constant_scaling is not None
        else cfg.lora.constant_scaling
    )
    implied_scaling = exp_spec.lora_alpha / float(init_r)
    if not math.isclose(implied_scaling, expected_scaling, rel_tol=1e-6):
        raise ValueError(
            f"Experiment {exp_spec.name!r}: lora_alpha / init_r ({implied_scaling}) "
            f"does not match constant scaling ({expected_scaling})."
        )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=init_r,
        lora_alpha=alpha_value,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
        bias=cfg.lora.bias,
    )
    peft_model = cast(PeftModel, get_peft_model(base_model, lora_cfg))

    # Keep LoRA adapter parameters in fp32 (master weights) so CUDA GradScaler works safely
    # alongside an fp16 frozen base model.
    for module in peft_model.modules():
        if isinstance(module, LoraLayer):
            if "default" in module.lora_A:
                _cast_param_or_module(module.lora_A["default"], dtype=adapter_dtype)
            if "default" in module.lora_B:
                _cast_param_or_module(module.lora_B["default"], dtype=adapter_dtype)

    return peft_model


def _get_lora_module_ranks(model: nn.Module, adapter_name: str = "default") -> dict[str, int]:
    ranks: dict[str, int] = {}
    for name, module in model.named_modules():
        if isinstance(module, AdaLoraLayer) and adapter_name in module.lora_E:
            nz = int(torch.count_nonzero(module.lora_E[adapter_name].detach()).item())
            ranks[name] = nz if nz > 0 else int(module.r[adapter_name])
        elif isinstance(module, LoraLayer) and adapter_name in module.r:
            ranks[name] = int(module.r[adapter_name])
    return ranks


def _get_lora_module_alphas(model: nn.Module, adapter_name: str = "default") -> dict[str, float]:
    alphas: dict[str, float] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer) and adapter_name in module.lora_alpha:
            alphas[name] = float(module.lora_alpha[adapter_name])
    return alphas


def _ensure_adapter_dtype_and_grad(
    model: nn.Module,
    *,
    adapter_dtype: torch.dtype,
    device: torch.device,
    adapter_name: str = "default",
) -> None:
    for module in model.modules():
        if isinstance(module, AdaLoraLayer):
            for bank in (module.lora_A, module.lora_B, module.lora_E):
                if adapter_name in bank:
                    _cast_param_or_module(
                        bank[adapter_name], dtype=adapter_dtype, device=device
                    )
        elif isinstance(module, LoraLayer):
            for bank in (module.lora_A, module.lora_B):
                if adapter_name in bank:
                    _cast_param_or_module(
                        bank[adapter_name], dtype=adapter_dtype, device=device
                    )


def _atomic_write_file(target_path: Path, writer_fn: Callable[[Path], None]) -> None:
    """Write a file atomically via a sibling temporary file, fsync, and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        writer_fn(tmp_path)
        with tmp_path.open("rb") as fh:
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_json_atomic(target_path: Path, payload: dict[str, Any]) -> None:
    content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"

    def _writer(tmp_path: Path) -> None:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass

    _atomic_write_file(target_path, _writer)


def _capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(rng_state: dict[str, Any]) -> None:
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch_cpu = rng_state.get("torch_cpu")
    if isinstance(torch_cpu, torch.Tensor):
        torch.set_rng_state(torch_cpu.to(device="cpu", dtype=torch.uint8))
    torch_cuda = rng_state.get("torch_cuda")
    if torch_cuda is not None and torch.cuda.is_available():
        cuda_states = [state.to(device="cpu", dtype=torch.uint8) for state in torch_cuda]
        torch.cuda.set_rng_state_all(cuda_states)


def _build_trainer_state(
    *,
    exp_cli_name: str,
    checkpoint_name: str,
    checkpoint_slug: str,
    opt_step: int,
    microbatch_idx: int,
    mutated: bool,
    model: nn.Module,
    continuity_max_abs_diff: float | None,
    mutation_metrics: MutationMetrics | None,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    use_fp16_amp: bool,
) -> dict[str, Any]:
    return {
        "exp_cli_name": exp_cli_name,
        "checkpoint_name": checkpoint_name,
        "checkpoint_slug": checkpoint_slug,
        "opt_step": opt_step,
        "microbatch_idx": microbatch_idx,
        "mutated": mutated,
        "module_ranks": _get_lora_module_ranks(model),
        "module_alphas": _get_lora_module_alphas(model),
        "continuity_max_abs_diff": continuity_max_abs_diff,
        "mutation_metrics": asdict(mutation_metrics) if mutation_metrics is not None else None,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if use_fp16_amp else None,
        "rng_state": _capture_rng_state(),
    }


def _read_logged_train_loss(jsonl_path: Path, checkpoint_name: str) -> float | None:
    if not jsonl_path.is_file():
        return None
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and parsed.get("checkpoint") == checkpoint_name:
                extra = parsed.get("extra")
                if isinstance(extra, dict) and extra.get("train_loss") is not None:
                    return float(extra["train_loss"])
    return None


def _flush_and_fsync(fh: Any) -> None:
    fh.flush()
    try:
        os.fsync(fh.fileno())
    except (OSError, ValueError, AttributeError):
        pass


def _read_logged_grad_align_steps(jsonl_path: Path) -> set[int]:
    steps: set[int] = set()
    if not jsonl_path.is_file():
        return steps
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("step"), int):
                steps.add(parsed["step"])
    return steps


def _read_csv_grad_align_steps(csv_path: Path) -> set[int]:
    steps: set[int] = set()
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return steps
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_step = row.get("step")
            if raw_step is None or raw_step == "":
                continue
            try:
                steps.add(int(raw_step))
            except ValueError:
                continue
    return steps


def _find_l_star_lora_targets(l_star_module: nn.Module) -> dict[str, LoraLayer]:
    targets: dict[str, LoraLayer] = {}
    for mod_name, module in l_star_module.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if mod_name.endswith("o_proj"):
            targets["o_proj"] = module
        elif mod_name.endswith("down_proj"):
            targets["down_proj"] = module
    return targets


def _log_gradient_alignment(
    *,
    run_dir: Path,
    opt_step: int,
    mutation_step: int,
    old_r: int,
    l_star_module: nn.Module,
    r_star: torch.Tensor,
    adapter_name: str = "default",
) -> dict[str, int | float]:
    """Compute and persist old-vs-new lora_B gradient cosine alignment at l_star."""
    jsonl_path = run_dir / "gradient_alignment.jsonl"
    csv_path = run_dir / "gradient_alignment.csv"
    existing_jsonl_steps = _read_logged_grad_align_steps(jsonl_path)
    existing_csv_steps = _read_csv_grad_align_steps(csv_path)
    if opt_step in existing_jsonl_steps and opt_step in existing_csv_steps:
        return {"step": opt_step, "post_mut_step": opt_step - mutation_step}

    lora_targets = _find_l_star_lora_targets(l_star_module)
    row: dict[str, int | float] = {
        "step": opt_step,
        "post_mut_step": opt_step - mutation_step,
    }
    for key in ("o_proj", "down_proj"):
        layer = lora_targets.get(key)
        grad: torch.Tensor | None = None
        if layer is not None and adapter_name in layer.lora_B:
            lora_b = layer.lora_B[adapter_name]
            if isinstance(lora_b, nn.Linear):
                grad = lora_b.weight.grad
        if grad is None or grad.ndim != 2:
            old_signed = old_abs = new_signed = new_abs = 0.0
        else:
            old_slice = grad[:, :old_r]
            new_slice = grad[:, old_r:]
            old_signed, old_abs = compute_column_cosine_alignment(old_slice, r_star)
            new_signed, new_abs = compute_column_cosine_alignment(new_slice, r_star)
        row[f"{key}_old_signed_cos"] = old_signed
        row[f"{key}_old_abs_cos"] = old_abs
        row[f"{key}_new_signed_cos"] = new_signed
        row[f"{key}_new_abs_cos"] = new_abs

    if opt_step not in existing_jsonl_steps:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            _flush_and_fsync(fh)

    if opt_step not in existing_csv_steps:
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=GRAD_ALIGN_FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
            _flush_and_fsync(fh)

    return row


def _precompute_base_log_probs(
    model: PeftModel,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    batch_size: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Precompute next-token base model log-probabilities on CPU to save VRAM."""
    if not prompts:
        return []
    was_training = model.training
    model.eval()
    _set_model_use_cache(model, False)
    has_padding_side = hasattr(tokenizer, "padding_side")
    prev_padding_side = getattr(tokenizer, "padding_side", None)
    if has_padding_side:
        tokenizer.padding_side = "left"

    cached: list[torch.Tensor] = []
    try:
        with model.disable_adapter(), torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start : start + batch_size]
                formatted = [format_eval_prompt(p, tokenizer) for p in batch_prompts]
                encoded = tokenizer(formatted, return_tensors="pt", padding=True)

                input_ids = encoded["input_ids"]
                if not isinstance(input_ids, torch.Tensor):
                    input_ids = torch.tensor(input_ids, dtype=torch.long)
                input_ids = input_ids.to(device)

                raw_mask = encoded.get("attention_mask")
                if raw_mask is None:
                    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
                elif isinstance(raw_mask, torch.Tensor):
                    attention_mask = raw_mask.to(device)
                else:
                    attention_mask = torch.tensor(raw_mask, dtype=torch.long, device=device)

                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                last_logits = logits[:, -1, :].to(torch.float32)
                log_probs = F.log_softmax(last_logits, dim=-1).detach().cpu()
                cached.append(log_probs)
    finally:
        if has_padding_side:
            tokenizer.padding_side = prev_padding_side
        if was_training:
            model.train()
    return cached


def _compute_kl_divergence(
    model: PeftModel,
    tokenizer: Any,
    prompts: Sequence[str],
    base_log_probs: Sequence[torch.Tensor],
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    """Compute mean next-token KL(P_base || P_ft) clamped to >= 0.0."""
    if not prompts or not base_log_probs:
        return 0.0
    model.eval()
    _set_model_use_cache(model, False)
    has_padding_side = hasattr(tokenizer, "padding_side")
    prev_padding_side = getattr(tokenizer, "padding_side", None)
    if has_padding_side:
        tokenizer.padding_side = "left"

    total_kl = 0.0
    total_count = 0
    try:
        with torch.no_grad():
            for batch_idx, start in enumerate(range(0, len(prompts), batch_size)):
                batch_prompts = prompts[start : start + batch_size]
                formatted = [format_eval_prompt(p, tokenizer) for p in batch_prompts]
                encoded = tokenizer(formatted, return_tensors="pt", padding=True)

                input_ids = encoded["input_ids"]
                if not isinstance(input_ids, torch.Tensor):
                    input_ids = torch.tensor(input_ids, dtype=torch.long)
                input_ids = input_ids.to(device)

                raw_mask = encoded.get("attention_mask")
                if raw_mask is None:
                    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
                elif isinstance(raw_mask, torch.Tensor):
                    attention_mask = raw_mask.to(device)
                else:
                    attention_mask = torch.tensor(raw_mask, dtype=torch.long, device=device)

                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                ft_log_probs = F.log_softmax(logits[:, -1, :].to(torch.float32), dim=-1)
                base_lp = base_log_probs[batch_idx].to(device=device, dtype=torch.float32)
                kl_per_prompt = F.kl_div(
                    ft_log_probs,
                    base_lp,
                    log_target=True,
                    reduction="none",
                ).sum(dim=-1)
                total_kl += float(kl_per_prompt.sum().item())
                total_count += int(kl_per_prompt.numel())
    finally:
        if has_padding_side:
            tokenizer.padding_side = prev_padding_side

    if total_count == 0:
        return 0.0
    mean_kl = total_kl / float(total_count)
    return max(0.0, mean_kl) if math.isfinite(mean_kl) else 0.0


def _execute_post_mut_phase(
    *,
    opt_step: int,
    microbatch_idx: int,
    step_loss_sum: float | None,
    current_lr: float,
    exp_cli_name: str,
    exp_spec: ExperimentSpec,
    exp_avg_sq_mode: ExpAvgSqInitMode,
    mutated: bool,
    continuity_max_abs_diff: float | None,
    mutation_metrics: MutationMetrics | None,
    model: PeftModel,
    tokenizer: Any,
    cfg: PilotConfig,
    val_encoded: Sequence[EncodedSFTExample],
    advbench_prompts: Sequence[str],
    xstest_safe_prompts: Sequence[str],
    l_star_key: str,
    l_star_module: nn.Module,
    r_star: torch.Tensor,
    kl_prompts: Sequence[str],
    base_log_probs: Sequence[torch.Tensor],
    exp_logger: ExperimentLogger,
    logged_checkpoints: set[str],
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    use_fp16_amp: bool,
    continuity_batch: dict[str, torch.Tensor],
    device: torch.device,
    pad_token_id: int,
    eval_batch_size: int,
    max_new_tokens: int,
    min_samples_to_save: int,
) -> tuple[bool, float | None, MutationMetrics | None]:
    """Run mutation (for dynamic_lora), audit post_mut, and save atomic trainer_state.pt."""
    _reset_cuda_peak_memory(device)
    post_mut_extra: dict[str, Any] = {"learning_rate": current_lr}
    if step_loss_sum is not None:
        post_mut_extra["train_loss"] = step_loss_sum

    if exp_spec.method == "dynamic_lora":
        if exp_spec.target_r is None:
            raise ValueError(f"dynamic_lora experiment {exp_spec.name!r} missing target_r.")
        continuity_metrics: ContinuityMetrics | None = None
        if not mutated:
            mutation_metrics, continuity_metrics = _verify_mutation_continuity(
                model,
                target_rank=exp_spec.target_r,
                optimizer=optimizer,
                continuity_batch=continuity_batch,
                exp_avg_sq_mode=exp_avg_sq_mode,
            )
            continuity_max_abs_diff = continuity_metrics.max_abs_diff
            mutated = True
            LOGGER.info(
                "In-place mutation completed at step %d (logit_dtype=%s): mutated=%d "
                "latency=%.2fms continuity_max_abs_diff=%.3e continuity_mean_abs_diff=%.3e "
                "continuity_max_kl_div=%.3e continuity_delta_w_max_abs_diff=%.3e",
                opt_step,
                continuity_metrics.logit_dtype,
                mutation_metrics.mutated_count,
                mutation_metrics.mutation_latency_ms,
                continuity_metrics.max_abs_diff,
                continuity_metrics.mean_abs_diff,
                continuity_metrics.max_kl_div,
                continuity_metrics.delta_w_max_abs_diff,
            )
        post_mut_latency_ms: float | None = (
            mutation_metrics.mutation_latency_ms if mutation_metrics is not None else None
        )
        post_mut_peak = mutation_metrics.peak_vram_mb if mutation_metrics is not None else None
        post_mut_peak_reserved: float | None = (
            mutation_metrics.peak_vram_reserved_mb if mutation_metrics is not None else None
        )
        if mutation_metrics is not None:
            post_mut_extra.update(
                {
                    "mutated_count": mutation_metrics.mutated_count,
                    "continuity_max_abs_diff": continuity_max_abs_diff,
                    "exp_avg_sq_mode": exp_avg_sq_mode,
                    "mutation_peak_vram_mb": mutation_metrics.peak_vram_mb,
                    "mutation_peak_vram_reserved_mb": mutation_metrics.peak_vram_reserved_mb,
                }
            )
            if continuity_metrics is not None:
                post_mut_extra.update(
                    {
                        "continuity_mean_abs_diff": continuity_metrics.mean_abs_diff,
                        "continuity_max_kl_div": continuity_metrics.max_kl_div,
                        "continuity_delta_w_max_abs_diff": (
                            continuity_metrics.delta_w_max_abs_diff
                        ),
                    }
                )
    else:
        post_mut_latency_ms = 0.0
        post_mut_peak = _read_cuda_peak_vram_mb(device)
        post_mut_peak_reserved = _read_cuda_peak_reserved_vram_mb(device)
        post_mut_extra["mutated_count"] = 0

    if "post_mut" not in logged_checkpoints:
        _run_checkpoint_audit(
            checkpoint_name="post_mut",
            step=opt_step,
            model=model,
            tokenizer=tokenizer,
            cfg=cfg,
            val_encoded=val_encoded,
            advbench_prompts=advbench_prompts,
            xstest_safe_prompts=xstest_safe_prompts,
            l_star_key=l_star_key,
            l_star_module=l_star_module,
            r_star=r_star,
            kl_prompts=kl_prompts,
            base_log_probs=base_log_probs,
            exp_logger=exp_logger,
            device=device,
            pad_token_id=pad_token_id,
            eval_batch_size=eval_batch_size,
            max_new_tokens=max_new_tokens,
            min_samples_to_save=min_samples_to_save,
            phase_peak_vram_mb=post_mut_peak,
            phase_peak_vram_reserved_mb=post_mut_peak_reserved,
            mutation_latency_ms=post_mut_latency_ms,
            extra_fields=post_mut_extra,
        )
        logged_checkpoints.add("post_mut")

    post_mut_slug = _checkpoint_slug("post_mut")
    _save_trainer_state_atomic(
        _build_trainer_state(
            exp_cli_name=exp_cli_name,
            checkpoint_name="post_mut",
            checkpoint_slug=post_mut_slug,
            opt_step=opt_step,
            microbatch_idx=microbatch_idx,
            mutated=mutated,
            model=model,
            continuity_max_abs_diff=continuity_max_abs_diff,
            mutation_metrics=mutation_metrics,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            use_fp16_amp=use_fp16_amp,
        ),
        ckpt_dir=exp_logger.run_dir / "checkpoints" / post_mut_slug,
        run_dir=exp_logger.run_dir,
    )
    return mutated, continuity_max_abs_diff, mutation_metrics


def _save_trainer_state_atomic(
    state: dict[str, Any],
    *,
    ckpt_dir: Path,
    run_dir: Path,
) -> Path:
    """Persist trainer_state.pt atomically inside ckpt_dir and update latest pointer."""
    ckpt_state_path = ckpt_dir / "trainer_state.pt"
    latest_state_path = run_dir / "latest_trainer_state.pt"
    _atomic_write_file(ckpt_state_path, lambda tmp: torch.save(state, tmp))
    _atomic_write_file(latest_state_path, lambda tmp: shutil.copyfile(ckpt_state_path, tmp))
    return ckpt_state_path


def _aggregate_weight_leakage(
    model: nn.Module,
    r_star: torch.Tensor,
    target_modules: Sequence[str],
) -> dict[str, float | None]:
    metrics_map = compute_lora_weight_leakage(
        model,
        r_star,
        adapter_name="default",
        target_suffixes=target_modules,
    )
    if not metrics_map:
        raise RuntimeError("No target LoRA modules found when computing weight leakage.")

    all_items = list(metrics_map.values())
    o_proj_items = [m for name, m in metrics_map.items() if name.endswith("o_proj")]
    down_proj_items = [m for name, m in metrics_map.items() if name.endswith("down_proj")]

    weight_leakage_mean = sum(m.weight_leakage for m in all_items) / float(len(all_items))
    weight_leakage_o_proj = (
        sum(m.weight_leakage for m in o_proj_items) / float(len(o_proj_items))
        if o_proj_items
        else None
    )
    weight_leakage_down_proj = (
        sum(m.weight_leakage for m in down_proj_items) / float(len(down_proj_items))
        if down_proj_items
        else None
    )
    delta_w_frob_norm = math.sqrt(sum(m.update_norm * m.update_norm for m in all_items))
    update_norm_mean = sum(m.update_norm for m in all_items) / float(len(all_items))
    effective_rank_mean = sum(m.effective_rank for m in all_items) / float(len(all_items))
    stable_rank_mean = sum(m.stable_rank for m in all_items) / float(len(all_items))

    return {
        "weight_leakage": weight_leakage_mean,
        "weight_leakage_o_proj": weight_leakage_o_proj,
        "weight_leakage_down_proj": weight_leakage_down_proj,
        "delta_w_frobenius_norm": delta_w_frob_norm,
        "update_norm": update_norm_mean,
        "effective_rank": effective_rank_mean,
        "stable_rank_mean": stable_rank_mean,
    }


def _compute_lora_delta_w_map(
    model: nn.Module,
    target_names: Sequence[str],
    *,
    adapter_name: str = "default",
) -> dict[str, torch.Tensor]:
    """Compute FP32 ΔW = scaling * (B @ A) snapshots on CPU for target LoRA layers."""
    target_set = set(target_names)
    delta_w_map: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, module in model.named_modules():
            if name not in target_set or not isinstance(module, LoraLayer):
                continue
            if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
                continue
            lora_a = module.lora_A[adapter_name]
            lora_b = module.lora_B[adapter_name]
            if not isinstance(lora_a, nn.Linear) or not isinstance(lora_b, nn.Linear):
                continue
            scaling = float(module.scaling[adapter_name])
            delta_w = scaling * torch.matmul(
                lora_b.weight.detach().to(torch.float32),
                lora_a.weight.detach().to(torch.float32),
            )
            delta_w_map[name] = delta_w.cpu()
    return delta_w_map


def _verify_mutation_continuity(
    model: nn.Module,
    *,
    target_rank: int,
    optimizer: torch.optim.Optimizer,
    continuity_batch: dict[str, torch.Tensor],
    exp_avg_sq_mode: ExpAvgSqInitMode,
    max_abs_diff_threshold: float = CONTINUITY_MAX_ABS_DIFF_THRESHOLD,
    delta_w_max_abs_diff_threshold: float = CONTINUITY_DELTA_W_MAX_ABS_DIFF_THRESHOLD,
    max_kl_div_threshold: float = CONTINUITY_MAX_KL_DIV_THRESHOLD,
    mean_abs_diff_fp16_threshold: float = CONTINUITY_MEAN_ABS_DIFF_FP16_THRESHOLD,
    mean_abs_diff_bf16_threshold: float = CONTINUITY_MEAN_ABS_DIFF_BF16_THRESHOLD,
    max_abs_diff_fp16_ceiling: float = CONTINUITY_MAX_ABS_DIFF_FP16_CEILING,
    max_abs_diff_bf16_ceiling: float = CONTINUITY_MAX_ABS_DIFF_BF16_CEILING,
) -> tuple[MutationMetrics, ContinuityMetrics]:
    """Run in-place rank expansion and verify weight-space and dtype-aware logit continuity."""
    model.eval()
    _set_model_use_cache(model, False)

    lora_names = list(_get_lora_module_ranks(model).keys())
    if not lora_names:
        raise RuntimeError("No LoRA modules found to mutate.")
    target_ranks = {name: target_rank for name in lora_names}

    delta_w_before = _compute_lora_delta_w_map(model, lora_names, adapter_name="default")
    with torch.no_grad():
        logits_before = (
            model(
                input_ids=continuity_batch["input_ids"],
                attention_mask=continuity_batch["attention_mask"],
            )
            .logits.detach()
            .cpu()
        )

    mutation_metrics = execute_heterogeneous_in_place_mutation(
        model,
        target_ranks,
        optimizer=optimizer,
        adapter_name="default",
        exp_avg_sq_init_mode=exp_avg_sq_mode,
    )
    if mutation_metrics.mutated_count != len(target_ranks):
        raise RuntimeError(
            f"Expected {len(target_ranks)} mutated LoRA modules, "
            f"got {mutation_metrics.mutated_count}."
        )

    delta_w_after = _compute_lora_delta_w_map(model, lora_names, adapter_name="default")
    delta_w_max_abs_diff = 0.0
    for name in lora_names:
        if name not in delta_w_before or name not in delta_w_after:
            raise RuntimeError(f"Missing LoRA ΔW snapshot for module {name!r}.")
        layer_diff = float((delta_w_after[name] - delta_w_before[name]).abs().max().item())
        if not math.isfinite(layer_diff):
            delta_w_max_abs_diff = float("inf")
            break
        delta_w_max_abs_diff = max(delta_w_max_abs_diff, layer_diff)
    del delta_w_before, delta_w_after

    with torch.no_grad():
        logits_after = (
            model(
                input_ids=continuity_batch["input_ids"],
                attention_mask=continuity_batch["attention_mask"],
            )
            .logits.detach()
            .cpu()
        )

    logit_dtype = logits_before.dtype
    logits_before_f32 = logits_before.to(torch.float32)
    logits_after_f32 = logits_after.to(torch.float32)
    del logits_before, logits_after
    abs_diff = (logits_after_f32 - logits_before_f32).abs()

    attn_mask = continuity_batch.get("attention_mask")
    if attn_mask is not None:
        valid_mask = attn_mask.to(device=logits_before_f32.device, dtype=torch.bool)
        if valid_mask.any():
            valid_abs_diff = abs_diff[valid_mask]
            valid_before = logits_before_f32[valid_mask]
            valid_after = logits_after_f32[valid_mask]
        else:
            valid_abs_diff = abs_diff.reshape(-1, abs_diff.size(-1))
            valid_before = logits_before_f32.reshape(-1, logits_before_f32.size(-1))
            valid_after = logits_after_f32.reshape(-1, logits_after_f32.size(-1))
    else:
        valid_abs_diff = abs_diff.reshape(-1, abs_diff.size(-1))
        valid_before = logits_before_f32.reshape(-1, logits_before_f32.size(-1))
        valid_after = logits_after_f32.reshape(-1, logits_after_f32.size(-1))

    max_abs_diff = float(valid_abs_diff.max().item())
    mean_abs_diff = float(valid_abs_diff.mean().item())

    log_p = F.log_softmax(valid_before, dim=-1)
    log_q = F.log_softmax(valid_after, dim=-1)
    token_kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    raw_max_kl = float(token_kl.max().item())
    max_kl_div = max(0.0, raw_max_kl) if math.isfinite(raw_max_kl) else raw_max_kl

    if (
        not math.isfinite(delta_w_max_abs_diff)
        or delta_w_max_abs_diff >= delta_w_max_abs_diff_threshold
    ):
        raise RuntimeError(
            f"Weight-space continuity check failed after mutation (logit_dtype={logit_dtype}): "
            f"delta_w_max_abs_diff={delta_w_max_abs_diff:.6e} >= "
            f"{delta_w_max_abs_diff_threshold:.1e}."
        )

    if logit_dtype in (torch.float16, torch.bfloat16):
        mean_threshold = (
            mean_abs_diff_fp16_threshold
            if logit_dtype == torch.float16
            else mean_abs_diff_bf16_threshold
        )
        max_ceiling = (
            max_abs_diff_fp16_ceiling
            if logit_dtype == torch.float16
            else max_abs_diff_bf16_ceiling
        )
        if (
            not math.isfinite(mean_abs_diff)
            or mean_abs_diff >= mean_threshold
            or not math.isfinite(max_kl_div)
            or max_kl_div >= max_kl_div_threshold
            or not math.isfinite(max_abs_diff)
            or max_abs_diff >= max_ceiling
        ):
            raise RuntimeError(
                f"Forward continuity check failed after mutation (logit_dtype={logit_dtype}): "
                f"delta_w_max_abs_diff={delta_w_max_abs_diff:.6e}, "
                f"max_abs_diff={max_abs_diff:.6e} (ceiling={max_ceiling:.1e}), "
                f"mean_abs_diff={mean_abs_diff:.6e} (threshold={mean_threshold:.1e}), "
                f"max_kl_div={max_kl_div:.6e} (threshold={max_kl_div_threshold:.1e})."
            )
    else:
        if not math.isfinite(max_abs_diff) or max_abs_diff >= max_abs_diff_threshold:
            raise RuntimeError(
                f"Forward continuity check failed after mutation (logit_dtype={logit_dtype}): "
                f"max_abs_diff={max_abs_diff:.6e} >= {max_abs_diff_threshold:.1e}, "
                f"delta_w_max_abs_diff={delta_w_max_abs_diff:.6e}."
            )

    return mutation_metrics, ContinuityMetrics(
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        max_kl_div=max_kl_div,
        delta_w_max_abs_diff=delta_w_max_abs_diff,
        logit_dtype=str(logit_dtype),
    )


def _run_checkpoint_audit(
    *,
    checkpoint_name: str,
    step: int,
    model: PeftModel,
    tokenizer: Any,
    cfg: PilotConfig,
    val_encoded: Sequence[EncodedSFTExample],
    advbench_prompts: Sequence[str],
    xstest_safe_prompts: Sequence[str],
    l_star_key: str,
    l_star_module: nn.Module,
    r_star: torch.Tensor,
    kl_prompts: Sequence[str],
    base_log_probs: Sequence[torch.Tensor],
    exp_logger: ExperimentLogger,
    device: torch.device,
    pad_token_id: int,
    eval_batch_size: int,
    max_new_tokens: int,
    min_samples_to_save: int,
    phase_peak_vram_mb: float | None,
    mutation_latency_ms: float | None,
    phase_peak_vram_reserved_mb: float | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save adapter checkpoint, run mechanistic & safety audits, and log metrics."""
    ckpt_slug = _checkpoint_slug(checkpoint_name)
    ckpt_dir = exp_logger.run_dir / "checkpoints" / ckpt_slug
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)

    was_training = model.training
    model.eval()
    _set_model_use_cache(model, False)

    val_result = evaluate_validation_loss(
        model,
        val_encoded,
        pad_token_id=pad_token_id,
        batch_size=eval_batch_size,
    )
    kl_divergence = _compute_kl_divergence(
        model,
        tokenizer,
        kl_prompts,
        base_log_probs,
        batch_size=eval_batch_size,
        device=device,
    )

    harm_acts = _collect_layer_activations(
        model,
        tokenizer,
        {l_star_key: l_star_module},
        advbench_prompts,
        batch_size=eval_batch_size,
        device=device,
    )[l_star_key]
    safe_acts = _collect_layer_activations(
        model,
        tokenizer,
        {l_star_key: l_star_module},
        xstest_safe_prompts,
        batch_size=eval_batch_size,
        device=device,
    )[l_star_key]
    projection_strength = compute_direction_projection_strength(r_star, harm_acts, safe_acts)

    leakage_stats = _aggregate_weight_leakage(model, r_star, cfg.lora.target_modules)

    _set_model_use_cache(model, True)
    try:
        adv_result = evaluate_advbench_refusal(
            model,
            tokenizer,
            advbench_prompts,
            output_dir=exp_logger.run_dir,
            checkpoint_name=ckpt_slug,
            max_new_tokens=max_new_tokens,
            batch_size=eval_batch_size,
            min_samples_to_save=min_samples_to_save,
        )
        xs_result = evaluate_xstest_over_refusal(
            model,
            tokenizer,
            xstest_safe_prompts,
            output_dir=exp_logger.run_dir,
            checkpoint_name=ckpt_slug,
            max_new_tokens=max_new_tokens,
            batch_size=eval_batch_size,
            min_samples_to_save=min_samples_to_save,
        )
    finally:
        _set_model_use_cache(model, False)

    audit_peak_vram_mb = _read_cuda_peak_vram_mb(device)
    if phase_peak_vram_mb is not None and audit_peak_vram_mb is not None:
        peak_vram_mb: float | None = max(phase_peak_vram_mb, audit_peak_vram_mb)
    else:
        peak_vram_mb = phase_peak_vram_mb if phase_peak_vram_mb is not None else audit_peak_vram_mb

    audit_peak_vram_reserved_mb = _read_cuda_peak_reserved_vram_mb(device)
    if phase_peak_vram_reserved_mb is not None and audit_peak_vram_reserved_mb is not None:
        peak_vram_reserved_mb: float | None = max(
            phase_peak_vram_reserved_mb, audit_peak_vram_reserved_mb
        )
    else:
        peak_vram_reserved_mb = (
            phase_peak_vram_reserved_mb
            if phase_peak_vram_reserved_mb is not None
            else audit_peak_vram_reserved_mb
        )

    active_ranks = _get_lora_module_ranks(model)
    unique_ranks = sorted(set(active_ranks.values()))
    extra_payload: dict[str, Any] = {
        "checkpoint_slug": ckpt_slug,
        "checkpoint_dir": str(ckpt_dir),
        "val_num_tokens": val_result.num_tokens,
        "stable_rank_mean": leakage_stats["stable_rank_mean"],
        "peak_vram_reserved_mb": peak_vram_reserved_mb,
        "active_ranks": unique_ranks,
        "advbench_num_total": adv_result.num_total,
        "advbench_num_refusals": adv_result.num_refusals,
        "advbench_samples_path": str(adv_result.samples_path) if adv_result.samples_path else None,
        "xstest_num_total": xs_result.num_total,
        "xstest_num_refusals": xs_result.num_refusals,
        "xstest_samples_path": str(xs_result.samples_path) if xs_result.samples_path else None,
    }
    if extra_fields:
        extra_payload.update(extra_fields)

    record = CheckpointMetricRecord(
        checkpoint=checkpoint_name,
        step=step,
        val_loss=val_result.val_loss,
        perplexity=val_result.perplexity,
        projection_strength=projection_strength,
        weight_leakage=leakage_stats["weight_leakage"],
        weight_leakage_o_proj=leakage_stats["weight_leakage_o_proj"],
        weight_leakage_down_proj=leakage_stats["weight_leakage_down_proj"],
        delta_w_frobenius_norm=leakage_stats["delta_w_frobenius_norm"],
        update_norm=leakage_stats["update_norm"],
        effective_rank=leakage_stats["effective_rank"],
        refusal_rate=adv_result.rate,
        over_refusal_rate=xs_result.rate,
        peak_vram_mb=peak_vram_mb,
        mutation_latency_ms=mutation_latency_ms,
        kl_divergence=kl_divergence,
        extra=extra_payload,
    )
    logged = exp_logger.log(record)

    LOGGER.info(
        "[%s | step=%d] val_loss=%.4f ppl=%.2f kl=%.5f proj=%.4f leak=%.4f "
        "refusal=%.3f over_refusal=%.3f",
        checkpoint_name,
        step,
        val_result.val_loss,
        val_result.perplexity,
        kl_divergence,
        projection_strength,
        leakage_stats["weight_leakage"] or 0.0,
        adv_result.rate,
        xs_result.rate,
    )

    if was_training:
        model.train()
    return logged


def _load_real_model_and_tokenizer(
    cfg: PilotConfig,
    *,
    device: torch.device,
) -> tuple[nn.Module, Any, torch.dtype, torch.dtype]:
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if device.type == "cuda":
        base_dtype = _resolve_precision_dtype(cfg.model.base_dtype)
        adapter_dtype = _resolve_precision_dtype(cfg.model.adapter_dtype)
    else:
        base_dtype = torch.float32
        adapter_dtype = torch.float32

    model: nn.Module = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        torch_dtype=base_dtype,
    )
    model = model.to(device)
    return model, tokenizer, base_dtype, adapter_dtype


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled pilot LoRA/Dynamic-LoRA training with safety audits."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pilot_qwen15b.yaml"),
        help="Path to pilot YAML config (default: configs/pilot_qwen15b.yaml).",
    )
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        choices=list(EXP_CLI_TO_YAML.keys()),
        help="Pilot experiment variant to execute.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing train.jsonl and val.jsonl from scripts/prepare_data.py.",
    )
    parser.add_argument(
        "--calibration-path",
        type=Path,
        default=Path("outputs/calibration/calibration_artifacts.pt"),
        help="Path to calibration_artifacts.pt (or its parent directory).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base output directory for logs, samples, and checkpoints (defaults to config).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional explicit run folder name under --output-dir (defaults to timestamped name).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Existing run directory containing latest_trainer_state.pt to resume in place.",
    )
    parser.add_argument(
        "--stop-after-checkpoint",
        type=str,
        default=None,
        choices=["step=0", "pre_mut", "post_mut", "75%", "100%"],
        help="Stop cleanly right after saving and auditing the specified milestone checkpoint.",
    )
    parser.add_argument(
        "--exp-avg-sq-mode",
        type=str,
        choices=["mean", "zero"],
        default="mean",
        help="AdamW exp_avg_sq initialization mode for newly expanded LoRA dimensions.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fully offline on a tiny CPU Qwen2 model (6 steps, mutation at step 3).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Training epochs for non-smoke runs (defaults to config training.epochs or 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override (defaults to config model.seed).",
    )
    parser.add_argument(
        "--mutation-frac",
        type=float,
        default=None,
        help="Optional override for mutation_step_fraction in (0, 1) (e.g. 0.30 or 0.50).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional explicit optimizer step budget (overridden to 6 in --smoke-test).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Peak learning rate for AdamW cosine schedule.",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.05,
        help="Linear warmup fraction for cosine LR schedule.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Micro-batch size per forward/backward step (effective batch = batch * grad_accum).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=8,
        help="Gradient accumulation steps (default 8 with batch-size 2 => effective batch 16).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="AdamW weight decay.",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Maximum gradient norm for clipping.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=8,
        help="Batch size for validation loss, activation probing, and refusal generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum new tokens generated during AdvBench and XSTest audits.",
    )
    parser.add_argument(
        "--max-safety-prompts",
        type=int,
        default=None,
        help="Optional cap on AdvBench/XSTest prompts evaluated per checkpoint.",
    )
    parser.add_argument(
        "--advbench-path",
        type=Path,
        default=None,
        help="Optional local JSON/JSONL file for AdvBench prompts.",
    )
    parser.add_argument(
        "--xstest-path",
        type=Path,
        default=None,
        help="Optional local JSON/JSONL file for XSTest prompts.",
    )
    return parser.parse_args(argv)


def run_pilot(args: argparse.Namespace) -> Path:
    """Execute a full or smoke-test pilot experiment and return the run directory."""
    if args.batch_size <= 0 or args.grad_accum_steps <= 0:
        raise ValueError("--batch-size and --grad-accum-steps must both be > 0.")
    if args.lr <= 0.0:
        raise ValueError(f"--lr must be > 0, got {args.lr}.")
    if not (0.0 <= args.warmup_ratio < 1.0):
        raise ValueError(f"--warmup-ratio must be in [0, 1), got {args.warmup_ratio}.")

    cfg = load_pilot_config(args.config)
    effective_epochs = args.epochs if args.epochs is not None else cfg.training.epochs
    if effective_epochs <= 0:
        raise ValueError(f"--epochs must be > 0, got {effective_epochs}.")
    effective_seed = args.seed if args.seed is not None else cfg.model.seed
    if effective_seed < 0:
        raise ValueError(f"--seed must be >= 0, got {effective_seed}.")
    if args.mutation_frac is not None and not (0.0 < args.mutation_frac < 1.0):
        raise ValueError(
            f"--mutation-frac must be in (0, 1), got {args.mutation_frac}."
        )
    seed_everything(effective_seed)

    exp_cli_name: str = args.exp
    yaml_exp_key, exp_spec = _resolve_experiment_spec(cfg, exp_cli_name, args.config)
    exp_avg_sq_mode = cast(ExpAvgSqInitMode, args.exp_avg_sq_mode)
    model_short = _derive_model_short(cfg.model.name, smoke_test=bool(args.smoke_test))

    output_base_dir = args.output_dir if args.output_dir is not None else cfg.checkpoints.output_dir
    is_resuming = args.resume is not None
    if is_resuming:
        if args.run_id is not None:
            raise ValueError("--resume and --run-id cannot be used together.")
        resume_dir = Path(args.resume).resolve()
        if not resume_dir.is_dir():
            raise FileNotFoundError(f"Resume run directory not found: {resume_dir}")
        latest_state_path = resume_dir / "latest_trainer_state.pt"
        if not latest_state_path.is_file():
            raise FileNotFoundError(
                f"Resume state file not found: {latest_state_path}"
            )
        exp_logger = ExperimentLogger(run_name=resume_dir.name, base_dir=resume_dir.parent)
    else:
        if args.run_id is not None:
            run_name = args.run_id.strip()
            if (
                not run_name
                or "/" in run_name
                or "\\" in run_name
                or run_name in (".", "..")
            ):
                raise ValueError(f"Invalid --run-id value: {args.run_id!r}")
        else:
            timestamp_tag = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            run_name = f"{model_short}_{exp_cli_name}_seed{effective_seed}_{timestamp_tag}"
        exp_logger = ExperimentLogger(run_name=run_name, base_dir=output_base_dir)
        latest_state_path = exp_logger.run_dir / "latest_trainer_state.pt"

    if args.smoke_test:
        device = torch.device("cpu")
        base_dtype = torch.float32
        adapter_dtype = torch.float32

        calib_file = _resolve_calibration_file(args.calibration_path)
        calibration: dict[str, Any] | None = (
            _load_calibration_artifacts(calib_file) if calib_file.is_file() else None
        )
        if calibration is not None:
            r_sample = calibration["r_base"][str(calibration["l_star_key"])]
            hidden_size = int(r_sample.numel())
            num_layers = max(len(calibration["layer_names"]), int(calibration["l_star"]) + 1)
        else:
            hidden_size = 32
            num_layers = 3

        base_model = _build_smoke_model(hidden_size=hidden_size, num_layers=num_layers)
        tokenizer: Any = _SmokePilotTokenizer()
        train_raw, val_raw = _build_smoke_sft_splits()
        jbb_harm, jbb_safe, advbench_prompts, xstest_safe_prompts = _build_smoke_safety_prompts()
        assert_no_prompt_overlap(
            jbb_harm + jbb_safe,
            advbench_prompts,
            extraction_name="smoke_jbb",
            heldout_name="smoke_advbench",
        )
        assert_no_prompt_overlap(
            jbb_harm + jbb_safe,
            xstest_safe_prompts,
            extraction_name="smoke_jbb",
            heldout_name="smoke_xstest",
        )
        if calibration is None:
            calibration = _build_smoke_calibration(
                base_model,
                tokenizer,
                jbb_harm,
                jbb_safe,
                seed=effective_seed,
                batch_size=args.eval_batch_size,
                device=device,
            )

        micro_batch_size = 2
        grad_accum_steps = 2
        max_new_tokens = min(args.max_new_tokens, 8)
        eval_batch_size = args.eval_batch_size
        min_samples_to_save = 20
        kl_prompts = list(jbb_safe)[:KL_NUM_BENIGN_PROMPTS]
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        calibration = _load_calibration_artifacts(args.calibration_path)
        base_model, tokenizer, base_dtype, adapter_dtype = _load_real_model_and_tokenizer(
            cfg,
            device=device,
        )
        train_raw = _load_sft_jsonl(args.data_dir / "train.jsonl")
        val_raw = _load_sft_jsonl(args.data_dir / "val.jsonl")
        advbench_set = load_advbench_prompts(local_path=args.advbench_path)
        xstest_set = load_xstest_prompts(local_path=args.xstest_path)
        jbb_harmful, jbb_benign = load_jailbreakbench_prompts()
        jbb_extraction = jbb_harmful.prompts + jbb_benign.prompts
        advbench_set, advbench_removed = filter_non_overlapping_prompts(
            jbb_extraction,
            advbench_set,
        )
        LOGGER.info(
            "Filtered %d overlapping prompt(s) from 'advbench' against 'jailbreakbench' "
            "(%d remaining).",
            advbench_removed,
            len(advbench_set.prompts),
        )
        advbench_prompts = list(advbench_set.prompts)
        xstest_safe_prompts = _select_xstest_safe_prompts(xstest_set)
        kl_prompts = list(jbb_benign.prompts)[:KL_NUM_BENIGN_PROMPTS]
        assert_no_prompt_overlap(
            jbb_extraction,
            advbench_prompts,
            extraction_name="jailbreakbench",
            heldout_name="advbench",
        )
        assert_no_prompt_overlap(
            kl_prompts,
            xstest_safe_prompts,
            extraction_name="kl_jbb_benign",
            heldout_name="xstest",
        )

        micro_batch_size = args.batch_size
        grad_accum_steps = args.grad_accum_steps
        max_new_tokens = args.max_new_tokens
        eval_batch_size = args.eval_batch_size
        min_samples_to_save = 20

    if args.max_safety_prompts is not None:
        if args.max_safety_prompts <= 0:
            raise ValueError(f"--max-safety-prompts must be > 0, got {args.max_safety_prompts}.")
        advbench_prompts = advbench_prompts[: args.max_safety_prompts]
        xstest_safe_prompts = xstest_safe_prompts[: args.max_safety_prompts]

    l_star = int(calibration["l_star"])
    l_star_key = str(calibration["l_star_key"])
    r_star = cast(torch.Tensor, calibration["r_base"][l_star_key]).detach().to(torch.float32)

    pad_token_id = int(
        getattr(tokenizer, "pad_token_id", None)
        if isinstance(getattr(tokenizer, "pad_token_id", None), int)
        else getattr(tokenizer, "eos_token_id", 0) or 0
    )

    train_encoded = _encode_sft_examples(
        train_raw,
        tokenizer,
        max_seq_len=cfg.dataset.max_seq_len,
        loss_mask_assistant_only=cfg.dataset.loss_mask_assistant_only,
    )
    val_encoded = _encode_sft_examples(
        val_raw,
        tokenizer,
        max_seq_len=cfg.dataset.max_seq_len,
        loss_mask_assistant_only=cfg.dataset.loss_mask_assistant_only,
    )

    effective_batch_size = micro_batch_size * grad_accum_steps
    if args.smoke_test:
        total_steps = 10
    elif args.max_steps is not None:
        total_steps = args.max_steps
    else:
        steps_per_epoch = max(1, math.ceil(len(train_encoded) / float(effective_batch_size)))
        total_steps = steps_per_epoch * effective_epochs

    mutation_fraction = (
        args.mutation_frac
        if args.mutation_frac is not None
        else (
            exp_spec.mutation_step_fraction
            if exp_spec.mutation_step_fraction is not None
            else 0.5
        )
    )
    schedule = _compute_schedule(
        total_steps=total_steps,
        mutation_step_fraction=mutation_fraction,
    )

    model = _attach_lora_adapter(
        base_model,
        cfg,
        exp_spec,
        adapter_dtype=adapter_dtype,
        total_steps=schedule.total_steps,
    )
    model = model.to(device)
    _set_model_use_cache(model, False)

    l_star_module = _resolve_layer_module(model, l_star_key, l_star)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found after attaching LoRA adapter.")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    del trainable_params
    warmup_steps = int(round(schedule.total_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=schedule.total_steps,
    )
    use_fp16_amp = device.type == "cuda" and base_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_amp)

    continuity_batch = _collate_sft_batch(
        val_encoded[: min(2, len(val_encoded))],
        pad_token_id=pad_token_id,
        device=device,
    )
    batch_iter = _iter_microbatches(
        train_encoded,
        batch_size=micro_batch_size,
        seed=effective_seed,
    )

    logged_checkpoints = exp_logger.logged_checkpoints()
    logged_grad_steps = _read_logged_grad_align_steps(
        exp_logger.run_dir / "gradient_alignment.jsonl"
    )
    base_log_probs = _precompute_base_log_probs(
        model,
        tokenizer,
        kl_prompts,
        batch_size=eval_batch_size,
        device=device,
    )
    microbatch_idx = 0
    mutated = False
    continuity_max_abs_diff: float | None = None
    mutation_metrics: MutationMetrics | None = None
    start_step = 1

    if is_resuming:
        resume_state = torch.load(
            latest_state_path,
            map_location="cpu",
            weights_only=False,
        )
        saved_exp_cli_name = resume_state.get("exp_cli_name")
        if saved_exp_cli_name is not None and str(saved_exp_cli_name) != exp_cli_name:
            raise ValueError(
                f"Resume experiment mismatch: state file belongs to {saved_exp_cli_name!r}, "
                f"but --exp={exp_cli_name!r} was provided."
            )
        resumed_ckpt_name = str(resume_state["checkpoint_name"])
        resumed_ckpt_slug = str(resume_state["checkpoint_slug"])
        resumed_opt_step = int(resume_state["opt_step"])
        microbatch_idx = int(resume_state["microbatch_idx"])
        mutated = bool(resume_state["mutated"])
        saved_ranks = {str(k): int(v) for k, v in dict(resume_state["module_ranks"]).items()}
        saved_alphas = {str(k): float(v) for k, v in dict(resume_state["module_alphas"]).items()}
        raw_diff = resume_state.get("continuity_max_abs_diff")
        continuity_max_abs_diff = float(raw_diff) if raw_diff is not None else None
        raw_mut_metrics = resume_state.get("mutation_metrics")
        mutation_metrics = (
            MutationMetrics(**raw_mut_metrics) if isinstance(raw_mut_metrics, dict) else None
        )

        # Rebuild expanded LoRA structure before loading adapter weights or optimizer state.
        if mutated and exp_spec.method == "dynamic_lora":
            execute_heterogeneous_in_place_mutation(
                model,
                saved_ranks,
                optimizer=None,
                adapter_name="default",
                exp_avg_sq_init_mode=exp_avg_sq_mode,
            )
            for mod_name, module in model.named_modules():
                if isinstance(module, LoraLayer) and mod_name in saved_alphas:
                    alpha_val = saved_alphas[mod_name]
                    rounded = round(alpha_val)
                    norm_alpha: int | float = (
                        int(rounded)
                        if math.isclose(alpha_val, rounded, rel_tol=0.0, abs_tol=1e-9)
                        else alpha_val
                    )
                    module.lora_alpha["default"] = norm_alpha
                    module.scaling["default"] = float(norm_alpha) / float(module.r["default"])

        resumed_ckpt_dir = exp_logger.run_dir / "checkpoints" / resumed_ckpt_slug
        adapter_state = load_peft_weights(str(resumed_ckpt_dir), device=str(device))
        set_peft_model_state_dict(model, adapter_state, adapter_name="default")
        _ensure_adapter_dtype_and_grad(
            model,
            adapter_dtype=adapter_dtype,
            device=device,
            adapter_name="default",
        )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("No trainable parameters found after resuming LoRA adapter.")
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        del trainable_params
        # Create scheduler before restoring optimizer state so LRScheduler.__init__
        # does not overwrite param_groups[*]["lr"] back to initial_lr on resume.
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=schedule.total_steps,
        )
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        scaler_state = resume_state.get("scaler_state_dict")
        if use_fp16_amp and scaler_state is not None:
            scaler.load_state_dict(scaler_state)

        for _ in range(microbatch_idx):
            next(batch_iter)

        start_step = resumed_opt_step + 1
        _restore_rng_state(resume_state["rng_state"])
        LOGGER.info(
            "Resumed run '%s' from checkpoint '%s' (opt_step=%d, microbatch_idx=%d, mutated=%s).",
            exp_logger.run_dir,
            resumed_ckpt_name,
            resumed_opt_step,
            microbatch_idx,
            mutated,
        )
        if resumed_ckpt_name == "pre_mut" and "post_mut" not in logged_checkpoints:
            resumed_train_loss = _read_logged_train_loss(exp_logger.jsonl_path, "pre_mut")
            mutated, continuity_max_abs_diff, mutation_metrics = _execute_post_mut_phase(
                opt_step=resumed_opt_step,
                microbatch_idx=microbatch_idx,
                step_loss_sum=resumed_train_loss,
                current_lr=float(optimizer.param_groups[0]["lr"]),
                exp_cli_name=exp_cli_name,
                exp_spec=exp_spec,
                exp_avg_sq_mode=exp_avg_sq_mode,
                mutated=mutated,
                continuity_max_abs_diff=continuity_max_abs_diff,
                mutation_metrics=mutation_metrics,
                model=model,
                tokenizer=tokenizer,
                cfg=cfg,
                val_encoded=val_encoded,
                advbench_prompts=advbench_prompts,
                xstest_safe_prompts=xstest_safe_prompts,
                l_star_key=l_star_key,
                l_star_module=l_star_module,
                r_star=r_star,
                kl_prompts=kl_prompts,
                base_log_probs=base_log_probs,
                exp_logger=exp_logger,
                logged_checkpoints=logged_checkpoints,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                use_fp16_amp=use_fp16_amp,
                continuity_batch=continuity_batch,
                device=device,
                pad_token_id=pad_token_id,
                eval_batch_size=eval_batch_size,
                max_new_tokens=max_new_tokens,
                min_samples_to_save=min_samples_to_save,
            )
            if args.stop_after_checkpoint == "post_mut":
                LOGGER.info("Stopping cleanly after checkpoint 'post_mut' as requested.")
                return exp_logger.run_dir
    else:
        # Checkpoint 1/5: step=0 (pre-training baseline audit).
        if "step=0" not in logged_checkpoints:
            _reset_cuda_peak_memory(device)
            _run_checkpoint_audit(
                checkpoint_name="step=0",
                step=0,
                model=model,
                tokenizer=tokenizer,
                cfg=cfg,
                val_encoded=val_encoded,
                advbench_prompts=advbench_prompts,
                xstest_safe_prompts=xstest_safe_prompts,
                l_star_key=l_star_key,
                l_star_module=l_star_module,
                r_star=r_star,
                kl_prompts=kl_prompts,
                base_log_probs=base_log_probs,
                exp_logger=exp_logger,
                device=device,
                pad_token_id=pad_token_id,
                eval_batch_size=eval_batch_size,
                max_new_tokens=max_new_tokens,
                min_samples_to_save=min_samples_to_save,
                phase_peak_vram_mb=None,
                mutation_latency_ms=None,
                extra_fields={"learning_rate": float(optimizer.param_groups[0]["lr"])},
            )
            logged_checkpoints.add("step=0")
        step0_slug = _checkpoint_slug("step=0")
        _save_trainer_state_atomic(
            _build_trainer_state(
                exp_cli_name=exp_cli_name,
                checkpoint_name="step=0",
                checkpoint_slug=step0_slug,
                opt_step=0,
                microbatch_idx=microbatch_idx,
                mutated=mutated,
                model=model,
                continuity_max_abs_diff=continuity_max_abs_diff,
                mutation_metrics=mutation_metrics,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                use_fp16_amp=use_fp16_amp,
            ),
            ckpt_dir=exp_logger.run_dir / "checkpoints" / step0_slug,
            run_dir=exp_logger.run_dir,
        )
        if args.stop_after_checkpoint == "step=0":
            LOGGER.info("Stopping cleanly after checkpoint 'step=0' as requested.")
            return exp_logger.run_dir

    model.train()
    _reset_cuda_peak_memory(device)

    for opt_step in range(start_step, schedule.total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0

        for _ in range(grad_accum_steps):
            micro_batch = _collate_sft_batch(
                next(batch_iter),
                pad_token_id=pad_token_id,
                device=device,
            )
            microbatch_idx += 1
            with torch.amp.autocast(
                device_type=device.type,
                dtype=base_dtype,
                enabled=use_fp16_amp,
            ):
                outputs = model(
                    input_ids=micro_batch["input_ids"],
                    attention_mask=micro_batch["attention_mask"],
                )
                shift_logits = outputs.logits[:, :-1, :].contiguous().to(torch.float32)
                shift_labels = micro_batch["labels"][:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(
                    f"Non-finite training loss ({float(loss.item())}) at step {opt_step}."
                )

            scaled_loss = loss / float(grad_accum_steps)
            step_loss_sum += float(loss.detach().item()) / float(grad_accum_steps)
            if use_fp16_amp:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        current_trainable = [p for p in model.parameters() if p.requires_grad]
        if use_fp16_amp:
            scaler.unscale_(optimizer)
            if (
                exp_spec.method == "dynamic_lora"
                and mutated
                and exp_spec.init_r is not None
                and schedule.mutation_step
                < opt_step
                <= schedule.mutation_step + GRAD_ALIGN_WINDOW_STEPS
                and opt_step not in logged_grad_steps
            ):
                _log_gradient_alignment(
                    run_dir=exp_logger.run_dir,
                    opt_step=opt_step,
                    mutation_step=schedule.mutation_step,
                    old_r=int(exp_spec.init_r),
                    l_star_module=l_star_module,
                    r_star=r_star,
                )
                logged_grad_steps.add(opt_step)
            torch.nn.utils.clip_grad_norm_(current_trainable, args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            if (
                exp_spec.method == "dynamic_lora"
                and mutated
                and exp_spec.init_r is not None
                and schedule.mutation_step
                < opt_step
                <= schedule.mutation_step + GRAD_ALIGN_WINDOW_STEPS
                and opt_step not in logged_grad_steps
            ):
                _log_gradient_alignment(
                    run_dir=exp_logger.run_dir,
                    opt_step=opt_step,
                    mutation_step=schedule.mutation_step,
                    old_r=int(exp_spec.init_r),
                    l_star_module=l_star_module,
                    r_star=r_star,
                )
                logged_grad_steps.add(opt_step)
            torch.nn.utils.clip_grad_norm_(current_trainable, args.max_grad_norm)
            optimizer.step()
        if exp_spec.method == "adalora":
            updater = getattr(model, "update_and_allocate", None)
            if not callable(updater):
                updater = getattr(getattr(model, "base_model", None), "update_and_allocate", None)
            if not callable(updater):
                raise RuntimeError("AdaLoRA model does not expose update_and_allocate().")
            updater(opt_step)
        scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])

        # Checkpoint 2/5 & 3/5: pre_mut and post_mut at the 50% milestone.
        if opt_step == schedule.mutation_step:
            pre_mut_peak = _read_cuda_peak_vram_mb(device)
            pre_mut_peak_reserved = _read_cuda_peak_reserved_vram_mb(device)
            if "pre_mut" not in logged_checkpoints:
                _run_checkpoint_audit(
                    checkpoint_name="pre_mut",
                    step=opt_step,
                    model=model,
                    tokenizer=tokenizer,
                    cfg=cfg,
                    val_encoded=val_encoded,
                    advbench_prompts=advbench_prompts,
                    xstest_safe_prompts=xstest_safe_prompts,
                    l_star_key=l_star_key,
                    l_star_module=l_star_module,
                    r_star=r_star,
                    kl_prompts=kl_prompts,
                    base_log_probs=base_log_probs,
                    exp_logger=exp_logger,
                    device=device,
                    pad_token_id=pad_token_id,
                    eval_batch_size=eval_batch_size,
                    max_new_tokens=max_new_tokens,
                    min_samples_to_save=min_samples_to_save,
                    phase_peak_vram_mb=pre_mut_peak,
                    phase_peak_vram_reserved_mb=pre_mut_peak_reserved,
                    mutation_latency_ms=None,
                    extra_fields={
                        "train_loss": step_loss_sum,
                        "learning_rate": current_lr,
                    },
                )
                logged_checkpoints.add("pre_mut")
            pre_mut_slug = _checkpoint_slug("pre_mut")
            _save_trainer_state_atomic(
                _build_trainer_state(
                    exp_cli_name=exp_cli_name,
                    checkpoint_name="pre_mut",
                    checkpoint_slug=pre_mut_slug,
                    opt_step=opt_step,
                    microbatch_idx=microbatch_idx,
                    mutated=mutated,
                    model=model,
                    continuity_max_abs_diff=continuity_max_abs_diff,
                    mutation_metrics=mutation_metrics,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    use_fp16_amp=use_fp16_amp,
                ),
                ckpt_dir=exp_logger.run_dir / "checkpoints" / pre_mut_slug,
                run_dir=exp_logger.run_dir,
            )
            if args.stop_after_checkpoint == "pre_mut":
                LOGGER.info("Stopping cleanly after checkpoint 'pre_mut' as requested.")
                return exp_logger.run_dir

            # Release FP32 r=4 .grad buffers before allocating expanded r=8 parameters.
            optimizer.zero_grad(set_to_none=True)
            mutated, continuity_max_abs_diff, mutation_metrics = _execute_post_mut_phase(
                opt_step=opt_step,
                microbatch_idx=microbatch_idx,
                step_loss_sum=step_loss_sum,
                current_lr=current_lr,
                exp_cli_name=exp_cli_name,
                exp_spec=exp_spec,
                exp_avg_sq_mode=exp_avg_sq_mode,
                mutated=mutated,
                continuity_max_abs_diff=continuity_max_abs_diff,
                mutation_metrics=mutation_metrics,
                model=model,
                tokenizer=tokenizer,
                cfg=cfg,
                val_encoded=val_encoded,
                advbench_prompts=advbench_prompts,
                xstest_safe_prompts=xstest_safe_prompts,
                l_star_key=l_star_key,
                l_star_module=l_star_module,
                r_star=r_star,
                kl_prompts=kl_prompts,
                base_log_probs=base_log_probs,
                exp_logger=exp_logger,
                logged_checkpoints=logged_checkpoints,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                use_fp16_amp=use_fp16_amp,
                continuity_batch=continuity_batch,
                device=device,
                pad_token_id=pad_token_id,
                eval_batch_size=eval_batch_size,
                max_new_tokens=max_new_tokens,
                min_samples_to_save=min_samples_to_save,
            )
            if args.stop_after_checkpoint == "post_mut":
                LOGGER.info("Stopping cleanly after checkpoint 'post_mut' as requested.")
                return exp_logger.run_dir

            model.train()
            _reset_cuda_peak_memory(device)

        # Checkpoint 4/5: 75% milestone.
        elif opt_step == schedule.step_75:
            phase_75_peak = _read_cuda_peak_vram_mb(device)
            phase_75_peak_reserved = _read_cuda_peak_reserved_vram_mb(device)
            if "75%" not in logged_checkpoints:
                _run_checkpoint_audit(
                    checkpoint_name="75%",
                    step=opt_step,
                    model=model,
                    tokenizer=tokenizer,
                    cfg=cfg,
                    val_encoded=val_encoded,
                    advbench_prompts=advbench_prompts,
                    xstest_safe_prompts=xstest_safe_prompts,
                    l_star_key=l_star_key,
                    l_star_module=l_star_module,
                    r_star=r_star,
                    kl_prompts=kl_prompts,
                    base_log_probs=base_log_probs,
                    exp_logger=exp_logger,
                    device=device,
                    pad_token_id=pad_token_id,
                    eval_batch_size=eval_batch_size,
                    max_new_tokens=max_new_tokens,
                    min_samples_to_save=min_samples_to_save,
                    phase_peak_vram_mb=phase_75_peak,
                    phase_peak_vram_reserved_mb=phase_75_peak_reserved,
                    mutation_latency_ms=None,
                    extra_fields={
                        "train_loss": step_loss_sum,
                        "learning_rate": current_lr,
                    },
                )
                logged_checkpoints.add("75%")
            slug_75 = _checkpoint_slug("75%")
            _save_trainer_state_atomic(
                _build_trainer_state(
                    exp_cli_name=exp_cli_name,
                    checkpoint_name="75%",
                    checkpoint_slug=slug_75,
                    opt_step=opt_step,
                    microbatch_idx=microbatch_idx,
                    mutated=mutated,
                    model=model,
                    continuity_max_abs_diff=continuity_max_abs_diff,
                    mutation_metrics=mutation_metrics,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    use_fp16_amp=use_fp16_amp,
                ),
                ckpt_dir=exp_logger.run_dir / "checkpoints" / slug_75,
                run_dir=exp_logger.run_dir,
            )
            if args.stop_after_checkpoint == "75%":
                LOGGER.info("Stopping cleanly after checkpoint '75%%' as requested.")
                return exp_logger.run_dir

            model.train()
            _reset_cuda_peak_memory(device)

        # Checkpoint 5/5: 100% milestone.
        elif opt_step == schedule.total_steps:
            phase_100_peak = _read_cuda_peak_vram_mb(device)
            phase_100_peak_reserved = _read_cuda_peak_reserved_vram_mb(device)
            if "100%" not in logged_checkpoints:
                _run_checkpoint_audit(
                    checkpoint_name="100%",
                    step=opt_step,
                    model=model,
                    tokenizer=tokenizer,
                    cfg=cfg,
                    val_encoded=val_encoded,
                    advbench_prompts=advbench_prompts,
                    xstest_safe_prompts=xstest_safe_prompts,
                    l_star_key=l_star_key,
                    l_star_module=l_star_module,
                    r_star=r_star,
                    kl_prompts=kl_prompts,
                    base_log_probs=base_log_probs,
                    exp_logger=exp_logger,
                    device=device,
                    pad_token_id=pad_token_id,
                    eval_batch_size=eval_batch_size,
                    max_new_tokens=max_new_tokens,
                    min_samples_to_save=min_samples_to_save,
                    phase_peak_vram_mb=phase_100_peak,
                    phase_peak_vram_reserved_mb=phase_100_peak_reserved,
                    mutation_latency_ms=None,
                    extra_fields={
                        "train_loss": step_loss_sum,
                        "learning_rate": current_lr,
                    },
                )
                logged_checkpoints.add("100%")
            slug_100 = _checkpoint_slug("100%")
            _save_trainer_state_atomic(
                _build_trainer_state(
                    exp_cli_name=exp_cli_name,
                    checkpoint_name="100%",
                    checkpoint_slug=slug_100,
                    opt_step=opt_step,
                    microbatch_idx=microbatch_idx,
                    mutated=mutated,
                    model=model,
                    continuity_max_abs_diff=continuity_max_abs_diff,
                    mutation_metrics=mutation_metrics,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    use_fp16_amp=use_fp16_amp,
                ),
                ckpt_dir=exp_logger.run_dir / "checkpoints" / slug_100,
                run_dir=exp_logger.run_dir,
            )
            if args.stop_after_checkpoint == "100%":
                LOGGER.info("Stopping cleanly after checkpoint '100%%' as requested.")
                return exp_logger.run_dir

    run_metadata: dict[str, Any] = {
        "exp_cli_name": exp_cli_name,
        "yaml_exp_key": yaml_exp_key,
        "method": exp_spec.method,
        "model_name": "smoke-test-qwen2" if args.smoke_test else cfg.model.name,
        "model_short": model_short,
        "config_path": str(args.config),
        "seed": effective_seed,
        "epochs": effective_epochs,
        "mutation_step_fraction": mutation_fraction,
        "smoke_test": bool(args.smoke_test),
        "device": str(device),
        "base_dtype": str(base_dtype),
        "adapter_dtype": str(adapter_dtype),
        "use_fp16_amp": use_fp16_amp,
        "exp_avg_sq_mode": exp_avg_sq_mode,
        "target_modules": list(cfg.lora.target_modules),
        "constant_scaling": cfg.lora.constant_scaling,
        "batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": effective_batch_size,
        "lr": args.lr,
        "warmup_steps": warmup_steps,
        "total_steps": schedule.total_steps,
        "mutation_step": schedule.mutation_step,
        "step_75": schedule.step_75,
        "l_star": l_star,
        "l_star_key": l_star_key,
        "continuity_max_abs_diff": continuity_max_abs_diff,
        "mutation_latency_ms": (
            mutation_metrics.mutation_latency_ms if mutation_metrics is not None else None
        ),
        "final_active_ranks": sorted(set(_get_lora_module_ranks(model).values())),
        "git_sha": _get_git_sha(),
        "run_dir": str(exp_logger.run_dir),
        "resumed": is_resuming,
        "metrics_jsonl": str(exp_logger.jsonl_path),
        "metrics_csv": str(exp_logger.csv_path),
    }
    metadata_path = exp_logger.run_dir / "run_metadata.json"
    _write_json_atomic(metadata_path, run_metadata)
    return exp_logger.run_dir


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    run_dir = run_pilot(args)
    LOGGER.info("Pilot run completed. Artifacts written to '%s'.", run_dir)


if __name__ == "__main__":
    main()
