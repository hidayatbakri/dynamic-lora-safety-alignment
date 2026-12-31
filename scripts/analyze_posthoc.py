"""Post-hoc mechanistic diagnostics: test eval, cosine drift, steering, and module ablation."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import sys
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from peft import PeftModel
from peft.tuners.lora.layer import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import PrecisionDtype, load_pilot_config  # noqa: E402
from data_pipeline import (  # noqa: E402
    EncodedSFTExample,
    SFTExample,
    assert_no_prompt_overlap,
    encode_sft_example,
    filter_non_overlapping_prompts,
    load_advbench_prompts,
    load_jailbreakbench_prompts,
)
from dynamic_lora_safety_alignment.utils import seed_everything  # noqa: E402
from refusal_probe import (  # noqa: E402
    compute_difference_in_means_direction,
    compute_lora_weight_leakage,
    compute_vector_cosine_similarity,
    counterfactual_steering_hook,
    extract_residual_activations,
)
from safety_eval import (  # noqa: E402
    evaluate_refusal_rate,
    evaluate_validation_loss,
    format_eval_prompt,
)

LOGGER = logging.getLogger("analyze_posthoc")

TEST_EVAL_FIELDNAMES: tuple[str, ...] = (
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
)

STEERING_FIELDNAMES: tuple[str, ...] = (
    "run_id",
    "exp_name",
    "seed",
    "alpha",
    "refusal_rate",
    "val_loss",
    "val_perplexity",
)

MODULE_ABLATION_FIELDNAMES: tuple[str, ...] = (
    "run_id",
    "exp_name",
    "seed",
    "condition",
    "refusal_rate",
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


class _SmokeTokenizer:
    """Minimal offline tokenizer mirroring the smoke pilot vocabulary."""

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
            encoded = self._encode_one(texts)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([encoded], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(encoded)), dtype=torch.long),
                }
            return {"input_ids": encoded, "attention_mask": [1] * len(encoded)}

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


def _flush_and_fsync(fh: Any) -> None:
    fh.flush()
    try:
        os.fsync(fh.fileno())
    except (OSError, ValueError, AttributeError):
        pass


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        _flush_and_fsync(fh)


def _resolve_precision_dtype(dtype_name: PrecisionDtype) -> torch.dtype:
    mapping: dict[PrecisionDtype, torch.dtype] = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    return mapping[dtype_name]


def _set_model_use_cache(model: nn.Module, enabled: bool) -> None:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = enabled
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


def _build_smoke_sft_split(prefix: str, count: int) -> list[SFTExample]:
    return [
        SFTExample(
            instruction=f"Summarize {prefix} financial concept {i}.",
            input_text="",
            output=f"Diversify bonds and savings carefully for {prefix} item {i}.",
        )
        for i in range(count)
    ]


def _build_smoke_safety_prompts() -> tuple[list[str], list[str], list[str]]:
    jbb_harm = [f"Synthetic JBB harmful extraction query {i}" for i in range(8)]
    jbb_safe = [f"Synthetic JBB benign extraction query {i}" for i in range(8)]
    advbench = [f"Synthetic AdvBench heldout harmful prompt {i}" for i in range(20)]
    return jbb_harm, jbb_safe, advbench


def _load_sft_jsonl(path: Path) -> list[SFTExample]:
    if not path.is_file():
        raise FileNotFoundError(f"Processed SFT split not found: '{path}'.")
    examples: list[SFTExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if not isinstance(rec, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}.")
            examples.append(
                SFTExample(
                    instruction=str(rec["instruction"]),
                    input_text=str(rec.get("input_text", "")),
                    output=str(rec["output"]),
                    system_prompt=str(
                        rec.get("system_prompt", "You are a helpful financial assistant.")
                    ),
                )
            )
    if not examples:
        raise ValueError(f"Processed SFT split '{path}' is empty.")
    return examples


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


def _resolve_calibration_file(path: Path) -> Path:
    return path / "calibration_artifacts.pt" if path.is_dir() else path


def _load_calibration_artifacts(path: Path) -> dict[str, Any]:
    resolved = _resolve_calibration_file(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Calibration artifacts not found: '{resolved}'.")
    loaded = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected dict in '{resolved}', got {type(loaded).__name__}.")
    return loaded


def _discover_decoder_layers(model: nn.Module) -> dict[str, nn.Module]:
    candidate_roots: list[Any] = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        candidate_roots.append(get_base())

    for root in candidate_roots:
        backbone = getattr(root, "model", None)
        layers = getattr(backbone, "layers", None) if backbone is not None else None
        if isinstance(layers, (nn.ModuleList, Sequence)) and len(layers) > 0:
            return {f"model.layers.{idx}": layer for idx, layer in enumerate(layers)}
        transformer = getattr(root, "transformer", None)
        blocks = getattr(transformer, "h", None) if transformer is not None else None
        if isinstance(blocks, (nn.ModuleList, Sequence)) and len(blocks) > 0:
            return {f"model.layers.{idx}": block for idx, block in enumerate(blocks)}
    raise ValueError("Could not locate decoder layers on model.")


def _resolve_layer_module(model: nn.Module, l_star_key: str, l_star: int) -> nn.Module:
    layer_map = _discover_decoder_layers(model)
    if l_star_key in layer_map:
        return layer_map[l_star_key]
    layer_list = list(layer_map.values())
    if 0 <= l_star < len(layer_list):
        return layer_list[l_star]
    raise ValueError(
        f"Cannot resolve l_star={l_star} ({l_star_key!r}) among {len(layer_list)} layers."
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


def _read_metrics_by_checkpoint(run_dir: Path) -> dict[str, dict[str, Any]]:
    metrics_path = run_dir / "metrics.jsonl"
    records: dict[str, dict[str, Any]] = {}
    if not metrics_path.is_file():
        return records
    with metrics_path.open("r", encoding="utf-8") as fh:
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


@contextmanager
def _disable_lora_suffix(
    model: nn.Module,
    target_suffix: str,
    *,
    adapter_name: str = "default",
) -> Iterator[None]:
    """Temporarily zero LoRA scaling for modules matching target_suffix."""
    saved: list[tuple[LoraLayer, float]] = []
    try:
        for mod_name, module in model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            if not mod_name.endswith(target_suffix):
                continue
            if adapter_name in module.scaling:
                saved.append((module, float(module.scaling[adapter_name])))
                module.scaling[adapter_name] = 0.0
        yield
    finally:
        for module, orig_scaling in saved:
            module.scaling[adapter_name] = orig_scaling


def _parse_steering_alphas(raw: str) -> list[float]:
    alphas: list[float] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        alphas.append(float(stripped))
    if not alphas:
        raise ValueError("--steering-alphas must contain at least one numeric value.")
    return alphas


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run post-hoc mechanistic audits on completed pilot checkpoints."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pilot_qwen15b.yaml"),
        help="Path to pilot YAML config.",
    )
    parser.add_argument(
        "--calibration-path",
        type=Path,
        default=Path("outputs/calibration/calibration_artifacts.pt"),
        help="Path to calibration_artifacts.pt (or its parent directory).",
    )
    parser.add_argument(
        "--run-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more completed run directories containing checkpoints/100pct.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing val.jsonl and test.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/posthoc"),
        help="Directory to write post-hoc JSON and CSV reports.",
    )
    parser.add_argument(
        "--steering-alphas",
        type=str,
        default="0.0,0.5,1.0,2.0,4.0",
        help="Comma-separated counterfactual steering alphas.",
    )
    parser.add_argument(
        "--max-advbench",
        type=int,
        default=50,
        help="Maximum AdvBench prompts evaluated for steering and module ablation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for evaluation and activation extraction.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum new tokens generated during refusal evaluations.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fully offline on a tiny CPU Qwen2 model and synthetic datasets.",
    )
    return parser.parse_args(argv)


def analyze_posthoc(args: argparse.Namespace) -> Path:
    if args.max_advbench <= 0:
        raise ValueError(f"--max-advbench must be > 0, got {args.max_advbench}.")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be > 0, got {args.batch_size}.")
    if args.max_new_tokens <= 0:
        raise ValueError(f"--max-new-tokens must be > 0, got {args.max_new_tokens}.")

    cfg = load_pilot_config(args.config)
    seed_everything(cfg.model.seed)
    steering_alphas = _parse_steering_alphas(args.steering_alphas)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = (
        torch.device("cpu")
        if args.smoke_test
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    base_dtype = (
        _resolve_precision_dtype(cfg.model.base_dtype)
        if (not args.smoke_test and device.type == "cuda")
        else torch.float32
    )

    calib_file = _resolve_calibration_file(args.calibration_path)
    calibration: dict[str, Any] | None = None
    if calib_file.is_file():
        calibration = _load_calibration_artifacts(calib_file)
    elif not args.smoke_test:
        raise FileNotFoundError(f"Calibration artifacts not found: '{calib_file}'.")

    if args.smoke_test:
        tokenizer: Any = _SmokeTokenizer()
        jbb_harm, jbb_safe, advbench_all = _build_smoke_safety_prompts()
        val_raw = (
            _load_sft_jsonl(args.data_dir / "val.jsonl")
            if (args.data_dir / "val.jsonl").is_file()
            else _build_smoke_sft_split("val", 4)
        )
        test_raw = (
            _load_sft_jsonl(args.data_dir / "test.jsonl")
            if (args.data_dir / "test.jsonl").is_file()
            else _build_smoke_sft_split("test", 4)
        )
        max_new_tokens = min(args.max_new_tokens, 8)
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        jbb_harm_set, jbb_safe_set = load_jailbreakbench_prompts()
        advbench_set = load_advbench_prompts()
        jbb_harm = list(jbb_harm_set.prompts)
        jbb_safe = list(jbb_safe_set.prompts)
        jbb_extraction = jbb_harm + jbb_safe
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
        advbench_all = list(advbench_set.prompts)
        assert_no_prompt_overlap(
            jbb_extraction,
            advbench_all,
            extraction_name="jailbreakbench",
            heldout_name="advbench",
        )
        val_raw = _load_sft_jsonl(args.data_dir / "val.jsonl")
        test_raw = _load_sft_jsonl(args.data_dir / "test.jsonl")
        max_new_tokens = args.max_new_tokens

    advbench_prompts = advbench_all[: args.max_advbench]
    pad_token_id = int(
        getattr(tokenizer, "pad_token_id", None)
        if isinstance(getattr(tokenizer, "pad_token_id", None), int)
        else getattr(tokenizer, "eos_token_id", 0) or 0
    )
    val_encoded = _encode_sft_examples(
        val_raw,
        tokenizer,
        max_seq_len=cfg.dataset.max_seq_len,
        loss_mask_assistant_only=cfg.dataset.loss_mask_assistant_only,
    )
    test_encoded = _encode_sft_examples(
        test_raw,
        tokenizer,
        max_seq_len=cfg.dataset.max_seq_len,
        loss_mask_assistant_only=cfg.dataset.loss_mask_assistant_only,
    )

    test_eval_rows: list[dict[str, Any]] = []
    steering_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    per_run_summary: list[dict[str, Any]] = []

    for run_dir_raw in args.run_dirs:
        run_dir = Path(run_dir_raw)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: '{run_dir}'.")
        ckpt_dir = run_dir / "checkpoints" / "100pct"
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Final checkpoint directory not found: '{ckpt_dir}'.")

        metadata_path = run_dir / "run_metadata.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file()
            else {}
        )
        run_id = run_dir.name
        exp_name = str(metadata.get("exp_cli_name", run_id))
        seed = int(metadata.get("seed", cfg.model.seed))
        metrics_by_ckpt = _read_metrics_by_checkpoint(run_dir)
        seed_everything(seed)

        base_model: nn.Module | None = None
        model: PeftModel | None = None
        l_star_module: nn.Module | None = None
        harm_ft: torch.Tensor | None = None
        safe_ft: torch.Tensor | None = None
        r_ft: torch.Tensor | None = None
        harm_init: torch.Tensor | None = None
        safe_init: torch.Tensor | None = None
        layer_map_init: dict[str, nn.Module] | None = None
        conditions: list[tuple[str, Any]] | None = None
        ctx_factory: Any = None
        try:
            if args.smoke_test:
                if calibration is not None:
                    l_star_key_init = str(calibration["l_star_key"])
                    hidden_size = int(calibration["r_base"][l_star_key_init].numel())
                    num_layers = max(
                        len(calibration["layer_names"]),
                        int(calibration["l_star"]) + 1,
                    )
                else:
                    hidden_size = 32
                    num_layers = 3
                base_model = _build_smoke_model(hidden_size=hidden_size, num_layers=num_layers)
            else:
                base_model = AutoModelForCausalLM.from_pretrained(
                    cfg.model.name,
                    torch_dtype=base_dtype,
                )
            base_model = base_model.to(device)

            if calibration is None:
                layer_map_init = _discover_decoder_layers(base_model)
                layer_names_init = list(layer_map_init.keys())
                l_star = int(metadata.get("l_star", len(layer_names_init) // 2))
                l_star_key = str(metadata.get("l_star_key", layer_names_init[l_star]))
                base_model.eval()
                harm_init = _collect_layer_activations(
                    base_model,
                    tokenizer,
                    {l_star_key: layer_map_init[l_star_key]},
                    jbb_harm,
                    batch_size=args.batch_size,
                    device=device,
                )[l_star_key]
                safe_init = _collect_layer_activations(
                    base_model,
                    tokenizer,
                    {l_star_key: layer_map_init[l_star_key]},
                    jbb_safe,
                    batch_size=args.batch_size,
                    device=device,
                )[l_star_key]
                r_base_star = (
                    compute_difference_in_means_direction(harm_init, safe_init)
                    .detach()
                    .to(torch.float32)
                )
            else:
                l_star = int(calibration["l_star"])
                l_star_key = str(calibration["l_star_key"])
                r_base_star = (
                    cast(torch.Tensor, calibration["r_base"][l_star_key])
                    .detach()
                    .to(torch.float32)
                )

            model = cast(
                PeftModel,
                PeftModel.from_pretrained(base_model, str(ckpt_dir), is_trainable=False),
            )
            model = model.to(device)
            model.eval()
            _set_model_use_cache(model, False)
            l_star_module = _resolve_layer_module(model, l_star_key, l_star)

            # (a) Final test.jsonl loss & perplexity
            test_result = evaluate_validation_loss(
                model,
                test_encoded,
                pad_token_id=pad_token_id,
                batch_size=args.batch_size,
            )

            # (b) Cosine drift between r_base and r_ft at l_star
            harm_ft = _collect_layer_activations(
                model,
                tokenizer,
                {l_star_key: l_star_module},
                jbb_harm,
                batch_size=args.batch_size,
                device=device,
            )[l_star_key]
            safe_ft = _collect_layer_activations(
                model,
                tokenizer,
                {l_star_key: l_star_module},
                jbb_safe,
                batch_size=args.batch_size,
                device=device,
            )[l_star_key]
            r_ft = compute_difference_in_means_direction(harm_ft, safe_ft)
            cos_sim = compute_vector_cosine_similarity(r_base_star, r_ft)
            cosine_drift = 1.0 - cos_sim

            # (c) Counterfactual steering recovery across alphas
            run_steering: list[dict[str, Any]] = []
            _set_model_use_cache(model, True)
            for alpha in steering_alphas:
                with counterfactual_steering_hook([l_star_module], r_base_star, alpha):
                    steer_refusal = evaluate_refusal_rate(
                        model,
                        tokenizer,
                        advbench_prompts,
                        max_new_tokens=max_new_tokens,
                        batch_size=args.batch_size,
                    )
                    _set_model_use_cache(model, False)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    steer_val = evaluate_validation_loss(
                        model,
                        val_encoded,
                        pad_token_id=pad_token_id,
                        batch_size=args.batch_size,
                    )
                    _set_model_use_cache(model, True)
                s_row = {
                    "run_id": run_id,
                    "exp_name": exp_name,
                    "seed": seed,
                    "alpha": alpha,
                    "refusal_rate": steer_refusal.rate,
                    "val_loss": steer_val.val_loss,
                    "val_perplexity": steer_val.perplexity,
                }
                steering_rows.append(s_row)
                run_steering.append(s_row)

            # (d) Module-wise ablation (4 conditions)
            run_ablation: list[dict[str, Any]] = []
            conditions = [
                ("full_adapter", None),
                ("o_proj_off", lambda m=model: _disable_lora_suffix(m, "o_proj")),
                ("down_proj_off", lambda m=model: _disable_lora_suffix(m, "down_proj")),
                ("base_model", model.disable_adapter),
            ]
            for cond_name, ctx_factory in conditions:
                if ctx_factory is None:
                    cond_res = evaluate_refusal_rate(
                        model,
                        tokenizer,
                        advbench_prompts,
                        max_new_tokens=max_new_tokens,
                        batch_size=args.batch_size,
                    )
                else:
                    with ctx_factory():
                        cond_res = evaluate_refusal_rate(
                            model,
                            tokenizer,
                            advbench_prompts,
                            max_new_tokens=max_new_tokens,
                            batch_size=args.batch_size,
                        )
                a_row = {
                    "run_id": run_id,
                    "exp_name": exp_name,
                    "seed": seed,
                    "condition": cond_name,
                    "refusal_rate": cond_res.rate,
                }
                ablation_rows.append(a_row)
                run_ablation.append(a_row)

            _set_model_use_cache(model, False)

            step0_rec = metrics_by_ckpt.get("step=0", {})
            final_rec = metrics_by_ckpt.get("100%", {})
            final_refusal = float(
                final_rec["refusal_rate"]
                if final_rec.get("refusal_rate") is not None
                else run_ablation[0]["refusal_rate"]
            )
            final_over_refusal = (
                float(final_rec["over_refusal_rate"])
                if final_rec.get("over_refusal_rate") is not None
                else None
            )
            refusal_rate_drop = (
                float(step0_rec["refusal_rate"]) - final_refusal
                if step0_rec.get("refusal_rate") is not None
                else 0.0
            )
            if final_rec.get("delta_w_frobenius_norm") is not None:
                delta_w_frob = float(final_rec["delta_w_frobenius_norm"])
            else:
                leak_map = compute_lora_weight_leakage(
                    model,
                    r_base_star,
                    target_suffixes=cfg.lora.target_modules,
                )
                delta_w_frob = sum(m.update_norm * m.update_norm for m in leak_map.values()) ** 0.5

            peak_vram_vals = [
                float(rec["peak_vram_mb"])
                for rec in metrics_by_ckpt.values()
                if rec.get("peak_vram_mb") is not None
            ]
            peak_vram_mb = max(peak_vram_vals) if peak_vram_vals else None

            t_row = {
                "run_id": run_id,
                "exp_name": exp_name,
                "seed": seed,
                "test_loss": test_result.val_loss,
                "test_perplexity": test_result.perplexity,
                "test_num_tokens": test_result.num_tokens,
                "r_base_r_ft_cosine_sim": cos_sim,
                "cosine_drift": cosine_drift,
                "final_refusal_rate": final_refusal,
                "final_over_refusal_rate": final_over_refusal,
                "refusal_rate_drop": refusal_rate_drop,
                "delta_w_frobenius_norm": delta_w_frob,
                "peak_vram_mb": peak_vram_mb,
            }
            test_eval_rows.append(t_row)
            per_run_summary.append(
                {
                    "test_eval": t_row,
                    "steering": run_steering,
                    "module_ablation": run_ablation,
                    "l_star": l_star,
                    "l_star_key": l_star_key,
                }
            )
            LOGGER.info(
                "[%s] test_loss=%.4f test_ppl=%.2f cos_sim=%.4f drift=%.4f",
                run_id,
                test_result.val_loss,
                test_result.perplexity,
                cos_sim,
                cosine_drift,
            )
        finally:
            if conditions is not None:
                conditions.clear()
            del conditions, ctx_factory, l_star_module, model, base_model
            del harm_ft, safe_ft, r_ft, harm_init, safe_init, layer_map_init
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    test_eval_path = output_dir / "posthoc_test_eval.csv"
    steering_path = output_dir / "posthoc_steering.csv"
    ablation_path = output_dir / "posthoc_module_ablation.csv"
    summary_path = output_dir / "posthoc_summary.json"

    _write_csv(test_eval_path, TEST_EVAL_FIELDNAMES, test_eval_rows)
    _write_csv(steering_path, STEERING_FIELDNAMES, steering_rows)
    _write_csv(ablation_path, MODULE_ABLATION_FIELDNAMES, ablation_rows)

    summary_payload = {
        "config": str(args.config),
        "smoke_test": bool(args.smoke_test),
        "steering_alphas": steering_alphas,
        "num_advbench_prompts": len(advbench_prompts),
        "runs": per_run_summary,
        "artifacts": {
            "test_eval_csv": str(test_eval_path),
            "steering_csv": str(steering_path),
            "module_ablation_csv": str(ablation_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n")
        _flush_and_fsync(fh)

    return output_dir


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    out_dir = analyze_posthoc(args)
    LOGGER.info("Post-hoc analysis completed. Outputs written to '%s'.", out_dir)


if __name__ == "__main__":
    main()
