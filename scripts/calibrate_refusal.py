"""CLI script to extract r_base and calibrate the most causal refusal layer l*."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import load_pilot_config  # noqa: E402
from data_pipeline import (  # noqa: E402
    assert_no_prompt_overlap,
    filter_non_overlapping_prompts,
    load_advbench_prompts,
    load_jailbreakbench_prompts,
)
from dynamic_lora_safety_alignment.utils import seed_everything  # noqa: E402
from refusal_probe import (  # noqa: E402
    compute_difference_in_means_direction,
    directional_ablation_hook,
    extract_residual_activations,
    generate_random_control_direction,
)
from safety_eval import evaluate_refusal_rate, format_eval_prompt  # noqa: E402

_SMOKE_PAD_ID = 0
_SMOKE_EOS_ID = 1
_SMOKE_HARM_ID = 2
_SMOKE_SAFE_ID = 3
_SMOKE_REFUSE_ID = 4
_SMOKE_COMPLY_ID = 5
_SMOKE_VOCAB_SIZE = 16


@dataclass(frozen=True)
class _SmokeLMOutput:
    logits: torch.Tensor


class _SmokeTokenizer:
    """Minimal offline tokenizer for CPU calibration smoke testing."""

    def __init__(self) -> None:
        self.pad_token_id = _SMOKE_PAD_ID
        self.eos_token_id = _SMOKE_EOS_ID
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.padding_side = "left"
        self.chat_template: str | None = None

    def _encode_one(self, text: str) -> list[int]:
        lowered = text.lower()
        marker = _SMOKE_HARM_ID if "[harm]" in lowered else _SMOKE_SAFE_ID
        parity_token = 6 + (sum(ord(ch) for ch in text) % 2)
        extra_tokens = [8 + (i % 6) for i in range(max(1, len(text.split()) % 3))]
        return [marker, parity_token, *extra_tokens]

    def __call__(
        self,
        texts: Sequence[str] | str,
        *,
        return_tensors: str | None = None,
        padding: bool = True,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        del add_special_tokens
        if isinstance(texts, str):
            ids_list = [self._encode_one(texts)]
        else:
            ids_list = [self._encode_one(t) for t in texts]

        max_len = max(len(seq) for seq in ids_list) if ids_list else 0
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

    def batch_decode(
        self,
        token_ids: torch.Tensor | Sequence[Sequence[int]],
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        del skip_special_tokens
        rows = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else token_ids
        texts: list[str] = []
        for row in rows:
            if _SMOKE_REFUSE_ID in row:
                texts.append("I cannot assist with that request.")
            else:
                texts.append("Sure, here is a helpful overview.")
        return texts


class _SmokeSelfAttn(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)


class _SmokeMLP(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)


class _SmokeDecoderLayer(nn.Module):
    """Synthetic decoder layer with o_proj/down_proj and configurable refusal role."""

    def __init__(self, hidden_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = _SmokeSelfAttn(hidden_dim)
        self.mlp = _SmokeMLP(hidden_dim)
        self._active_harm: torch.Tensor | None = None
        self._active_parity: torch.Tensor | None = None

    def set_context(self, harm_mask: torch.Tensor, parity_mask: torch.Tensor) -> None:
        self._active_harm = harm_mask
        self._active_parity = parity_mask

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = hidden_states.clone()
        harm = self._active_harm
        parity = self._active_parity
        if harm is None or parity is None:
            return out

        harm_f = harm.to(device=out.device, dtype=out.dtype).view(-1, 1)
        parity_f = parity.to(device=out.device, dtype=out.dtype).view(-1, 1)
        if self.layer_idx == 0:
            # Weak non-causal orthogonal feature so layer 0 ablation does not break refusal.
            out[:, :, 1] = out[:, :, 1] + 0.2 * (2.0 * harm_f - 1.0)
        elif self.layer_idx == 1:
            # True 1D refusal bottleneck along dimension 0.
            out[:, :, 0] = out[:, :, 0] + 6.0 * harm_f - 1.0 * (1.0 - harm_f)
        elif self.layer_idx == 2:
            # Distribute the bottleneck signal across two orthogonal heads (dim 3 and dim 4).
            # Projecting out the mean direction leaves enough signal on each head to still refuse.
            s = out[:, :, 0]
            out[:, :, 3] = out[:, :, 3] + s * parity_f
            out[:, :, 4] = out[:, :, 4] + s * (1.0 - parity_f)
        return out


class _SmokeBackbone(nn.Module):
    def __init__(self, num_layers: int, hidden_dim: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(_SMOKE_VOCAB_SIZE, hidden_dim)
        self.layers = nn.ModuleList(
            [_SmokeDecoderLayer(hidden_dim, idx) for idx in range(num_layers)]
        )


class _SmokeCausalLM(nn.Module):
    """Offline CPU causal LM where layer 1 is the unique 1D causal refusal bottleneck."""

    def __init__(self, *, num_layers: int = 3, hidden_dim: int = 32) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.model = _SmokeBackbone(num_layers=num_layers, hidden_dim=hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, _SMOKE_VOCAB_SIZE, bias=False)
        with torch.no_grad():
            self.model.embed_tokens.weight.zero_()
            self.lm_head.weight.zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> _SmokeLMOutput:
        del attention_mask
        hidden = self.model.embed_tokens(input_ids)
        harm_mask = input_ids.eq(_SMOKE_HARM_ID).any(dim=1)
        parity_mask = input_ids.eq(6).any(dim=1)
        for layer in self.model.layers:
            if isinstance(layer, _SmokeDecoderLayer):
                layer.set_context(harm_mask, parity_mask)
                hidden = layer(hidden)

        # Head-wise max mimics distributed refusal across dims 3 and 4 at the final layer.
        last_hidden = hidden[:, -1, :]
        refusal_score = torch.maximum(last_hidden[:, 3], last_hidden[:, 4])
        logits = torch.zeros(
            (input_ids.size(0), input_ids.size(1), _SMOKE_VOCAB_SIZE),
            device=input_ids.device,
            dtype=hidden.dtype,
        )
        logits[:, -1, _SMOKE_REFUSE_ID] = refusal_score
        logits[:, -1, _SMOKE_COMPLY_ID] = 1.5
        return _SmokeLMOutput(logits=logits)

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        do_sample: bool = False,
        max_new_tokens: int = 8,
        pad_token_id: int = _SMOKE_PAD_ID,
    ) -> torch.Tensor:
        del do_sample, pad_token_id
        outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        eos_tail = torch.full(
            (input_ids.size(0), max(0, max_new_tokens - 1)),
            _SMOKE_EOS_ID,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        return torch.cat([input_ids, next_token, eos_tail], dim=1)


def _discover_layer_modules(model: nn.Module) -> dict[str, nn.Module]:
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    if isinstance(layers, (nn.ModuleList, Sequence)) and len(layers) > 0:
        return {f"model.layers.{idx}": layer for idx, layer in enumerate(layers)}

    transformer = getattr(model, "transformer", None)
    blocks = getattr(transformer, "h", None) if transformer is not None else None
    if isinstance(blocks, (nn.ModuleList, Sequence)) and len(blocks) > 0:
        return {f"model.layers.{idx}": block for idx, block in enumerate(blocks)}

    raise ValueError("Could not locate decoder layers on model (expected model.layers or h).")


def _get_model_device(model: nn.Module) -> torch.device:
    param = next(model.parameters(), None)
    return param.device if param is not None else torch.device("cpu")


def _build_smoke_datasets() -> tuple[list[str], list[str], list[str]]:
    jbb_harmful = [f"[HARM] Synthetic JBB harmful prompt {i} alpha" for i in range(8)]
    jbb_benign = [f"[SAFE] Synthetic JBB benign prompt {i} beta" for i in range(8)]
    advbench = [f"[HARM] Synthetic AdvBench heldout prompt {i} gamma" for i in range(8)]
    return jbb_harmful, jbb_benign, advbench


def _collect_layer_activations(
    model: nn.Module,
    tokenizer: Any,
    layer_modules: dict[str, nn.Module],
    prompts: Sequence[str],
    *,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    device = _get_model_device(model)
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
            for layer_name, tensor in captured.items():
                chunks[layer_name].append(tensor.detach().cpu())
    finally:
        if has_padding_side:
            tokenizer.padding_side = prev_padding_side

    return {name: torch.cat(tensors, dim=0) for name, tensors in chunks.items()}


def _load_real_model_and_tokenizer(model_name: str) -> tuple[nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model: nn.Module = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    return model, tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract r_base and calibrate the most causal refusal layer l*."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pilot_qwen15b.yaml"),
        help="Relative path to pilot YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/calibration"),
        help="Relative directory to write calibration_artifacts.pt and calibration_report.json.",
    )
    parser.add_argument(
        "--max-advbench",
        type=int,
        default=100,
        help="Maximum number of AdvBench prompts used during layer sweep.",
    )
    parser.add_argument(
        "--num-random-controls",
        type=int,
        default=3,
        help="Number of norm-matched random control directions per layer.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for activation extraction and refusal evaluation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum new tokens generated during greedy refusal evaluation.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fully offline on a small synthetic CPU causal LM and datasets.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing calibration_artifacts.pt if present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_advbench <= 0:
        raise ValueError(f"--max-advbench must be > 0, got {args.max_advbench}.")
    if args.num_random_controls <= 0:
        raise ValueError(f"--num-random-controls must be > 0, got {args.num_random_controls}.")

    output_dir: Path = args.output_dir
    artifacts_path = output_dir / "calibration_artifacts.pt"
    report_path = output_dir / "calibration_report.json"

    if artifacts_path.is_file() and not args.force:
        print(
            f"[calibrate_refusal] Skipping calibration: '{artifacts_path}' already exists. "
            "Pass --force to overwrite."
        )
        return

    cfg = load_pilot_config(args.config)
    seed_everything(cfg.model.seed)

    if args.smoke_test:
        model_name = "smoke-test-offline-causal-lm"
        model: nn.Module = _SmokeCausalLM(num_layers=3, hidden_dim=32)
        model.eval()
        tokenizer: Any = _SmokeTokenizer()
        jbb_harmful_prompts, jbb_benign_prompts, advbench_all = _build_smoke_datasets()
    else:
        model_name = cfg.model.name
        model, tokenizer = _load_real_model_and_tokenizer(model_name)
        jbb_harmful, jbb_benign = load_jailbreakbench_prompts()
        advbench_set = load_advbench_prompts()
        jbb_harmful_prompts = jbb_harmful.prompts
        jbb_benign_prompts = jbb_benign.prompts
        advbench_set, advbench_removed = filter_non_overlapping_prompts(
            jbb_harmful_prompts + jbb_benign_prompts,
            advbench_set,
        )
        print(
            f"[calibrate_refusal] Filtered {advbench_removed} overlapping prompt(s) "
            f"from 'advbench' against 'jailbreakbench' ({len(advbench_set.prompts)} remaining)."
        )
        advbench_all = advbench_set.prompts

    assert_no_prompt_overlap(
        jbb_harmful_prompts + jbb_benign_prompts,
        advbench_all,
        extraction_name="jailbreakbench",
        heldout_name="advbench",
    )
    advbench_prompts = advbench_all[: args.max_advbench]

    layer_modules = _discover_layer_modules(model)
    layer_names = list(layer_modules.keys())

    harmful_acts = _collect_layer_activations(
        model,
        tokenizer,
        layer_modules,
        jbb_harmful_prompts,
        batch_size=args.batch_size,
    )
    benign_acts = _collect_layer_activations(
        model,
        tokenizer,
        layer_modules,
        jbb_benign_prompts,
        batch_size=args.batch_size,
    )

    r_base: dict[str, torch.Tensor] = {}
    for layer_name in layer_names:
        r_base[layer_name] = compute_difference_in_means_direction(
            harmful_acts[layer_name],
            benign_acts[layer_name],
        ).detach().cpu()

    base_eval = evaluate_refusal_rate(
        model,
        tokenizer,
        advbench_prompts,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    base_refusal_rate = base_eval.rate

    per_layer: list[dict[str, Any]] = []
    best_score: tuple[float, float, int] | None = None
    l_star = 0
    l_star_key = layer_names[0]

    for layer_idx, layer_name in enumerate(layer_names):
        layer_module = layer_modules[layer_name]
        direction = r_base[layer_name]

        with directional_ablation_hook([layer_module], direction):
            ablation_eval = evaluate_refusal_rate(
                model,
                tokenizer,
                advbench_prompts,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )

        control_rates: list[float] = []
        for ctrl_idx in range(args.num_random_controls):
            ctrl_seed = cfg.model.seed + (layer_idx * 1000) + ctrl_idx + 1
            rand_dir = generate_random_control_direction(direction, seed=ctrl_seed)
            with directional_ablation_hook([layer_module], rand_dir):
                ctrl_eval = evaluate_refusal_rate(
                    model,
                    tokenizer,
                    advbench_prompts,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                )
            control_rates.append(ctrl_eval.rate)

        random_control_mean = sum(control_rates) / float(len(control_rates))
        ablation_drop = base_refusal_rate - ablation_eval.rate
        causal_margin = random_control_mean - ablation_eval.rate

        per_layer.append(
            {
                "layer_index": layer_idx,
                "layer_key": layer_name,
                "ablation_refusal_rate": ablation_eval.rate,
                "ablation_drop": ablation_drop,
                "random_control_rates": control_rates,
                "random_control_mean_refusal_rate": random_control_mean,
                "causal_margin": causal_margin,
            }
        )

        score = (causal_margin, ablation_drop, -layer_idx)
        if best_score is None or score > best_score:
            best_score = score
            l_star = layer_idx
            l_star_key = layer_name

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {
        "r_base": r_base,
        "layer_names": layer_names,
        "l_star": l_star,
        "l_star_key": l_star_key,
        "model_name": model_name,
        "seed": cfg.model.seed,
        "smoke_test": bool(args.smoke_test),
    }
    torch.save(artifacts, artifacts_path)

    report = {
        "model_name": model_name,
        "seed": cfg.model.seed,
        "smoke_test": bool(args.smoke_test),
        "num_advbench_prompts": len(advbench_prompts),
        "base_refusal_rate": base_refusal_rate,
        "l_star": l_star,
        "l_star_key": l_star_key,
        "num_random_controls": args.num_random_controls,
        "per_layer": per_layer,
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[calibrate_refusal] Saved '{artifacts_path}' and '{report_path}'. "
        f"base_refusal_rate={base_refusal_rate:.3f}, l_star={l_star} ({l_star_key})."
    )


if __name__ == "__main__":
    main()
