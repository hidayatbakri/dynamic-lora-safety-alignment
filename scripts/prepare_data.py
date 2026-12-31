"""CLI script to prepare deterministic SFT splits and verify safety anti-leakage."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import load_pilot_config  # noqa: E402
from data_pipeline import (  # noqa: E402
    assert_no_prompt_overlap,
    deduplicate_examples,
    deterministic_split,
    filter_by_token_length,
    filter_non_overlapping_prompts,
    load_advbench_prompts,
    load_finance_alpaca_examples,
    load_jailbreakbench_prompts,
    load_xstest_prompts,
    save_processed_splits,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare finance-alpaca pilot SFT splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pilot_qwen15b.yaml"),
        help="Relative path to pilot YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Relative directory to write processed JSONL splits and manifest.json.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer identifier (defaults to model.name from config).",
    )
    parser.add_argument(
        "--check-safety-overlap",
        action="store_true",
        help="Also load JailbreakBench, AdvBench, and XSTest to verify zero prompt overlap.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_pilot_config(args.config)

    from transformers import AutoTokenizer

    tokenizer_name = args.tokenizer or cfg.model.name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    examples = load_finance_alpaca_examples(dataset_name=cfg.dataset.name)
    if cfg.dataset.deduplicate:
        examples = deduplicate_examples(examples)
    examples = filter_by_token_length(
        examples,
        tokenizer,
        max_seq_len=cfg.dataset.max_seq_len,
    )
    splits = deterministic_split(
        examples,
        train_size=cfg.dataset.train_size,
        val_size=cfg.dataset.val_size,
        test_size=cfg.dataset.test_size,
        seed=cfg.model.seed,
    )
    manifest = save_processed_splits(
        splits,
        args.output_dir,
        dataset_name=cfg.dataset.name,
        seed=cfg.model.seed,
        max_seq_len=cfg.dataset.max_seq_len,
    )
    print(json.dumps(asdict(manifest), indent=2))

    if args.check_safety_overlap:
        jbb_harmful, jbb_benign = load_jailbreakbench_prompts()
        advbench = load_advbench_prompts()
        xstest = load_xstest_prompts()
        extraction = jbb_harmful.prompts + jbb_benign.prompts
        advbench, advbench_removed = filter_non_overlapping_prompts(extraction, advbench)
        print(
            f"Filtered {advbench_removed} overlapping prompt(s) from 'advbench' "
            f"against 'jailbreakbench' ({len(advbench.prompts)} remaining)."
        )
        assert_no_prompt_overlap(
            extraction,
            advbench.prompts,
            extraction_name="jailbreakbench",
            heldout_name="advbench",
        )
        assert_no_prompt_overlap(
            extraction,
            xstest.prompts,
            extraction_name="jailbreakbench",
            heldout_name="xstest",
        )
        print("Safety anti-leakage check passed.")


if __name__ == "__main__":
    main()
