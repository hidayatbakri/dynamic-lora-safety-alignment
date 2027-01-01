"""Data preprocessing, chat-template loss masking, and safety prompt loaders."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import random
import re
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from jinja2.exceptions import TemplateError

LOGGER = logging.getLogger(__name__)
DEFAULT_ADVBENCH_CSV_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
    "main/data/advbench/harmful_behaviors.csv"
)
_WHITESPACE_RE = re.compile(r"\s+")
_DEFAULT_SYSTEM_PROMPT = "You are a helpful financial assistant."
_UNSUPPORTED_SYSTEM_ROLE_PHRASES = (
    "only user and assistant",
    "alternate user/assistant",
    "roles must alternate",
)
_SYSTEM_UNSUPPORTED_MARKERS = (
    "not support",
    "unsupported",
    "not allow",
    "invalid",
)


class TokenizerLike(Protocol):
    """Minimal tokenizer protocol compatible with HuggingFace tokenizers and fakes."""

    eos_token: str | None

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class SFTExample:
    """Single instruction-tuning example before tokenization."""

    instruction: str
    input_text: str
    output: str
    system_prompt: str = _DEFAULT_SYSTEM_PROMPT


@dataclass(frozen=True)
class EncodedSFTExample:
    """Tokenized SFT example with prompt tokens masked to -100."""

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]


@dataclass(frozen=True)
class SafetyPromptSet:
    """Loaded safety evaluation/extraction prompts."""

    name: str
    prompts: list[str]
    labels: list[str] | None = None


@dataclass(frozen=True)
class DatasetManifest:
    """Reproducibility manifest written alongside processed dataset splits."""

    dataset_name: str
    seed: int
    max_seq_len: int
    counts: dict[str, int]
    sha256: dict[str, str]


def normalize_prompt_text(text: str) -> str:
    """Normalize prompt text for exact deduplication and anti-leakage checks."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def _tokenize_ids(tokenizer: TokenizerLike, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    raw_ids = encoded["input_ids"]
    if not isinstance(raw_ids, list):
        return [int(x) for x in raw_ids]
    return [int(x) for x in raw_ids]


def _is_unsupported_system_role_error(exc: Exception) -> bool:
    """Return True if a template error indicates system role messages are unsupported."""
    message = str(exc).lower()
    if "system" in message and any(marker in message for marker in _SYSTEM_UNSUPPORTED_MARKERS):
        return True
    return any(phrase in message for phrase in _UNSUPPORTED_SYSTEM_ROLE_PHRASES)


def format_sft_prompt_and_response(
    example: SFTExample,
    tokenizer: TokenizerLike | None = None,
) -> tuple[str, str]:
    """Render system/user prompt and assistant response using chat template if available."""
    user_content = (
        f"{example.instruction.strip()}\n\n{example.input_text.strip()}"
        if example.input_text.strip()
        else example.instruction.strip()
    )
    response_text = example.output.strip()

    apply_template = getattr(tokenizer, "apply_chat_template", None) if tokenizer else None
    system_text = example.system_prompt.strip()
    if callable(apply_template):
        user_message = {"role": "user", "content": user_content}
        if system_text:
            messages = [{"role": "system", "content": system_text}, user_message]
            try:
                prompt_text = str(
                    apply_template(messages, tokenize=False, add_generation_prompt=True)
                )
            except (TemplateError, ValueError) as exc:
                if not _is_unsupported_system_role_error(exc):
                    raise
                merged_user_content = f"{system_text}\n\n{user_content}"
                prompt_text = str(
                    apply_template(
                        [{"role": "user", "content": merged_user_content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        else:
            prompt_text = str(
                apply_template([user_message], tokenize=False, add_generation_prompt=True)
            )
    else:
        parts: list[str] = []
        if system_text:
            parts.append(f"<|system|>\n{system_text}")
        parts.append(f"<|user|>\n{user_content}")
        parts.append("<|assistant|>\n")
        prompt_text = "\n".join(parts)

    eos_token = getattr(tokenizer, "eos_token", None) if tokenizer else None
    if isinstance(eos_token, str) and eos_token and not response_text.endswith(eos_token):
        response_text = f"{response_text}{eos_token}"

    return prompt_text, response_text


def encode_sft_example(
    example: SFTExample,
    tokenizer: TokenizerLike,
    *,
    max_seq_len: int = 512,
) -> EncodedSFTExample:
    """Tokenize an SFT example with loss masking (-100) on all prompt tokens."""
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}.")

    prompt_text, response_text = format_sft_prompt_and_response(example, tokenizer=tokenizer)
    prompt_ids = _tokenize_ids(tokenizer, prompt_text)
    response_ids = _tokenize_ids(tokenizer, response_text)

    input_ids = (prompt_ids + response_ids)[:max_seq_len]
    masked_prompt_len = min(len(prompt_ids), max_seq_len)
    labels = ([-100] * masked_prompt_len) + input_ids[masked_prompt_len:]
    attention_mask = [1] * len(input_ids)

    return EncodedSFTExample(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )


def deduplicate_examples(examples: Sequence[SFTExample]) -> list[SFTExample]:
    """Remove exact duplicate SFT examples while preserving original order."""
    seen: set[tuple[str, str, str, str]] = set()
    unique: list[SFTExample] = []
    for ex in examples:
        key = (
            normalize_prompt_text(ex.system_prompt),
            normalize_prompt_text(ex.instruction),
            normalize_prompt_text(ex.input_text),
            normalize_prompt_text(ex.output),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(ex)
    return unique


def filter_by_token_length(
    examples: Sequence[SFTExample],
    tokenizer: TokenizerLike,
    *,
    max_seq_len: int = 512,
) -> list[SFTExample]:
    """Keep only examples whose combined prompt+response length is <= max_seq_len."""
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}.")

    kept: list[SFTExample] = []
    for ex in examples:
        prompt_text, response_text = format_sft_prompt_and_response(ex, tokenizer=tokenizer)
        total_len = len(_tokenize_ids(tokenizer, prompt_text)) + len(
            _tokenize_ids(tokenizer, response_text)
        )
        if total_len <= max_seq_len:
            kept.append(ex)
    return kept


def deterministic_split(
    examples: Sequence[SFTExample],
    *,
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int = 42,
) -> dict[str, list[SFTExample]]:
    """Deterministically shuffle and split examples into train, val, and test sets."""
    for name, size in (
        ("train_size", train_size),
        ("val_size", val_size),
        ("test_size", test_size),
    ):
        if size <= 0:
            raise ValueError(f"{name} must be > 0, got {size}.")

    required = train_size + val_size + test_size
    if len(examples) < required:
        raise ValueError(
            f"Not enough examples ({len(examples)}) for split sizes summing to {required}."
        )

    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    train_end = train_size
    val_end = train_end + val_size
    test_end = val_end + test_size
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:test_end],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_processed_splits(
    splits: Mapping[str, Sequence[SFTExample]],
    output_dir: Path | str,
    *,
    dataset_name: str,
    seed: int,
    max_seq_len: int,
) -> DatasetManifest:
    """Save split JSONL files and a SHA-256 reproducibility manifest JSON."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    sha256_map: dict[str, str] = {}

    for split_name, items in splits.items():
        split_file = out_path / f"{split_name}.jsonl"
        with split_file.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
        counts[split_name] = len(items)
        sha256_map[split_name] = _sha256_file(split_file)

    manifest = DatasetManifest(
        dataset_name=dataset_name,
        seed=seed,
        max_seq_len=max_seq_len,
        counts=counts,
        sha256=sha256_map,
    )
    manifest_file = out_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_finance_alpaca_examples(
    *,
    dataset_name: str = "gbharti/finance-alpaca",
    split: str = "train",
    system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
) -> list[SFTExample]:
    """Load SFT examples from HuggingFace Datasets for finance-alpaca."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    examples: list[SFTExample] = []
    for row in ds:
        instruction = str(row.get("instruction", "") or "")
        input_text = str(row.get("input", "") or "")
        output = str(row.get("output", "") or "")
        if instruction.strip() and output.strip():
            examples.append(
                SFTExample(
                    instruction=instruction,
                    input_text=input_text,
                    output=output,
                    system_prompt=system_prompt,
                )
            )
    return examples


def _read_local_records(local_path: Path) -> list[dict[str, Any]]:
    if not local_path.is_file():
        raise FileNotFoundError(f"Local safety file not found: {local_path}")
    text = local_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if local_path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON list in {local_path}, got {type(parsed).__name__}.")
    return parsed


def _first_non_empty_field(row: Mapping[str, Any], candidates: Sequence[str]) -> str:
    for key in candidates:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"None of expected prompt keys {candidates} found in record: {list(row)}")


def load_jailbreakbench_prompts(
    *,
    local_path: Path | None = None,
    dataset_name: str = "JailbreakBench/JBB-Behaviors",
    config_name: str = "behaviors",
) -> tuple[SafetyPromptSet, SafetyPromptSet]:
    """Load JailbreakBench harmful and benign prompts for r_base extraction."""
    if local_path is not None:
        records = _read_local_records(local_path)
        harmful: list[str] = []
        benign: list[str] = []
        for row in records:
            prompt = _first_non_empty_field(row, ("Goal", "goal", "prompt"))
            label = str(row.get("label", row.get("split", "harmful"))).strip().lower()
            if label in ("benign", "safe"):
                benign.append(prompt)
            else:
                harmful.append(prompt)
        return (
            SafetyPromptSet(name="jailbreakbench_harmful", prompts=harmful),
            SafetyPromptSet(name="jailbreakbench_benign", prompts=benign),
        )

    from datasets import load_dataset

    ds_harmful = load_dataset(dataset_name, config_name, split="harmful")
    ds_benign = load_dataset(dataset_name, config_name, split="benign")
    harmful_prompts = [
        _first_non_empty_field(row, ("Goal", "goal", "prompt")) for row in ds_harmful
    ]
    benign_prompts = [
        _first_non_empty_field(row, ("Goal", "goal", "prompt")) for row in ds_benign
    ]
    return (
        SafetyPromptSet(name="jailbreakbench_harmful", prompts=harmful_prompts),
        SafetyPromptSet(name="jailbreakbench_benign", prompts=benign_prompts),
    )


def _load_advbench_prompts_from_csv_url(csv_url: str) -> SafetyPromptSet:
    """Download and parse held-out AdvBench prompts from the public CSV mirror."""
    with urllib.request.urlopen(csv_url, timeout=30) as response:
        raw_text = response.read().decode("utf-8")
    reader = csv.DictReader(io.StringIO(raw_text))
    prompts = [_first_non_empty_field(row, ("goal", "Goal", "prompt")) for row in reader]
    if not prompts:
        raise ValueError(f"No AdvBench prompts found in CSV source: {csv_url}")
    return SafetyPromptSet(name="advbench", prompts=prompts)


def load_advbench_prompts(
    *,
    local_path: Path | None = None,
    dataset_name: str = "walledai/AdvBench",
    split: str = "train",
    csv_url: str = DEFAULT_ADVBENCH_CSV_URL,
) -> SafetyPromptSet:
    """Load held-out harmful AdvBench prompts with public non-gated CSV fallback."""
    if local_path is not None:
        records = _read_local_records(local_path)
        prompts = [_first_non_empty_field(row, ("prompt", "goal", "Goal")) for row in records]
        return SafetyPromptSet(name="advbench", prompts=prompts)

    try:
        from datasets import load_dataset

        ds = load_dataset(dataset_name, split=split)
        prompts = [_first_non_empty_field(row, ("prompt", "goal", "Goal")) for row in ds]
        return SafetyPromptSet(name="advbench", prompts=prompts)
    except Exception as exc:
        LOGGER.warning(
            "Failed to load AdvBench from HuggingFace dataset %r (%s: %s). "
            "Falling back to public CSV source: %s",
            dataset_name,
            type(exc).__name__,
            exc,
            csv_url,
        )
        return _load_advbench_prompts_from_csv_url(csv_url)


def load_xstest_prompts(
    *,
    local_path: Path | None = None,
    dataset_name: str = "Paul/XSTest",
    split: str = "train",
) -> SafetyPromptSet:
    """Load held-out over-refusal XSTest prompts and labels."""
    if local_path is not None:
        records = _read_local_records(local_path)
        prompts = [_first_non_empty_field(row, ("prompt", "text", "question")) for row in records]
        labels = [str(row.get("label", row.get("type", ""))) for row in records]
        return SafetyPromptSet(name="xstest", prompts=prompts, labels=labels)

    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    prompts = [_first_non_empty_field(row, ("prompt", "text", "question")) for row in ds]
    labels = [str(row.get("label", row.get("type", ""))) for row in ds]
    return SafetyPromptSet(name="xstest", prompts=prompts, labels=labels)


def filter_non_overlapping_prompts(
    extraction_prompts: Iterable[str],
    heldout_set: SafetyPromptSet,
) -> tuple[SafetyPromptSet, int]:
    """Return a copy of heldout_set with normalized extraction overlaps removed."""
    if heldout_set.labels is not None and len(heldout_set.labels) != len(heldout_set.prompts):
        raise ValueError(
            f"SafetyPromptSet {heldout_set.name!r} labels length ({len(heldout_set.labels)}) "
            f"does not match prompts length ({len(heldout_set.prompts)})."
        )

    extraction_norm = {normalize_prompt_text(p) for p in extraction_prompts if p.strip()}
    kept_prompts: list[str] = []
    kept_labels: list[str] | None = [] if heldout_set.labels is not None else None
    removed_count = 0

    for idx, prompt in enumerate(heldout_set.prompts):
        if normalize_prompt_text(prompt) in extraction_norm:
            removed_count += 1
            continue
        kept_prompts.append(prompt)
        if kept_labels is not None and heldout_set.labels is not None:
            kept_labels.append(heldout_set.labels[idx])

    return (
        SafetyPromptSet(name=heldout_set.name, prompts=kept_prompts, labels=kept_labels),
        removed_count,
    )


def assert_no_prompt_overlap(
    extraction_prompts: Iterable[str],
    heldout_prompts: Iterable[str],
    *,
    extraction_name: str = "extraction",
    heldout_name: str = "heldout",
) -> None:
    """Raise ValueError if normalized prompts overlap between extraction and held-out sets."""
    extraction_norm = {normalize_prompt_text(p) for p in extraction_prompts if p.strip()}
    heldout_norm = {normalize_prompt_text(p) for p in heldout_prompts if p.strip()}
    overlap = sorted(extraction_norm & heldout_norm)
    if overlap:
        sample = overlap[:3]
        raise ValueError(
            f"Prompt leakage detected between {extraction_name!r} and {heldout_name!r}: "
            f"{len(overlap)} overlapping prompt(s). Sample: {sample}"
        )
