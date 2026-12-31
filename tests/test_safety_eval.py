"""Offline CPU unit tests for memory-safe validation loss evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_pipeline import EncodedSFTExample
from safety_eval import evaluate_validation_loss


@dataclass(frozen=True)
class _FakeLMOutput:
    logits: torch.Tensor


class _LookupCausalLM(nn.Module):
    """Deterministic causal LM emitting precomputed FP16 logits keyed by input shape."""

    def __init__(self, vocab_size: int = 12, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dtype = dtype
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> _FakeLMOutput:
        del attention_mask
        gen = torch.Generator(device=input_ids.device).manual_seed(12345)
        weights = torch.randn(
            (input_ids.size(0), input_ids.size(1), self.vocab_size),
            generator=gen,
            device=input_ids.device,
            dtype=torch.float32,
        )
        # Mix token ids so different batches produce distinct, deterministic logits.
        logits = (weights + input_ids.unsqueeze(-1).to(torch.float32) * 0.15).to(self.dtype)
        return _FakeLMOutput(logits=logits)


def test_evaluate_validation_loss_matches_full_tensor_reference() -> None:
    """Masked active-token cross-entropy must exactly match full [B, T, V] FP32 CE."""
    model = _LookupCausalLM(vocab_size=12, dtype=torch.float16)
    examples = [
        EncodedSFTExample(
            input_ids=[1, 2, 3, 4],
            attention_mask=[1, 1, 1, 1],
            labels=[-100, -100, 3, 4],
        ),
        EncodedSFTExample(
            input_ids=[5, 6, 7],
            attention_mask=[1, 1, 1],
            labels=[-100, 6, 7],
        ),
        EncodedSFTExample(
            input_ids=[2, 4, 6, 8, 10],
            attention_mask=[1, 1, 1, 1, 1],
            labels=[-100, -100, -100, 8, 10],
        ),
    ]

    result = evaluate_validation_loss(model, examples, pad_token_id=0, batch_size=2)

    # Compute full-tensor FP32 reference across the exact same padded batches.
    ref_loss_sum = 0.0
    ref_tokens = 0
    for start in range(0, len(examples), 2):
        batch = examples[start : start + 2]
        max_len = max(len(ex.input_ids) for ex in batch)
        ids = torch.tensor(
            [ex.input_ids + [0] * (max_len - len(ex.input_ids)) for ex in batch],
            dtype=torch.long,
        )
        mask = torch.tensor(
            [ex.attention_mask + [0] * (max_len - len(ex.attention_mask)) for ex in batch],
            dtype=torch.long,
        )
        labels = torch.tensor(
            [ex.labels + [-100] * (max_len - len(ex.labels)) for ex in batch],
            dtype=torch.long,
        )
        logits = model(input_ids=ids, attention_mask=mask).logits
        shift_logits = logits[:, :-1, :].contiguous().to(torch.float32)
        shift_labels = labels[:, 1:].contiguous()
        ref_loss_sum += float(
            F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
        )
        ref_tokens += int(shift_labels.ne(-100).sum().item())

    ref_val_loss = ref_loss_sum / float(ref_tokens)
    ref_ppl = math.exp(ref_val_loss)

    assert result.num_tokens == ref_tokens
    assert result.val_loss == pytest.approx(ref_val_loss, rel=1e-6, abs=1e-6)
    assert result.perplexity == pytest.approx(ref_ppl, rel=1e-6, abs=1e-6)


def test_evaluate_validation_loss_skips_all_masked_batch() -> None:
    """A batch whose shifted labels are all -100 must be skipped cleanly."""
    model = _LookupCausalLM(vocab_size=10, dtype=torch.float16)
    all_masked = [
        EncodedSFTExample(
            input_ids=[1, 2, 3],
            attention_mask=[1, 1, 1],
            labels=[-100, -100, -100],
        ),
        EncodedSFTExample(
            input_ids=[4, 5, 6],
            attention_mask=[1, 1, 1],
            labels=[-100, -100, -100],
        ),
    ]
    active_only = [
        EncodedSFTExample(
            input_ids=[2, 3, 4, 5],
            attention_mask=[1, 1, 1, 1],
            labels=[-100, -100, 4, 5],
        ),
    ]

    combined = evaluate_validation_loss(
        model,
        [*all_masked, *active_only],
        pad_token_id=0,
        batch_size=2,
    )
    solo = evaluate_validation_loss(model, active_only, pad_token_id=0, batch_size=2)

    assert combined.num_tokens == solo.num_tokens == 2
    assert combined.val_loss == pytest.approx(solo.val_loss, rel=1e-7, abs=1e-7)
    assert combined.perplexity == pytest.approx(solo.perplexity, rel=1e-7, abs=1e-7)


def test_evaluate_validation_loss_raises_when_all_batches_masked() -> None:
    """ValueError must be raised when no unmasked target tokens exist anywhere."""
    model = _LookupCausalLM(vocab_size=10, dtype=torch.float16)
    examples = [
        EncodedSFTExample(
            input_ids=[1, 2, 3],
            attention_mask=[1, 1, 1],
            labels=[9, -100, -100],  # label at index 0 is shifted out
        ),
    ]
    with pytest.raises(ValueError, match="No unmasked target tokens"):
        evaluate_validation_loss(model, examples, batch_size=2)
