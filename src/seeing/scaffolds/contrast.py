"""Greedy visual contrastive decoding with one shared prefix per pair of views."""

import math

import torch
from transformers import RepetitionPenaltyLogitsProcessor

from .distort import paired_inputs


def combine(clean, degraded, alpha, beta):
    """Leng et al.: remove unlikely tokens according to the unmodified clean logits."""
    if not 0 <= beta <= 1 or alpha < 0:
        raise ValueError("Invalid contrast strength or cutoff")
    mixed = clean + alpha * (clean - degraded)
    if not beta:
        return mixed
    cutoff = clean.amax(dim=-1, keepdim=True) + math.log(beta)
    return mixed.masked_fill(clean < cutoff, -math.inf)


class PairedGreedy:
    """One generation batch; force the noisy branch to follow the same chosen tokens."""

    def __init__(self, alpha, beta, repetition, digits):
        self.alpha = alpha
        self.beta = beta
        self.penalty = RepetitionPenaltyLogitsProcessor(repetition)
        self.digits = digits
        self.first_gaps = None

    def __call__(self, input_ids, scores):
        clean, degraded = scores.chunk(2)
        if self.first_gaps is None:
            # Log all digit gaps before the cutoff. No target or candidate list enters decoding.
            self.first_gaps = clean.amax(1, keepdim=True) - clean[:, self.digits]
        mixed = combine(clean, degraded, self.alpha, self.beta)
        adjusted = self.penalty(input_ids[: len(clean)], mixed)
        return torch.cat((adjusted, adjusted))


def digit_ids(tokenizer):
    tokens = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError("Digit diagnostics require the pinned tokenizer")
    if tokenizer.encode("10", add_special_tokens=False) != tokens[1] + tokens[0]:
        raise ValueError("Expected two digit tokens for ten")
    return [ids[0] for ids in tokens]


@torch.inference_mode()
def contrastive(model, processor, inputs, seeds, power, alpha, beta, max_tokens):
    paired = paired_inputs(inputs, seeds, power)
    repetition = model.generation_config.repetition_penalty
    rule = PairedGreedy(alpha, beta, repetition, digit_ids(processor.tokenizer))
    output = model.generate(
        **paired,
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=1.0,
        repetition_penalty=1.0,  # Reapply the checkpoint penalty exactly once after combining.
        logits_processor=[rule],
    )
    clean, degraded = output[:, inputs["input_ids"].size(1) :].chunk(2)
    if not torch.equal(clean, degraded):
        raise RuntimeError("Contrastive generation prefixes diverged")
    raw = processor.batch_decode(clean, skip_special_tokens=True)
    return raw, rule.first_gaps.tolist()
