"""Check the actual cached GRPO update against an uncached policy gradient."""

from statistics import mean, stdev
from unittest.mock import patch

import torch
from torch.nn.functional import cosine_similarity

from .. import training
from ..data import QUESTION
from ..evaluation import parse
from ..model import encode


def gradient(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    parts = [p.grad.flatten().float() for p in model.parameters() if p.requires_grad]
    return torch.cat(parts)


def advantages(raw, batch, size):
    """Recompute binary rewards and sample-standardized advantages in Python."""
    values = []
    for i, scene in enumerate(batch):
        answers = raw[i * size : (i + 1) * size]
        hits = [int(parse(text) == scene.answer) for text in answers]
        values.extend((hit - mean(hits)) / (stdev(hits) + 1e-4) for hit in hits)
    return values


def reference_loss(model, processor, batch, tokens, weights):
    """No prompt sharing, importance ratios or reusable training loss functions."""
    size = len(tokens) // len(batch)
    images = [scene.render() for scene in batch for _ in range(size)]
    inputs = encode(processor, images, [QUESTION] * len(images))
    stops = model.generation_config.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops)
    lengths = [
        next((i + 1 for i, token in enumerate(row) if token in stops), len(row))
        for row in tokens.tolist()
    ]
    # Unpadded prompts; causal masking keeps post-EOS tokens out of scored prefixes.
    inputs["input_ids"] = torch.cat([inputs.input_ids, tokens], dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs.input_ids)
    output = model(**inputs, use_cache=False, logits_to_keep=tokens.size(1) + 1)
    logits = output.logits[:, :-1].float()
    losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tokens, reduction="none")
    per_answer = [row[:n].mean() * w for row, n, w in zip(losses, lengths, weights, strict=True)]
    return torch.stack(per_answer).mean()


def compare(cached, plain):
    return {
        "cosine": cosine_similarity(cached, plain, dim=0).item(),
        "relative_error": ((cached - plain).norm() / plain.norm()).item(),
        "reference_norm": plain.norm().item(),
    }


def group_reference(model, processor, batch, tokens, weights):
    """Accumulate equal-size groups separately to bound FP32 activation memory."""
    size = len(tokens) // len(batch)
    total = 0
    for i, scene in enumerate(batch):
        part = slice(i * size, (i + 1) * size)
        loss = reference_loss(model, processor, [scene], tokens[part], weights[part])
        total = total + gradient(model, loss)
    return total / len(batch)


def replay(model, processor, batch, config, tokens):
    """Recompute the same branches without resampling at a different precision."""
    draws = iter(tokens.split(1, dim=1))
    with patch.object(torch, "multinomial", side_effect=lambda *_: next(draws)):
        log = {"step": 1}
        loss = training.grpo_loss(model, processor, batch, config, log)
    return gradient(model, loss), log


def check_gradient(model, processor, batch, config):
    """Capture one draw so both gradients see exactly the same stochastic branches."""
    captured = []
    sample = training.shared_rollouts

    def record(*args):
        tokens, logps = sample(*args)
        captured.append(tokens)
        return tokens, logps

    torch.manual_seed(config["train_seed"])
    log = {"step": 1, "ids": [scene.id for scene in batch]}
    model.train()
    with patch.object(training, "shared_rollouts", record):
        loss = training.grpo_loss(model, processor, batch, config, log)
    if loss is None:
        raise ValueError("No gradient signal in this batch")
    cached = gradient(model, loss)
    weights = advantages(log["raw"], batch, config["group_size"])
    plain = gradient(model, reference_loss(model, processor, batch, captured[0], weights))
    log.update(bf16=compare(cached, plain), parameters=plain.numel())
    print("BF16:", log["bf16"], flush=True)
    # Cast after all predictions. Compare both paths to an identical FP32 reference.
    model.float()
    exact, replay_log = replay(model, processor, batch, config, captured[0])
    assert replay_log["raw"] == log["raw"]
    reference = group_reference(model, processor, batch, captured[0], weights)
    log.update(
        fp32=compare(exact, reference),
        fp32_logp_error=replay_log["cache_check_max_abs_logp"],
        cached_vs_fp32=compare(cached, reference),
        plain_vs_fp32=compare(plain, reference),
    )
    print("Gradient comparison:", log, flush=True)
    return log
