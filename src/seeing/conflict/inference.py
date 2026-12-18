"""Free greedy predictions and separate teacher-forced answer likelihoods."""

from itertools import batched

import torch

from ..evaluation import parse
from ..model import encode, generate
from ..training import completion_logps
from .prompts import candidates


def inputs_for(processor, batch, images, cache):
    key = tuple((t.scene.id, t.prompt) for t in batch)
    if key not in cache:
        cache[key] = encode(processor, [images[k] for k, _ in key], [q for _, q in key])
    return cache[key]


def answer_scores(model, tokenizer, inputs, numbers):
    """Sum natural log probabilities including end-of-turn, excluding right padding."""
    labels = [
        tokenizer.encode(str(n), add_special_tokens=False) + [tokenizer.eos_token_id]
        for n in numbers
    ]
    width = max(map(len, labels))
    padded = [ids + [tokenizer.pad_token_id] * (width - len(ids)) for ids in labels]
    tokens = inputs.input_ids.new_tensor(padded)
    lengths = tokens.new_tensor(list(map(len, labels)))
    mask = torch.arange(width, device=tokens.device) < lengths[:, None]
    scores = completion_logps(model, inputs, tokens, mask)
    return scores.masked_fill(~mask, 0).sum(1).tolist()


def score_alternatives(model, processor, trials, images, rows, batch_size, cache):
    tasks = [(t, row, n) for t, row in zip(trials, rows, strict=True) for n in candidates(t)]
    # Keep prompt lengths uniform for position handling during teacher forcing.
    for frame in ("normal", "caption"):
        selected = [task for task in tasks if task[0].frame == frame]
        for batch in batched(selected, batch_size):
            prompts, records, numbers = zip(*batch, strict=True)
            inputs = inputs_for(processor, prompts, images, cache)
            if not inputs.attention_mask.all():
                raise ValueError("Expected uniform prompt lengths for candidate scoring")
            scores = answer_scores(model, processor.tokenizer, inputs, numbers)
            for row, n, score in zip(records, numbers, scores, strict=True):
                row.setdefault("logp", {})[str(n)] = score


@torch.inference_mode()
def predict(model, processor, trials, images, config, cache):
    rows = []
    for batch in batched(trials, config["batch_size"]):
        inputs = inputs_for(processor, batch, images, cache)
        _, replies = generate(model, processor, inputs, config["max_new_tokens"])
        for trial, text in zip(batch, replies, strict=True):
            rows.append({**trial.metadata(), "raw": text, "prediction": parse(text)})
    score_alternatives(model, processor, trials, images, rows, config["batch_size"], cache)
    return rows
