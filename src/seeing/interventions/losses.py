"""Compute a single update's gradients from a batch of mixed caption prompts."""

from collections import defaultdict

import torch

from ..evaluation import reward
from ..model import encode
from ..training import completion_logps, shared_rollouts


def prompts(processor, batch):
    return encode(processor, [x.scene.render() for x in batch], [x.question for x in batch])


def answer_tokens(tokenizer, batch):
    labels = [
        tokenizer.encode(str(x.scene.answer), add_special_tokens=False) + [tokenizer.eos_token_id]
        for x in batch
    ]
    return torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(ids) for ids in labels],
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    ).cuda()


def sft(model, processor, batch, cfg, log):
    tokens = answer_tokens(processor.tokenizer, batch)
    mask = tokens.ne(processor.tokenizer.pad_token_id)
    log["loss"] = 0.0
    for idx in buckets(batch):
        inputs = prompts(processor, [batch[i] for i in idx])
        assert inputs.attention_mask.all()
        scores = completion_logps(model, inputs, tokens[idx], mask[idx])
        valid = scores[mask[idx]]
        if log["step"] == 1:
            ref = builtin_loss(model, inputs, tokens[idx], mask[idx])
            check_error(log, (ref + valid.mean()).abs().item(), limit=1e-4)
        loss = -valid.sum() / mask.sum()
        loss.backward()
        log["loss"] += loss.item()
    return True


@torch.no_grad()
def builtin_loss(model, inputs, tokens, mask):
    """Compare suffix-only scoring with the model's standard shifted-label loss."""
    full = dict(inputs)
    full["input_ids"] = torch.cat([inputs.input_ids, tokens], 1)
    full["attention_mask"] = torch.cat([inputs.attention_mask, mask.long()], 1)
    labels = torch.full_like(full["input_ids"], -100)
    labels[:, -tokens.shape[1] :] = tokens.masked_fill(~mask, -100)
    return model(**full, labels=labels, use_cache=False).loss


def buckets(batch):
    """Group the pinned tokenizer's clean, one-digit and two-digit caption lengths."""
    indices = defaultdict(list)
    for i, item in enumerate(batch):
        width = 0 if item.number is None else len(str(item.number))
        indices[width].append(i)
    return indices.values()


def check_error(log, error, limit=0.5):
    if not 0 <= error <= limit:
        raise ValueError(f"First-batch log probability mismatch: {error}")
    log["max_logp_difference"] = max(log.get("max_logp_difference", 0), error)


def sample(model, processor, batch, cfg, log):
    inputs = prompts(processor, batch)
    size = cfg["group_size"]
    tokens, scores = shared_rollouts(model, processor, inputs, size, cfg["max_new_tokens"])
    stops = torch.isin(tokens, tokens.new_tensor(model.generation_config.eos_token_id))
    mask = stops.cumsum(1) - stops.long() == 0
    if log["step"] == 1:
        with torch.no_grad():
            reference = completion_logps(model, inputs, tokens[::size], mask[::size])
            diff = (reference - scores[::size]).abs()[mask[::size]]
            check_error(log, diff.max().item())
    raw = processor.batch_decode(tokens, skip_special_tokens=True)
    return raw, scores, mask


def policy_gradient(scores, mask, rewards, batch_size):
    """At the current policy the ratio gradient equals the log-probability gradient."""
    std = rewards.std(1, keepdim=True)
    advantages = (rewards - rewards.mean(1, keepdim=True)) / (std + 1e-4)
    sequence = (scores * mask).sum(1) / mask.sum(1)
    # Normalize by the global batch; summing per-bucket means would overweight rare tens.
    loss = -(sequence.view_as(advantages) * advantages).mean(1).sum() / batch_size
    mixed = int((std > 0).sum().item())
    if mixed:
        loss.backward()
    return mixed


def grpo(model, processor, batch, cfg, log):
    size = cfg["group_size"]
    log.update(raw=[None] * len(batch), rewards=[None] * len(batch), mixed_groups=0)
    for idx in buckets(batch):
        raw, scores, mask = sample(model, processor, [batch[i] for i in idx], cfg, log)
        for j, i in enumerate(idx):
            replies = raw[j * size : (j + 1) * size]
            log["raw"][i] = replies
            log["rewards"][i] = [reward(text, batch[i].scene.answer) for text in replies]
        rewards = scores.new_tensor([log["rewards"][i] for i in idx])
        log["mixed_groups"] += policy_gradient(scores, mask, rewards, len(batch))
    return log["mixed_groups"] > 0
