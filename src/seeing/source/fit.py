"""Single-pass supervised training with explicit image and caption labels."""

import time
from collections import defaultdict
from itertools import batched

import torch

from ..interventions.fit import initialize
from ..interventions.losses import builtin_loss, prompts
from ..training import completion_logps
from .requests import requests


def groups(batch):
    indices = defaultdict(list)
    for i, row in enumerate(batch):
        width = 0 if row.number is None else len(str(row.number))
        indices[row.task, row.template, width].append(i)
    return indices


def targets(tokenizer, batch):
    labels = [
        tokenizer.encode(str(row.target), add_special_tokens=False) + [tokenizer.eos_token_id]
        for row in batch
    ]
    return torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x) for x in labels], batch_first=True, padding_value=tokenizer.pad_token_id
    ).cuda()


def backward(model, processor, batch, checked):
    tokens = targets(processor.tokenizer, batch)
    mask = tokens.ne(processor.tokenizer.pad_token_id)
    total = 0.0
    for key, idx in groups(batch).items():
        inputs = prompts(processor, [batch[i] for i in idx])
        if not inputs.attention_mask.all():
            raise ValueError("Mixed prompt lengths")
        scores = completion_logps(model, inputs, tokens[idx], mask[idx])[mask[idx]]
        if key not in checked:
            reference = builtin_loss(model, inputs, tokens[idx], mask[idx])
            diff = (reference + scores.mean()).abs().item()
            if not 0 <= diff < 1e-4:
                raise ValueError(f"Mismatch with shifted-label loss: {diff}")
            checked[key] = diff
        loss = -scores.sum() / mask.sum()
        loss.backward()
        total += loss.item()
    return total


def fit(cfg, path):
    model, processor = initialize(cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    rows = requests(cfg)[: cfg["steps"] * cfg["batch_size"]]
    assert len(rows) == cfg["steps"] * cfg["batch_size"]
    logs, checked = [], {}
    start = time.monotonic()
    for step, batch in enumerate(batched(rows, cfg["batch_size"]), 1):
        opt.zero_grad(set_to_none=True)
        loss = backward(model, processor, batch, checked)
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
        opt.step()
        log = {
            "step": step,
            "ids": [x.scene.id for x in batch],
            "counts": [x.scene.answer for x in batch],
            "claims": [x.number for x in batch],
            "tasks": [x.task for x in batch],
            "templates": [x.template for x in batch],
            "targets": [x.target for x in batch],
            "loss": loss,
            "grad_norm": norm.item(),
            "elapsed_s": time.monotonic() - start,
        }
        logs.append(log)
    model.save_pretrained(path / str(cfg["steps"]), save_embedding_layers=False)
    return logs, {
        "config": cfg,
        "adapter": path.name,
        "gpu": torch.cuda.get_device_name(),
        "trainable_params": sum(p.numel() for p in params),
        "updates": len(logs),
        "training_s": logs[-1]["elapsed_s"],
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "loss_differences": {str(k): v for k, v in checked.items()},
    }
