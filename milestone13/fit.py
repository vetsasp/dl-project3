"""Fit one wording arm: Select's supervised loss, or GRPO rewarded on the requested source."""

import time
from itertools import batched

import torch

from seeing.evaluation import reward
from seeing.interventions.fit import initialize
from seeing.interventions.losses import policy_gradient, sample
from seeing.source.fit import backward, groups

from .requests import requests


def grpo_backward(model, processor, batch, cfg, log):
    """Unpadded prompt groups as in supervised training; reward = the requested source."""
    size = cfg["group_size"]
    log.update(rewards=[None] * len(batch), mixed_groups=0)
    for idx in groups(batch).values():
        raw, scores, mask = sample(model, processor, [batch[i] for i in idx], cfg, log)
        for j, i in enumerate(idx):
            log["rewards"][i] = [reward(t, batch[i].target) for t in raw[j * size : (j + 1) * size]]
        rewards = scores.new_tensor([log["rewards"][i] for i in idx])
        log["mixed_groups"] += policy_gradient(scores, mask, rewards, len(batch))
    return log["mixed_groups"] > 0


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
        log = {
            "step": step,
            "ids": [x.scene.id for x in batch],
            "targets": [x.target for x in batch],
        }
        log["tasks"] = [x.task for x in batch]
        log["templates"] = [x.template for x in batch]
        if cfg["objective"] == "sft":
            log["loss"] = backward(model, processor, batch, checked)
            update = True
        else:
            update = grpo_backward(model, processor, batch, cfg, log)
        if update:
            norm = torch.nn.utils.clip_grad_norm_(
                params, cfg["max_grad_norm"], error_if_nonfinite=True
            )
            opt.step()
            log["grad_norm"] = norm.item()
        log["elapsed_s"] = time.monotonic() - start
        logs.append(log)
        if step % 25 == 0:
            print(path.name, step, round(log["elapsed_s"], 1), flush=True)
    model.save_pretrained(path / str(cfg["steps"]), save_embedding_layers=False)
    return logs, {
        "config": cfg,
        "adapter": path.name,
        "gpu": torch.cuda.get_device_name(),
        "trainable_params": sum(p.numel() for p in params),
        "updates": sum("grad_norm" in log for log in logs),
        "training_s": logs[-1]["elapsed_s"],
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "loss_differences": {str(k): v for k, v in checked.items()},
    }
