"""Fit one independently initialized adapter and retain fixed-step snapshots."""

import time
from itertools import batched

import torch
from peft import LoraConfig, get_peft_model

from ..model import load
from .losses import grpo, sft
from .mixtures import examples


def initialize(cfg):
    torch.manual_seed(cfg["train_seed"])
    base, processor = load(cfg)
    spec = LoraConfig(
        r=cfg["rank"],
        lora_alpha=cfg["alpha"],
        lora_dropout=0.0,
        bias="none",
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base, spec).train(), processor


def update(model, processor, batch, opt, params, cfg, step):
    log = {
        "step": step,
        "ids": [x.scene.id for x in batch],
        "targets": [x.scene.answer for x in batch],
        "claims": [x.number for x in batch],
    }
    opt.zero_grad(set_to_none=True)
    backward = {"sft": sft, "grpo": grpo}[cfg["objective"]]
    if backward(model, processor, batch, cfg, log):
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
        opt.step()
        log["grad_norm"] = norm.item()
    return log


def fit(cfg, path):
    model, processor = initialize(cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    rows = examples(cfg)[: cfg["batch_size"] * cfg["steps"]]
    assert len(rows) == cfg["batch_size"] * cfg["steps"]
    logs = []
    start = time.monotonic()
    for step, batch in enumerate(batched(rows, cfg["batch_size"]), 1):
        log = update(model, processor, batch, opt, params, cfg, step)
        log["elapsed_s"] = time.monotonic() - start
        logs.append(log)
        if step in cfg["checkpoints"]:
            model.save_pretrained(path / str(step), save_embedding_layers=False)
            print(path.name, step, round(log["elapsed_s"], 1), flush=True)
    stats = {
        "config": cfg,
        "adapter": path.name,
        "gpu": torch.cuda.get_device_name(),
        "trainable_params": sum(p.numel() for p in params),
        "updates": sum("grad_norm" in log for log in logs),
        "training_s": logs[-1]["elapsed_s"],
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    return logs, stats
