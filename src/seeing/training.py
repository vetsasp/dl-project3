"""Small, single-GPU LoRA runs. Each update consumes fresh train scenes."""

import random
import time
from statistics import mean

import torch
from peft import LoraConfig, get_peft_model

from .data import QUESTION, scenes
from .evaluation import parse
from .model import encode, generate, load


def completion_logps(model, inputs, tokens, mask):
    """Teacher force only the suffix, including the stop token. Never score prompt padding."""
    full = dict(inputs)
    full["input_ids"] = torch.cat([inputs.input_ids, tokens], dim=1)
    full["attention_mask"] = torch.cat([inputs.attention_mask, mask.long()], dim=1)
    output = model(**full, use_cache=False, logits_to_keep=tokens.size(1) + 1)
    logits = output.logits[:, :-1].float()
    return logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def supervised_loss(model, processor, batch):
    inputs = encode(processor, [s.render() for s in batch], [QUESTION] * len(batch))
    tokenizer = processor.tokenizer
    labels = [
        tokenizer.encode(str(s.answer), add_special_tokens=False) + [tokenizer.eos_token_id]
        for s in batch
    ]
    tokens = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(ids) for ids in labels],
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    ).cuda()
    mask = tokens.ne(tokenizer.pad_token_id)
    return -completion_logps(model, inputs, tokens, mask)[mask].mean()


def grpo_loss(model, processor, batch, config, log):
    """Single on-policy GRPO update, beta=0. No replay or stale policy."""
    size = config["group_size"]
    images = [s.render() for s in batch]
    inputs = encode(
        processor, [im for im in images for _ in range(size)], [QUESTION] * len(batch) * size
    )
    tokens, raw = generate(model, processor, inputs, config["max_new_tokens"], sample=True)
    # Include the first EOS and exclude everything after it, even if PAD is itself an EOS.
    stops = torch.isin(tokens, tokens.new_tensor(model.generation_config.eos_token_id))
    mask = stops.cumsum(1) - stops.long() == 0
    rewards = torch.tensor(
        [float(parse(text) == batch[i // size].answer) for i, text in enumerate(raw)],
        device=tokens.device,
    ).reshape(-1, size)
    std = rewards.std(dim=1, keepdim=True)
    advantages = (rewards - rewards.mean(dim=1, keepdim=True)) / (std + 1e-4)
    log.update(
        raw=raw,
        rewards=rewards.tolist(),
        reward=rewards.mean().item(),
        mixed_groups=int((std > 0).sum().item()),
    )
    if not log["mixed_groups"]:
        return None
    logps = completion_logps(model, inputs, tokens, mask)
    # At the first update the old policy equals the current one. The ratio is
    # numerically 1, but its gradient is the policy score; clipping is inactive.
    ratio = (logps - logps.detach()).exp()
    objective = ratio * advantages.reshape(-1, 1)
    return -((objective * mask).sum(1) / mask.sum(1)).mean()


def train_adapter(config, path):
    torch.manual_seed(config["train_seed"])
    base, processor = load(config)
    model = get_peft_model(
        base,
        LoraConfig(
            r=config["rank"],
            lora_alpha=config["alpha"],
            lora_dropout=0.0,
            bias="none",
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
            task_type="CAUSAL_LM",
        ),
    )
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=config["lr"], weight_decay=0.0)
    pool = list(scenes("train", config["seed"]))
    random.Random(config["train_seed"]).shuffle(pool)
    bs = config["batch_size"]
    if config["steps"] * bs > len(pool):
        raise ValueError("Training schedule exceeds one epoch")
    logs = []
    start = time.monotonic()
    for i in range(config["steps"]):
        batch = pool[i * bs : (i + 1) * bs]
        log = {"step": i + 1, "ids": [s.id for s in batch], "targets": [s.answer for s in batch]}
        opt.zero_grad(set_to_none=True)
        if config["method"] == "sft":
            loss = supervised_loss(model, processor, batch)
        else:
            loss = grpo_loss(model, processor, batch, config, log)
        if loss is not None:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                trainable, config["max_grad_norm"], error_if_nonfinite=True
            )
            opt.step()
            log.update(loss=loss.item(), grad_norm=norm.item())
        log["elapsed_s"] = time.monotonic() - start
        logs.append(log)
        if i == 0 or (i + 1) % 10 == 0:
            print(
                {k: v for k, v in log.items() if k not in ("raw", "ids", "targets", "rewards")},
                flush=True,
            )

    path.mkdir(parents=True)
    model.save_pretrained(path, save_embedding_layers=False)
    stats = {
        "config": config,
        "adapter": path.name,
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "trainable_params": sum(p.numel() for p in trainable),
        "updates": sum("grad_norm" in row for row in logs),
        "training_s": logs[-1]["elapsed_s"],
    }
    if config["method"] == "sft":
        stats.update(
            first_10_loss=mean(r["loss"] for r in logs[:10]),
            last_10_loss=mean(r["loss"] for r in logs[-10:]),
        )
    else:
        stats.update(
            mixed_groups=sum(r["mixed_groups"] for r in logs),
            mean_reward=mean(r["reward"] for r in logs),
        )
    return logs, stats
