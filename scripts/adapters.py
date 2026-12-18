"""Verify training schedules and rewards, then build an explicit adapter manifest."""

import argparse
import json
import math
import tomllib
from pathlib import Path
from statistics import mean

from audit import read

from seeing.data import training_pool
from seeing.evaluation import parse, reward


def recipes():
    """Check the recorded run settings against the published TOMLs, not just the log."""
    pilot = tomllib.loads(Path("configs/pilot.toml").read_text())
    common = {k: pilot[k] for k in ("model", "revision", "seed", "max_new_tokens")}
    train = tomllib.loads(Path("configs/train.toml").read_text())
    controls = tomllib.loads(Path("configs/controls.toml").read_text())
    overrides = {"sft": {}, "grpo": {}, "grpo_smoke": {}, **controls}
    return {
        name: {
            **common,
            **train["lora"],
            **train[opts.get("recipe", name)],
            **opts,
            "method": name,
        }
        for name, opts in overrides.items()
    }


def verify(folder):
    stats = json.loads((folder / "summary.json").read_text())
    config = stats["config"]
    method = config["method"]
    assert {k: v for k, v in config.items() if k != "commit"} == recipes()[method], folder
    assert stats["adapter"].startswith(f"{method}-{config['commit'][:8]}-")
    pool = training_pool(config)
    if method == "grpo_smoke":
        pool = pool[: config["steps"] * config["batch_size"]]
    logs = read(folder / "steps.jsonl")
    assert len(logs) == config["steps"]
    assert sum("grad_norm" in row for row in logs) == stats["updates"]
    assert logs[-1]["elapsed_s"] == stats["training_s"]
    assert [key for row in logs for key in row["ids"]] == [s.id for s in pool]
    assert [n for row in logs for n in row["targets"]] == [s.answer for s in pool]
    groups = exact_mixed = correct = answers = 0
    for i, row in enumerate(logs, 1):
        assert i == row["step"]
        assert row["elapsed_s"] > (logs[i - 2]["elapsed_s"] if i > 1 else 0)
        assert len(row["ids"]) == min(
            config["batch_size"], len(pool) - (i - 1) * config["batch_size"]
        )
        assert ("grad_norm" in row) == ("loss" in row)
        if "grad_norm" in row:
            assert math.isfinite(row["grad_norm"]) and math.isfinite(row["loss"])
        if "group_size" in config:
            size = config["group_size"]
            assert len(row["raw"]) == size * len(row["ids"])
            mixed = 0
            for j, (target, group) in enumerate(zip(row["targets"], row["rewards"], strict=True)):
                raw = row["raw"][j * size : (j + 1) * size]
                assert group == [reward(text, target, config.get("near_credit", 0)) for text in raw]
                mixed += int(len(set(group)) > 1)
                hits = sum(parse(text) == target for text in raw)
                exact_mixed += int(0 < hits < size)
                answers += size
                correct += hits
            assert mixed == row["mixed_groups"] and bool(mixed) == ("grad_norm" in row)
            assert row["reward"] == mean(r for group in row["rewards"] for r in group)
            groups += mixed
    if "group_size" in config:
        assert groups == stats["mixed_groups"]
        assert mean(row["reward"] for row in logs) == stats["mean_reward"]
        if config.get("shared_prompt"):
            assert 0 <= logs[0]["cache_check_max_abs_logp"] <= 0.5
        print(
            config["method"],
            f"exact {correct}/{answers}",
            f"mixed {groups}",
            f"mixed under exact {exact_mixed}",
        )
    else:
        assert stats["updates"] == len(logs)
        assert stats["first_10_loss"] == mean(row["loss"] for row in logs[:10])
        assert stats["last_10_loss"] == mean(row["loss"] for row in logs[-10:])
    return config["method"], stats["adapter"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "folders", nargs="+", type=Path, help="SFT, GRPO and all control run directories"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/adapters.json"))
    parser.add_argument("--smoke", type=Path, help="Also audit the separate feasibility run")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization; checks require assertions")
    if args.smoke:
        assert verify(args.smoke)[0] == "grpo_smoke"
    expected = [name for name in recipes() if name != "grpo_smoke"]
    verified = dict(verify(path) for path in args.folders)
    if set(verified) != set(expected) or len(args.folders) != len(expected):
        raise ValueError("Expected one run per recipe")
    manifest = {name: verified[name] for name in expected}
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.out, manifest)


if __name__ == "__main__":
    main()
