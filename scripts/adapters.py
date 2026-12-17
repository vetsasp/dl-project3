"""Verify training schedules and rewards, then build an explicit adapter manifest."""

import argparse
import json
import math
import tomllib
from pathlib import Path

from audit import read

from seeing.data import training_pool
from seeing.evaluation import parse, reward


def verify(folder):
    stats = json.loads((folder / "summary.json").read_text())
    config = stats["config"]
    pool = training_pool(config)
    logs = read(folder / "steps.jsonl")
    assert len(logs) == config["steps"]
    assert sum("grad_norm" in row for row in logs) == stats["updates"]
    assert [key for row in logs for key in row["ids"]] == [s.id for s in pool]
    assert [n for row in logs for n in row["targets"]] == [s.answer for s in pool]
    groups = exact_mixed = correct = answers = 0
    for i, row in enumerate(logs, 1):
        assert i == row["step"]
        assert len(row["ids"]) == min(
            config["batch_size"], len(pool) - (i - 1) * config["batch_size"]
        )
        if "grad_norm" in row:
            assert math.isfinite(row["grad_norm"]) and math.isfinite(row["loss"])
        if "group_size" in config:
            size = config["group_size"]
            assert len(row["raw"]) == size * len(row["ids"])
            for j, (target, group) in enumerate(zip(row["targets"], row["rewards"], strict=True)):
                raw = row["raw"][j * size : (j + 1) * size]
                assert group == [reward(text, target, config.get("near_credit", 0)) for text in raw]
                groups += int(len(set(group)) > 1)
                hits = sum(parse(text) == target for text in raw)
                exact_mixed += int(0 < hits < size)
                answers += size
                correct += hits
    if "group_size" in config:
        assert groups == stats["mixed_groups"]
        print(
            config["method"],
            f"exact {correct}/{answers}",
            f"mixed {groups}",
            f"mixed under exact {exact_mixed}",
        )
    return config["method"], stats["adapter"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "folders", nargs="+", type=Path, help="SFT, GRPO and eight control run directories"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/adapters.json"))
    args = parser.parse_args()
    expected = ["sft", "grpo", *tomllib.loads(Path("configs/controls.toml").read_text())]
    verified = dict(verify(path) for path in args.folders)
    if set(verified) != set(expected) or len(args.folders) != len(expected):
        raise ValueError("Expected one run per recipe")
    manifest = {name: verified[name] for name in expected}
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.out, manifest)


if __name__ == "__main__":
    main()
