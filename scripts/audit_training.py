"""Replay the caption assignments and reward calculations, then export exact run IDs."""

import argparse
import json
import math
from pathlib import Path

from intervention_source import check_revision

from seeing.evaluation import parse
from seeing.interventions.mixtures import examples
from seeing.interventions.recipes import recipes


def check_samples(row, size):
    mixed = 0
    for replies, rewards, target in zip(row["raw"], row["rewards"], row["targets"], strict=True):
        assert len(replies) == size
        assert rewards == [int(parse(answer) == target) for answer in replies]
        mixed += len(set(rewards)) > 1
    assert mixed == row["mixed_groups"]
    return mixed > 0


def check_steps(folder, recipe):
    rows = list(map(json.loads, (folder / "steps.jsonl").read_text().splitlines()))
    assert len(rows) == recipe["steps"]
    tolerance = 1e-4 if recipe["objective"] == "sft" else 0.5
    assert 0 <= rows[0]["max_logp_difference"] <= tolerance
    order = examples(recipe)
    width = recipe["batch_size"]
    for i, row in enumerate(rows):
        batch = order[i * width : (i + 1) * width]
        assert row["step"] == i + 1
        assert row["elapsed_s"] > (rows[i - 1]["elapsed_s"] if i else 0)
        assert row["ids"] == [x.scene.id for x in batch]
        assert row["targets"] == [x.scene.answer for x in batch]
        assert row["claims"] == [x.number for x in batch]
        if recipe["objective"] == "sft":
            assert math.isfinite(row["loss"]) and row["loss"] >= 0
            update = True
        else:
            update = check_samples(row, recipe["group_size"])
        assert update == ("grad_norm" in row)
        if update:
            assert math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0
    return rows


def audit(folder, seed, smoke):
    manifest = {}
    for name, recipe in recipes(seed, smoke).items():
        arm = folder / name
        stats = json.loads((arm / "summary.json").read_text())
        cfg = stats["config"].copy()
        commit = cfg.pop("commit")
        check_revision(commit, training=True)
        assert cfg == recipe, name
        assert stats["adapter"].startswith(f"caption-{name}-{seed}-{commit[:8]}-")
        assert stats["trainable_params"] == 1_843_200
        assert 0 <= stats["bucket_gradient_error"] <= 1e-7
        rows = check_steps(arm, recipe)
        assert stats["updates"] == sum("grad_norm" in row for row in rows)
        assert stats["training_s"] == rows[-1]["elapsed_s"]
        manifest[name] = stats["adapter"]
        print(
            name, stats["updates"], "updates,", sum(r.get("mixed_groups", 0) for r in rows), "mixed"
        )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.folder, args.seed, args.smoke)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
