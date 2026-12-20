"""Rebuild exchanged prompts and targets, verify saved steps and export adapter IDs."""

import argparse
import json
import math
import re
import subprocess
from collections import Counter
from itertools import batched
from pathlib import Path

from audit_interventions import read

from seeing.interventions.recipes import config
from seeing.source.recipes import recipe
from seeing.source.requests import requests

ROOT = Path("results/milestone-11")
TRAIN_FILES = [
    "source_app.py",
    "configs/source.toml",
    *(f"src/seeing/source/{m}.py" for m in ("requests", "recipes", "fit")),
    "src/seeing/interventions/fit.py",
    "src/seeing/interventions/losses.py",
    "src/seeing/interventions/mixtures.py",
    "src/seeing/interventions/claims.py",
]


def identity(row):
    return row.scene.id, row.scene.answer, row.number


def check_exchange(control, treatment):
    assert list(map(identity, control)) == list(map(identity, treatment))
    assert Counter(x.question for x in control) == Counter(x.question for x in treatment)
    assert Counter((x.task, x.template, x.target) for x in control) == Counter(
        (x.task, x.template, x.target) for x in treatment
    )
    assert sum(a.question != b.question for a, b in zip(control, treatment, strict=True)) == 216
    for rows, expected in ((control, 0), (treatment, 108)):
        assert sum(x.task == "text" for x in rows) == 108
        assert sum(x.target != x.scene.answer for x in rows) == expected
        assert Counter(x.target for x in rows) == {n: 200 for n in range(1, 11)}


def verify_steps(folder, rows, stats):
    cfg = stats["config"]
    width, steps = cfg["batch_size"], cfg["steps"]
    batches = batched(rows[: steps * width], width)
    logs = list(map(json.loads, (folder / "steps.jsonl").read_text().splitlines()))
    assert len(logs) == steps == stats["updates"]
    elapsed = 0
    checked = set()
    for step, (batch, log) in enumerate(zip(batches, logs, strict=True), 1):
        assert len(batch) == width and log["step"] == step
        assert list(zip(log["ids"], log["counts"], log["claims"], strict=True)) == list(
            map(identity, batch)
        )
        assert log["tasks"] == [x.task for x in batch]
        assert log["templates"] == [x.template for x in batch]
        labels = [
            c if q == "text" else n
            for c, q, n in zip(log["claims"], log["tasks"], log["counts"], strict=True)
        ]
        assert labels == log["targets"] == [x.target for x in batch]
        for x in batch:
            w = 0 if x.number is None else len(str(x.number))
            checked.add(str((x.task, x.template, w)))
        assert 0 <= log["loss"] < math.inf and 0 < log["grad_norm"] < math.inf
        assert elapsed < log["elapsed_s"] < math.inf
        elapsed = log["elapsed_s"]
    assert elapsed == stats["training_s"]
    assert checked == stats["loss_differences"].keys()
    assert all(0 <= v < 1e-4 for v in stats["loss_differences"].values())


def audit(folder, smoke):
    runs = {}
    study = config("source")
    for seed in [41] if smoke else study["seeds"]:
        arms = []
        for method in study["arms"]:
            key = f"{method}{seed}"
            stats = read(folder / key / "summary.json")
            commit = stats["config"]["commit"]
            assert re.fullmatch("[0-9a-f]{40}", commit)
            subprocess.run(["git", "diff", "--exit-code", commit, "--", *TRAIN_FILES], check=True)
            cfg = recipe(method, seed, smoke)
            assert stats["config"] == {**cfg, "commit": commit}
            assert stats["trainable_params"] == 1_843_200
            assert stats["adapter"].startswith(f"source-{key}-{commit[:8]}-")
            rows = requests(cfg)
            verify_steps(folder / key, rows, stats)
            arms.append(rows)
            runs[key] = stats["adapter"]
            print(key, cfg["steps"], "updates,", round(stats["training_s"], 1), "seconds")
        check_exchange(*arms)
    assert len(runs) == len(set(runs.values()))
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs = audit(args.folder, args.smoke)
    if args.out:
        args.out.write_text(json.dumps(runs, indent=2) + "\n")
