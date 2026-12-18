"""Reconstruct every treatment and check archived free and forced answers on CPU."""

import argparse
import json
import math
import subprocess
import tomllib
from pathlib import Path

from adapters import recipes

from seeing.conflict.pairs import pairs
from seeing.conflict.prompts import candidates, trials
from seeing.evaluation import parse


def check_config(cfg, manifest):
    spec = tomllib.loads(Path("configs/conflict.toml").read_text())
    models = json.loads(manifest.read_text())
    names = spec.pop("models")
    expected = {m: recipes()[m] for m in names if m != "base"}
    assert cfg["models"] == {m: models[m] if m != "base" else None for m in names}
    assert cfg["expected"] == expected
    assert all(cfg[k] == v for k, v in spec.items())
    assert all(cfg[k] == expected["grpo"][k] for k in ("model", "revision", "max_new_tokens"))
    assert cfg["split"] in {"smoke", "dev"}


def check_revision(cfg):
    """Compare the inputs to inference, independently of later analysis code."""
    paths = [
        "conflict_app.py",
        "configs/conflict.toml",
        *(f"src/seeing/conflict/{name}.py" for name in ("pairs", "prompts", "inference", "study")),
    ]
    if cfg["split"] == "smoke":
        paths.append("src/seeing/conflict/gradients.py")
    revision = cfg["commit"]
    assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
    subprocess.run(["git", "diff", "--exit-code", revision, "--", *paths], check=True)


def check_gradient(log, cfg):
    group = cfg["expected"]["grpo"]["group_size"]
    samples = [p.after for p in pairs(cfg) if p.after.answer >= 7]
    assert log["ids"] == [s.id for s in samples]
    assert len(log["raw"]) == len(samples) * group
    rewards = [
        [int(parse(x) == scene.answer) for x in log["raw"][i * group : (i + 1) * group]]
        for i, scene in enumerate(samples)
    ]
    assert rewards == log["rewards"]
    assert sum(len(set(row)) == 2 for row in rewards) == log["mixed_groups"] > 0
    assert log["parameters"] == 1_843_200
    for name in ("bf16", "fp32", "plain_vs_fp32", "cached_vs_fp32"):
        check = log[name]
        assert check["reference_norm"] > 0 and math.isfinite(check["relative_error"])
        assert -1.00001 <= check["cosine"] <= 1.00001
    assert log["fp32"]["cosine"] > 0.999 and log["fp32"]["relative_error"] < 0.01
    bf16 = log["bf16"]
    status = "pass" if bf16["cosine"] >= 0.99 and bf16["relative_error"] <= 0.1 else "FAIL"
    print(f"BF16 gradient tolerance: {status}; FP32 replay: pass", bf16)


def read_records(path, tasks):
    records = {}
    with path.open() as stream:
        for line, trial in zip(stream, tasks, strict=True):
            row = json.loads(line)
            assert all(row[k] == v for k, v in trial.metadata().items())
            assert row["prediction"] == parse(row["raw"])
            scores = row.get("logp", {})
            assert set(scores) == {str(n) for n in candidates(trial)}
            assert all(math.isfinite(x) and x <= 0 for x in scores.values())
            assert sum(math.exp(x) for x in scores.values()) <= 1.001
            key = row["id"], row["frame"], row["number"]
            assert key not in records
            records[key] = row
    return records


def load(folder, manifest=Path("results/milestone-4/adapters.json")):
    stats = json.loads((folder / "summary.json").read_text())
    cfg = stats["config"]
    check_config(cfg, manifest)
    if folder.name in {"smoke", "dev"}:
        assert cfg["split"] == folder.name
    if folder.parent.name == "milestone-8":
        check_revision(cfg)
    if cfg["split"] == "smoke":
        check_gradient(stats["gradient"], cfg)
    families = list(pairs(cfg))
    tasks = [t for pair in families for s in (pair.before, pair.after) for t in trials(s)]
    assert {f.stem for f in folder.glob("*.jsonl")} == set(cfg["models"]) == set(stats["seconds"])
    data = {m: read_records(folder / f"{m}.jsonl", tasks) for m in cfg["models"]}
    return families, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--manifest", type=Path, default=Path("results/milestone-4/adapters.json"))
    args = parser.parse_args()
    for folder in args.folders:
        families, panels = load(folder, args.manifest)
        print(folder, len(families), "pairs,", sum(map(len, panels.values())), "decisions")
