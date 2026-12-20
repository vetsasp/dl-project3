"""Reconstruct paired trials and provenance from a source-selection archive."""

import argparse
import math
import re
import subprocess
from pathlib import Path

from audit_interventions import index, read
from audit_source_training import ROOT

from seeing.source.panel import panel
from seeing.source.schedule import settings
from seeing.source.scores import routing

DEV_INPUTS = [
    "source_eval_app.py",
    "configs/confirmation.toml",
    "configs/source.toml",
    *(f"src/seeing/source/{m}.py" for m in ("panel", "schedule", "evaluate", "recipes")),
    "src/seeing/interventions/panel.py",
    "src/seeing/interventions/evaluate.py",
    "src/seeing/scaffolds/prompts.py",
]


def provenance(summary, manifest, split, seed, freeze=None):
    cfg = summary["config"]
    commit = cfg["commit"]
    assert re.fullmatch("[0-9a-f]{40}", commit)
    assert cfg == settings(split, seed, commit, read(manifest))
    if freeze:
        assert commit == freeze
    else:
        assert split in ("smoke", "dev") and seed == 41
    subprocess.run(["git", "diff", "--exit-code", commit, "--", *DEV_INPUTS], check=True)
    assert set(summary["seconds"]) == set(cfg["policies"])
    assert all(0 < value < math.inf for value in summary["seconds"].values())
    assert 0 < summary["peak_allocated_gib"] < math.inf
    return cfg


def load(folder, manifest, split, seed=41, freeze=None):
    summary = read(folder / "summary.json")
    cfg = provenance(summary, manifest, split, seed, freeze)
    assert {p.stem for p in folder.glob("*.jsonl")} == set(cfg["policies"])
    queries = panel(cfg)
    data = {}
    for name in cfg["policies"]:
        path = folder / f"{name}.jsonl"
        data[name] = index(path, panel(cfg, verification=True) if name == "verify" else queries)
    data["route"] = routing(queries, data["clean"])
    return cfg, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "adapters.json")
    parser.add_argument("--split", choices=("dev", "smoke"), default="dev")
    args = parser.parse_args()
    cfg, data = load(args.folder, args.manifest, args.split)
    for name in cfg["policies"]:
        rows = data[name]
        bad = sum(r["prediction"] is None for r in rows.values())
        print(name, len(rows), "decisions,", bad, "invalid")
