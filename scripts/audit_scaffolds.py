"""Rebuild the matched inference-time comparisons; audit raw replies and first-token gaps."""

import argparse
import math
import subprocess
from pathlib import Path

from audit_interventions import REFERENCE, index, read
from audit_interventions import ROOT as INTERVENTIONS
from intervention_source import check_revision

from seeing.interventions.schedule import settings as original
from seeing.scaffolds.design import METHODS, prompts, routed, settings

ROOT = Path("results/milestone-10")
MANIFEST = INTERVENTIONS / "adapters.json"


def check_inputs(cfg, manifest, reference):
    commit = cfg["commit"]
    check_revision(commit, training=False)
    paths = ["scaffold_app.py", "configs/scaffolds.toml", "src/seeing/scaffolds"]
    subprocess.run(["git", "diff", "--exit-code", commit, "--", *paths], check=True)
    base = read(Path("results/milestone-4/dev/summary.json"))["config"]
    base["models"] = {"base": None, **read(reference)}
    expected = original(41, read(manifest), base, commit)
    assert cfg == settings(expected, cfg["split"], commit)


def check_gaps(records):
    """The clean branch receives exactly the same input at token one for both cutoffs."""
    for key in records["greedy"]:
        gaps = records["vcd"][key]["first_gaps"]
        assert len(gaps) == 10 and all(0 <= x < math.inf for x in gaps)
        for method in ("relaxed", "null"):
            if method in records:
                other = records[method][key]["first_gaps"]
                assert len(other) == 10 and all(0 <= x < math.inf for x in other)
                assert max(abs(a - b) for a, b in zip(gaps, other, strict=True)) <= 0.5


def check_archive(records, name, split, queries):
    """Recorded runs had exact clean-logit agreement and reproduced the reference replies."""
    for key, row in records["vcd"].items():
        assert row["first_gaps"] == records["relaxed"][key]["first_gaps"]
        if split == "smoke":
            assert row["first_gaps"] == records["null"][key]["first_gaps"]
            assert records["greedy"][key]["raw"] == records["null"][key]["raw"]
    if split == "dev":
        reference = index(INTERVENTIONS / "dev" / f"{name}.jsonl", queries)
        assert records["greedy"] == reference


def load(folder, manifest=MANIFEST, reference=REFERENCE):
    summary = read(folder / "summary.json")
    cfg = summary["config"]
    check_inputs(cfg, manifest, reference)
    if folder.name in ("smoke", "dev"):
        assert cfg["split"] == folder.name
    methods = (*METHODS, "null") if cfg["split"] == "smoke" else METHODS
    assert set(summary["seconds"]) == set(cfg["models"])
    expected = {f"{m}-{key}" for m in cfg["models"] for key in methods}
    assert {p.stem for p in folder.glob("*.jsonl")} == expected
    data = {}
    for name in cfg["models"]:
        seconds = summary["seconds"][name]
        assert set(seconds) == set(methods)
        records = {}
        for method in methods:
            queries = prompts(cfg, "greedy" if method == "null" else method)
            records[method] = index(folder / f"{name}-{method}.jsonl", queries)
            assert 0 < seconds[method] < math.inf
        check_gaps(records)
        if folder.parent == ROOT:
            check_archive(records, name, cfg["split"], prompts(cfg, "greedy"))
        records["route"] = routed(cfg, records["greedy"])
        data[name] = records
    return summary, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    summary, data = load(args.folder, args.manifest, args.reference)
    for name, methods in data.items():
        rows = [r for k, rs in methods.items() if k != "route" for r in rs.values()]
        print(name, len(rows), "generated,", sum(r["prediction"] is None for r in rows), "invalid")
        if "null" in methods:
            changed = sum(
                r["raw"] != methods["null"][k]["raw"] for k, r in methods["greedy"].items()
            )
            print("Zero contrast vs greedy:", changed, "changed replies")
