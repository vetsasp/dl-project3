"""Compare a cluster smoke fit against the archived cloud pilot for the same arm and seed.

python scripts/compare_pilot.py runs/source-pilot-*/select41 results/milestone-11/pilot/select41
"""

import json
import sys
from pathlib import Path


def steps(folder):
    return [json.loads(line) for line in (Path(folder) / "steps.jsonl").read_text().splitlines()]


def main(new, old, tolerance=0.05):
    a, b = steps(new), steps(old)
    if len(a) != len(b):
        raise SystemExit(f"Step counts differ: {len(a)} vs {len(b)}")
    same = ("ids", "counts", "claims", "tasks", "templates", "targets")
    for x, y in zip(a, b, strict=True):
        for key in same:
            if x[key] != y[key]:
                raise SystemExit(f"Step {x['step']}: {key} differs, so the data order changed")
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        rel = abs(x["loss"] - y["loss"]) / max(abs(y["loss"]), 1e-8)
        worst = max(worst, rel)
        print(f"step {x['step']}: loss {x['loss']:.5f} vs {y['loss']:.5f} (rel {rel:.2%})")
    gpus = [json.loads((Path(f) / "summary.json").read_text())["gpu"] for f in (new, old)]
    print(f"GPUs: {gpus[0]} vs {gpus[1]}; identical batches; worst relative loss gap {worst:.2%}")
    if worst > tolerance:
        raise SystemExit(f"Loss gap above {tolerance:.0%}: check before training real arms")
    print("PORT OK")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
