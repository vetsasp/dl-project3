"""Join the audited clean, hard and exchanged-question SFT adapters by seed."""

import argparse
import json
from pathlib import Path

from audit_interventions import read
from audit_source_training import ROOT, audit
from audit_training import check_steps
from intervention_source import check_revision

from seeing.interventions.recipes import config, recipes
from seeing.source.schedule import settings


def extra_hard(path, seed):
    stats = read(path / "summary.json")
    commit = stats["config"]["commit"]
    check_revision(commit, training=True)
    cfg = recipes(seed)["sft_hard"]
    assert stats["config"] == {**cfg, "commit": commit}
    assert stats["adapter"].startswith(f"caption-sft_hard-{seed}-{commit[:8]}-")
    assert stats["trainable_params"] == 1_843_200
    assert 0 <= stats["bucket_gradient_error"] <= 1e-7
    steps = check_steps(path, cfg)
    assert stats["training_s"] == steps[-1]["elapsed_s"]
    assert stats["updates"] == len(steps)
    print(f"hard{seed}", len(steps), "updates,", round(stats["training_s"], 1), "seconds")
    return stats["adapter"]


def manifest(training, replicas, clean, hard, development):
    output = audit(training, smoke=False)
    original = read(clean)
    for seed in [41] if development else config("source")["seeds"]:
        output[f"clean{seed}"] = original["sft" if seed == 41 else f"sft{seed}"]
        if seed == 41:
            output["hard41"] = read(hard)["sft_hard"]
        else:
            output[f"hard{seed}"] = extra_hard(replicas / f"hard{seed}", seed)
        settings("dev" if development else "test", seed, "manifest", output)
    assert len(output) == len(set(output.values()))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", type=Path, default=ROOT / "training")
    parser.add_argument("--replicas", type=Path, default=ROOT / "replicas")
    parser.add_argument("--clean", type=Path, default=Path("results/milestone-4/adapters.json"))
    parser.add_argument("--hard", type=Path, default=Path("results/milestone-9/adapters.json"))
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/sources.json"))
    args = parser.parse_args()
    result = manifest(args.training, args.replicas, args.clean, args.hard, args.development)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
