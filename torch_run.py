"""Run source-selection training and development evaluation on a Slurm GPU node.

Mirrors source_app.py::source_train and source_eval_app.py::source_panel without the
cloud platform and without editing frozen modules. Adapters go to $SEEING_ADAPTERS (default $SCRATCH/dlp3-adapters);
records go to runs/ exactly as the cloud launchers write them.

    python torch_run.py source-train --seeds 41 --arms select --smoke
    python torch_run.py source-panel --manifest runs/sources.json --split dev
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

TRACKED = ["src", "configs", "torch_run.py"]


def save(path, stats, records):
    path.mkdir(parents=True, exist_ok=True)
    for name, items in records.items():
        (path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in items))
    (path / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")


def revision():
    if subprocess.check_output(["git", "status", "--porcelain", "--", *TRACKED]):
        raise RuntimeError("Commit experiment code and config before running.")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def adapters():
    """Point the frozen evaluator's hard-coded /adapters at a cluster folder.

    The evaluation modules are covered by freeze guards, so they stay byte-identical;
    only their module-level Path name is redirected for the "/adapters" root.
    """
    from seeing.interventions import evaluate

    default = Path(os.environ.get("SCRATCH", ".")) / "dlp3-adapters"
    root = Path(os.environ.setdefault("SEEING_ADAPTERS", str(default)))
    root.mkdir(parents=True, exist_ok=True)

    def relocated(first, *rest):
        return root.joinpath(*rest) if str(first) == "/adapters" else Path(first, *rest)

    evaluate.Path = relocated
    return root


def host():
    return {
        "host": "slurm",
        "job": os.environ.get("SLURM_JOB_ID"),
        "array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }


def source_train(args):
    import torch

    from seeing.source.fit import fit
    from seeing.source.recipes import recipe

    source = revision()
    root_dir = adapters()
    runs = [
        recipe(m, int(s), args.smoke) for s in args.seeds.split(",") for m in args.arms.split(",")
    ]
    if len({(r["method"], r["train_seed"]) for r in runs}) != len(runs):
        raise ValueError("Duplicate run")
    stage = "pilot" if args.smoke else "train"
    root = Path("runs") / f"source-{stage}-{source[:8]}-{time.time_ns()}"
    print(root, flush=True)
    for cfg in runs:
        torch.cuda.reset_peak_memory_stats()
        key = f"{cfg['method']}{cfg['train_seed']}"
        name = f"source-{key}-{source[:8]}-{time.time_ns()}"
        logs, stats = fit({**cfg, "commit": source}, root_dir / name)
        stats.update(host())
        save(root_dir / name, stats, {"steps": logs})
        save(root / key, stats, {"steps": logs})
        print(name, stats["training_s"], max(stats["loss_differences"].values()), flush=True)


def source_panel(args):
    import gc

    import torch

    from seeing.source.evaluate import study
    from seeing.source.schedule import settings

    if args.split not in ("dev", "smoke"):
        raise ValueError("Development only")
    source = revision()
    adapters()
    cfg = settings(args.split, 41, source, json.loads(Path(args.manifest).read_text()))
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    rows, stats = study(cfg)
    stats.update(host())
    path = Path("runs") / f"source-{args.split}-{source[:8]}-{time.time_ns()}"
    save(path, stats, rows)
    print(path, stats["gpu"], stats["peak_allocated_gib"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("source-train")
    train.add_argument("--seeds", default="41")
    train.add_argument("--arms", default="agree,select")
    train.add_argument("--smoke", action="store_true")
    train.set_defaults(run=source_train)
    panel = sub.add_parser("source-panel")
    panel.add_argument("--manifest", required=True)
    panel.add_argument("--split", default="dev")
    panel.set_defaults(run=source_panel)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
