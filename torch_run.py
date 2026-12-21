"""Run source-selection training and development evaluation on a Slurm GPU node.

Mirrors source_app.py::source_train and source_eval_app.py::source_panel without the
cloud platform and without editing frozen modules. Adapters go to $SEEING_ADAPTERS (default $SCRATCH/dlp3-adapters);
records go to runs/ exactly as the cloud launchers write them.

    python torch_run.py source-train --seeds 41 --arms select --smoke
    sbatch slurm/run.sbatch source-train --arms agree,select --seeds 41,42,43
    python torch_run.py clean-train --seeds 41,42,43
    python torch_run.py hard-train --seeds 41,42,43
    python torch_run.py manifest --out runs/torch-sources.json
    python torch_run.py source-panel --manifest runs/torch-sources.json --split dev
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

TRACKED = ["src", "configs", "milestone13", "torch_run.py"]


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


def clean_config(seed, source):
    """The clean SFT recipe exactly as modal_app.py::train / controls build it."""
    from seeing.interventions.recipes import config

    pilot, train, controls = config("pilot"), config("train"), config("controls")
    common = {key: pilot[key] for key in ("model", "revision", "seed", "max_new_tokens")}
    name = "sft" if seed == 41 else f"sft{seed}"
    cfg = {**common, **train["lora"], **train["sft"], **controls.get(name, {}), "method": name}
    if seed == 41:
        cfg["train_seed"] = 41
    return {**cfg, "commit": source}


def clean_train(args):
    import torch

    from seeing.training import train_adapter

    source = revision()
    root_dir = adapters()
    for seed in map(int, args.seeds.split(",")):
        torch.cuda.reset_peak_memory_stats()
        cfg = clean_config(seed, source)
        run = f"{cfg['method']}-{source[:8]}-{time.time_ns()}"
        path = root_dir / run
        steps, stats = train_adapter(cfg, path)
        stats.update(host())
        (path / "run.json").write_text(json.dumps(stats, indent=2))
        (path / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in steps))
        save(Path("runs") / run, stats, {"steps": steps})
        print(run, stats.get("training_s"), flush=True)


def hard_train(args):
    import torch

    from seeing.interventions.checks import check_denominator
    from seeing.interventions.fit import fit
    from seeing.interventions.recipes import recipes

    source = revision()
    root_dir = adapters()
    for seed in map(int, args.seeds.split(",")):
        torch.cuda.reset_peak_memory_stats()
        cfg = {**recipes(seed)["sft_hard"], "commit": source}
        run = f"caption-sft_hard-{seed}-{source[:8]}-{time.time_ns()}"
        error = check_denominator()
        logs, stats = fit(cfg, root_dir / run)
        stats["bucket_gradient_error"] = error
        stats.update(host())
        save(root_dir / run, stats, {"steps": logs})
        save(Path("runs") / run, stats, {"steps": logs})
        print(run, stats["training_s"], stats["updates"], flush=True)


def wording_train(args):
    import torch

    from milestone13.fit import fit
    from milestone13.recipes import recipe

    source = revision()
    root_dir = adapters()
    for seed in map(int, args.seeds.split(",")):
        for arm in args.arms.split(","):
            torch.cuda.reset_peak_memory_stats()
            cfg = {**recipe(arm, seed, args.smoke), "commit": source}
            stage = "smoke-" if args.smoke else ""
            run = f"wording-{stage}{arm}{seed}-{source[:8]}-{time.time_ns()}"
            logs, stats = fit(cfg, root_dir / run)
            stats.update(host())
            save(root_dir / run, stats, {"steps": logs})
            save(Path("runs") / run, stats, {"steps": logs})
            print(run, round(stats["training_s"], 1), stats["updates"], flush=True)


def wording_panel(args):
    import gc

    import torch

    from milestone13.evaluate import study
    from milestone13.recipes import recipe
    from milestone13.settings import study as load_study
    from seeing.source.schedule import settings

    source = revision()
    adapters()
    runs = json.loads(Path(args.manifest).read_text())
    seed = args.seed
    cfg = settings(args.split, seed, source, runs)
    for arm in load_study()["arms"]:
        if f"{arm}{seed}" in runs:
            cfg["adapters"][arm] = {"run": runs[f"{arm}{seed}"], "recipe": recipe(arm, seed)}
    wanted = (
        args.policies.split(",") if args.policies else load_study()["evaluation"]["dev_policies"]
    )
    base = {"verify": "clean", "select_verify": "select"}
    cfg["policies"] = [p for p in wanted if base.get(p, p) in cfg["adapters"]]
    print("policies", cfg["policies"], flush=True)
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    rows, stats = study(cfg)
    stats.update(host())
    path = Path("runs") / f"wording-{args.split}-{source[:8]}-{time.time_ns()}"
    save(path, stats, rows)
    print(path, stats["gpu"], round(stats["peak_allocated_gib"], 1), flush=True)


def manifest(args):
    """Newest finished adapter per policy and seed, in the shape schedule.settings reads.

    Runs on a login node: it must not import torch.
    """
    default = Path(os.environ.get("SCRATCH", ".")) / "dlp3-adapters"
    root = Path(os.environ.get("SEEING_ADAPTERS", str(default)))
    prefixes = {"clean": "sft{s}-", "hard": "caption-sft_hard-{s}-"}
    prefixes.update({arm: f"source-{arm}{{s}}-" for arm in ("agree", "select")})
    import tomllib

    arms = tomllib.loads(Path("milestone13/wording.toml").read_text())["arms"]
    for arm in arms:
        prefixes[arm] = f"wording-{arm}{{s}}-"
    found = {}
    for seed in (41, 42, 43):
        for key, pattern in prefixes.items():
            prefix = "sft-" if key == "clean" and seed == 41 else pattern.format(s=seed)
            done = [
                p.name
                for p in root.iterdir()
                if p.name.startswith(prefix)
                and ((p / "run.json").exists() or (p / "summary.json").exists())
            ]
            if done:
                found[f"{key}{seed}"] = max(done, key=lambda n: int(n.rsplit("-", 1)[1]))
    Path(args.out).write_text(json.dumps(found, indent=2, sort_keys=True) + "\n")
    print(json.dumps(found, indent=2, sort_keys=True))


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
    clean = sub.add_parser("clean-train")
    clean.add_argument("--seeds", default="41")
    clean.set_defaults(run=clean_train)
    hard = sub.add_parser("hard-train")
    hard.add_argument("--seeds", default="41")
    hard.set_defaults(run=hard_train)
    wtrain = sub.add_parser("wording-train")
    wtrain.add_argument("--arms", default="select12,select48,gselect48")
    wtrain.add_argument("--seeds", default="41")
    wtrain.add_argument("--smoke", action="store_true")
    wtrain.set_defaults(run=wording_train)
    wpanel = sub.add_parser("wording-panel")
    wpanel.add_argument("--manifest", required=True)
    wpanel.add_argument("--split", default="dev")
    wpanel.add_argument("--seed", type=int, default=41)
    wpanel.add_argument("--policies", default="")
    wpanel.set_defaults(run=wording_panel)
    listing = sub.add_parser("manifest")
    listing.add_argument("--out", default="runs/torch-sources.json")
    listing.set_defaults(run=manifest)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
