"""Single-GPU launcher for the matched caption mixtures."""

import gc
import json
import subprocess
import time
from pathlib import Path

from modal_app import adapters, app, cache, revision, train_image

resources = {
    "image": train_image.add_local_python_source("modal_app"),
    "volumes": {"/hf": cache, "/adapters": adapters},
    "gpu": "H100",
    "max_containers": 1,
    "scaledown_window": 2,
}


def save(path, stats, records):
    path.mkdir(parents=True, exist_ok=True)
    for name, items in records.items():
        (path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in items))
    (path / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")


def commit():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "intervention_app.py"], check=True)
    return revision()


@app.function(**resources, timeout=800)
def train_one(cfg: dict, run: str):
    import torch

    from seeing.interventions.checks import check_denominator
    from seeing.interventions.fit import fit

    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    cache.reload()
    path = Path("/adapters") / run
    error = check_denominator()
    logs, stats = fit(cfg, path)
    stats["bucket_gradient_error"] = error
    save(path, stats, {"steps": logs})
    adapters.commit()
    return stats, logs


@app.local_entrypoint()
def intervene(smoke: bool = False, seed: int = 41, only: str = ""):
    from seeing.interventions.recipes import recipes

    source = commit()
    pool = recipes(seed, smoke)
    names = only.split(",") if only else list(pool)
    if set(names) - pool.keys() or len(set(names)) != len(names):
        raise ValueError(f"Choose unique entries in {list(pool)}")
    stage = "smoke" if smoke else "training"
    root = Path("runs") / f"intervention-{stage}-{source[:8]}-{time.time_ns()}"
    print(root, flush=True)
    for name in names:
        run = f"caption-{name}-{seed}-{source[:8]}-{time.time_ns()}"
        cfg = {**pool[name], "commit": source}
        stats, steps = train_one.remote(cfg, run)
        save(root / name, stats, {"steps": steps})
        print(
            run, stats["training_s"], stats["updates"], steps[0]["max_logp_difference"], flush=True
        )
