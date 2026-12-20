"""Source selection development runner. Held-out evaluation has a separate entrypoint."""

import json
import subprocess
import time
from pathlib import Path

from intervention_app import commit, resources, save
from modal_app import adapters, app, cache

image = resources["image"].add_local_python_source("intervention_app")


@app.function(**{**resources, "image": image}, timeout=1500)
def evaluate_source(cfg: dict):
    import gc

    import torch

    from seeing.source.evaluate import study

    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    cache.reload()
    adapters.reload()
    return study(cfg)


@app.local_entrypoint()
def source_panel(manifest: str, split: str = "dev"):
    from seeing.source.schedule import settings

    if split not in ("dev", "smoke"):
        raise ValueError("Development only")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "source_eval_app.py"], check=True)
    source = commit()
    cfg = settings(split, 41, source, json.loads(Path(manifest).read_text()))
    rows, stats = evaluate_source.remote(cfg)
    path = Path("runs") / f"source-{split}-{source[:8]}-{time.time_ns()}"
    save(path, stats, rows)
    print(path, stats["gpu"], stats["peak_allocated_gib"])
