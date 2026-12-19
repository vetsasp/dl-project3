"""Single GPU for verification and paired visual contrastive decoding."""

import json
import subprocess
import time
from pathlib import Path

from intervention_app import commit, resources, save
from modal_app import adapters, app, cache, panel_config

image = resources["image"].add_local_python_source("intervention_app")


@app.function(**{**resources, "image": image}, timeout=2450)
def measure_scaffolds(cfg: dict):
    from seeing.scaffolds.study import study

    cache.reload()
    adapters.reload()
    return study(cfg)


@app.local_entrypoint()
def scaffold(split: str, manifest: str, reference: str):
    from seeing.interventions.schedule import settings as original
    from seeing.scaffolds.design import settings

    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "scaffold_app.py"], check=True)
    runs = json.loads(Path(manifest).read_text())
    source = commit()
    cfg = settings(original(41, runs, panel_config(reference), source), split, source)
    records, stats = measure_scaffolds.remote(cfg)
    path = Path("runs") / f"scaffold-{split}-{source[:8]}-{time.time_ns()}"
    save(path, stats, records)
    print(path, stats["gpu"], stats["peak_allocated_gib"])
