"""Compare the seed-41 interventions to the four original full-image policies."""

import json
import subprocess
import time
from pathlib import Path

from intervention_app import commit, resources, save
from modal_app import adapters, app, cache, panel_config

image = resources["image"].add_local_python_source("intervention_app")


@app.function(**{**resources, "image": image}, timeout=1450)
def assess(cfg: dict):
    from seeing.interventions.evaluate import compare

    cache.reload()
    adapters.reload()
    return compare(cfg)


@app.local_entrypoint()
def assessment(manifest: str, reference: str):
    from seeing.interventions.schedule import settings

    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "assessment_app.py"], check=True)
    runs = json.loads(Path(manifest).read_text())
    cfg = settings(41, runs, panel_config(reference), commit())
    records, stats = assess.remote(cfg)
    path = Path("runs") / f"assessment-{cfg['commit'][:8]}-{time.time_ns()}"
    save(path, stats, records)
    print(path, stats["gpu"], sum(stats["seconds"].values()))
