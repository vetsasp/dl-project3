"""Run the caption experiment with make conflict-smoke or make conflict-dev."""

import json
import subprocess
import time
import tomllib
from pathlib import Path

from modal_app import adapters, app, cache, panel_config, train_image


@app.function(
    image=train_image.add_local_python_source("modal_app"),
    volumes={"/hf": cache, "/adapters": adapters},
    gpu="H100",
    timeout=1400,
    max_containers=1,
    scaledown_window=2,
)
def measure(config: dict):
    from seeing.conflict.study import study

    cache.reload()
    adapters.reload()
    return study(config)


def settings(split, manifest):
    if split not in {"smoke", "dev"}:
        raise ValueError("Only smoke and development are open")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "conflict_app.py"], check=True)
    panel = panel_config(manifest)
    spec = tomllib.loads(Path("configs/conflict.toml").read_text())
    common = {k: panel[k] for k in ("model", "revision", "max_new_tokens", "commit")}
    models = {k: panel["models"][k] for k in spec.pop("models")}
    expected = {k: panel["expected"][k] for k in models if k != "base"}
    for name, recipe in expected.items():
        recipe["method"] = name
    return {**common, **spec, "split": split, "models": models, "expected": expected}


@app.local_entrypoint()
def conflict(split: str, manifest: str):
    config = settings(split, manifest)
    records, stats = measure.remote(config)
    path = Path("runs") / f"conflict-{split}-{config['commit'][:8]}-{time.time_ns()}"
    path.mkdir(parents=True)
    for name, rows in records.items():
        (path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(path, stats["seconds"])
