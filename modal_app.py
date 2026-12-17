"""Run from the repository root: uv run modal run modal_app.py."""

import json
import subprocess
import time
import tomllib
from pathlib import Path

import modal

app = modal.App("dl-project3")
cache = modal.Volume.from_name("dl-project3-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "transformers==4.57.3",
        "accelerate==1.10.1",
        "huggingface-hub==0.36.0",
        "pillow==11.3.0",
    )
    .env({"HF_HOME": "/hf", "PYTHONPATH": "/project/src", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src/seeing", remote_path="/project/src/seeing", ignore=["**/__pycache__/**"])
)
resources = {"image": image, "volumes": {"/hf": cache}, "max_containers": 1, "scaledown_window": 2}


@app.function(**resources, timeout=900)
def prepare(config: dict):
    """Fetch weights before starting the GPU clock."""
    from huggingface_hub import snapshot_download

    snapshot_download(config["model"], revision=config["revision"], ignore_patterns=["*.md"])
    cache.commit()


@app.function(**resources, gpu="L4", timeout=600)
def evaluate(config: dict):
    from seeing.pilot import run

    cache.reload()
    return run(config)


def load_config():
    return tomllib.loads(Path("configs/pilot.toml").read_text())


@app.local_entrypoint()
def warm():
    prepare.remote(load_config())


@app.local_entrypoint()
def pilot():
    config = load_config()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "configs", "modal_app.py"]
    ):
        raise RuntimeError("Commit experiment code and config before running the pilot.")
    start = time.monotonic()
    prepare.remote(config)
    gpu_start = time.monotonic()
    rows, stats = evaluate.remote(config)
    stats.update(
        config=config,
        commit=commit,
        gpu_call_wall_s=time.monotonic() - gpu_start,
        wall_s=time.monotonic() - start,
    )
    out = Path("runs") / f"pilot-{commit[:8]}-{time.time_ns()}"
    out.mkdir(parents=True)
    (out / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(out, json.dumps(stats, indent=2))
