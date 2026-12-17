"""Run from the repository root, e.g. uv run modal run modal_app.py::pilot."""

import json
import subprocess
import time
import tomllib
from pathlib import Path

import modal

app = modal.App("dl-project3")
cache = modal.Volume.from_name("dl-project3-hf", create_if_missing=True)
adapters = modal.Volume.from_name("dl-project3-adapters", create_if_missing=True)
base = (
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
)
image = base.add_local_dir(
    "src/seeing", remote_path="/project/src/seeing", ignore=["**/__pycache__/**"]
)
learning = base.uv_pip_install("peft==0.17.1")
train_image = learning.add_local_dir(
    "src/seeing", remote_path="/project/src/seeing", ignore=["**/__pycache__/**"]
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


def revision():
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "configs", "modal_app.py"]
    ):
        raise RuntimeError("Commit experiment code and config before running.")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


@app.function(
    image=train_image,
    volumes={"/hf": cache, "/adapters": adapters},
    gpu="H100",
    timeout=1800,
    max_containers=1,
    scaledown_window=2,
)
def fit(config: dict, run_id: str):
    from seeing.training import train_adapter

    cache.reload()
    path = Path("/adapters") / run_id
    steps, stats = train_adapter(config, path)
    (path / "run.json").write_text(json.dumps(stats, indent=2))
    adapters.commit()
    return steps, stats


@app.local_entrypoint()
def train(method: str):
    spec = tomllib.loads(Path("configs/train.toml").read_text())
    if method not in ("sft", "grpo_smoke"):
        raise ValueError("Choose sft or grpo_smoke")
    shared = load_config()
    config = {key: shared[key] for key in ("model", "revision", "seed", "max_new_tokens")}
    config.update(spec["lora"], **spec[method], method=method, commit=revision())
    run_id = f"{method}-{config['commit'][:8]}-{time.time_ns()}"
    prepare.remote(config)
    steps, stats = fit.remote(config, run_id)
    out = Path("runs") / run_id
    out.mkdir(parents=True)
    (out / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in steps))
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(out, json.dumps(stats, indent=2))


@app.local_entrypoint()
def warm():
    prepare.remote(load_config())


@app.local_entrypoint()
def pilot():
    config = load_config()
    commit = revision()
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
