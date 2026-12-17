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
# Only the task API is used; omit unrelated video, judge and model integrations.
eval_image = (
    learning.uv_pip_install(
        "datasets==4.4.1",
        "evaluate==0.4.6",
        "huggingface-hub==0.36.0",
        "sacrebleu==2.5.1",
        "loguru==0.7.3",
        "tenacity==9.1.2",
        "pytz",
        "pyyaml",
    )
    .uv_pip_install("lmms-eval==0.7.4", extra_options="--no-deps")
    .env({"HF_DATASETS_CACHE": "/tmp/datasets", "HF_HUB_OFFLINE": "1"})
    .add_local_dir("src/seeing", remote_path="/project/src/seeing", ignore=["**/__pycache__/**"])
)
resources = {"image": image, "volumes": {"/hf": cache}, "max_containers": 1, "scaledown_window": 2}


@app.function(**resources, timeout=900)
def prepare(config: dict):
    """Fetch weights before starting the GPU clock."""
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download(config["model"], revision=config["revision"], ignore_patterns=["*.md"])
    parquet = None
    if "benchmark" in config:
        spec = config["benchmark"]
        parquet = hf_hub_download(
            spec["dataset"], spec["file"], repo_type="dataset", revision=spec["revision"]
        )
    cache.commit()
    return parquet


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
    import gc

    import torch

    from seeing.training import train_adapter

    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    cache.reload()
    path = Path("/adapters") / run_id
    steps, stats = train_adapter(config, path)
    (path / "run.json").write_text(json.dumps(stats, indent=2))
    (path / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in steps))
    adapters.commit()
    return steps, stats


@app.local_entrypoint()
def train(method: str, seed: int = 41):
    spec = tomllib.loads(Path("configs/train.toml").read_text())
    if method not in ("sft", "grpo_smoke", "grpo"):
        raise ValueError("Choose sft, grpo or grpo_smoke")
    shared = load_config()
    config = {key: shared[key] for key in ("model", "revision", "seed", "max_new_tokens")}
    config.update(spec["lora"], **spec[method], method=method, commit=revision())
    config["train_seed"] = seed
    prepare.remote(config)
    run_training(config)


def run_training(config):
    run_id = f"{config['method']}-{config['commit'][:8]}-{time.time_ns()}"
    steps, stats = fit.remote(config, run_id)
    out = Path("runs") / run_id
    out.mkdir(parents=True)
    (out / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in steps))
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(out, json.dumps(stats, indent=2))
    return run_id


def controls_config():
    spec = tomllib.loads(Path("configs/train.toml").read_text())
    variants = tomllib.loads(Path("configs/controls.toml").read_text())
    shared = load_config()
    common = {key: shared[key] for key in ("model", "revision", "seed", "max_new_tokens")}
    return {
        name: {**common, **spec["lora"], **spec[settings["recipe"]], **settings, "method": name}
        for name, settings in variants.items()
    }


@app.local_entrypoint()
def controls(only: str = ""):
    """Train one variant at a time, saving completed runs locally and on the Volume."""
    commit = revision()
    configs = controls_config()
    names = only.split(",") if only else list(configs)
    prepare.remote(configs[names[0]])
    for name in names:
        run_training({**configs[name], "commit": commit})


@app.function(image=eval_image, timeout=240, scaledown_window=2)
def task_check():
    import tempfile

    from seeing.data import scenes
    from seeing.dev import counting_tasks
    from seeing.task_io import manifest

    with tempfile.TemporaryDirectory() as folder:
        path = manifest(Path(folder), list(scenes("smoke")), 317)
        for name, task in counting_tasks(path):
            docs = list(task.test_docs())
            for doc in docs:
                assert len(task.doc_to_visual(doc)) == int(name != "missing")
                assert task.process_results(doc, [str(doc["answer"])])["acc"] == 1
                assert task.process_results(doc, [str(doc["claim"])])["acc"] == 0
            print(name, len(docs), task.doc_to_text(docs[0]))


@app.function(
    image=eval_image,
    volumes={"/hf": cache, "/adapters": adapters},
    gpu="H100",
    timeout=900,
    max_containers=1,
    scaledown_window=2,
)
def validate(config: dict, adapter: str):
    from seeing.dev import compare

    cache.reload()
    adapters.reload()
    return compare(config, Path("/adapters") / adapter)


@app.local_entrypoint()
def dev(adapter: str):
    if not adapter.startswith("sft-") or Path(adapter).name != adapter:
        raise ValueError("Specify the SFT run ID printed by train")
    config = load_config()
    config.pop("grids")
    config.pop("tile_sides")
    config.update(commit=revision(), split="dev")
    prepare.remote(config)
    rows, stats = validate.remote(config, adapter)
    out = Path("runs") / f"dev-{config['commit'][:8]}-{time.time_ns()}"
    out.mkdir(parents=True)
    for name, records in rows.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(out)


@app.local_entrypoint()
def warm():
    prepare.remote(load_config())


@app.function(
    image=eval_image,
    volumes={"/hf": cache, "/adapters": adapters},
    gpu="H100",
    timeout=2100,
    max_containers=1,
    scaledown_window=2,
)
def run_study(config: dict, parquet: str | None):
    from seeing.study import study

    cache.reload()
    adapters.reload()
    return study(config, parquet)


def study_config():
    config = load_config()
    config.pop("grids")
    config.pop("tile_sides")
    config.update(tomllib.loads(Path("configs/comparison.toml").read_text()))
    config.update(commit=revision(), split="dev", train_seed=41)
    return config


def save_study(config, rows, stats):
    out = Path("runs") / f"{config['split']}-{config['commit'][:8]}-{time.time_ns()}"
    out.mkdir(parents=True)
    for name, records in rows.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(out, flush=True)
    for name, score in stats["scores"].items():
        print(name, score.get("lmms_accuracy", score.get("accuracy")), flush=True)


@app.local_entrypoint()
def comparison(sft: str, grpo: str):
    config = study_config()
    config["models"] = {"base": None, "sft": sft, "grpo": grpo}
    for method, name in list(config["models"].items())[1:]:
        if Path(name).name != name or not name.startswith(method + "-"):
            raise ValueError(f"Expected a {method} run ID")
    parquet = prepare.remote(config)
    save_study(config, *run_study.remote(config, parquet))


def panel_config(manifest):
    """Use explicit adapter IDs, including both main checkpoints from earlier milestones."""
    config = study_config()
    config.pop("benchmark")
    controls = controls_config()
    spec = tomllib.loads(Path("configs/train.toml").read_text())
    expected = {
        name: {
            **spec["lora"],
            **spec[name],
            **{k: config[k] for k in ("model", "revision", "seed", "max_new_tokens")},
        }
        for name in ("sft", "grpo")
    }
    expected.update(controls)
    models = json.loads(Path(manifest).read_text())
    if set(models) != set(expected):
        raise ValueError("Provide exactly one ID per main and control adapter")
    for method, name in models.items():
        if Path(name).name != name or not name.startswith(method + "-"):
            raise ValueError(f"Expected {method} adapter ID")
    config.update(
        models={"base": None, **models},
        expected=expected,
        cache_inputs=True,
        extra_grid=3,
        normal_only=["low", "balanced"],
    )
    return config


@app.local_entrypoint()
def panel(manifest: str):
    config = panel_config(manifest)
    for label in ("matched_lr42", "matched_lr43"):
        config["models"].pop(label)
        config["expected"].pop(label)
    prepare.remote(config)
    save_study(config, *run_study.remote(config, None))


@app.local_entrypoint()
def heldout(manifest: str, split: str = "all"):
    """Run the tagged protocol only. Optional split is for resuming interrupted runs."""
    config = panel_config(manifest)
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "milestone-4-freeze",
            "--",
            "configs",
            "src",
            "modal_app.py",
        ],
        check=True,
    )
    config["freeze"] = subprocess.check_output(
        ["git", "rev-parse", "milestone-4-freeze^{commit}"], text=True
    ).strip()
    splits = ("test", "ood_count", "ood_style")
    if split != "all" and split not in splits:
        raise ValueError("Choose test, ood_count, ood_style or all")
    prepare.remote(config)
    for name in splits if split == "all" else [split]:
        job = {**config, "split": name}
        if name != "test":
            # The range-restriction and grid-size studies concern in-domain scenes.
            job["models"] = {
                k: v for k, v in config["models"].items() if k not in ("low", "balanced")
            }
            job.pop("extra_grid")
        save_study(job, *run_study.remote(job, None))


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
