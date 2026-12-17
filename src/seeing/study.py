"""Paired evaluation on synthetic scenes and a fixed CountBenchQA sample."""

import hashlib
import json
import random
import tempfile
import time
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
import torch
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.utils import load_yaml_config
from peft import PeftModel
from PIL import Image

from .data import scenes
from .dev import TASKS, counting_tasks, evaluate, infer
from .evaluation import parse
from .model import load
from .task_io import manifest


def benchmark_task(folder, config, parquet):
    spec = config["benchmark"]
    if hashlib.sha256(Path(parquet).read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("CountBenchQA data does not match pinned version")
    table = pq.read_table(parquet, columns=["question", "number", "image"])
    indices = random.Random(config["seed"]).sample(range(len(table)), spec["size"])
    path = folder / "public.jsonl"
    with path.open("w") as stream:
        for i in indices:
            image = Image.open(BytesIO(table["image"][i].as_py()["bytes"])).convert("RGB")
            image.thumbnail((spec["max_side"],) * 2)
            filename = folder / f"public-{i}.png"
            image.save(filename)
            doc = {
                "id": f"public-{i}",
                "image_path": str(filename),
                "question": table["question"][i].as_py() + " Reply with a single integer.",
                "answer": table["number"][i].as_py(),
            }
            print(json.dumps(doc), file=stream)
    task = load_yaml_config(yaml_path=str(TASKS / "counting.yaml"))
    task.update(task="countbenchqa", dataset_kwargs={"data_files": {"evaluation": str(path)}})
    return ConfigurableTask(config=task)


def public_eval(model, processor, config, task):
    start = time.monotonic()
    docs = list(task.test_docs())
    outputs = infer(model, processor, task, docs, {**config, "batch_size": 8}, 1, False)
    records = [
        {
            "id": d["id"],
            "target": d["answer"],
            "prediction": parse(raw[0]),
            "raw": raw,
            "correct": bool(task.process_results(d, raw)["acc"]),
        }
        for d, raw in zip(docs, outputs, strict=True)
    ]
    return records, {
        "accuracy": task.aggregation()["acc"]([int(r["correct"]) for r in records]),
        "seconds": time.monotonic() - start,
    }


def study(config, parquet=None):
    model, processor = load(config)
    rows = {}
    stats = {"config": config, "gpu": torch.cuda.get_device_name(), "scores": {}}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        samples = list(scenes(config["split"], config["seed"]))
        tasks = list(counting_tasks(manifest(folder, samples, config["seed"])))
        public = benchmark_task(folder, config, parquet) if parquet else None
        for label, adapter in config["models"].items():
            if adapter:
                path = Path("/adapters") / adapter
                train = json.loads((path / "run.json").read_text())["config"]
                if train["method"] != label or any(
                    train[k] != config[k] for k in ("model", "revision", "seed", "train_seed")
                ):
                    raise ValueError(f"Mismatched checkpoint {adapter}")
                model = PeftModel.from_pretrained(model, path).eval()
            print(label, flush=True)
            rows[label], stats["scores"][label] = evaluate(model, processor, config, samples, tasks)
            if label in ("base", "grpo"):
                name = f"{label}_tile"
                rows[name], stats["scores"][name] = evaluate(
                    model, processor, config, samples, tasks, config["grid"]
                )
            if public:
                name = f"{label}_public"
                rows[name], stats["scores"][name] = public_eval(model, processor, config, public)
            if adapter:
                model = model.unload().eval()
    stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return rows, stats
