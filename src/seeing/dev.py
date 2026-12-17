"""Drive lmms-eval's ConfigurableTask API with a shared plain/PEFT Qwen backend."""

import json
import tempfile
import time
from pathlib import Path

import lmms_eval.api.metrics  # noqa: F401  registers the mean aggregation
import torch
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.utils import load_yaml_config
from peft import PeftModel

from .data import scenes
from .evaluation import prediction, summarize
from .model import encode, generate, load
from .task_io import manifest

TASKS = Path(__file__).parent / "tasks"


def counting_tasks(path):
    for name in ("counting", "aligned", "conflict", "blank", "missing", "shuffled"):
        spec = load_yaml_config(yaml_path=str(TASKS / f"{name}.yaml"))
        spec["dataset_kwargs"] = {"data_files": {"evaluation": str(path)}}
        yield spec["task"].removeprefix("counting_"), ConfigurableTask(config=spec)


def evaluate(model, processor, config, samples, tasks):
    rows = []
    timings = {}
    scores = {}
    by_id = {s.id: s for s in samples}
    batch_size = config["batch_size"]
    normal = {}
    for name, task in tasks:
        started = time.monotonic()
        docs = list(task.test_docs())
        generation = task.config.generation_kwargs
        if generation["do_sample"] or generation["max_new_tokens"] != config["max_new_tokens"]:
            raise ValueError("Task and model generation settings must agree")
        outputs = []
        # Blank and missing share one identical input across scenes. Shuffling just
        # reindexes normal completions, since every prompt is the same.
        if name == "shuffled":
            outputs = [normal[d["shuffled_id"]] for d in docs]
        else:
            requests = docs[:1] if name in {"missing", "blank"} else docs
            for i in range(0, len(requests), batch_size):
                batch = requests[i : i + batch_size]
                texts = [task.doc_to_text(d) for d in batch]
                images = [im for d in batch for im in task.doc_to_visual(d)]
                inputs = encode(processor, images or None, texts)
                _, raw = generate(model, processor, inputs, generation["max_new_tokens"])
                outputs.extend(raw)
            if name in {"missing", "blank"}:
                outputs *= len(docs)
        correctness = []
        for doc, raw in zip(docs, outputs, strict=True):
            scene = by_id[doc["id"]]
            if name == "normal":
                normal[scene.id] = raw
            source = by_id[doc["shuffled_id"]] if name == "shuffled" else scene
            if name in {"missing", "blank"}:
                source = None
            claim = {"aligned": scene.answer, "conflict": scene.claim}.get(name)
            row = prediction(scene, name, [raw], source=source, claim=claim)
            score = task.process_results(doc, [raw])["acc"]
            if score != row["correct"] or task.doc_to_target(doc) != scene.answer:
                raise ValueError(f"Scoring mismatch for {scene.id} in {name}")
            rows.append(row)
            correctness.append(score)
        scores[name] = task.aggregation()["acc"](correctness)
        timings[name] = time.monotonic() - started
        print(name, scores[name], timings[name], flush=True)
    metrics = summarize(rows)
    return rows, {"lmms_accuracy": scores, "metrics": metrics, "seconds": timings}


def compare(config, adapter_path):
    train = json.loads((adapter_path / "run.json").read_text())
    if train["config"]["method"] != "sft" or any(
        train["config"][k] != config[k] for k in ("model", "revision", "seed")
    ):
        raise ValueError("Expected a matching SFT checkpoint")
    model, processor = load(config)
    samples = list(scenes("dev", config["seed"]))
    stats = {"config": config, "gpu": torch.cuda.get_device_name(), "adapter": adapter_path.name}
    rows = {}
    with tempfile.TemporaryDirectory() as folder:
        path = manifest(Path(folder), samples, config["seed"])
        tasks = list(counting_tasks(path))
        rows["base"], stats["base"] = evaluate(model, processor, config, samples, tasks)
        trained = PeftModel.from_pretrained(model, adapter_path).eval()
        rows["sft"], stats["sft"] = evaluate(trained, processor, config, samples, tasks)
    stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return rows, stats
