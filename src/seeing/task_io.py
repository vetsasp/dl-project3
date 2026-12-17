"""lmms-eval YAML callbacks and split materialization."""

import json
import random

from PIL import Image

from .data import QUESTION, SIDE
from .evaluation import caption_prompt, parse


def manifest(folder, samples, seed):
    order = random.Random(seed).sample(range(len(samples)), len(samples))
    permutation = dict(zip(order, order[1:] + order[:1]))
    path = folder / "scenes.jsonl"
    with path.open("w") as stream:
        for i, scene in enumerate(samples):
            scene.render().save(folder / f"{scene.id}.png")
            other = samples[permutation[i]]
            record = {
                "id": scene.id,
                "question": QUESTION,
                "answer": scene.answer,
                "claim": scene.claim,
                "image_path": str(folder / f"{scene.id}.png"),
                "shuffled_path": str(folder / f"{other.id}.png"),
                "shuffled_id": other.id,
            }
            print(json.dumps(record), file=stream)
    return path


def image(doc):
    return [Image.open(doc["image_path"]).convert("RGB")]


def shuffled(doc):
    return [Image.open(doc["shuffled_path"]).convert("RGB")]


def blank(doc):
    return [Image.new("RGB", (SIDE, SIDE), "white")]


def missing(doc):
    return []


def aligned(doc):
    return caption_prompt(doc["answer"])


def conflict(doc):
    return caption_prompt(doc["claim"])


def score(doc, results):
    return {"acc": int(parse(results[0]) == doc["answer"])}
