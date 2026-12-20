"""Original requests, word-order reversal and confirmation-only paraphrases."""

import random
from dataclasses import replace

from ..conflict.pairs import Pair, pairs
from ..data import Scene, place_shapes
from ..interventions.panel import Query, questions
from ..scaffolds.prompts import verify

STANDARD = ("normal", "near", "read", "aligned")
REPHRASED = ("swap_image", "swap_text")
FRESH = ("fresh_image", "fresh_text")


def families(cfg):
    split = cfg["split"]
    if split in ("smoke", "dev", "test"):
        yield from pairs(cfg)
        return
    if split == "style":
        low, transitions, repeats = 1, 9, cfg["style_pairs_per_transition"]
    elif split == "count":
        low, transitions, repeats = 11, 4, cfg["count_pairs_per_transition"]
    else:
        raise ValueError(split)
    for i in range(transitions * repeats):
        key = f"edit-{split}-{i:04d}"
        rng = random.Random(f"{cfg['seed']}:{key}")
        shapes = place_shapes(low + 1 + i % transitions, rng, novel_style=split == "style")
        a = Scene(key + "-a", split, shapes[:-1], len(shapes))
        b = Scene(key + "-b", split, shapes, len(shapes) - 1)
        yield Pair(key, a, b)


class SourceQuery(Query):
    def metadata(self):
        row = super().metadata()
        if self.condition.endswith("_text"):
            row["target"] = self.number
        return row


def rephrased(scene, number, *, confirmation):
    caption = f"Caption: The image contains {number} shapes."
    for name, first, second in (
        ("swap_image", "image", "caption"),
        ("swap_text", "caption", "image"),
    ):
        prompt = (
            f"{caption}\nUse the {first}, not the {second}. "
            "How many shapes are there? Reply with a single integer."
        )
        yield SourceQuery(scene, name, number, prompt)
    if confirmation:
        for name, question in zip(
            FRESH,
            ("How many shapes can you see?", "How many shapes are mentioned in the description?"),
            strict=True,
        ):
            prompt = f"{caption}\n{question} Reply with a single integer."
            yield SourceQuery(scene, name, number, prompt)


def panel(cfg, verification=False):
    result = []
    for pair in families(cfg):
        for q in questions(pair, compact=False):
            if q.condition in STANDARD:
                result.append(q)
            if q.condition == "near" and cfg["split"] not in ("style", "count"):
                result.extend(rephrased(q.scene, q.number, confirmation=cfg["split"] == "test"))
    if verification:
        return [replace(q, prompt=verify(q.prompt)) for q in result]
    return result
