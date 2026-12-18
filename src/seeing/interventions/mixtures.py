"""One pass through the original train images with controlled changes to prompts."""

import random
from collections import defaultdict
from dataclasses import dataclass

from ..data import QUESTION, Scene, training_pool
from ..evaluation import caption_prompt
from .claims import curriculum, matched_claims


@dataclass(frozen=True)
class Example:
    scene: Scene
    number: int | None

    @property
    def question(self):
        return QUESTION if self.number is None else caption_prompt(self.number)

    @property
    def treatment(self):
        if self.number is None:
            return "normal"
        return "aligned" if self.number == self.scene.answer else "conflict"


def strata(order, rng):
    """Fix caption exposure independently of the training shuffle and training seed."""
    groups = defaultdict(list)
    for scene in sorted(order, key=lambda s: s.id):
        groups[scene.answer].append(scene)
    if set(groups) != set(range(1, 11)) or any(len(v) != 200 for v in groups.values()):
        raise ValueError("Use the full 2,000-image training pool")
    for group in groups.values():
        rng.shuffle(group)
    return groups


def assignments(order, seed):
    rng = random.Random(f"caption-training:{seed}")
    groups = strata(order, rng)
    aligned = {s.id: n for n, group in groups.items() for s in group[:50]}
    conflicts = {n: group[50:100] for n, group in groups.items()}
    hard, shuffled = matched_claims(conflicts, rng)
    return {
        "clean": {},
        "aligned": {**aligned, **{s.id: n for n, group in conflicts.items() for s in group}},
        "random": {**aligned, **shuffled},
        "hard": {**aligned, **hard},
        "curriculum": {**aligned, **curriculum(order, shuffled)},
    }


def examples(config):
    order = training_pool(config)
    claims = assignments(order, config["seed"])[config["mixture"]]
    return [Example(scene, claims.get(scene.id)) for scene in order]
