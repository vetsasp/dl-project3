"""Change one object while keeping the rest of the scene pixel-identical."""

import random
from dataclasses import dataclass

from ..data import Scene, place_shapes


@dataclass(frozen=True)
class Pair:
    key: str
    before: Scene
    after: Scene


def pairs(config):
    split = config["split"]
    repeats = config["pairs_per_transition"][split]
    for i in range(9 * repeats):
        key = f"edit-{split}-{i:04d}"
        rng = random.Random(f"{config['seed']}:{key}")
        shapes = place_shapes(2 + i % 9, rng, novel_style=False)
        # The other view's answer is a valid incompatible claim, not a model input.
        before = Scene(key + "-a", split, shapes[:-1], len(shapes))
        after = Scene(key + "-b", split, shapes, len(shapes) - 1)
        yield Pair(key, before, after)
