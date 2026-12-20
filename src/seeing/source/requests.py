"""Exchange the question between scenes with literally identical captions."""

import random
from collections import defaultdict
from dataclasses import dataclass

from ..data import QUESTION
from ..interventions.mixtures import Example, examples

SUFFIX = " Reply with a single integer."
TEXT = (
    "According to the caption, how many shapes are there?",
    "What number of shapes is stated in the caption?",
    "Read the caption. What count does it give?",
)
IMAGE = (
    "According to the picture, how many shapes are there?",
    "What number of shapes is visible in the image?",
    "Look at the picture. What count do you see?",
)


@dataclass(frozen=True)
class Request(Example):
    task: str
    template: int

    @property
    def target(self):
        return self.number if self.task == "text" else self.scene.answer

    @property
    def question(self):
        if self.template < 0:
            return super().question
        prompt = TEXT if self.task == "text" else IMAGE
        return super().question.removesuffix(QUESTION) + prompt[self.template] + SUFFIX


def exchanges(pool, cfg):
    """Draw both directions of every count transition for each wording."""
    rng = random.Random(cfg["assignment_seed"])
    strata = defaultdict(list)
    for row in sorted(pool, key=lambda x: x.scene.id):
        if row.number is not None:
            strata[row.scene.answer, row.number].append(row.scene.id)
    for group in strata.values():
        rng.shuffle(group)
    for i in range(len(TEXT)):
        for low in range(1, 10):
            for n, c in ((low, low + 1), (low + 1, low)):
                for _ in range(cfg["per_direction_template"]):
                    yield strata[c, c].pop(), strata[n, c].pop(), i


def requests(cfg):
    if cfg["method"] not in ("agree", "select") or cfg["mixture"] != "hard":
        raise ValueError("Expected an agree/select arm of the hard mixture")
    pool = examples(cfg)
    tasks = {}
    for aligned, conflict, i in exchanges(pool, cfg):
        text, image = (aligned, conflict) if cfg["method"] == "agree" else (conflict, aligned)
        tasks[text] = ("text", i)
        tasks[image] = ("image", i)
    return [Request(x.scene, x.number, *tasks.get(x.scene.id, ("image", -1))) for x in pool]
