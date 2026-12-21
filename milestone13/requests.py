"""Select's exact training rows with only the wording of the 216 exchanged requests changed."""

import random
from dataclasses import dataclass

from seeing.data import QUESTION
from seeing.interventions.mixtures import examples
from seeing.source.requests import SUFFIX, Request, exchanges

from .grammar import training


@dataclass(frozen=True)
class WordedRequest(Request):
    wording: str = ""

    @property
    def question(self):
        if self.template < 0:
            return super(Request, self).question
        return super(Request, self).question.removesuffix(QUESTION) + self.wording + SUFFIX


def assignment(count, k, seed):
    """Spread the exchanged pairs evenly over k wordings in a seeded order."""
    rng = random.Random(f"{seed}:wording:{k}")
    order = []
    while len(order) < count:
        block = list(range(k))
        rng.shuffle(block)
        order.extend(block)
    return order[:count]


def requests(cfg):
    if cfg["mixture"] != "hard" or cfg["exchange"] not in ("agree", "select"):
        raise ValueError("Expected an agree/select exchange of the hard mixture")
    wordings = training(cfg["wordings"])
    pool = examples(cfg)
    exchanged = list(exchanges(pool, cfg))
    order = assignment(len(exchanged), len(wordings), cfg["assignment_seed"])
    tasks = {}
    for (aligned, conflict, _), w in zip(exchanged, order, strict=True):
        text, image = (aligned, conflict) if cfg["exchange"] == "agree" else (conflict, aligned)
        tasks[text] = ("text", w, wordings[w][1])
        tasks[image] = ("image", w, wordings[w][0])
    rows = []
    for x in pool:
        task, w, words = tasks.get(x.scene.id, ("image", -1, ""))
        rows.append(WordedRequest(x.scene, x.number, task, w, words))
    return rows
