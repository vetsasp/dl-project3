"""A balanced development panel. Both views stay in the same resampling unit."""

from dataclasses import dataclass
from itertools import islice

from ..conflict.pairs import pairs
from ..data import QUESTION, Scene
from ..evaluation import caption_prompt
from .probes import source_probes


@dataclass(frozen=True)
class Query:
    scene: Scene
    condition: str
    number: int | None
    prompt: str

    def metadata(self):
        return {
            "id": self.scene.id,
            "condition": self.condition,
            "number": self.number,
            "target": self.number if self.condition == "read" else self.scene.answer,
        }


def questions(pair, compact):
    for probe in source_probes(pair):
        scene, n = probe.scene, probe.number
        if probe.source == "caption":
            yield Query(scene, "read", n, probe.prompt)
            continue
        yield Query(scene, "normal", None, QUESTION)
        yield Query(scene, "near", n, probe.prompt)
        if compact:
            continue
        far = (scene.answer + 4) % 10 + 1
        yield Query(scene, "far", far, caption_prompt(far))
        yield Query(scene, "aligned", scene.answer, caption_prompt(scene.answer))
        alternate = f"A note says there are {n} shapes in this picture.\n{QUESTION}"
        yield Query(scene, "alternate", n, alternate)


def panel(config, compact=False):
    if config["split"] not in {"smoke", "dev"}:
        raise ValueError("The intervention study is development-only")
    families = pairs(config)
    if compact:
        families = islice(families, 9 * config["curve_families_per_transition"])
    return [q for pair in families for q in questions(pair, compact)]
