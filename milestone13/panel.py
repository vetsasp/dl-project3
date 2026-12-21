"""Milestone-11 requests plus development paraphrases and, on test, sealed wordings."""

import json

from seeing.source.panel import SourceQuery, families
from seeing.source.panel import panel as source_panel
from seeing.source.requests import SUFFIX

from .grammar import development
from .settings import SEALED


def sealed():
    """Wordings written blind by a teammate; committed as a hash before training."""
    data = json.loads(SEALED.read_text())
    return tuple(zip(data["image"], data["text"], strict=True))


def wordings(split):
    found = {f"dev{j}": pair for j, pair in enumerate(development())}
    if split == "test" and SEALED.exists():
        found.update({f"sealed{j}": pair for j, pair in enumerate(sealed())})
    return found


def extra(scene, number, split):
    caption = f"Caption: The image contains {number} shapes.\n"
    for name, (image, text) in wordings(split).items():
        yield SourceQuery(scene, f"{name}_image", number, caption + image + SUFFIX)
        yield SourceQuery(scene, f"{name}_text", number, caption + text + SUFFIX)


def panel(cfg):
    rows = list(source_panel(cfg))
    for q in list(rows):
        if q.condition == "near" and cfg["split"] in ("smoke", "dev", "test"):
            rows.extend(extra(q.scene, q.number, cfg["split"]))
    return rows


__all__ = ["families", "panel", "wordings"]
