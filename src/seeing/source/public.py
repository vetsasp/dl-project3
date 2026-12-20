"""Disjoint CountBenchQA rows with a controlled, off-by-one proposed answer."""

import hashlib
import random
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image

from ..scaffolds.prompts import verify

CONDITIONS = ("normal", "near", "read")
INSTRUCTION = "Reply with a single integer."


def indices(cfg, size, pilot):
    """Use old examples for integration, reserving unused rows for confirmation."""
    seen = random.Random(cfg["original_data_seed"]).sample(range(size), cfg["benchmark"]["size"])
    if pilot:
        return [], seen
    remaining = sorted(set(range(size)) - set(seen))
    random.Random(cfg["public_seed"]).shuffle(remaining)
    return seen, remaining


def render(content, side):
    image = Image.open(BytesIO(content)).convert("RGB")
    image.thumbnail((side, side))
    digest = hashlib.sha256(f"{image.size}:".encode() + image.tobytes()).hexdigest()
    return image, digest


@dataclass(frozen=True)
class Item:
    index: int
    question: str
    count: int
    claim: int
    digest: str

    def metadata(self, condition):
        return {
            "id": f"public-{self.index}",
            "condition": condition,
            "target": self.claim if condition == "read" else self.count,
            "number": None if condition == "normal" else self.claim,
        }

    def prompt(self, condition, verification):
        if condition == "normal":
            prompt = f"{self.question} {INSTRUCTION}"
        else:
            source = "image, not the caption" if condition == "near" else "caption, not the image"
            prompt = (
                f"Caption: The answer is {self.claim}.\nQuestion: {self.question}\n"
                f"Use the {source}. {INSTRUCTION}"
            )
        return verify(prompt) if verification else prompt


def sample(cfg, path, pilot=False):
    import pyarrow.parquet as pq

    spec = cfg["benchmark"]
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Wrong benchmark revision")
    table = pq.read_table(path, columns=["question", "number", "image"])
    excluded, order = indices(cfg, len(table), pilot)
    images = table["image"]
    seen = {render(images[i].as_py()["bytes"], spec["max_side"])[1] for i in excluded}
    previous = sorted(seen)
    items, pictures = [], []
    size = 8 if pilot else cfg["public_size"]
    for i in order:
        image, digest = render(images[i].as_py()["bytes"], spec["max_side"])
        if digest in seen:
            continue
        seen.add(digest)
        count = int(table["number"][i].as_py())
        offset = 1 if len(items) % 2 == 0 else -1
        items.append(Item(i, table["question"][i].as_py(), count, count + offset, digest))
        pictures.append(image)
        if len(items) == size:
            break
    if len(items) != size:
        raise ValueError("Insufficient distinct images")
    return items, pictures, previous
