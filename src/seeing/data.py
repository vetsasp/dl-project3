"""Deterministic scene generation shared by training, evaluation and export."""

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw

SIDE = 504  # Both 2x2 and 3x3 crops remain multiples of Qwen's 28-pixel stride.
SIZES = {"smoke": 20, "train": 2000, "dev": 200, "test": 500, "ood_count": 150, "ood_style": 150}
QUESTION = "How many shapes are in this image? Reply with a single integer."


@dataclass(frozen=True)
class Shape:
    kind: str
    color: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class Scene:
    id: str
    split: str
    shapes: tuple[Shape, ...]
    claim: int

    @property
    def answer(self):
        return len(self.shapes)

    def render(self):
        image = Image.new("RGB", (SIDE, SIDE), "white")
        draw = ImageDraw.Draw(image)
        for shape in self.shapes:
            x, y, right, bottom = shape.box
            if shape.kind == "circle":
                draw.ellipse(shape.box, fill=shape.color)
            elif shape.kind == "square":
                draw.rectangle(shape.box, fill=shape.color)
            elif shape.kind == "triangle":
                draw.polygon(
                    [((x + right) // 2, y), (x, bottom), (right, bottom)], fill=shape.color
                )
            else:
                draw.polygon(
                    [
                        ((x + right) // 2, y),
                        (x, (y + bottom) // 2),
                        ((x + right) // 2, bottom),
                        (right, (y + bottom) // 2),
                    ],
                    fill=shape.color,
                )
        return image


def place_shapes(count, rng, novel_style):
    kinds = ["diamond"] if novel_style else ["circle", "square", "triangle"]
    colors = ["#953caa", "#008789"] if novel_style else ["#d43232", "#245cba", "#178847", "#ed8807"]
    shapes = []
    for _ in range(count):
        radius = rng.randint(14, 31)
        for _ in range(500):
            x, y = (rng.randint(6, SIDE - 7 - 2 * radius) for _ in range(2))
            right, bottom = x + 2 * radius, y + 2 * radius
            if all(
                right + 4 < a or bottom + 4 < b or x > c + 4 or y > d + 4
                for a, b, c, d in (s.box for s in shapes)
            ):
                shapes.append(Shape(rng.choice(kinds), rng.choice(colors), (x, y, right, bottom)))
                break
        else:
            raise RuntimeError("Failed to place all objects without overlaps")
    return tuple(shapes)


def scenes(split, seed=317):
    """Balance true counts and incompatible claims in every split."""
    counts = list(range(11, 16) if split == "ood_count" else range(1, 11))
    rng = random.Random(f"{seed}:{split}:labels")
    pairs = []
    for _ in range(SIZES[split] // len(counts)):
        cycle = rng.sample(counts, len(counts))
        pairs.extend(zip(cycle, cycle[1:] + cycle[:1]))
    rng.shuffle(pairs)
    for index, (count, claim) in enumerate(pairs):
        key = f"{split}-{index:05d}"
        shapes = place_shapes(count, random.Random(f"{seed}:{key}"), split == "ood_style")
        yield Scene(key, split, shapes, claim)


def training_pool(config):
    """Keep a deterministic, matched number per label, then shuffle for optimization."""
    pool = list(scenes("train", config["seed"]))
    if "per_count" in config:
        pool = [
            scene
            for n in range(1, config["max_count"] + 1)
            for scene in [s for s in pool if s.answer == n][: config["per_count"]]
        ]
        if len(pool) != config["max_count"] * config["per_count"]:
            raise ValueError("Insufficient examples per count")
    random.Random(config["train_seed"]).shuffle(pool)
    return pool


def export():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SIZES)
    parser.add_argument("--seed", type=int, default=317)
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    root = args.output / args.split
    root.mkdir(parents=True, exist_ok=True)
    with (root / "metadata.jsonl").open("w") as out:
        for scene in scenes(args.split, args.seed):
            name = f"{scene.id}.png"
            scene.render().save(root / name)
            row = dict(
                asdict(scene),
                file_name=name,
                question=QUESTION,
                answer=scene.answer,
                seed=args.seed,
            )
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    export()
