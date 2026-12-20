# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "pillow==11.3.0"]
# ///
"""Check split separation and one-object edits from pixels, without model calls."""

import hashlib
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seeing.conflict.pairs import pairs
from seeing.data import SIZES, scenes
from seeing.source.panel import families


def register(image, seen):
    digest = hashlib.sha256(image.tobytes()).digest()
    assert digest not in seen
    seen.add(digest)


def check(pair, seen):
    a, b = pair.before.render(), pair.after.render()
    register(a, seen)
    register(b, seen)
    foreground = np.asarray(a.convert("L")) != 255
    changed = np.asarray(a.convert("L")) != np.asarray(b.convert("L"))
    assert label(foreground)[1] == pair.before.answer
    assert label(changed)[1] == 1
    assert label(foreground | changed)[1] == pair.after.answer
    assert np.array_equal(np.asarray(a)[foreground], np.asarray(b)[foreground])


if __name__ == "__main__":
    seen = set()
    for split in SIZES:
        for scene in scenes(split):
            register(scene.render(), seen)
    spec = tomllib.loads((ROOT / "configs/conflict.toml").read_text())
    for split in spec["pairs_per_transition"]:
        for pair in pairs({**spec, "split": split}):
            check(pair, seen)
    shifts = tomllib.loads((ROOT / "configs/confirmation.toml").read_text())
    for split in ("style", "count"):
        for pair in families({**spec, **shifts, "split": split}):
            check(pair, seen)
    print(f"{len(seen):,} distinct RGB arrays; every edit adds one connected object")
