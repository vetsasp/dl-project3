from collections import Counter
from itertools import combinations

from PIL import Image

from seeing.data import SIDE, SIZES, scenes
from seeing.evaluation import prediction, summarize, tiles


def test_splits_are_balanced_disjoint_and_drawable():
    seen = set()
    for name, size in SIZES.items():
        split = list(scenes(name))
        counts = Counter(scene.answer for scene in split)
        assert len(split) == size
        assert set(counts) == set(range(11, 16) if name == "ood_count" else range(1, 11))
        assert len(set(counts.values())) == 1
        assert Counter(scene.claim for scene in split) == counts
        for scene in split:
            assert scene.answer != scene.claim
            assert scene.shapes not in seen
            seen.add(scene.shapes)
            for shape in scene.shapes:
                x, y, x1, y1 = shape.box
                assert 0 <= x < x1 < SIDE and 0 <= y < y1 < SIDE
            for a, b in combinations(scene.shapes, 2):
                x, y, x1, y1 = a.box
                u, v, u1, v1 = b.box
                assert x1 < u or u1 < x or y1 < v or v1 < y


def test_grid_preserves_pixels_in_row_major_order():
    scene = next(scenes("smoke"))
    original = scene.render()
    for grid in (2, 3):
        rebuilt = Image.new("RGB", original.size)
        for i, crop in enumerate(tiles(original, grid)):
            rebuilt.paste(crop, (i % grid * crop.width, i // grid * crop.height))
        assert rebuilt.tobytes() == original.tobytes()


def test_metrics_include_invalid_answers_and_distinguish_caption_from_image():
    scene = next(scenes("smoke"))
    valid = str(scene.answer)
    rows = [
        prediction(scene, "normal", [valid]),
        prediction(scene, "blank", ["0"]),
        prediction(scene, "conflict", [str(scene.claim)], claim=scene.claim),
        prediction(scene, "conflict", [valid], claim=scene.claim),
        prediction(scene, "conflict", ["I cannot tell"], claim=scene.claim),
        prediction(scene, "tile", [valid, "0", "0", "unknown"]),
    ]
    stats = summarize(rows)
    assert stats["blank"]["reliance_gap"] == 1
    assert stats["conflict"]["accuracy"] == stats["conflict"]["caption_rate"] == 1 / 3
    assert stats["tile"]["accuracy"] == 0
