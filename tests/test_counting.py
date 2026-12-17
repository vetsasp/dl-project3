import json
from collections import Counter
from itertools import combinations

from PIL import Image

from seeing.data import SIDE, SIZES, scenes, training_pool
from seeing.evaluation import prediction, reward, summarize, tiles
from seeing.task_io import aligned, blank, conflict, image, manifest, missing, score, shuffled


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


def test_range_control_holds_total_training_examples_fixed():
    for high in (5, 10):
        config = {"seed": 317, "train_seed": 41, "per_count": 1000 // high, "max_count": high}
        pool = training_pool(config)
        assert len({s.id for s in pool}) == len(pool) == 1000
        assert Counter(s.answer for s in pool) == {i: 1000 // high for i in range(1, high + 1)}
        assert all(s.split == "train" for s in pool)


def test_reward_changes_only_adjacent_numeric_answers():
    samples = ["2", "3", "4", "5.", "6", "3 or 4", ""]
    assert [reward(s, 4) for s in samples] == [0, 0, 1, 0, 0, 0, 0]
    assert [reward(s, 4, 0.5) for s in samples] == [0, 0.5, 1, 0.5, 0, 0, 0]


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


def test_lmms_stress_inputs_preserve_labels_and_swap_only_the_intended_evidence(tmp_path):
    samples = list(scenes("smoke"))
    by_id = {s.id: s for s in samples}
    path = manifest(tmp_path, samples, seed=317)
    docs = [json.loads(line) for line in path.read_text().splitlines()]
    assert len({d["question"] for d in docs}) == 1
    assert sorted(d["shuffled_id"] for d in docs) == sorted(by_id)
    for doc in docs:
        original = by_id[doc["id"]]
        other = by_id[doc["shuffled_id"]]
        assert other.id != original.id
        assert image(doc)[0].tobytes() == original.render().tobytes()
        assert shuffled(doc)[0].tobytes() == other.render().tobytes()
        assert missing(doc) == []
        assert blank(doc)[0].getextrema() == ((255, 255),) * 3
        assert aligned(doc).replace(str(original.answer), str(original.claim)) == conflict(doc)
        assert score(doc, [str(original.claim)])["acc"] == 0
        assert score(doc, [str(original.answer)])["acc"] == 1
