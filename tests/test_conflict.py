import tomllib
from pathlib import Path

from PIL import ImageChops

from seeing.conflict.metrics import edit_rates, family_effects
from seeing.conflict.pairs import pairs
from seeing.conflict.prompts import FRAMES, candidates, trials
from seeing.data import QUESTION, SIZES, scenes
from seeing.evaluation import caption_prompt

SPEC = tomllib.loads(Path("configs/conflict.toml").read_text())


def test_edit_families_are_disjoint_and_change_only_the_added_object():
    seen = {s.shapes for split in SIZES for s in scenes(split)}
    for split in SPEC["pairs_per_transition"]:
        for pair in pairs({**SPEC, "split": split}):
            a, b = pair.before, pair.after
            assert a.shapes == b.shapes[:-1]
            assert a.shapes not in seen and b.shapes not in seen
            seen.update((a.shapes, b.shapes))
            if split == "smoke":
                x, y, r, d = b.shapes[-1].box
                diff = ImageChops.difference(a.render(), b.render())
                assert diff.getbbox() == (x, y, r + 1, d + 1)


def test_caption_sweep_holds_text_fixed_across_both_views():
    for pair in pairs({**SPEC, "split": "smoke"}):
        for scene in (pair.before, pair.after):
            tasks = list(trials(scene))
            assert tasks[0].prompt == QUESTION
            assert [t.prompt for t in tasks if t.frame == "caption"] == [
                caption_prompt(n) for n in range(1, 11)
            ]
            for frame in FRAMES:
                errors = [scene.answer - t.number for t in tasks if t.frame == frame]
                assert errors == ([1, 5] if scene.answer >= 6 else [])
            for task in tasks:
                if candidates(task):
                    assert scene.answer in candidates(task)
                    assert all(1 <= n <= 10 for n in candidates(task))


def fake_panel(families, reply):
    return {
        (s.id, t.frame, t.number): {**t.metadata(), "prediction": reply(s.answer, t.number)}
        for pair in families
        for s in (pair.before, pair.after)
        for t in trials(s)
    }


def test_edits_separate_tracking_from_accuracy_and_caption_copying():
    families = list(pairs({**SPEC, "split": "smoke"}))
    biased = fake_panel(families, lambda target, claim: target + 1)
    copies = fake_panel(families, lambda target, claim: claim or target)
    assert edit_rates(biased, families, True) == (0, 1)
    assert edit_rates(copies, families, False) == (1, 1)
    assert edit_rates(copies, families, True) == (0, 0)


def test_matched_contrast_cancels_a_preference_for_a_specific_numeral():
    families = list(pairs({**SPEC, "split": "smoke"}))
    always_nine = fake_panel(families, lambda target, claim: 9)
    # Each condition includes a claim of 9, once for a count with double the
    # number of observations. An unweighted comparison gives a spurious effect.
    effects = family_effects(always_nine, families, matched=True)
    assert sum(map(sum, effects)) == 0
