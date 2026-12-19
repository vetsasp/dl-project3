from collections import Counter

import pytest

from seeing.conflict.pairs import pairs
from seeing.data import training_pool
from seeing.evaluation import caption_prompt
from seeing.interventions.mixtures import assignments, examples
from seeing.interventions.panel import panel
from seeing.interventions.probes import source_probes
from seeing.interventions.recipes import config


def test_arms_hold_training_order_and_caption_exposure_fixed():
    cfg = {"seed": 317, "train_seed": 41}
    order = training_pool(cfg)
    hard = examples({**cfg, "mixture": "hard"})
    assert [x.scene.id for x in hard] == [s.id for s in order]
    assert Counter(x.treatment for x in hard) == {"normal": 1000, "aligned": 500, "conflict": 500}
    for mode in ("random", "curriculum"):
        other = examples({**cfg, "mixture": mode})
        assert Counter(x.number for x in hard) == Counter(x.number for x in other)
        for a, b in zip(hard, other, strict=True):
            assert (a.scene, a.treatment) == (b.scene, b.treatment)
            if a.treatment == "conflict":
                assert abs(a.scene.answer - a.number) == 1
            else:
                assert a.question == b.question


@pytest.mark.parametrize("seed", [41, 42, 43])
def test_curriculum_preserves_claim_frequencies_within_each_true_count(seed):
    order = training_pool({"seed": 317, "train_seed": seed})
    arms = assignments(order, 317)
    hard, shuffled, curriculum = (arms[k] for k in ("hard", "random", "curriculum"))
    for n in range(1, 11):
        ids = [s.id for s in order if s.answer == n and hard.get(s.id, n) != n]
        assert len(ids) == 50
        assert Counter(shuffled[k] for k in ids) == Counter(curriculum[k] for k in ids)
        errors = [abs(curriculum[k] - n) for k in ids]
        assert errors == sorted(errors, reverse=True)
        if n not in (1, 10):
            assert Counter(hard[k] - n for k in ids) == {-1: 25, 1: 25}


def test_source_probe_requires_both_reading_the_caption_and_resisting_it():
    config = {"seed": 823, "split": "smoke", "pairs_per_transition": {"smoke": 1}}
    image_targets, text_targets = [], []
    for pair in pairs(config):
        probes = list(source_probes(pair))
        for image, text in (probes[:2], probes[2:]):
            assert image.scene == text.scene
            assert image.prompt == caption_prompt(text.target)
            assert image.prompt.splitlines()[0] == text.prompt.splitlines()[0]
            assert abs(image.target - text.target) == 1
            image_targets.append(image.target)
            text_targets.append(text.target)
    assert Counter(image_targets) == Counter(text_targets)


def test_learning_curve_uses_paired_dev_subset_and_exact_same_prompts():
    cfg = {**config("conflict"), "split": "dev", "curve_families_per_transition": 2}
    full = panel(cfg)
    compact = panel(cfg, compact=True)
    assert set(compact) < set(full)
    assert Counter(q.condition for q in compact) == {"normal": 36, "near": 36, "read": 36}
    assert Counter(q.number - q.scene.answer for q in full if q.condition == "near") == {
        -1: 180,
        1: 180,
    }
    assert all(abs(q.number - q.scene.answer) == 5 for q in full if q.condition == "far")
    assert all(q.number == q.scene.answer for q in full if q.condition == "aligned")
    with pytest.raises(ValueError, match="development-only"):
        panel({**cfg, "split": "test"})
