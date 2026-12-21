from collections import Counter

from milestone13.grammar import development, leaks, training
from milestone13.recipes import recipe
from milestone13.requests import requests
from seeing.source.recipes import recipe as source_recipe
from seeing.source.requests import requests as source_requests


def test_training_wordings_avoid_held_out_phrases():
    for name in ("frames", "full"):
        assert leaks(name) == []
    assert len(training("original")) == 3
    assert len(training("frames")) == 12
    assert len(training("full")) == 48
    assert set(training("frames")) < set(training("full"))


def test_development_wordings_are_unseen():
    seen = {q for name in ("original", "frames", "full") for pair in training(name) for q in pair}
    assert not seen & {q for pair in development() for q in pair}


def test_pairs_differ_only_in_source_noun():
    for image, text in training("full") + development():
        assert image != text
        assert len(set(image.split()) ^ set(text.split())) <= 4


def test_arms_keep_selects_rows_and_targets():
    old = source_requests(source_recipe("select", 41))
    for arm in ("select12", "select48", "gselect48"):
        new = requests(recipe(arm, 41))
        assert [r.scene.id for r in new] == [r.scene.id for r in old]
        assert [(r.task, r.target, r.number) for r in new] == [
            (r.task, r.target, r.number) for r in old
        ]
        changed = [r for r in new if r.template >= 0]
        assert len(changed) == 216
        assert Counter(r.task for r in changed) == {"text": 108, "image": 108}


def test_wordings_are_spread_evenly():
    rows = requests(recipe("select12", 41))
    counts = Counter(r.wording for r in rows if r.template >= 0 and r.task == "text")
    assert len(counts) == 12 and set(counts.values()) == {9}


def test_triple_readback_arms():
    for arm in ("select48x3", "select12x3", "select3x3"):
        rows = requests(recipe(arm, 41))
        assert Counter(r.task for r in rows if r.template >= 0) == {"text": 324, "image": 324}
        assert len(rows) == 2000


def test_grpo_arm_matches_hard_grpo_settings():
    cfg = recipe("gselect48", 41)
    assert cfg["objective"] == "grpo" and cfg["group_size"] == 8 and cfg["lr"] == 5e-05


def test_latest_cache_keeps_one_batch():
    from milestone13.cache import Latest

    cache = Latest()
    cache["a"] = 1
    cache["b"] = 2
    assert dict(cache) == {"b": 2}


def test_volume_control_changes_only_the_wordings():
    wide, narrow = (requests(recipe(a, 42)) for a in ("select12x3", "select3x3"))
    assert [(r.scene.id, r.task, r.target) for r in wide] == [
        (r.scene.id, r.task, r.target) for r in narrow
    ]
    used = Counter(r.wording for r in narrow if r.template >= 0)
    assert set(used) == {q for pair in training("original") for q in pair}
    assert set(used.values()) == {108}


def test_fresh_requests_are_not_training_wordings():
    from seeing.source.panel import rephrased

    asked = {q.prompt for q in rephrased(None, 3, confirmation=True)}
    for name in ("original", "frames", "full"):
        for pair in training(name):
            assert not any(q in prompt for q in pair for prompt in asked)
