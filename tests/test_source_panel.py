from collections import Counter

from seeing.interventions.panel import panel as earlier
from seeing.interventions.recipes import config
from seeing.source.panel import FRESH, STANDARD, families, panel
from seeing.source.requests import IMAGE, SUFFIX, TEXT


def test_new_prompts_require_source_order_instead_of_a_keyword():
    cfg = {**config("conflict"), "split": "dev"}
    queries = panel(cfg)
    assert [q for q in queries if q.condition in STANDARD] == [
        q for q in earlier(cfg) if q.condition in STANDARD
    ]
    training = {text + SUFFIX for text in TEXT + IMAGE}
    by_id = {(q.scene.id, q.condition): q for q in queries}
    for q in queries:
        if q.condition != "swap_image":
            continue
        other = by_id[q.scene.id, "swap_text"]
        assert q.number == other.number
        assert q.metadata()["target"] == q.scene.answer != other.metadata()["target"] == q.number
        assert Counter(q.prompt.replace(",", "").replace(".", "").split()) == Counter(
            other.prompt.replace(",", "").replace(".", "").split()
        )
        assert all(p.prompt.splitlines()[-1] not in training for p in (q, other))


def test_shifted_pairs_keep_a_single_edit_and_conflicting_claims():
    cfg = {**config("conflict"), **config("confirmation")}
    for split, counts in (("style", range(1, 11)), ("count", range(11, 16))):
        ps = list(families({**cfg, "split": split}))
        assert {s.answer for p in ps for s in (p.before, p.after)} == set(counts)
        for p in ps:
            assert p.before.shapes == p.after.shapes[:-1]
            assert p.before.claim == p.after.answer
            assert p.after.claim == p.before.answer
            assert all((s.kind == "diamond") == (split == "style") for s in p.after.shapes)


def test_reserved_wordings_are_disjoint_and_change_the_target():
    cfg = config("conflict")
    dev = {q.prompt for q in panel({**cfg, "split": "dev"})}
    held = [q for q in panel({**cfg, "split": "test"}) if q.condition in FRESH]
    assert len(held) == 2 * 720
    for q in held:
        assert q.prompt not in dev
        question = q.prompt.splitlines()[-1]
        assert question not in {p + SUFFIX for p in TEXT + IMAGE}
        assert "image" not in question and "caption" not in question
        target = q.metadata()["target"]
        assert target == (q.number if q.condition == "fresh_text" else q.scene.answer)
