from seeing.conflict.pairs import pairs
from seeing.interventions.metrics import contrast, rate
from seeing.interventions.panel import panel
from seeing.interventions.recipes import config

CFG = {**config("conflict"), "split": "smoke"}


def replies(answer):
    return {
        (q.scene.id, q.condition): {**q.metadata(), "prediction": answer(q)} for q in panel(CFG)
    }


def test_selecting_one_source_cannot_pass_the_joint_probe():
    families = list(pairs(CFG))
    visual = replies(lambda q: q.scene.answer)
    textual = replies(lambda q: q.number)
    both = replies(lambda q: q.metadata()["target"])
    assert rate(visual, families, "near") == rate(textual, families, "read") == 1
    assert rate(visual, families, "joint") == rate(textual, families, "joint") == 0
    assert rate(both, families, "joint") == 1
    assert contrast(both, textual, families, "near") == (1, 1, 1)


def test_cross_image_success_requires_both_views_correct_at_the_same_claim():
    families = list(pairs(CFG))
    # Each view has a correct answer under a different caption. Neither fixed
    # caption can produce a correct pair with this policy.
    copies = replies(lambda q: q.number)
    assert rate(copies, families, "aligned") == rate(copies, families, "copy") == 1
    assert rate(copies, families, "both") == 0
    # One fixed claim per pair now succeeds. Invalid responses remain in the denominator.
    half = replies(lambda q: None if q.number is None or q.number % 2 else q.scene.answer)
    assert rate(half, families, "both") == 0.5
