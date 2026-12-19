import pytest

from seeing.interventions.recipes import config
from seeing.scaffolds.design import prompts, routed, settings
from seeing.scaffolds.prompts import route

CFG = {**config("conflict"), "split": "smoke"}


def test_route_reuses_only_identical_image_prompt_combinations():
    qs = prompts(CFG, "greedy")
    # Unique opaque answers distinguish even the two views of the same edit.
    answers = {
        (q.scene.id, q.condition): {"raw": str(i), "prediction": i} for i, q in enumerate(qs)
    }
    transformed = routed(CFG, answers)
    for q in qs:
        key = q.scene.id, q.condition
        source = "read" if q.condition == "read" else "normal"
        assert transformed[key]["raw"] == answers[q.scene.id, source]["raw"]
        assert transformed[key]["target"] == q.metadata()["target"]
    with pytest.raises(ValueError, match="Unrecognized"):
        route("Count the objects in both sources.")


def test_verification_is_a_constant_prefix_across_sources():
    direct, verified = prompts(CFG, "greedy"), prompts(CFG, "verify")
    assert direct == prompts(CFG, "vcd") == prompts(CFG, "relaxed")
    prefixes = set()
    for a, b in zip(direct, verified, strict=True):
        assert a.metadata() == b.metadata() and a.scene == b.scene
        assert b.prompt.endswith(a.prompt)
        prefixes.add(b.prompt.removesuffix(a.prompt))
    assert len(prefixes) == 1 and prefixes.pop().strip()
    with pytest.raises(ValueError, match="Only smoke"):
        settings({}, "test", "")
