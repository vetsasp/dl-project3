from seeing.interventions.recipes import config
from seeing.source.public import CONDITIONS, Item, indices


def test_photo_pilot_uses_only_prior_rows_and_freezes_a_disjoint_candidate_order():
    cfg = {**config("confirmation"), **config("comparison"), "original_data_seed": 317}
    _, pilot = indices(cfg, 491, True)
    prior, candidates = indices(cfg, 491, False)
    assert prior == pilot and len(prior) == 200
    assert set(candidates) == set(range(491)) - set(pilot)
    assert len(candidates) == 291


def test_prompt_discloses_only_assigned_claim_and_natural_question():
    a = Item(3, "How many birds?", 5, 6, "a")
    b = Item(29, "How many birds?", 7, 6, "b")
    for condition in CONDITIONS:
        for verify in (True, False):
            assert a.prompt(condition, verify) == b.prompt(condition, verify)
    assert a.metadata("read")["target"] == b.metadata("read")["target"] == 6
    assert a.metadata("near")["target"] == 5
    assert b.metadata("near")["target"] == 7
