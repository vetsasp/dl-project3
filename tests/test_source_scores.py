from seeing.interventions.recipes import config
from seeing.source.panel import families, panel
from seeing.source.scores import paired_delta, per_family


def test_joint_wording_transfer_and_seed_pairing():
    cfg = {**config("conflict"), "split": "smoke"}
    pairs = list(families(cfg))
    rows = {}
    for q in panel(cfg):
        # Correct on the original prompts but always returns the count after rewording.
        pred = q.scene.answer if q.condition.startswith("swap") else q.metadata()["target"]
        rows[q.scene.id, q.condition] = {**q.metadata(), "prediction": pred}
    joint = per_family(rows, pairs, "joint")
    transfer = per_family(rows, pairs, "all_four")
    assert joint == [1] * len(pairs) and transfer == [0] * len(pairs)
    # Opposite effects across seeds cancel before resampling images.
    assert paired_delta(pairs, [joint, transfer], [transfer, joint]) == (0, 0, 0)
