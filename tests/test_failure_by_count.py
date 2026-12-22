import importlib.util
from pathlib import Path

import pytest

from seeing.conflict.metrics import effect_interval

PATH = Path(__file__).resolve().parents[1] / "scripts" / "failure_by_count.py"
spec = importlib.util.spec_from_file_location("failure_by_count", PATH)
failure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(failure)


def toy_counts():
    # Two pairs per transition 1->2 ... 9->10, as in the edit splits.
    counts = {}
    for i in range(18):
        a = 1 + i % 9
        counts[f"edit-test-{i:04d}-a"], counts[f"edit-test-{i:04d}-b"] = a, a + 1
    return counts


def test_bin_weights_reproduce_plain_accuracy():
    counts = toy_counts()
    values = {i: float(n % 2) for i, n in counts.items()}  # correct on odd counts only
    edits = failure.pairs(counts)
    stats = failure.statistics(failure.groups(counts))
    for name, members in failure.groups(counts).items():
        direct = sum(values[i] for i in members) / len(members)
        point, _, _ = effect_interval(failure.strata(values, edits, stats[name]))
        assert point == pytest.approx(direct)


def test_claim_sets_hold_the_claim_fixed():
    counts = toy_counts()
    sets = failure.groups(counts)
    assert len(sets["claim above"]) == len(sets["claim below"])
    above = sorted(counts[i] + 1 for i in sets["claim above"])
    below = sorted(counts[i] - 1 for i in sets["claim below"])
    assert above == below == sorted(list(failure.CLAIMS) * 2)


def test_constant_accuracy_has_zero_width_interval():
    counts = toy_counts()
    values = dict.fromkeys(counts, 1.0)
    edits = failure.pairs(counts)
    stats = failure.statistics(failure.groups(counts))
    assert effect_interval(failure.strata(values, edits, stats["7-10"])) == pytest.approx(
        (1.0, 1.0, 1.0)
    )
    gap = effect_interval(failure.strata(values, edits, stats["above minus below"]))
    assert gap == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)


def test_rejects_views_that_are_not_one_object_apart():
    with pytest.raises(ValueError):
        failure.pairs({"edit-test-0000-a": 3, "edit-test-0000-b": 5})
