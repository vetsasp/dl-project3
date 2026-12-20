from collections import Counter

from seeing.interventions.mixtures import examples
from seeing.interventions.probes import READ_BACK
from seeing.source.recipes import recipe
from seeing.source.requests import requests


def test_question_exchange_changes_evidence_without_changing_marginals():
    for seed in (41, 42, 43):
        cfg = recipe("agree", seed)
        original = examples(cfg)
        agree, select = requests(cfg), requests(recipe("select", seed))
        assert Counter(x.question for x in agree) == Counter(x.question for x in select)
        assert Counter((x.task, x.template, x.target) for x in agree) == Counter(
            (x.task, x.template, x.target) for x in select
        )
        assert sum(a.question != b.question for a, b in zip(agree, select, strict=True)) == 216
        for rows, kind in ((agree, "aligned"), (select, "conflict")):
            reads = [x for x in rows if x.task == "text"]
            assert len(reads) == 108 and all(x.treatment == kind for x in reads)
            assert all(x.number == x.target and READ_BACK not in x.question for x in reads)
            assert Counter(x.target for x in rows) == {n: 200 for n in range(1, 11)}
            for x, y in zip(original, rows, strict=True):
                assert (x.scene, x.number) == (y.scene, y.number)
                if y.task == "image":
                    assert y.target == x.scene.answer
                if y.template == -1:
                    assert y.question == x.question


def test_selected_scenes_are_fixed_across_shuffles():
    def assignment(seed):
        return {
            x.scene.id: (x.task, x.template, x.number, x.target)
            for x in requests(recipe("select", seed))
        }

    assert assignment(41) == assignment(42) == assignment(43)
