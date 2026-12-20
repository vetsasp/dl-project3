"""Check the disjoint public panel, prompts, target directions and free responses."""

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

from audit_source_panel import ROOT, provenance, read

from seeing.evaluation import parse
from seeing.source.public import CONDITIONS, Item, indices, sample


def check_items(summary, pilot, parquet):
    cfg = summary["config"]
    items = [Item(**row) for row in summary["items"]]
    excluded, order = indices(cfg, 491, pilot)
    assert len(items) == (8 if pilot else cfg["public_size"])
    assert len({x.index for x in items}) == len(items)
    assert not set(excluded).intersection(x.index for x in items)
    ranks = [order.index(x.index) for x in items]
    assert sorted(ranks) == ranks
    hashes = summary["excluded_hashes"]
    if pilot:
        assert not hashes
    else:
        # Two of the original 200 questions have byte-identical photographs.
        assert 0 < len(hashes) <= len(excluded) - 1
    assert len(set(hashes + [x.digest for x in items])) == len(items) + len(hashes)
    for i, item in enumerate(items):
        assert item.question.strip() and re.fullmatch("[a-f0-9]{64}", item.digest)
        assert item.claim == item.count + (1 if i % 2 == 0 else -1)
    if parquet:
        originals, _, rejected = sample(cfg, parquet, pilot=pilot)
        assert [asdict(x) for x in originals] == summary["items"]
        assert rejected == hashes
    return items


def load(folder, manifest, seed, freeze=None, parquet=None):
    pilot = freeze is None
    summary = read(folder / "summary.json")
    cfg = provenance(summary, manifest, "smoke" if pilot else "public", seed, freeze)
    items = check_items(summary, pilot, parquet)
    expected = [x.metadata(c) for c in CONDITIONS for x in items]
    assert {p.stem for p in folder.glob("*.jsonl")} == set(cfg["policies"])
    data = {}
    for name in cfg["policies"]:
        rows = (folder / f"{name}.jsonl").read_text().splitlines()
        replies = {}
        for meta, line in zip(expected, rows, strict=True):
            r = json.loads(line)
            assert r == {**meta, "raw": r["raw"], "prediction": parse(r["raw"])}
            replies[r["id"], r["condition"]] = r
        assert len(replies) == len(expected)
        data[name] = replies
    return items, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "adapters.json")
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--freeze")
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    items, data = load(args.folder, args.manifest, args.seed, args.freeze, args.parquet)
    print(len(items), "photographs,", sum(map(len, data.values())), "decisions")
