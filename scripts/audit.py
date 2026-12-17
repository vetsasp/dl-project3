"""Check saved study outputs against the generator, raw answers and paired controls."""

import argparse
import json
from pathlib import Path
from statistics import mean

from seeing.data import scenes
from seeing.evaluation import parse, summarize


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(folder):
    stats = json.loads((folder / "summary.json").read_text())
    cfg = stats["config"]
    if cfg.get("freeze"):
        manifest = json.loads((folder.parent / "adapters.json").read_text())
        assert all(manifest[k] == v for k, v in cfg["models"].items() if k != "base")
    samples = {s.id: s for s in scenes(cfg["split"], cfg["seed"])}
    expected = set(cfg["models"])
    for model in ("base", "grpo"):
        if model in cfg["models"]:
            expected.add(f"{model}_tile")
            if cfg.get("extra_grid"):
                expected.add(f"{model}_grid3")
    if "benchmark" in cfg:
        expected.update(f"{model}_public" for model in cfg["models"])
    assert set(stats["scores"]) == expected
    references = {}
    raw_ids = set(samples)
    for name, report in stats["scores"].items():
        rows = read(folder / f"{name}.jsonl")
        public = name.endswith("_public")
        pairs = {(r.get("condition"), r["id"]): r for r in rows}
        assert len(pairs) == len(rows)
        for (condition, key), row in pairs.items():
            target = row["target"]
            raw = row["raw"]
            width = (
                cfg["grid"]
                if name.endswith("_tile")
                else cfg.get("extra_grid")
                if name.endswith("_grid3")
                else 1
            )
            assert len(raw) == width**2
            parsed = [parse(t) for t in raw]
            assert row["prediction"] == (sum(parsed) if None not in parsed else None)
            assert row["correct"] == (target == row["prediction"])
            if not public:
                scene = samples[key]
                assert row["split"] == scene.split and target == scene.answer
                assert row["claim"] == {"aligned": target, "conflict": scene.claim}.get(condition)
                if condition == "shuffled":
                    source = row["source_id"]
                    assert source != key and raw == pairs["normal", source]["raw"]
                else:
                    assert row["source_id"] == (None if condition in ("blank", "missing") else key)
        if public:
            assert len(rows) == cfg["benchmark"]["size"]
            assert mean(r["correct"] for r in rows) == report["accuracy"]
            print(name, report["accuracy"])
        else:
            assert summarize(rows) == report["metrics"]
            conditions = {"normal", "aligned", "conflict", "blank", "missing", "shuffled"}
            if name.endswith("_grid3") or name in cfg.get("normal_only", []):
                conditions = {"normal"}
            assert set(report["lmms_accuracy"]) == conditions
            if "shuffled" in conditions:
                assert {pairs["shuffled", key]["source_id"] for key in raw_ids} == raw_ids
                for control in ("blank", "missing"):
                    assert len({tuple(pairs[control, key]["raw"]) for key in raw_ids}) == 1
            assert set(pairs) == {(c, k) for c in report["lmms_accuracy"] for k in samples}
            for c, acc in report["lmms_accuracy"].items():
                assert report["metrics"][c]["accuracy"] == acc
            print(
                name,
                report["lmms_accuracy"],
                "caption:",
                report["metrics"].get("conflict", {}).get("caption_rate"),
            )
        for key, row in pairs.items():
            metadata = (row["target"], row.get("source_id"), row.get("claim"))
            assert references.setdefault(key, metadata) == metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        audit(folder)
