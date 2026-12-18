"""Check saved study outputs against the generator, raw answers and paired controls."""

import argparse
import hashlib
import json
import random
import tomllib
from pathlib import Path
from statistics import mean

from seeing.data import scenes
from seeing.evaluation import parse, summarize, tiles


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def public_targets(spec, seed, parquet):
    """Recover the ordered sample; optionally verify targets against the upstream file."""
    indices = random.Random(seed).sample(range(491), spec["size"])
    targets = dict.fromkeys(f"public-{i}" for i in indices)
    if parquet is not None:
        import pyarrow.parquet as pq

        assert hashlib.sha256(parquet.read_bytes()).hexdigest() == spec["sha256"]
        data = pq.read_table(parquet, columns=["number", "image"])
        assert len(data) == 491
        images = set()
        for i in indices:
            targets[f"public-{i}"] = data["number"][i].as_py()
            images.add(hashlib.sha256(data["image"][i].as_py()["bytes"]).digest())
        print(f"CountBenchQA: {len(targets)} questions, {len(images)} distinct image files")
    return targets


def check_panel(folder, cfg, freeze):
    """A self-consistent subset of the frozen panel is still an incomplete archive."""
    split = cfg["split"]
    manifest = json.loads((folder.parent / "adapters.json").read_text())
    assert cfg["cache_inputs"] is True
    if freeze:
        assert folder.name == split
    if split == "dev":
        for name in ("matched_lr42", "matched_lr43"):
            del manifest[name]
    else:
        assert split in {"test", "ood_count", "ood_style"} and cfg["freeze"]
        if freeze:
            assert cfg["commit"] == cfg["freeze"] == freeze
    assert set(cfg["expected"]) == set(manifest)
    if split in {"ood_count", "ood_style"}:
        for name in ("low", "balanced"):
            del manifest[name]
    assert cfg["models"] == {"base": None, **manifest}
    assert cfg["normal_only"] == ["low", "balanced"]
    assert cfg.get("extra_grid") == (3 if split in {"dev", "test"} else None)


def study_header(folder, stats, freeze):
    """Normalize the three historical archive formats before scoring."""
    cfg = stats["config"]
    pilot = tomllib.loads(Path("configs/pilot.toml").read_text())
    for field in ("model", "revision", "seed", "max_new_tokens"):
        assert cfg[field] == pilot[field]
    if "metrics" in stats:
        assert cfg["grids"] == pilot["grids"]
        if "tile_sides" in cfg:
            assert cfg["tile_sides"] == pilot["tile_sides"]
        return {**cfg, "split": "smoke"}, {"predictions": {"metrics": stats["metrics"]}}
    if "scores" not in stats:
        assert cfg["split"] == "dev" and cfg["batch_size"] == pilot["batch_size"]
        return cfg, {key: stats[key] for key in ("base", "sft")}

    spec = tomllib.loads(Path("configs/comparison.toml").read_text())
    assert all(cfg[k] == spec[k] for k in ("grid", "crop_side", "batch_size"))
    expected = set(cfg["models"]) | {"base_tile", "grpo_tile"}
    if "benchmark" in cfg:
        assert cfg["benchmark"] == spec["benchmark"]
        assert cfg["split"] == "dev" and set(cfg["models"]) == {"base", "sft", "grpo"}
        expected.update(f"{model}_public" for model in cfg["models"])
    else:
        check_panel(folder, cfg, freeze)
        if cfg.get("extra_grid"):
            expected.update({"base_grid3", "grpo_grid3"})
    assert set(stats["scores"]) == expected
    return cfg, stats["scores"]


def check_conditions(cfg, name, report, samples, rows, pairs):
    """Require every scene under every scheduled condition, even for the smaller controls."""
    conditions = {"normal", "aligned", "conflict", "blank", "missing", "shuffled"}
    if cfg["split"] == "smoke":
        for grid in cfg["grids"]:
            for side in cfg.get("tile_sides", [None]):
                conditions.add(f"tile_{grid}x{grid}" + (f"_{side}px" if side else ""))
    if name.endswith("_grid3") or name in cfg.get("normal_only", []):
        conditions = {"normal"}
    assert set(pairs) == {(c, k) for c in conditions for k in samples}
    for control in ("blank", "missing"):
        if control in conditions:
            assert len({tuple(pairs[control, key]["raw"]) for key in samples}) == 1
    assert summarize(rows) == report["metrics"]
    if cfg["split"] != "smoke":
        assert report["lmms_accuracy"] == {c: report["metrics"][c]["accuracy"] for c in conditions}


def audit(folder, freeze=None, parquet=None):
    stats = json.loads((folder / "summary.json").read_text())
    cfg, scores = study_header(folder, stats, freeze)
    assert {p.stem for p in folder.glob("*.jsonl")} == set(scores)
    if "benchmark" in cfg:
        targets = public_targets(cfg["benchmark"], cfg["seed"], parquet)
    samples = {s.id: s for s in scenes(cfg["split"], cfg["seed"])}
    order = random.Random(cfg["seed"]).sample(list(samples), len(samples))
    shuffled = dict(zip(order, order[1:] + order[:1], strict=True))
    references = {}
    n = 0
    for name, report in scores.items():
        rows = read(folder / f"{name}.jsonl")
        n += len(rows)
        public = name.endswith("_public")
        pairs = {(r.get("condition"), r["id"]): r for r in rows}
        assert len(pairs) == len(rows)
        grid = 1
        if name.endswith("_tile"):
            grid = cfg["grid"]
        elif name.endswith("_grid3"):
            grid = cfg["extra_grid"]
        for (condition, key), row in pairs.items():
            target = row["target"]
            raw = row["raw"]
            width = grid
            if cfg["split"] == "smoke" and condition.startswith("tile_"):
                width = int(condition.split("_")[1].split("x")[0])
                if "tile_sides" in cfg:
                    crops = tiles(samples[key].render(), width)
                    assert row["empty"] == [c.getextrema() == ((255, 255),) * 3 for c in crops]
            assert len(raw) == width**2
            parsed = [parse(t) for t in raw]
            assert row["prediction"] == (sum(parsed) if None not in parsed else None)
            assert row["correct"] == (target == row["prediction"])
            if public:
                assert condition is None
                if parquet is not None:
                    assert target == targets[key]
            else:
                scene = samples[key]
                assert row["split"] == scene.split and target == scene.answer
                assert row["claim"] == {"aligned": target, "conflict": scene.claim}.get(condition)
                if condition == "shuffled":
                    source = row["source_id"]
                    assert source == shuffled[key] and raw == pairs["normal", source]["raw"]
                else:
                    assert row["source_id"] == (None if condition in ("blank", "missing") else key)
        if public:
            assert [r["id"] for r in rows] == list(targets)
            assert mean(r["correct"] for r in rows) == report["accuracy"]
            print(name, report["accuracy"])
        else:
            check_conditions(cfg, name, report, samples, rows, pairs)
        for key, row in pairs.items():
            metadata = (row["target"], row.get("source_id"), row.get("claim"))
            assert references.setdefault(key, metadata) == metadata
    print(f"{folder}: verified {n:,} records ({stats['gpu']})")
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--freeze", help="Require the original held-out execution commit")
    parser.add_argument("--parquet", type=Path, help="Check public labels against CountBenchQA")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization; checks require assertions")
    total = sum(audit(folder, args.freeze, args.parquet) for folder in args.folders)
    print(f"Verified {total:,} records")
