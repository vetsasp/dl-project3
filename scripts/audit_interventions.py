"""Check the entire development design against the audited training manifests."""

import argparse
import json
from pathlib import Path

from intervention_source import check_revision

from seeing.evaluation import parse
from seeing.interventions.panel import panel
from seeing.interventions.schedule import settings, snapshots

ROOT = Path("results/milestone-9")
REFERENCE = Path("results/milestone-4/adapters.json")


def read(path):
    return json.loads(path.read_text())


def verify_settings(cfg, manifest, baseline):
    reference = read(Path("results/milestone-4/dev/summary.json"))["config"]
    reference["models"] = {"base": None, **read(baseline)}
    assert cfg == settings(41, read(manifest), reference, cfg["commit"])
    check_revision(cfg["commit"], training=False)


def index(path, queries):
    expected = {(q.scene.id, q.condition): q.metadata() for q in queries}
    assert len(expected) == len(queries)
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"], row["condition"]
            assert key not in rows and key in expected
            assert all(row[k] == v for k, v in expected[key].items())
            assert parse(row["raw"]) == row["prediction"]
            rows[key] = row
    assert rows.keys() == expected.keys()
    return rows


def load(folder=ROOT / "dev", manifest=ROOT / "adapters.json", baseline=REFERENCE):
    summary = read(folder / "summary.json")
    cfg = summary["config"]
    verify_settings(cfg, manifest, baseline)
    panels = {compact: panel(cfg, compact) for compact in (True, False)}
    data = {}
    for key, _, _, compact in snapshots(cfg):
        data[key] = index(folder / f"{key}.jsonl", panels[compact])
        assert summary["seconds"][key] > 0
    assert set(data) == set(summary["seconds"]) == {p.stem for p in folder.glob("*.jsonl")}
    return cfg, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "dev")
    parser.add_argument("--manifest", type=Path, default=ROOT / "adapters.json")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    cfg, data = load(args.folder, args.manifest, args.reference)
    records = [row for panel in data.values() for row in panel.values()]
    print(len(data), "policies/checkpoints,", len(records), "decisions")
    print(sum(row["prediction"] is None for row in records), "invalid answers counted as errors")
