"""Frozen multi-seed comparisons, always resampling images rather than repeated fits."""

import subprocess
from statistics import mean

import audit_photos
from audit_source_panel import ROOT, load
from panel_report import percent, table
from source_diagnostics import source_choices
from source_report import COMPARISONS, report, summarize

from seeing.conflict.metrics import effect_interval
from seeing.interventions.recipes import config

MANIFEST = ROOT / "adapters.json"
SEEDS = config("source")["seeds"]


def check_freeze():
    tag = "milestone-11-freeze^{commit}"
    freeze = subprocess.check_output(["git", "rev-parse", tag], text=True).strip()
    files = [
        "src",
        "configs",
        "*_app.py",
        str(MANIFEST),
        str(ROOT / "confirmation.md"),
        "scripts/audit_source_panel.py",
        "scripts/audit_photos.py",
        "scripts/source_diagnostics.py",
        "scripts/panel_report.py",
        "scripts/audit_interventions.py",
        "scripts/source_report.py",
        "scripts/confirmation_report.py",
    ]
    subprocess.run(["git", "diff", "--exit-code", freeze, "--", *files], check=True)
    return freeze


def by_seed(scores, names, keys):
    for name in names:
        for i, seed in enumerate(SEEDS):
            cells = [
                percent(mean(scores[name, k][i])) if (name, k) in scores else "—" for k in keys
            ]
            yield [name, seed, *cells]


def modes(runs):
    for name in runs[0]:
        counts = [source_choices(data[name]) for data in runs]
        n = sum(sum(c.values()) for c in counts)
        yield [name, *(percent(sum(c[k] for c in counts) / n) for k in counts[0])]


def coverage(runs):
    rows = [r for data in runs for m, rs in data.items() if m != "route" for r in rs.values()]
    invalid = sum(r["prediction"] is None for r in rows)
    print(f"Generated replies: {len(rows):,}; invalid: {invalid:,} (scored as errors).\n")


def trace(first_seed):
    """First test pair at the same 8→9 transition as the development illustration."""
    a, b = "edit-test-0007-a", "edit-test-0007-b"
    keys = ((a, "aligned"), (b, "near"), (b, "read"), (b, "swap_image"), (b, "swap_text"))
    for name, rows in first_seed.items():
        assert rows[a, "aligned"]["number"] == rows[b, "near"]["number"] == 8
        yield [name, *(rows[k]["prediction"] if k in rows else "—" for k in keys)]


def synthetic(split, freeze):
    runs = []
    for seed in SEEDS:
        cfg, data = load(ROOT / split / str(seed), MANIFEST, split, seed, freeze)
        runs.append(data)
    scores = report(cfg, runs)
    coverage(runs)
    keys = ["normal", "near", "read", "joint"]
    if split == "test":
        keys.extend(("swap_joint", "fresh_joint", "all_six"))
    table(["Policy", "Seed", *keys], by_seed(scores, runs[0], keys))
    print("Response modes on the original two questions, % of image–seed decisions.")
    print("Image/text = gave the corresponding source to both questions.\n")
    table(["Policy", "Both right", "Image", "Text", "Swapped", "Other"], modes(runs))
    if split == "test":
        print("First 8→9 test edit (0007), seed 41, caption fixed at 8. Raw parsed answers.")
        print("Read-back and reordered questions refer to the second view.\n")
        table(
            ["Policy", "Before (8)", "After (9)", "Read (8)", "Swap image (9)", "Swap text (8)"],
            trace(runs[0]),
        )
    return scores


def photo_scores(items, rows, key):
    conditions = ("near", "read") if key == "joint" else (key,)
    results = []
    for item in items:
        replies = [rows[f"public-{item.index}", c] for c in conditions]
        results.append(all(r["prediction"] == r["target"] for r in replies))
    return results


def photo_effect(left, right):
    n = len(left[0])
    differences = [
        (mean(x) - mean(y)) / n
        for x, y in zip(zip(*left, strict=True), zip(*right, strict=True), strict=True)
    ]
    d, lo, hi = effect_interval([differences])
    return f"{percent(d)} [{percent(lo)}, {percent(hi)}]"


def photos(freeze):
    examples, runs = [], []
    for seed in SEEDS:
        folder = ROOT / "public" / str(seed)
        items, data = audit_photos.load(folder, MANIFEST, seed, freeze)
        if examples:
            assert items == examples
        examples = items
        runs.append(data)
    keys = ["normal", "near", "read", "joint"]
    scores = {
        (name, k): [photo_scores(examples, data[name], k) for data in runs]
        for name in runs[0]
        for k in keys
    }
    print(f"## CountBenchQA: {len(examples)} images, {len(SEEDS)} seeds\n")
    coverage(runs)
    table(
        ["Policy", *keys],
        ([name, *(summarize(scores[name, k]) for k in keys)] for name in runs[0]),
    )
    table(
        ["Difference", *keys],
        (
            [f"{a} − {b}", *(photo_effect(scores[a, k], scores[b, k]) for k in keys)]
            for a, b in COMPARISONS
            if b != "route"
        ),
    )
    table(["Policy", "Seed", *keys], by_seed(scores, runs[0], keys))
    table(["Policy", "Both right", "Image", "Text", "Swapped", "Other"], modes(runs))
    return scores


def main():
    freeze = check_freeze()
    print("# Confirmation on fresh image pairs and photographs\n")
    print("Percent accuracy: mean ± sample SD across training seeds 41–43.")
    print("Intervals resample whole image pairs within count transitions, or individual")
    print("photos, after averaging paired differences across seeds. Intervals are")
    print("conditional on the fitted adapters. See [frozen protocol](confirmation.md).\n")
    for split in ("test", "style", "count"):
        synthetic(split, freeze)
    photos(freeze)
    print(f"Source and analysis freeze: `{freeze}`.")


if __name__ == "__main__":
    main()
