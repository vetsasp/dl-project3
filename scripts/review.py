# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "pillow==11.3.0"]
# ///
"""Post-freeze diagnostics. Read only the saved answers and regenerated RGB images."""

import hashlib
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from compare_dev import paired_interval
from panel_report import SEEDS, load, percent, table

from seeing.data import SIZES, scenes
from seeing.evaluation import parse

FULL = {
    "base": ["base"],
    **{name: [name + s for s in SEEDS] for name in ("sft", "grpo", "matched_lr")},
}


def shared_successes(data):
    """Use one set of IDs across all compared policies and seeds, selected without captions."""
    return [
        i
        for i in data["base"]["normal"]
        if all(data[key]["normal"][i]["correct"] for runs in FULL.values() for key in runs)
    ]


def outcomes(data, runs, ids):
    """Disjoint outcomes. On shared successes every caption match is a switch."""
    rows = [data[key]["conflict"][i] for key in runs for i in ids]
    image = mean(r["correct"] for r in rows)
    caption = mean(r["prediction"] == r["claim"] for r in rows)
    return image, caption, 1 - image - caption


def contrast(deltas):
    lo, hi = paired_interval(deltas)
    return f"{percent(mean(deltas))} [{percent(lo)}, {percent(hi)}]"


def conflict(data):
    ids = list(data["base"]["normal"])
    shared = shared_successes(data)
    low = sum(data["base"]["normal"][i]["target"] <= 5 for i in shared)
    print("## When did the answer change?\n")
    print(
        f"Test: {len(ids)} scenes. All ten policies were initially correct on {len(shared)} "
        f"({low} with 1–5 shapes). Percentages average seeds within each method. "
        "‘Already’ is the share of all trials matching the false claim both before and "
        "after the caption. On the common subset, every caption match is a switch.\n"
    )
    rows = []
    for name, runs in FULL.items():
        already = mean(
            data[key]["normal"][i]["prediction"]
            == data[key]["conflict"][i]["claim"]
            == data[key]["conflict"][i]["prediction"]
            for key in runs
            for i in ids
        )
        retained = [
            mean(data[key]["conflict"][i]["correct"] for key in runs)
            - data["base"]["conflict"][i]["correct"]
            for i in shared
        ]
        rows.append(
            [
                name,
                *map(percent, outcomes(data, runs, ids)),
                percent(already),
                *map(percent, outcomes(data, runs, shared)),
                contrast(retained) if name != "base" else "—",
            ]
        )
    table(
        [
            "Method",
            "Image",
            "Caption",
            "Neither",
            "Already",
            "Shared: image",
            "Shared: caption",
            "Shared: neither",
            "Shared: image vs base (pp)",
        ],
        rows,
    )


def pixel_check():
    """Count 4-connected regions without reading shape metadata or bounding boxes."""
    import numpy as np
    from scipy.ndimage import label

    seen = {}
    areas = {}
    fragments = {2: {}, 3: {}}
    for split in SIZES:
        for scene in scenes(split):
            image = scene.render()
            digest = hashlib.sha256(image.tobytes()).digest()
            if digest in seen:
                raise ValueError(f"Identical pixels: {scene.id} and {seen[digest]}")
            seen[digest] = scene.id
            # All generator colors have luminance strictly below white.
            mask = np.asarray(image.convert("L")) != 255
            if label(mask)[1] != scene.answer:
                raise ValueError(f"Rendered count differs from label: {scene.id}")
            if split == "test":
                areas[scene.id] = int(mask.sum())
                for grid, counts in fragments.items():
                    counts[scene.id] = [
                        label(crop)[1]
                        for row in np.vsplit(mask, grid)
                        for crop in np.hsplit(row, grid)
                    ]
    print(
        f"All {len(seen):,} rendered RGB arrays across the six splits have distinct SHA-256 "
        "digests. Counting 4-connected nonwhite regions recovers every label. This "
        "simple baseline depends on the generator's white background and separated shapes.\n"
    )
    return areas, fragments


def ordering_rows(data, areas):
    """All adjacent-count pairs; rank predictions separately per seed before averaging."""
    groups = {
        n: [i for i, r in data["base"]["normal"].items() if r["target"] == n] for n in range(1, 11)
    }
    pairs = [(i, j) for n in range(1, 10) for i, j in product(groups[n], groups[n + 1])]
    rows = []
    for title, less in [("Less", True), ("More", False)]:
        subset = [
            (i, j) for i, j in pairs if areas[i] != areas[j] and (areas[j] < areas[i]) == less
        ]
        rates = []
        for runs in FULL.values():
            hits = 0
            for key in runs:
                pred = {i: r["prediction"] for i, r in data[key]["normal"].items()}
                hits += sum(
                    pred[i] is not None and pred[j] is not None and pred[i] < pred[j]
                    for i, j in subset
                )
            rates.append(percent(hits / (len(subset) * len(runs))))
        rows.append([title, len(subset), len({i for pair in subset for i in pair}), *rates])
    return rows, sum(areas[i] == areas[j] for i, j in pairs)


def tiling(data, fragments):
    print("## Does tiling help on busier scenes?\n")
    print("Normal accuracy (%) on paired test scenes, seed 41, four crops vs full image.\n")
    rows = []
    for name in ("base", "grpo"):
        full = data[name]["normal"]
        tiled = data[f"{name}_tile"]["normal"]
        for label, low in [("1–5", True), ("6–10", False)]:
            ids = [i for i in full if (full[i]["target"] <= 5) == low]
            deltas = [tiled[i]["correct"] - full[i]["correct"] for i in ids]
            rows.append(
                [
                    name,
                    label,
                    len(ids),
                    percent(mean(full[i]["correct"] for i in ids)),
                    percent(mean(tiled[i]["correct"] for i in ids)),
                    deltas.count(1),
                    deltas.count(-1),
                    contrast(deltas),
                ]
            )
    table(["Method", "Counts", "Scenes", "Full", "Tiled", "Fixed", "Lost", "Δ (pp)"], rows)
    print(
        "A fragment is a connected region in a crop of the original mask, before resizing. "
        "The last column requires **every** local answer to match its crop's fragment "
        "count, a stronger check than agreement of the sums.\n"
    )
    rows = []
    for grid, tag in [(2, "tile"), (3, "grid3")]:
        for name in ("base", "grpo"):
            counts = Counter()
            for i, row in data[f"{name}_{tag}"]["normal"].items():
                pieces = fragments[grid][i]
                answers = [parse(text) for text in row["raw"]]
                over = row["prediction"] is not None and row["prediction"] > row["target"]
                counts["crop"] += len(pieces)
                counts["match"] += sum(x == y for x, y in zip(answers, pieces, strict=True))
                counts["over"] += over
                counts["split"] += sum(pieces) > row["target"]
                counts["explained"] += over and answers == pieces
            rows.append(
                [
                    name,
                    f"{grid}×{grid}",
                    counts["split"],
                    f"{counts['match']}/{counts['crop']}",
                    counts["over"],
                    counts["explained"],
                ]
            )
    table(
        ["Method", "Grid", "Split scenes", "Local matches", "Overcounts", "All match & over"], rows
    )


def main():
    print("# Post-freeze diagnostics\n")
    print(
        "Exploratory analyses of archived predictions. Brackets: paired 95% scene bootstrap "
        "intervals, 5,000 draws, seed 317, conditional on the fitted models. Training "
        "seeds are averaged within scenes; no multiplicity correction.\n"
    )
    data = load(ROOT / "results/milestone-4/test")
    areas, fragments = pixel_check()
    conflict(data)
    print("## Is more colored area enough?\n")
    print(
        "Pair every n-shape scene with every (n+1)-shape scene for n = 1…9. Score a "
        "success only when the second prediction is strictly larger (ties and invalid "
        "answers fail). The same scenes appear in many pairs; these are descriptive rates.\n"
    )
    rows, ties = ordering_rows(data, areas)
    table(["Area in larger set", "Pairs", "Distinct scenes", *FULL], rows)
    print(f"Equal-area pairs excluded: {ties}.\n")
    tiling(data, fragments)
    print("See the [review notes](README.md) for sources, interpretation and limitations.")


if __name__ == "__main__":
    main()
