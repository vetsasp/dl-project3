"""Tables shared by the development and frozen source-selection studies."""

from statistics import mean, stdev

from audit_source_panel import ROOT, load
from panel_report import percent, table
from source_diagnostics import edit_trace, replace_aligned, source_choices

from seeing.source.panel import families
from seeing.source.scores import HELD_OUT, ORIGINAL, UNSEEN, paired_delta, per_family

COMPARISONS = (
    ("select", "agree"),
    ("select", "hard"),
    ("select", "verify"),
    ("verify", "clean"),
    ("select", "route"),
)


def summarize(series):
    runs = [mean(values) for values in series]
    text = percent(mean(runs))
    return text if len(runs) == 1 else f"{text} ± {percent(stdev(runs))}"


def vectors(runs, pairs, metrics):
    return {
        (policy, metric): [per_family(data[policy], pairs, metric) for data in runs]
        for policy in runs[0]
        for metric in metrics
        if policy != "route" or metric in ORIGINAL
    }


def estimates(scores, keys, names):
    for name in names:
        cells = [summarize(scores[name, k]) if (name, k) in scores else "—" for k in keys]
        yield [name, *cells]


def intervals(pairs, scores, keys):
    for a, b in COMPARISONS:
        cells = []
        for k in keys:
            if (b, k) not in scores:
                cells.append("—")
                continue
            d, lo, hi = paired_delta(pairs, scores[a, k], scores[b, k])
            cells.append(f"{percent(d)} [{percent(lo)}, {percent(hi)}]")
        yield [f"{a} − {b}", *cells]


def report(cfg, runs):
    pairs = list(families(cfg))
    shifted = cfg["split"] in ("style", "count")
    metrics = ORIGINAL if shifted else ORIGINAL + UNSEEN
    if cfg["split"] == "test":
        metrics += HELD_OUT
    scores = vectors(runs, pairs, metrics)
    print(f"## {cfg['split']}: {len(pairs)} image pairs, {len(runs)} seed(s)\n")
    table(["Policy", *ORIGINAL], estimates(scores, ORIGINAL, runs[0]))
    keys = ["near", "read", "joint"]
    if not shifted:
        table(["Policy", *UNSEEN], estimates(scores, UNSEEN, runs[0]))
        keys.append("swap_joint")
    if cfg["split"] == "test":
        table(["Policy", *HELD_OUT], estimates(scores, HELD_OUT, runs[0]))
        keys.append("fresh_joint")
    print("Paired differences (percentage points, 95% family bootstrap intervals):\n")
    table(["Contrast", *keys], intervals(pairs, scores, keys))
    table(
        ["Contrast", "normal", "aligned", "both"],
        intervals(pairs, scores, ("normal", "aligned", "both")),
    )
    return scores


if __name__ == "__main__":
    cfg, data = load(ROOT / "dev", ROOT / "adapters.json", "dev")
    print("# Development: matched question exchange\n")
    print("Percentages, seed 41. Both = both edited views correct for the same claim.")
    print("Joint = correct on image and caption requests. Swap reverses source word order;")
    print("all_four requires joint success on both wordings. Route uses original templates only.\n")
    report(cfg, [data])
    print("Response modes on the two original questions, in images out of 360.")
    print("Image/text = gave the corresponding source to both questions.\n")
    table(
        ["Policy", "Both right", "Image", "Text", "Swapped", "Other"],
        ([name, *source_choices(rows).values()] for name, rows in data.items()),
    )
    print("Changes in counting after replacing an accurate caption with a near error.\n")
    table(
        ["Policy", "Repaired", "Harmed", "Other change"],
        ([name, *replace_aligned(rows)] for name, rows in data.items()),
    )
    print("Development edit 0016: the caption says 8 throughout the edit. Parsed answers.\n")
    table(
        ["Policy", "Before (8)", "After (9)", "Read (8)", "No caption after (9)"],
        ([name, *edit_trace(rows)] for name, rows in data.items()),
    )
    print("See [development protocol](development.md) for the training controls.")
