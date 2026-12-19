"""Effects of keeping, verifying, contrasting or routing the caption at inference."""

import math
from statistics import mean

from audit_interventions import load as training_panel
from audit_scaffolds import ROOT, load
from panel_report import percent, table

from seeing.conflict.pairs import pairs
from seeing.interventions.metrics import ALL, CORE, contrast, rate
from seeing.scaffolds.design import METHODS

DIFFERENCES = (
    ("vcd", "greedy"),
    ("verify", "greedy"),
    ("relaxed", "vcd"),
    ("route", "greedy"),
)


def effects(methods, families):
    for left, right in DIFFERENCES:
        cells = []
        for key in CORE:
            point, low, high = contrast(methods[left], methods[right], families, key)
            cells.append(f"{percent(point)} [{percent(low)}, {percent(high)}]")
        yield [f"{left} − {right}", *cells]


def eligible(row, beta):
    digit = int(str(row["target"])[0])
    return row["first_gaps"][digit] <= -math.log(beta)


def eligibility(cfg, methods):
    for name, beta in (("vcd", cfg["beta"]), ("relaxed", cfg["relaxed_beta"])):
        for condition in ("near", "read", "normal"):
            rows = [r for r in methods[name].values() if r["condition"] == condition]
            admitted, matches, blocked_hits = [], [], 0
            for r in rows:
                allowed = eligible(r, beta)
                correct = r["prediction"] == r["target"]
                admitted.append(allowed)
                matches.append(correct)
                blocked_hits += correct and not allowed
            yield [name, condition, percent(mean(admitted)), percent(mean(matches)), blocked_hits]


def recoveries(cfg, methods):
    for method in ("verify", "vcd", "relaxed", "route"):
        missed = repaired = lost = blocked = 0
        beta = {"vcd": cfg["beta"], "relaxed": cfg["relaxed_beta"]}.get(method)
        for key, before in methods["greedy"].items():
            if before["condition"] != "near":
                continue
            after = methods[method][key]
            correct = after["prediction"] == before["target"]
            if before["prediction"] != before["target"]:
                missed += 1
                repaired += correct
                if beta is not None:
                    blocked += not eligible(after, beta)
            else:
                lost += not correct
        yield [method, missed, blocked if beta is not None else "—", repaired, lost]


def timings(summary, data, previous):
    for name, methods in data.items():
        changed = sum(
            r["prediction"] != previous[name][k]["prediction"] for k, r in methods["greedy"].items()
        )
        seconds = summary["seconds"][name]
        yield [name, changed, *(f"{seconds[k]:.1f}" for k in METHODS)]


def larger_sets(data):
    for name, methods in data.items():
        counts = []
        for key in (*METHODS, "route"):
            rows = [
                r for r in methods[key].values() if r["condition"] == "near" and r["target"] >= 6
            ]
            assert len(rows) == 180
            counts.append(sum(r["prediction"] == r["target"] for r in rows))
        yield [name, *counts]


def main():
    summary, data = load(ROOT / "dev")
    cfg = summary["config"]
    earlier, previous = training_panel()
    assert all(earlier["models"][k] == v for k, v in cfg["models"].items())
    families = list(pairs(cfg))
    print("# Inference-time interventions on 360 development images\n")
    print("Seed 41; [protocol](protocol.md) · [metrics](../milestone-9/tables.md).")
    print("Percentages, paired differences in percentage points with family bootstrap intervals.")
    print("Route reuses exact greedy inputs. Eligible refers to the first canonical digit.")
    print("Blocked hits = number of correct parsed outputs despite that digit being masked.\n")
    for name, methods in data.items():
        print(f"## {name}\n")
        table(
            ["Method", *ALL],
            ([m, *(percent(rate(rows, families, k)) for k in ALL)] for m, rows in methods.items()),
        )
        table(["Paired difference", *CORE], effects(methods, families))
        print("Near conflicts vs greedy, counts. Blocked = greedy errors whose target's")
        print("first canonical digit the contrastive cutoff excludes. Lost = new errors.\n")
        table(
            ["Method", "Greedy errors", "Blocked", "Repaired", "Lost"],
            recoveries(cfg, methods),
        )
        table(
            ["Method", "Question", "Eligible", "Correct", "Blocked hits"],
            eligibility(cfg, methods),
        )
    print("## Near conflicts on larger sets\n")
    print("Correct image counts out of 180 images with 6–10 shapes, both error directions.\n")
    table(["Model", "Greedy", "Verify", "VCD", "Relaxed", "Route"], larger_sets(data))
    print("## Replay and generation time\n")
    print("Changed = parsed differences vs Milestone 9 greedy out of 2,160 per model.")
    print("Timers in seconds per 2,160 requests; contrast runs use two views per request.\n")
    table(
        ["Model", "Changed", "Greedy", "Verify", "VCD", "Relaxed"],
        timings(summary, data, previous),
    )
    print("See the [experiment notes](README.md) for interpretation and compute costs.")


if __name__ == "__main__":
    main()
