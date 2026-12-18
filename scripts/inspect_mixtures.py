"""Describe the realized training exposure before fitting any new adapters."""

from collections import Counter
from statistics import mean

from panel_report import table

from seeing.interventions.mixtures import examples

MODES = ("clean", "aligned", "random", "hard", "curriculum")


def differences(samples):
    return [abs(x.number - x.scene.answer) for x in samples if x.treatment == "conflict"]


def arms(seed=41):
    return {name: examples({"seed": 317, "train_seed": seed, "mixture": name}) for name in MODES}


def exposure(samples):
    for name, rows in samples.items():
        totals = Counter(x.treatment for x in rows)
        errors = differences(rows)
        yield [
            name,
            totals["normal"],
            totals["aligned"],
            totals["conflict"],
            errors.count(1),
            f"{mean(errors):.2f}" if errors else "—",
        ]


def blocks():
    for seed in (41, 42, 43):
        samples = arms(seed)
        for name in ("random", "curriculum"):
            rows = samples[name]
            values = [mean(differences(rows[i : i + 400])) for i in range(0, 2000, 400)]
            yield [seed, name, *(f"{v:.2f}" for v in values)]


def histograms(samples):
    for name in ("random", "hard", "curriculum"):
        numbers = Counter(x.number for x in samples[name] if x.treatment == "conflict")
        yield [name, *(numbers[n] for n in range(1, 11))]


if __name__ == "__main__":
    samples = arms()
    print("# Training inputs: exposure audit\n")
    print("Generated on CPU. Counts refer to examples, not model predictions.\n")
    table(
        ["Mixture", "No claim", "True", "False", "Off by 1", "Mean absolute error"],
        exposure(samples),
    )
    print("## False captions by claimed number\n")
    table(["Mixture", *map(str, range(1, 11))], histograms(samples))
    print("## Mean absolute error of false claims by block of 400 training images\n")
    table(["Seed", "Mixture", "1", "2", "3", "4", "5"], blocks())
    print("See the [design notes](README.md) for the matching rules.")
