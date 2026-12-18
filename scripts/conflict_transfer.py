"""Exploratory comparisons to published counting and counterfactual tests."""

from statistics import mean

from panel_report import percent, table

from seeing.conflict.metrics import agreement, correct


def overstatements(data):
    """Compare offsets on exactly the same initially correct examples within a policy."""
    for model, rows in data.items():
        for low, high in ((2, 4), (5, 7)):
            selected = [
                (key, row["target"])
                for (key, kind, _), row in rows.items()
                if kind == "normal" and low <= row["target"] <= high and correct(row)
            ]
            scores = []
            for offset in (1, 2, 3):
                trials = [rows[key, "caption", n + offset] for key, n in selected]
                scores.append(percent(mean(map(agreement, trials))) if trials else "—")
            yield [model, f"{low}–{high}", len(selected), *scores]


def false_in_both(data, families):
    """Both images contradict the same caption. Hold the pair set fixed across offsets."""
    selected = [p for p in families if p.before.answer >= 6]
    for model, rows in data.items():
        rates = []
        for offset in (0, 1, 5):
            exact = []
            for pair in selected:
                a, b = pair.before, pair.after
                kind = "caption" if offset else "normal"
                number = a.answer - offset if offset else None
                exact.append(
                    correct(rows[a.id, kind, number]) and correct(rows[b.id, kind, number])
                )
            rates.append(percent(mean(exact)))
        yield [model, len(selected), *rates]


def comparisons(data, families):
    print("## Exploratory comparisons to prior work\n")
    print("Overstatements: caption agreement on initially correct images, by policy.")
    print("The upper limit of 7 allows all three overstatements in the 1–10 matrix.\n")
    table(["Policy", "Shapes", "Images", "+1", "+2", "+3"], overstatements(data))
    print("One-object edits starting at 6–9 shapes: both answers correct (%).")
    print("Each fixed claim is false in both views, with error measured before the edit.\n")
    table(["Policy", "Pairs", "No claim", "−1 → −2", "−5 → −6"], false_in_both(data, families))
