# Milestone 5 — Counting analysis and first draft

Target Dec 21, 2026. Prepared Dec 17, 2026. No new model runs or charges.

The [first draft](https://github.com/vetsasp/dl-project3/blob/milestone-5/report/seeing-or-guessing.pdf) uses the frozen Milestone 4
evaluation, with the public transfer and resolution checks from earlier milestones.
The seed-41 five-way comparison and the three-seed training comparison answer
different questions. GRPO-H is the higher-rate follow-up, selected on development
data before the freeze. It is not the model behind the GRPO + tiles row.

| Evidence | Source |
|---|---|
| Fig. 1: conflict examples | `test-00053` and `ood_count-00005`, seed 41 |
| Table 1 and Fig. 2: training | [Main SFT](../milestone-2/sft), [main GRPO](../milestone-3/grpo), [repeats and controls](../milestone-4/training) |
| Table 2 and Fig. 3: tiles | [Test predictions](../milestone-4/test); `test-00004` and `test-00074` illustrate intact and split cases |
| Fig. 4: accuracy and caption matches per count | Test and [count shift](../milestone-4/ood_count); 50 and 30 distinct scenes per count |
| Intervals, shifts and subset analysis | [Paired tables](../milestone-4/tables.md), [protocol](../milestone-4/protocol.md), [public sample](../milestone-3/dev) |

At `milestone-5`, `make report` rebuilds the six-page PDF. The [original figure script](https://github.com/vetsasp/dl-project3/blob/milestone-5/report/figures.py)
prints the predictions for the four selected scenes. `uv run python scripts/diagnose.py`
recomputes the boundary breakdown from the generator and saved predictions.
Figures 1 and 3 are illustrative selections, not random samples. All aggregate
comparisons include every scene in the specified split or subset.

See the [research review](../milestone-7/README.md) for the revised draft.
