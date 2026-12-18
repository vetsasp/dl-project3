# Milestone 7 — V1 research review

**Requested and performed:** Dec 17, 2026. **Starting point:** `milestone-6`
(`6e0576a`). **Review cost:** $0.0000. [Working draft](../../report/seeing-or-guessing.pdf)
· [Post-hoc tables](tables.md) · [Original comparisons](../milestone-4/tables.md)
· [Ledger](../README.md)

The review checked the project against the course rubric and the initial study
plan. The evaluation remains the one run at `milestone-4-freeze` (`e049487`).
All additional analyses below are exploratory. We used the archived predictions
without selecting new checkpoints, tuning on test outcomes or running new inference.

## What changed and why

- **Question and prior work.** The report now connects the two main interventions
  to work on conflicting evidence and spatial counting. We checked the 98.4% and
  96.2% figures in [Reason-RFT, Table 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/08d70284b013c03ba89cd2b642bc864b-Paper-Conference.pdf).
  Those are Qwen2-VL-2B results on CLEVR-Math. Our single-integer task tests
  whether the direction of that result transfers; it does not reproduce the full
  arithmetic task, reasoning format or training budget.
- **Scope.** We concentrated on counting rather than adding spatial and ordinal-color
  tasks. This allows one constant question, balanced targets, three seeds for the
  main training methods and separate count and style shifts.
  The model conclusions are limited to this task and backbone. The proposed
  five-way comparison, reward, count-range and grid controls are in the
  [protocol](../milestone-4/protocol.md). GRPO-H is the development-motivated
  learning-rate follow-up. Original GRPO remains the tiled and public comparison.
- **Fairness and compute.** The six-page report mistakenly grouped held-out
  evaluation with H100 training. The launcher requested and billing recorded H100, but the
  [test](../milestone-4/test/summary.json), [count](../milestone-4/ood_count/summary.json)
  and [style](../milestone-4/ood_style/summary.json) logs all report **H200**.
  Training and development logs report H100 80 GB, pilots L4. The revision shows
  actual update counts (GRPO-H skipped 2–3 batches), matched data, differing
  rollout budgets and uncached development timings. Timings are observations,
  not controlled speed benchmarks.
- **Scoring.** The uncaptioned question is constant. A known wrong caption rules
  out one target. The [pinned generation settings](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/generation_config.json)
  include a repetition penalty of 1.05 for greedy evaluation; GRPO sampled the
  current policy without it. Matching a caption and changing to its number are
  different measurements. A tiled result is a sum, with an extra crop instruction
  in caption trials.

## New checks on the same scenes

1. **Label and split audit.** SHA-256 on the rendered RGB arrays found 3,020
   distinct images across all six splits. A four-connected component count on
   nonwhite pixels recovered every label independently of shape metadata. This
   is also a perfect task-specific baseline: separated shapes on white are much
   easier to segment than objects in natural photographs.
2. **Caption switches (Fig. 4).** On 22/500 scenes the base already gave the
   false claim before seeing it. Intersecting normal successes across *all ten*
   Table 1 policies gives 260 scenes, of which 212 have 1–5 objects. On this
   common set, SFT and GRPO-H each retained 67.6% accuracy, versus 46.5% for
   base and 49.4% for GRPO. This is a selected, easier subset. The earlier
   [per-seed comparison](../milestone-4/tables.md#test) used base, SFT and
   original GRPO only, so its seed-41 denominator is 261.
3. **Foreground area (Fig. 5).** Of 22,500 adjacent-count pairs, 5,819 put more
   objects in less colored area. SFT ordered 91.5% of those pairs correctly.
   A nondecreasing function of total foreground area alone would get zero;
   other visual shortcuts remain possible. Pairs reuse scenes. The illustrations
   are the largest five-shape foreground (`test-00422`) and smallest six-shape
   foreground (`test-00340`), selected by pixels, not answers.
4. **Crowded scenes and cuts (Fig. 3).** On 6–10 objects the base 2×2 grid fixed
   54 errors and lost 55 correct answers. The overall decline was concentrated
   on 1–5 shapes. In 180/264 base overcounts every local answer agreed with the
   number of foreground fragments in its crop. A cut can therefore make an exact
   local count incompatible with an exact global sum. Grid positions were fixed,
   not randomized.

The [original examples and training curves](../milestone-5/README.md) remain
Figures 1–3. Figure 6 is the previous per-count Figure 4. The
[figure script](../../report/figures.py) now derives both main tables, the
conflict plot and the ordering table from archived runs. The revised discussion
also includes the previously tabulated style-shift conflict gain and distinguishes
full-image from tiled results on 11–15 objects.

## Verification and reproduction

From a full clone at `milestone-7` with [the documented dependencies](../../README.md):

```sh
make setup
make verify
make report
```

`make verify` runs `make check`, compares experiment files and adapter IDs to
the freeze, checks the 12 training runs and the feasibility run
(112,160 sampled GRPO rewards), and rescores 87,760 archived evaluation records.
The count includes repeated development evaluations, 600 public records and
64,400 held-out records. It checks the exact shuffled permutation, public sample
IDs, group variation and update decisions, and compares the regenerated
`make -s report-panel` and `make -s review` tables byte for byte. In separate
negative checks, swapped shuffle sources with identical predictions, a dropped
seed, a changed learning rate and redistributed per-step mixed-group totals all
failed verification.

For an additional independent comparison to the public labels, we downloaded
the [pinned file](https://huggingface.co/datasets/vikhyatk/CountBenchQA/resolve/76d600309e9d6147bd3713b4cd431518ac1206c8/data/test-00000-of-00001.parquet)
outside Git. Pass its local path as follows:

```sh
uv run --with pyarrow==21.0.0 python scripts/audit.py results/milestone-3/dev \
    --parquet /path/to/test-00000-of-00001.parquet
```

The file digest, 200 sampled indices and all three sets of targets matched.
Rows 162 and 370 ask different questions of the same image. The reported
intervals resample questions. Both rows were wrong for all three models, so
neither contributes a nonzero paired difference.

**Billing:** a platform billing report for Dec 17, broken down by resource, filtered to
the 13 project app IDs, summed to $4.61300663 before credits at review time. The
cumulative ledger rounds this to **$4.6130**.

## Reproducibility of the archived V1 draft

On Dec 17 a fresh clone of `c9ff767` passed the three commands above with
uv 0.13.9, Python 3.12.13 and TeX Live 2026 (pdfTeX 1.40.29). Lint, formatting,
all six tests, the archive checks and both table comparisons passed. Rebuilding
left the checkout clean and produced the same PDF byte for byte. We inspected all
seven rendered pages, verified embedded fonts and checked the clickable GitHub
URL on page one. The LaTeX log had no warnings or overfull boxes.

**Archived draft at `milestone-7`:** [report/seeing-or-guessing.pdf](https://github.com/vetsasp/dl-project3/blob/milestone-7/report/seeing-or-guessing.pdf)
(305,120 bytes, seven pages including citations). SHA-256:
`04cbe38d331348a245f8225794d61b1640211b11d1d5edd8cf7f59c2a06eba84`.

**Current working draft:** [report/seeing-or-guessing.pdf](../../report/seeing-or-guessing.pdf)
(305,329 bytes, seven pages). SHA-256:
`f756d1c3c5c1b35c1603bd14df1f1576aaa1be370a1ec8279395eca1526398b5`.
This revision labels the draft V1 and removes platform names and initial-plan
attribution from the repository documentation. No results or analysis changed.

Research is ongoing. Open questions include how caption phrasing changes the
results, whether moving crop boundaries changes the errors, and how far the
findings extend beyond synthetic counting.
