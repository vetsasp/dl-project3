# Milestone 13 — Does wording diversity teach source selection? (protocol)

> **Numbering.** This experiment was planned, committed and tagged (`milestone-13-freeze`) as
> milestone 13. The report revision on `main` used that number first, so the results live in
> `results/milestone-15/`. "Milestone 13" below means this experiment.

Written before any milestone-13 training. Owner: Rahim Askarov. Runs on NYU HPC
(A100 80GB, `torch_run.py`, `slurm/run.sbatch`).

## Question

Select learned to answer "count the picture" and "read the caption" correctly on the three
wordings it was trained on, then collapsed on new wordings (18.1% joint on reserved
questions, milestone 11). Is that because it saw too few wordings, or because a small
adapter learns lexical cues whatever the wording set? Does reinforcement learning on the
same data generalize better than supervised training?

## Arms (only one thing changes per arm)

All arms use Select's exact 2,000 rows, order, targets, adapter (rank 8, q/v), learning
rate and 125 steps. Only the wording of the 216 exchanged requests, or the objective, changes.

| Arm | Wordings | Objective | Read-back examples |
|---|---|---|---:|
| `select` (S3, retrained on A100) | 3 originals | SFT | 108 |
| `select12` | 12 frames × 1 noun pair | SFT | 108 |
| `select48` | 12 frames × 4 noun pairs | SFT | 108 |
| `gselect48` | as `select48` | GRPO, reward = requested source | 108 |
| `select48x3` (optional) | as `select48` | SFT | 324 |
| `select12x3` (added after dev panel 1) | as `select12` | SFT | 324 |

Scaffold controls: `verify` (Clean + verification prompt) and `select_verify`
(Select + the same prompt).

Training wordings come from `milestone13/grammar.py`. A unit test checks that
none contains a held-out phrase ("see", "description", "mentioned", "not the",
"use the"), a development frame or noun, or an evaluation question.

## Held-out wordings

- **Development** (selection only): 2 frames × 2 noun pairs never used in training.
- **Test**: Swap and Fresh from milestone 11, plus **sealed wordings** written by Jeet
  without seeing the training grammar. Only their SHA-256 is committed
  (`milestone13/sealed_wordings.sha256`) before training; the file is revealed after the freeze.

## Decision rule (fixed now)

1. Development, seed 41: the winner is the arm with the highest **mean joint success over
   Swap and the four development wordings**, among arms that keep plain counting ≥ 88% and
   true-caption accuracy ≥ 85%.
2. Train the winner and `select` on seeds 42 and 43. Tag `milestone-13-freeze`.
3. Primary test contrast: winner − `select` on mean joint over Swap, Fresh and the sealed
   wordings, three seeds, paired bootstrap. Success: lower bound > 0 and the winner ahead
   on every seed.
4. Everything else (scaling curve, GRPO vs SFT, scaffolds, transfer) is descriptive.

## Amendment after development panel 1 (2026-12-21, before any test run)

Every arm counted the image well on new wordings (about 90%) but rarely read the caption
when asked in new words (18.6–31.7% on `dev0`). GRPO's caption reward fell from 0.85 to
0.39 over training. We therefore added `select12x3` (twelve frames, three times the
read-back examples) and evaluated it with `select48x3`, which the first panel had omitted.
The decision rule above is unchanged and is applied to all development arms.

## Amendment 2 (2026-12-21, after development, before any test run)

**Sealed wordings dropped.** No teammate outside the training work was available to write
them blind, and wordings written now, after development results, would not be blind either.
The primary held-out score on test is therefore the mean joint success over **Swap and
Fresh**, both reserved in milestone 11 and never used for training or selection. The four
development wordings are also scored on test images but reported as secondary, since they
guided selection.

**Winner under the unchanged rule: `select12`.** `select12x3` and `select48x3` had the highest
held-out development scores (34.6% and 33.9%) but true-caption accuracy of 84.4% and 83.9%,
below the 85% guard fixed before training. `select12` (20.8% held-out, 89.7% true-caption)
is the confirmatory arm. `select12x3` is carried to test as a **secondary, descriptive** arm
with the same seeds and test images.

Primary test contrast: `select12` − `select`, mean joint over Swap and Fresh, seeds 41–43,
paired bootstrap over test images within seed. Success: lower bound > 0 and `select12` ahead
on every seed. The same numbers are reported for `select12x3` without a success claim.

## Amendment 3 (2026-12-21, after a failed test attempt, before any test result)

The first test jobs (Slurm 27494972–4) ran out of GPU memory about 13 minutes in, before
writing any result. The evaluator's shared input cache keeps every encoded batch on the
GPU; the test panel is four times the development panel. The evaluator now keeps only the
current batch. Inputs, batches, prompts, adapters and greedy decoding are unchanged, so
predictions are unchanged; only memory use differs. No test output was produced or read
before this change.

## Amendment 4 (2026-12-21, after the confirmation test was read)

**Result under the rule.** `select12` − `select` was +6.9 points [+5.7, +8.1] and positive on
every seed, so the pre-registered test succeeded. Descriptively, `select12x3` − `select` was
+48.5 [+46.0, +51.0].

**Correction to amendment 2.** It said Swap was never used for selection. That is wrong: Swap
was one of the five wordings in the development score that picked the arm. Only its test
images are new. Fresh is the only family unseen in both training and selection, so results
are also reported for Fresh alone.

**Post-hoc control.** `select12x3` changes the number of read-back rows relative to `select12`,
and both the number and the wordings relative to `select`. To separate the two we add
`select3x3`: the rows and targets of `select12x3`, asked in Select's original three wordings,
seeds 41–43, same test panel. It was designed after seeing the test and is exploratory.

**Second correction.** The 720 test images are the ones used for milestone 11's test, not new
images. Select's low Swap and Fresh scores there motivated this study. No milestone-13 arm was
scored on them before the freeze, but they were not new to the authors.

**Intervals.** The rule's interval resampled single images within each seed ([+5.7, +8.1]). The
report uses milestone 11's more conservative method, which averages seeds and resamples edit
pairs within transitions ([+5.6, +8.1]). The conclusion is the same.

## Amendment 5 (2026-12-21, control finished)

`select3x3` reached 52.0% on Swap and Fresh: +35.7 points over `select` and 12.8 below
`select12x3`. Its first seed-41 job (Slurm 27522619, node ga010) stopped in training when the
built-in loss comparison differed by 6.7e-4 against a limit of 1e-4. It wrote no adapter or
score. The identical commit passed on another node (27528362, ga013). Every completed fit in
this study passed the same check with a difference of at most 1.1e-6.

`select12x3` seeds 42 and 43 were submitted twice by accident before the test. The manifest
always takes the newest finished adapter, so the second fits were tested. The first were not.
