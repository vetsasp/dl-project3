# Milestone 13 — Does wording diversity teach source selection? (protocol)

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
