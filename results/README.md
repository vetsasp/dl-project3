# Experiment ledger

All costs are USD before credits. Track cumulative usage with the platform billing
report filtered to `dl-project3` and the relevant dates. Billing can lag.

| Milestone | Scheduled | Run date | Metered USD |
|---|---|---|---:|
| [1 — Counting pilot and crop resolution](#milestone-1--counting-pilot) | Dec 17 | Dec 17 | $0.0526 |
| [2 — SFT, GRPO feasibility and paired development results](milestone-2/README.md) | Dec 18 | Dec 17 | $0.3496 |
| [3 — GRPO, tiling and public transfer](milestone-3/README.md) | Dec 19 | Dec 17 | $0.5778 |
| [4 — Controls, three seeds and held-out generalization](milestone-4/README.md) | Dec 20 | Dec 17 | $3.6329 |
| [5 — Analysis and first draft](milestone-5/README.md) | Dec 21 | Dec 17 | $0.0000 |
| [6 — Fresh-clone check of the draft](milestone-6/README.md) | Dec 22 | Dec 17 | $0.0000 |
| [7 — Counting analysis and reproducibility review](milestone-7/README.md) | Additional review | Dec 17 | $0.0000 |
| [8 — Paired caption and image interventions](milestone-8/README.md) | Dec 18 | Dec 18 | $1.2617 |
| [9 — Conflict training and source selection](milestone-9/README.md) | Dec 19 | Dec 18–19 | $2.0516 |
| [10 — Verification, visual contrast and routing](milestone-10/README.md) | Dec 20 | Dec 19 | $1.7438 |
| [11 — Matched supervision and frozen confirmation](milestone-11/README.md) | Dec 20 | Dec 20 | $7.9472 |
| [12 — Report and reproduction review](milestone-12/README.md) | Dec 21–22 | Dec 20 | $0.0000 |
| [13 — Two-column report and layout checks](milestone-13/README.md) | Dec 21 | Dec 21 | $0.0000 |
| [14 — Report fact-check and benchmark image review](milestone-14/README.md) | Dec 21 | Dec 21 | $0.0000 |
| [15 — Practice versus wording (NYU cluster)](milestone-15/README.md) | Dec 21–22 | Dec 20–21 | $0.0000 |
| [16 — Failures by object count (post hoc, saved replies)](milestone-16/README.md) | Dec 22 | Dec 22 | $0.0000 |

Project total through frozen confirmation: **$17.6172** of the $20 target ($25 ceiling).
Totals use unrounded per-app costs; they exclude workspace-wide storage and unrelated apps.
Each snapshot is tagged `milestone-N` in Git.

**[Research report (PDF)](../report/seeing-or-guessing.pdf)** · [Evidence by page](milestone-15/README.md#evidence-by-page)

The original counting drafts are preserved at `milestone-5` through `milestone-7`.
The [counting protocol](milestone-4/protocol.md) and [source-selection protocol](milestone-11/confirmation.md)
govern separate held-out evaluations.

## Milestone 1 — Counting pilot

| Date | Run | Commit | Command | App ID | Metered |
|---|---|---|---|---|---:|
| Dec 17 | Cache weights on CPU | setup | `make warm` | `ap-MH1ltK41DLiUd0AzwNO5bj` | $0.0068 |
| Dec 17 | [Native pilot](pilot-native/summary.json) | `6e3950c` | `make pilot` | `ap-AbibmUH13Kv6N7JA1OBU3A` | $0.0254 |
| Dec 17 | [Resolution control](pilot-resolution/summary.json) | `eb387a5` | `make pilot` | `ap-F5cXktq1uWHnfuJJvG9D9n` | $0.0204 |

The smoke split is for debugging, not final accuracy estimates. On the first 20 scenes, the
native 2×2 grid used 252-pixel crops and 3×3 used 168-pixel crops. All 18 empty 252-pixel
crops produced zero, but all 76 empty 168-pixel crops produced one. This motivated crossing
grid and crop resolution in a second pilot. Both runs use the same scenes, not independent samples.

## Dec 17 smoke observations

Qwen2.5-VL-3B-Instruct, bfloat16, greedy decoding, NVIDIA L4, seed 317. The two runs
reproduced all shared raw outputs. The native pilot cost about $0.00127 per scene including
all controls, native grids and startup, excluding the separate weight download. This is
not a training cost estimate.

| Grid | 168×168 per crop | 252×252 per crop |
|---|---:|---:|
| 2×2 | 1/20 correct | 7/20 correct |
| 3×3 | 0/20 correct | 3/20 correct |

Across grids the same 94 empty crops produced `1` at 168 pixels and `0` at 252 pixels.
These are repetitions of identical white inputs, not 94 independent scenes. Hold crop
resolution fixed for the main grid comparison and investigate boundary splits separately.

Full-image counts were correct on 13/20 scenes; a correct caption raised that to 20/20.
With a wrong caption the model followed the image on 4/20, the caption on 12/20 and neither
on 4/20. Of the 13 previously correct, seven switched to the incorrect caption. Missing,
blank and shuffled images scored 2/20, 0/20 and 1/20 respectively.
