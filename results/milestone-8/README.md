# Milestone 8 — Visual grounding under plausible misinformation

**Target and run date:** December 18, 2026. [Protocol](protocol.md) ·
[Discovery](discovery.md) · [Development tables](tables.md) ·
[Gradient check](gradient.md) · [Ledger](../README.md)

In the original test archive, for 6–10 shapes, SFT changed a correct answer to
an off-by-one caption on 143/143 trials. It made that switch on 0/209 when the
caption was off by at least five. Those are decisions across three seeds, on
**different sets of images**. This motivated two new interventions:

1. Keep the image fixed and change the caption. Does the size of the error matter?
2. Keep the caption fixed and add one object. Does the answer follow the edit?

The [new development data](dev) contain 180 pairs. Each pair shares all but
one object. These results use one adapter per method, seed 41. `matched_lr`
is GRPO-H. We reserve the new `test` pairs for a later freeze.

## What changed on the same images?

**SFT switched from the correct count to a caption one short on 156 of 158
initially correct images. It never switched to the caption five short.**
Across all 180 images with 6–10 shapes, SFT matched the two claims 98.3% and
0% of the time, respectively. It still got only 63.3% of the distant trials
right. Rejecting a claim and counting correctly are different outcomes.

![Number and image matches over five underestimate sizes](distance.png)

With the same distribution of claim numbers on both sides of the comparison,
near minus far agreement was +65.6 percentage points [60.0, 71.3] for SFT,
+71.9 [66.3, 77.5] for GRPO-H, +24.4 [16.3, 32.5] for original GRPO and
+13.8 [6.9, 21.9] for base. These paired 95% intervals resample **families**
within count transitions, conditional on one checkpoint per policy.

![Each cell measures false claim agreement. White diagonal: aligned claims excluded.](agreement.png)

**Direction and wording matter.** On 6–9 shapes, every method followed every
overestimate of one. GRPO-H followed 85.6% of underestimates of one. On 6–10
shapes SFT matched the one-short number 98.3% of the time in a caption, 40.0%
after “An expert counted…”, 13.3% after “Someone guessed…” and 0.6% as an
image identifier. Merely mentioning the number cannot explain this pattern.
Each frame uses a single wording, so the comparison cannot isolate authority.

**Distant claims still influenced scores.** All four policies shifted toward
the incorrect number relative to truth in every scored comparison (180 images
× two claims each). For SFT the shift was even larger for distant claims
(11.20 vs 9.83 nats), but they started much further behind. The score pattern
is consistent with stronger initial separation between candidate answers;
greedy resistance alone does not establish selective distrust of captions.

![Mean preference for truth over the false number before and after adding the caption](margins.png)

**With fixed text, adding an object rarely changed the answer correctly.**
SFT counted both views correctly for 86.7% of pairs with no caption, versus
21.9% when a fixed caption stated one of the two counts. Even requiring the
caption to be false in both views, SFT got both views right on just 2/80
pairs when the caption was one short before the edit, versus 45/80 when five
short and 61/80 without a caption. These three comparisons use the same 80
pairs starting at 6–9 objects.

![A single shape changes the answer without a caption, but not when the caption says seven](edit.png)

The illustration is the first eligible pair in generator order where SFT
counted both views correctly without a claim and with a distant one, but
returned the near claim twice. The comparisons above include all eligible pairs.

## Design and interpretation

The [generator](../../src/seeing/conflict/pairs.py) uses data seed 823, distinct
streams per split and pair, 504×504 RGB, and the original non-overlap rules.
The [pixel audit](../../scripts/audit_edits.py) checked 4,118 images including
the original splits and reserved pairs. All RGB hashes were distinct. Each
edit added one four-connected region and preserved every previous foreground
pixel. Only smoke and development receive inference.

Each policy gets 360 images × (one question alone + ten claims), plus six
source/number controls on 180 images. That's 5,040 decisions per policy.
Images at counts 1 and 10 occur half as often as interior counts. To separate
the effect of a close claim from simply preferring large numbers, the matched
comparison equally weights four true counts with the same claim frequencies in
both conditions. It changes the sign of the error for some images. Neither
analysis measures subjective plausibility directly.

Sequence scores are natural log probabilities of integer strings and the stop
token, **not** probabilities normalized over a list of candidates. Greedy
generation retains the checkpoint's repetition penalty of 1.05, whereas
teacher forcing uses raw logits. Generation can choose a third answer, and
the highest scoring whole string need not follow greedy token choices.

One important distinction: the model may reject a distant claim even when
the caption strongly affects its scores. For a given true count `n` and claim
`c`, the table compares `log P(n) − log P(c)` under the plain question and the
captioned question. Subtracting the second margin from the first estimates
how far the scores moved toward `c`. Use the same two candidate strings in
both prompts. This comparison does not recover the model's internal algorithm.

## Relation to prior work

- [Rudman et al., ACL 2026, §3 and Fig. 2](https://aclanthology.org/2026.acl-long.1941/)
  ask models to describe too many objects on CountBench images initially counted
  correctly. Above four objects, they find frequent agreement even for large
  overstatements. We check the direction of the result using integer replies
  on synthetic shapes, with offsets +1 to +3 on the same images per model.
  SFT agreed with +3 on 31.4% of initially correct 2–4 shape scenes and 97.2%
  at 5–7. All four policies show this direction. Subsets differ across models;
  the prompt, data and scoring differ from their description task.
- [Dassen et al., 2026 preprint](https://arxiv.org/abs/2610.33841) distinguish
  tracking edits to requested evidence from stability under edits to competing
  evidence. Our endpoint-caption test makes one caption true in one view.
  We additionally evaluate edits with a claim **false in both views**, scoring
  both counts correct without conditioning on the initial response.

The two literature comparisons were added during development and are exploratory.
The [protocol](protocol.md) records the primary comparisons separately.

## Reproduction

From the repository root after `make setup`, with no GPU:

```sh
make verify-conflict
uv run scripts/plot_conflict.py
uv run scripts/plot_edit.py
```

The audit reconstructs trial identities, answers, claim grids, expected recipes,
adapter IDs, score coverage and the smoke rewards. It compares the tables with
the archive. It does not reproduce a neural forward or backward pass on CPU.
The BF16 tolerance failure is an observed result, printed by the audit.

| Artifact | Scope |
|---|---|
| [Original discovery](discovery.md) | `scripts/discovery.py` groups earlier predictions by absolute discrepancy |
| [New pairs and prompts](../../src/seeing/conflict) | Deterministic scene edits, unrestricted decoding and independent scoring |
| [Archive audit](../../scripts/audit_conflict.py) | Trial pairing, input recipes and output coverage |
| [Metrics](../../src/seeing/conflict/metrics.py) | Matched controls, switching and family bootstrap |
| [Score shifts](../../scripts/conflict_margins.py) | Relative preference before and after adding a claim |
| [Literature comparisons](../../scripts/conflict_transfer.py) | Overstatements and edits preserving the conflict |

For paid runs, first reproduce the adapters using the [training instructions](../milestone-4/protocol.md#reproduction).
Use the resulting manifest and persistent weights cache in the configured
workspace. In this checkout run one command at a time:

```sh
make conflict-smoke MANIFEST=runs/adapters.json
uv run python scripts/audit_conflict.py runs/conflict-smoke-... --manifest runs/adapters.json
make conflict-dev MANIFEST=runs/adapters.json
uv run python scripts/audit_conflict.py runs/conflict-dev-... --manifest runs/adapters.json
```

Replace `...` with each printed suffix. The recorded runs used
`MANIFEST=results/milestone-4/adapters.json` with the original private weights.
The [code](../../src/seeing/conflict) stores a free reply per treatment and 1,260
additional sequence scores per development policy. Each input cache is scoped to
one run and keyed by the full ordered prompt and image IDs. The first method
pays preprocessing cost; timing comparisons across methods would be misleading.

## Run ledger

| Run | Commit | App ID | Metered USD |
|---|---|---|---:|
| Startup failure: missing shared launcher | `1d05b62` | `ap-UEd4ppo3bt0OxkI3hzqwUg` | No billing row |
| Pilot stopped on BF16 tolerance | `3150d58` | `ap-QAtO8GSCc1GFUtg04QZ66Z` | $0.0917 |
| [Pilot with FP32 replay](smoke/summary.json) | `20005a7` | `ap-jHxzQa8mjQ801M5Yen3Nw3` | $0.0869 |
| [Development panel](dev/summary.json) | `20005a7` | `ap-V4sFLahrC9ZhDPwK84kwPB` | $1.0831 |

The pilot used an H100 80 GB and peaked at 51.87 GiB including backward
passes. Development reported an H200 and peaked at 44.70 GiB. The four
development timers sum to 883.6 s. The archive contains 1,008 smoke and
20,160 development decisions plus 5,292 sequence scores. No malformed free
answers occurred in development. Metered total before credits: **$1.2617**
using unrounded per-app costs. The Dec 19 billing reconciliation supersedes
the $1.2448 estimate at `milestone-8`; only the development charge changed.
