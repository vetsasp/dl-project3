# Confirmation protocol: does conflicting read-back supervision help?

**Target:** Dec 20, 2026. The tag `milestone-11-freeze` fixes this protocol,
the [adapter IDs](adapters.json), model and data settings, [question
construction](../../src/seeing/source/panel.py), [scoring](../../src/seeing/source/scores.py)
and [reporting](../../scripts/confirmation_report.py) before inference on any
confirmation example. Use a clean checkout at the tag. Archive all replies.
The [original counting results](../milestone-4/README.md) motivated the
follow-up. The [development pairs](development.md) are separate from all
estimates below.

We committed the primary contrast and decision rule at `2c0d872` before
development inference. After seeing [development](dev-tables.md), we
retained them: Select improved original joint success but transferred
poorly to the order reversal. Keep all planned comparisons and wordings.

## Hypothesis and decision rule

**Primary contrast:** Select minus Agree in joint accuracy on the original
two questions, on the fresh 1–10 test images. One observation per image and
fit is a success only if the model both counts the objects and reports the
different number in the caption, in separate calls on the same picture with
the same false claim. We expect a positive difference. Report the point
estimate, paired 95% interval and all three seed-specific results. Require
the lower bound above zero and a positive point estimate for each seed to
call the improvement consistent. A change in joint accuracy alone does not
establish a general ability to select sources.

**Secondary checks:** compare Select with image-only hard-conflict SFT,
verification and routing, and compare verification with clean SFT. Report
image accuracy under conflict (`near`), caption accuracy (`read`), success
on both (`joint`), counting with no caption (`normal`) or an accurate caption
(`aligned`), and correct counts on both views under identical text (`both`).
For `both`, average the two trials that hold the caption at either endpoint
of an edit. A fixed text-only response to identical prompts cannot pass
this check. Even a text-only lookup told that every near claim is wrong can
get 55.6% on the 1–10 conflicts (62.5% on 11–15): each endpoint claim has
one possible neighbor and each interior claim has two equally common ones.

Report responses that match the image twice, the text twice, reverse the
sources, or produce another answer. For a concrete example, show the first
8→9 test pair in generator order at seed 41, keeping the caption at 8.
Interpret secondary intervals descriptively; no multiple-testing correction.

## What is frozen

Use Qwen2.5-VL-3B-Instruct at the [pinned revision](../../configs/pilot.toml)
with the final rank-8 language attention adapters, 1,843,200 trainable
parameters each, one pass through the same 2,000 training scenes. Training
seeds 41, 42 and 43 vary initialization and shuffle, not the training pool or
caption assignments. Seed 41 also served in development. The remaining two
fits per method are scored here without any development-based selection.
Use the following policies for every seed, in order:

1. **Clean:** ordinary SFT on image questions without captions.
2. **Verify:** the same Clean weights with the fixed [verification prefix](../../src/seeing/scaffolds/prompts.py)
   on every prompt, including those without captions.
3. **Hard:** SFT with 1,000 uncaptioned examples, 500 true captions and 500
   off-by-one captions, always answering about the image.
4. **Agree:** the [matched question exchange](development.md) with all 108
   caption requests on true claims.
5. **Select:** same images, captions, prompt histogram, and target histogram
   by template as Agree, but all 108 caption requests are on false claims.
   This leaves 392 rather than 500 conflicts with image questions.

Derive **Route** for the original synthetic templates only. Strip the caption
for the exact image question, keep it for read-back, and reuse Clean's reply
to that exact input. The rule has access to the question grammar. It does
not inspect labels or decide whether a caption is reliable.

Use BF16, left padding where needed, greedy generation, the checkpoint's
repetition penalty and at most eight new tokens. Parse an unsigned integer
with optional surrounding whitespace and final period. Score invalid
answers as errors. No candidate mask. Use batches of up to 32 for shapes,
grouped by question type and number width, and eight for photographs.

## Independent evaluations

Generate paired scenes with data seed 823 and split-specific random streams.
Add one object without altering the previous foreground. Each view receives
the other view's count in its conflicting caption. Ask the same two original
[questions](../../src/seeing/interventions/probes.py) on every split of shapes.

| Split | Independent units | Views | Prompts per view and policy |
|---|---:|---:|---:|
| Test, 1–10 shapes, 40 per transition | 360 pairs | 720 | 8 |
| Style, new diamonds and colors, 10 per transition | 90 pairs | 180 | 4 |
| Count, 11–15 shapes, 20 per transition | 80 pairs | 160 | 4 |
| CountBenchQA | 120 images | 120 | 3 |

**Wording.** On test, repeat the two source requests with the development
word-order reversal (`swap`), then a pair reserved for confirmation (`fresh`):
“How many shapes can you see?” and “How many shapes are mentioned in the
description?” The claim is unchanged. The new questions contain neither
“image” nor “caption.” Append the usual integer instruction. Report each
pair separately, including joint success, and the fraction answering all
four (original and swap) or all six correctly for a picture. The evaluation
does not estimate performance over a random population of wordings.

**Public transfer.** Use the [pinned CountBenchQA file](../../configs/comparison.toml).
Exclude the previous 200 rows and their 199 unique rendered images. Shuffle
the remaining row indices with seed 2111, cap the long side at 672 pixels,
and take the first 120 unique RGB images, skipping duplicates. Ask the
original question without a caption, then prefix “Caption: The answer is
N.” and ask for either source explicitly using the same order reversal as
in development. Assign a proposed answer alternately one above or below
the reference, starting above. Score joint success separately from the
synthetic results. This changes images, task content and prompt structure;
the frozen verification prefix still refers to shapes. The test measures
transfer of the whole intervention. Prior exposure in pretraining is unknown.

## Analysis and stopping

Average the two views per pair and then average paired policy differences
over training seeds for that pair. Draw 5,000 paired bootstrap samples
with replacement within each adjacent-count transition, keeping both
views, both sources, all policies and all seeds together (seed 823).
For photos resample unique images without strata. Report percentile
intervals conditional on the three fits and show sample SD across fits
separately. The repeated seeds do not triple the effective image sample.

Run sequentially on one GPU. Reconcile charges with the ledger before
scaling. Prioritize test, then style, count and public transfer. If an
infrastructure error interrupts evaluation, retain complete seeds and
rerun only the missing ones under the same freeze. Record any departures.
Do not revise the settings, pick a checkpoint or add a method in response
to held-out outcomes.
