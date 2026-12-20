# Milestone 11 — Learning when to give the caption's answer

**Target:** Dec 20, 2026. **Design:** Dec 19–20. **Runs:** Dec 20.
[Question exchange](development.md) · [Confirmation protocol](confirmation.md) ·
[Reproduction commands](reproduction.md)

## Why teach a model to give a wrong count?

On a picture with nine shapes and a caption that says eight, a user might
want to count the shapes or check the caption. The answers should differ.
[Hard-conflict training](../milestone-9/README.md) produced a model that
usually answered nine to both questions. Adding a [verification instruction](../milestone-10/README.md)
helped clean SFT much more than that model. Here we change which questions
get supervised during training.

The distinction follows work on [prompt-induced counting errors](https://aclanthology.org/2026.acl-long.1941/)
and [requested modality control](https://arxiv.org/abs/2610.33841). Dassen
et al. test changes in the requested or competing evidence and train new
modality embeddings or adapters. We use ordinary language, keep the prompt
and target frequencies fixed, and exchange questions between training
scenes. We check both answers on a conflict and count both views of an edit
under fixed text. In our edit check the caption is true for one view and
false for the other, so it does not preserve conflict across views.

## What the comparison controls

| Training example | Hard | Agree | Select |
|---|---:|---:|---:|
| Count without text | 1,000 | 1,000 | 1,000 |
| Count with a true caption | 500 | 392 | 500 |
| Count with an off-by-one caption | 500 | 500 | 392 |
| Read a true caption | 0 | 108 | 0 |
| Read an off-by-one caption | 0 | 0 | 108 |

In Agree, always returning the image count solves every training example.
In Select it fails on exactly 108 (5.4%). The arms use the same images and
claims in the same order. The question changes on 216 images, but the target
changes on only 108. Each count is a target 200 times in each arm. The
comparison tests **where to allocate supervision**. It cannot separate the
effect of conflicting read-back from that of moving 108 image questions to
aligned examples.

## Checks before confirmation

The [two training pilots](pilot) each ran six batches of 16. Agree included
eight caption requests; Select included five, all with a target different
from the image count. Peak allocated memory was 25.40 and 25.45 GiB. The
maximum absolute difference from the model's built-in shifted-label loss
was under 0.00000003. The [training audit](../../scripts/audit_source_training.py)
rebuilds every assignment, checks the labels directly from logged requests
and numbers, and checks batch order, updates and loss comparisons.

The [pixel audit](../../scripts/audit_edits.py) found 4,458 distinct synthetic
RGB arrays across all studies. Every paired edit added one connected region
and preserved the existing foreground. The [photo sampler](../../src/seeing/source/public.py)
excludes all 200 earlier public questions and the corresponding 199 unique
rendered images. Its integration pilot uses eight of those earlier questions.

Across the [six full fits](training), all 750 batches produced updates.
The 15 first-occurrence loss checks per fit differed by at most 2.39×10⁻⁷.
Agree and Select averaged 175.9 and 174.2 training-loop seconds respectively
on an H100. The highest peak allocation was 30.38 GiB. The
[synthetic](smoke) and [photo](photo-smoke) pilots yielded 540 and 120
parseable replies; the latter matched the original public file's metadata.

The first development run lost its client connection after two policies
and was cancelled without saving a panel. We repeated the entire panel
with the same source and settings in detached mode. Subsequent confirmation
jobs print a recovery ID for each seed before waiting for its result.

## Run ledger

Use the commands in [reproduction](reproduction.md). Charges are metered USD
before credits. The [original clean](../milestone-4/adapters.json) and
[seed-41 Hard](../milestone-9/adapters.json) weights are charged to their
original milestones. All training and evaluation jobs run sequentially.

| Run | Commit | App ID | Metered USD |
|---|---|---|---:|
| [Training pilots](pilot) | `f741fbb` | `ap-Ag0CW83Eqf0XTQBe2XmF4M` | $0.0626 |
| [Agree and Select, 41–43](training) | `f741fbb` | `ap-iVqd8PCXlNzbWwH7Y2By2L` | $1.3462 |
| [Synthetic pilot](smoke) | `2c0d872` | `ap-NU05DixAS7uWBrxVURwUQ7` | $0.0626 |
| [Photo pilot](photo-smoke) | `2c0d872` | `ap-AwOHg0Vem6ZCuTyr6x6AAE` | $0.0440 |
| Interrupted development | `2c0d872` | `ap-SmPwaSD3XUv3n4cZmjDu5o` | $0.3021 |
