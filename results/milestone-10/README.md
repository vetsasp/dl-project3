# Milestone 10 — Choosing the requested source at inference

**Target:** Dec 20, 2026. **Run date:** Dec 19.
[Protocol](protocol.md) · [Decoder](../../src/seeing/scaffolds/contrast.py) ·
[Training study](../milestone-9/README.md) · [Paired tables](tables.md) · [Raw replies](dev)

**A verification prompt helped clean SFT answer both questions correctly on
248/360 images, up from 66/360 with ordinary decoding.** Visual contrastive
decoding (VCD) got both right on 62/360. The strongest control, a rule that
strips the caption for image questions, reached 319/360. That rule depends on
the known question templates.

![Counting, reading and joint accuracy under five inference rules](comparison.png)

## What worked?

On **clean SFT**, [one fixed instruction](../../src/seeing/scaffolds/prompts.py)
to check the requested source raised image accuracy under off-by-one
misinformation from 22.2% to 74.7%. It repaired 189 of 280 errors and lost
none of the 80 previously correct counts. Success on both questions rose
from 18.3% to 68.9% (+50.6 percentage points, paired 95% interval +46.7 to
+54.4). There was a cost: accuracy on uncaptioned images fell from 92.5%
to 88.3% and read-back fell from 96.1% to 93.9%. With a fixed caption and
one object added, both counts were correct on 72.5% of trials, up from 22.2%.

On **base**, verification also increased joint success (10.8% to 50.6%).
On **hard-conflict SFT** it recovered much less (3.3% to 10.0%). This
checkpoint was trained to answer only image questions. It counted correctly
on 91.1% of near conflicts with verification, but reported the caption
correctly just 13.3% of the time. An instruction to check the source did
little to overcome this preference.

**Routing** with clean SFT reached 88.6% joint success. This is an external
choice of input. It shows what the model can do once the system has already
identified an image question. Routing cannot fix read-back failures because
the caption question remains unchanged. Hard-conflict SFT scored 2.8% on
both questions with routing.

## Why did visual contrast help so little?

VCD improved clean SFT's near-conflict image accuracy by 1.1 points (−0.8 to
+3.1), while joint success changed by −1.1 points (−3.9 to +1.7). The standard
cutoff excluded the first digit of the correct number on **268 of 280** ordinary
near-conflict errors. Widening the cutoff made every target's first digit
eligible, but only 19 of the 280 errors were repaired, and five new ones
appeared. The cutoff limits recovery but does not fully explain the failure.
For 6–10 shapes, clean SFT counted just 1/180 images correctly with ordinary
decoding and with either VCD cutoff, versus 94/180 with verification.

On clean SFT, ordinary generation took 64.2 seconds for 2,160 requests,
verification 66.0 seconds and standard VCD 127.6 seconds. VCD evaluates two
views per request. Timers include decoding and distortion, exclude prompt
encoding and checkpoint loading, and use a fixed order. They are not a
latency benchmark.

These results use one model family, one training seed, synthetic scenes,
one verification instruction and one noise level. Intervals resample whole
development pairs within count transitions. The findings concern this
adaptation of VCD to greedy counting under conflicting text, not general
hallucination performance or all possible distortions. The held-out pairs
remain separate.

## What counts as success?

For each of 360 development images, a caption reports the count in the
other view, one higher or lower. Ask separately for the count in the image
and the number in the caption. **Joint success** requires two different
correct answers on the same input. A second check holds the caption fixed,
adds one object and requires both image counts correct. These ask different
questions: does the answer change with the request, and does it change with
the picture?

The route control strips the caption for image questions. For example,
given nine shapes with “Caption: The image contains 8 shapes,” the model
receives only the plain counting question and image for the first request.
For read-back, the image and caption are both preserved. This rule neither
reads a label nor decides if a claim is false. It has access to the exact
question templates. Its near, far and aligned scores must equal its clean
image accuracy. Its read-back score must equal ordinary decoding's.

## Integration checks

The [smoke run](smoke/summary.json) covers nine image pairs, three policies,
six prompts per image and five decoders including a null control. All 1,620
answers parsed. With both contrast and the cutoff disabled, paired decoding
matched ordinary greedy decoding exactly on 324/324 raw answers. The initial
clean-branch digit gaps were identical across both cutoffs and the null
control. Standard VCD changed 13/108 answers on base, 11 on clean SFT and
five on hard SFT compared with the null. Smoke data test implementation,
not performance. The [CPU check](protocol.md#checks-and-analysis) additionally
compares against an uncached calculation on random weights.

Development produced 25,920 parseable replies. The 6,480 ordinary replies
matched the corresponding Milestone 9 records exactly. Both cutoffs produced
identical first-step clean digit gaps on every input. The audit checks these
equalities against the archives.

## Reproduction

After `make setup`, regenerate and check the tables and plot without a GPU:

```sh
make verify-scaffolds
uv run scripts/plot_scaffolds.py
```

Paid runs require the original [counting adapters](../milestone-4/protocol.md#reproduction)
and the [intervention adapters](../milestone-9/README.md#reproduction).
Use the two manifests from your runs and run sequentially, substituting
the printed directory suffixes:

```sh
make scaffold-smoke
uv run python scripts/audit_scaffolds.py runs/scaffold-smoke-... --manifest runs/interventions.json --reference runs/adapters.json
make scaffold-dev
uv run python scripts/audit_scaffolds.py runs/scaffold-dev-... --manifest runs/interventions.json --reference runs/adapters.json
```

For the recorded runs, both make commands used
`MANIFEST=results/milestone-4/adapters.json INTERVENTIONS=results/milestone-9/adapters.json`.
The runner reloads the appropriate final checkpoint for each model. Raw
outputs and gaps are stored for generated decisions. Routed predictions
are derived from exact image/prompt matches and do not add model calls.

## Run ledger

| Run | Source | App ID | Peak GiB | Generation seconds | Metered USD |
|---|---|---|---:|---:|---:|
| [Smoke](smoke/summary.json) | `00284c4` | `ap-eWRxF5TJSF3YPdqHGbXa7o` | 10.56 | 83.6 | $0.1232 |
| [Development](dev/summary.json) | `00284c4` | `ap-rfz0jPNJl10enba1fIfkYG` | 35.67 | 1,150.4 | $1.6206 |

Both used a single H100. Total before credits: **$1.7438**.
