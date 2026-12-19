# Milestone 10 — Choosing the requested source at inference

**Target:** Dec 20, 2026. **Run date:** Dec 19.
[Protocol](protocol.md) · [Decoder](../../src/seeing/scaffolds/contrast.py) ·
[Prompt controls](../../src/seeing/scaffolds/prompts.py) · [Training study](../milestone-9/README.md)

Training on hard conflicts dramatically improved image accuracy but often
made the model give the image count even when asked about the caption. We
compare two ways to intervene while keeping both sources available:
explicit verification instructions and visual contrastive decoding (VCD).
We also measure what can be achieved by routing the known question templates.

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

## Reproduction

From the root after `make setup`, the saved pilot can be audited without
a GPU:

```sh
uv run python scripts/audit_scaffolds.py results/milestone-10/smoke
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
