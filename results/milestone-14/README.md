# Milestone 14 — Report fact-check

**Target and review:** Dec 21, 2026. **Report commit:** `0c6f19b`.
**Additional compute charges:** $0.00. [Six-page report](../../report/seeing-or-guessing.pdf) ·
[LaTeX](../../report/main.tex) · [Run ledger](../README.md)

The archived replies support the reported results. On 720 images, Select
passed both requests on 532, 543 and 606 images for seeds 41–43; Agree
passed on 42, 37 and 32. The paired gain was **72.7 percentage points**
(95% interval 69.8–75.5). It shrank under rewording and reversed on larger
counts. The corrections concern the benchmark images, comparison baselines
and descriptions of the methods.

## Evidence by page

| PDF page | Evidence |
|---|---|
| 1 | [Figure 1 selection rule](../milestone-11/confirmation.md#hypothesis-and-decision-rule), [example replies](../milestone-11/tables.md), [exploratory overstatement comparison](../milestone-8/tables.md#exploratory-comparisons-to-prior-work), [pixel checks](../../scripts/audit_edits.py). |
| 2 | [Training and scoring](../milestone-4/protocol.md), [gradient comparison](../milestone-8/gradient.md), Table 1: [original results](../milestone-4/tables.md), [crop counts](../milestone-7/tables.md), [caption discovery](../milestone-8/discovery.md). |
| 3 | Figure 2: [caption sweep, likelihoods and cue controls](../milestone-8/tables.md). Tables 2–3: [training mixtures](../milestone-9/tables.md) and [inference methods](../milestone-10/tables.md). |
| 4 | [Decoding diagnostics](../milestone-10/dev), Table 4: [question assignments](../milestone-11/development.md), [training logs](../milestone-11/training), [development scores](../milestone-11/dev-tables.md), [frozen protocol](../milestone-11/confirmation.md), [paired estimates](../milestone-11/tables.md) and [first CountBenchQA sample](../milestone-3/README.md). |
| 5 | Table 5 and Figure 3: [individual seeds and transfer](../milestone-11/tables.md), [independent primary reconstruction](../milestone-12/README.md#independent-primary-check), [public replies](../milestone-11/public), [compute costs](../README.md). |
| 6 | Team contributions, code acknowledgments and [14 references](../../report/references.tex) in first-citation order. Individual contributions are team statements; experiment logs alone cannot establish them. |

## What we checked

- We separately parsed the raw answers, joined requests by image ID and
  recalculated the table scores, sample SDs, conditional switches, log
  probability differences and 19 paired intervals. We used 5,000 draws,
  sampling scenes for the original comparison (seed 317), entire edit pairs
  within transitions or whole benchmark images for the follow-up (seed 823).
  We averaged paired differences across fits before resampling. The intervals
  condition on those fits. The estimates matched at the reported precision.
- We checked the settings, shuffled IDs, updates and training times for the
  23 fits used in the paper. The [matched arms](../milestone-11/training)
  exchanged 216 questions and changed 108 targets per seed. Logged BF16
  gradient error was 16.47%, above the 10% tolerance; FP32 replay on the
  same tokens yielded 0.00079%. The 34 billed jobs, including the interrupted
  development run, total $17.62 before credits.
- The 36.2-point tiling loss compares **seed 41** with itself (406 vs.
  225 correct out of 500). The full-image GRPO row averages three seeds.
  On Clean's 360 development conflicts, relaxed VCD fixed 19 errors and
  introduced five relative to greedy decoding. Relative to standard VCD
  it fixed ten and introduced none.
- In the compiled PDF, both images in Figure 1 matched the seeded 8→9
  edit pixel for pixel. We checked the 12 example replies, all 40 curve
  coordinates in Figure 2, and 45 seed points, 15 ranges and 15 labeled
  means in Figure 3 against the archived answers. The lines in Figure 3
  show the observed seed ranges, not confidence intervals.
- We checked titles, lead authors, cited years and venues, and the claims
  attributed to the papers. All 16 external bibliography destinations
  resolved, including the VCD code and dataset mirror. We also checked
  the repository link on page one and both freeze tags.

## CountBenchQA image review

The [pinned file](../../configs/comparison.toml) has 491 rows. We verified
the file digest, reconstructed both samples and inspected the images. The
first 200 questions include two rows (`public-162` and `public-370`) with
the same crossed-out camera icon. After excluding those 200 rows and all
199 distinct rendered images, the second sample contains 120 distinct
images, including illustrations, collages and a “No Photo” placeholder
(`public-116`, labeled five game cartridges). The benchmark labels are
the scoring reference; the placeholder supplies no visual count.

The frozen results include every sampled row. None of the five policies
passed both requests on `public-116` in any seed. As a post hoc sensitivity
check, excluding only that row changes Select's joint score from 69/360
(19.2%) to 69/357 (19.3%). Agree goes from 44/360 to 44/357; the gain rounds
to 7.0 rather than 6.9 points. These denominators count image–seed trials.

## Reproduction

Use a full clone with tags and the [report dependencies](../../README.md#rebuild-the-report):

```sh
make setup
make verify
make report
git diff --exit-code HEAD
sha256sum report/seeing-or-guessing.pdf
```

These commands audit the archive and rebuild the report. For the optional
source-file checks, follow the [first-sample](../milestone-7/README.md#verification-and-reproduction)
and [confirmation](../milestone-11/reproduction.md#optional-independent-public-label-check)
instructions. Visual review and comparison to the cited papers were separate checks.

All 29 tests passed. A fresh clone of `0c6f19b` rebuilt the 254,143-byte
PDF byte for byte with TeX Live 2026 (pdfTeX 1.40.29). We inspected all six
rendered pages and verified font embedding and a clean final LaTeX pass.

**SHA-256 at `milestone-14`:** `f89af081cf9325112b0aafbcdd66c5374b71321065f45442758498ef560387f1`

**SHA-256 after the author name update on pages 1 and 6:** `3ded54ad69ecf72e4d95fee7c0451dbcae3ec2ef327fa14d9ac913fe748eda50`
