# Milestone 13 — Two-column report

**Target and review:** Dec 21, 2026. **Report commit:** `477b99a`.
**Additional compute charges:** $0.00. We rebuilt the report from saved predictions.

[Archived six-page PDF](https://github.com/vetsasp/dl-project3/blob/milestone-13/report/seeing-or-guessing.pdf) · [Archived LaTeX](https://github.com/vetsasp/dl-project3/tree/milestone-13/report) ·
[Counting figures and tables](../../report/figures.py) · [Paired comparisons](../../report/evidence.py)

The page numbers and checksum below refer to `milestone-13`. See the
[fact-check and updated evidence map](../milestone-14/README.md) for the revised report.

The report uses the same [AAAI 2026 style file](../../report/aaai2026.sty)
as Projects 1 and 2. Table 5 puts the original questions, individual seeds
and wording tests side by side. The caption error curves fit one column;
the transfer plot spans both.

## Evidence by page

| PDF page | Evidence |
|---|---|
| 1 | Figure 1: [preselected 8→9 edit, seed 41](../milestone-11/tables.md). Related work: [exploratory overstatement comparison](../milestone-8/tables.md#exploratory-comparisons-to-prior-work). |
| 2 | [Training protocol](../milestone-4/protocol.md), [BF16 and FP32 gradient checks](../milestone-8/gradient.md), Table 1: [counting and tiling](../milestone-4/tables.md), [crop audit](../milestone-7/tables.md), [discovery analysis](../milestone-8/discovery.md) and [answer scores](../milestone-8/tables.md). |
| 3 | Figure 2: [caption shortfall and wording controls](../milestone-8/tables.md). Tables 2–3: [training mixtures](../milestone-9/tables.md) and [inference methods](../milestone-10/tables.md). |
| 4 | Table 4: [matched question exchange](../milestone-11/development.md) and [development outcomes](../milestone-11/dev-tables.md). [Frozen decision rule](../milestone-11/confirmation.md), [paired estimates](../milestone-11/tables.md) and [first CountBenchQA evaluation](../milestone-3/README.md). |
| 5 | Table 5 and Figure 3: [per-seed results, wording and transfer](../milestone-11/tables.md). [Independent primary check](../milestone-12/README.md#independent-primary-check), [compute ledger](../README.md), limitations and contributions. |
| 6 | [References](../../report/references.tex) in order of first citation. |

Moving 108 read-back questions onto conflicts raised joint accuracy by
72.7 points on the original questions. The gain shrank under rewording
and reversed for larger counts. The paired intervals condition on the
three fitted models, which share the same evaluation images.

## Build checks

From a full clone with tags and the [report dependencies](../../README.md#rebuild-the-report):

```sh
make setup
make check
make report
git diff --exit-code HEAD
sha256sum report/seeing-or-guessing.pdf
```

All 29 tests passed. A fresh clone of `477b99a` reproduced the 253,790-byte
PDF with `make report` on TeX Live 2026 (pdfTeX 1.40.29). We compared the
generated table rows, example replies and 15 transfer percentages against
the [archived report](../milestone-12/README.md). We inspected all six pages,
checked the page-one repository link, embedded fonts and all 14 citations,
and found no warnings or box overflows in the final LaTeX pass.

**SHA-256:** `a6201fdde3a524bef2545a0d2ab5ce524cbbfa96b5b2e68e9654783787c27899`
