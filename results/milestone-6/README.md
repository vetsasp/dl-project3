# Milestone 6 — Fresh-clone verification

Target Dec 22, 2026. Verified Dec 17, 2026 from a new SSH clone of GitHub at
`7e7bfa7` (`milestone-5`). This check used saved results, with no new GPU runs.

- `make setup` installed the locked environment. `make check` passed lint, formatting
  and six tests. `src/`, `configs/` and `modal_app.py` matched `milestone-4-freeze`.
- `make audit-panel` passed the training, pairing and scoring checks.
  `make -s report-panel` reproduced `results/milestone-4/tables.md` byte for byte.
- `make report` compiled without LaTeX warnings. All six pages rendered identically
  to the archived PDF at 110 dpi with Poppler. Fonts are embedded. Page one has
  the three authors and a clickable repository URL.

**Artifact at this milestone:** [seeing-or-guessing.pdf](https://github.com/vetsasp/dl-project3/blob/milestone-6/report/seeing-or-guessing.pdf)
(276,063 bytes). SHA-256 of the archived file:
`6a9fd4cc6cd01605182b8b0f87ced5104d5fe8159dca8094af1b8c1528d84f38`.
PDF build timestamps can change on recompilation.

The [additional review](../milestone-7/README.md) supersedes this handoff and records
the new PDF checksum.

The team should confirm individual credits and staff access to the private repo.
One member uploads the PDF to Brightspace before 11:59 p.m. on Dec 22, 2026.
The Git tag records verification, not a Brightspace submission.
