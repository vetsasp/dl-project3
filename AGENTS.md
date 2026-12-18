# Seeing or guessing? — DL Project 3

Read `README.md` for setup and the experiment plan. The team is comparing LoRA training
and inference-time tiling on small VLMs. Counting is the first end-to-end task.

- Run GPU experiments on the configured cloud platform, one container at a time. The team
  budget is $20 target, $25 maximum cumulatively. Check the platform billing summary and
  the experiment ledger before scaling.
- Use `smoke` for integration and `dev` for tuning. Freeze configurations before evaluating
  `test`, `ood_count`, and `ood_style`. Keep IDs paired across conditions. Never put targets,
  metadata, or file names into model inputs. A caption is an explicit experimental treatment.
- Record the code commit, configuration, seed, timings, model revision and raw outputs. Save
  representative predictions and summaries under `results/`. Keep checkpoints and bulk data out of Git.
- Keep milestones separate. Prefix commits with the milestone, group artifacts in
  `results/milestone-N/`, and write report notes there with target date, actual runs, commands,
  interpretation, costs and limitations. Link from the ledger and tag each milestone snapshot.
- Run `make check` before sharing changes. Document external code and coding-LLM assistance.
- Due Dec 22, 2026 before 11:59 pm. GitHub must be accessible to staff. Report: eight pages
  including citations, repository URL on page one, team names and contributions, prior work,
  methods, two controlled investigations, figures, failure analysis and limitations.
