# Milestone 15 — Practice versus wording

**Runs:** Dec 20–21, 2026, NYU Torch cluster (A100 80 GB). **Additional metered cloud cost:** $0.00.
Owner: Rahim Askarov. [Protocol and amendments](protocol.md) · [Tables](tables.md) · [Adapters](adapters.json)

Select answered its three training wordings and failed on new ones. We asked whether it needed
more varied wordings or more examples of reading a false caption.

**Practice mattered most.** Mean joint success on Swap and Fresh, 720 images, seeds 41–43:

| | 3 wordings | 12 wordings |
|---|---:|---:|
| 108 read-back examples | 16.2% (Select) | 23.1% (Select-12) |
| 324 read-back examples | 52.0% (post-hoc control) | **64.8%** (Select-12, 3x) |

- **Primary test, passed:** Select-12 minus Select, +6.9 points [+5.6, +8.1], positive in every seed.
- **Secondary, no success claim:** Select-12 with triple practice, +48.5 [+45.4, +51.5]. It missed the
  85% true-caption guard on development data (84.4%), so it was not the confirmatory arm.
- **Post-hoc control:** triple practice with the original wordings, +35.7 [+33.3, +38.2]. Varied
  wording added 12.8 [+10.1, +15.5].
- **Cost:** Select-12 with triple practice leans toward the caption. Under "Use the image, not the
  caption" it counted correctly on 55.2% of conflicts, against 84.6% for Select.
- **GRPO (one development seed):** 6.7% on new wordings against 16.9% for matched SFT. Its mean reward
  on caption requests fell from 0.82 to 0.62 to 0.40 over the thirds of training while the reward on
  image requests rose from 0.66 to 0.87.

## Limits

The 720 images are those of the milestone 11 test, whose result motivated this study. Swap helped
choose the arm; Fresh did not. Intervals condition on three fits. We did not test the new arms on
larger counts, new shapes or CountBenchQA.

## Archive

`test/` holds the frozen comparison (commit `418b82b`), `control/` the post-hoc arm (`ef08d1b`),
`dev/` the two selection panels and `training/` the log of every fit used. The
[freeze](https://github.com/vetsasp/dl-project3/tree/milestone-13-freeze) (`913d362`) preceded all test
results; the memory fix after it is described in amendment 3.

```sh
make verify-wordings   # rebuild every request, check replies and logs, compare the tables
```

GPU runs use [`torch_run.py`](../../torch_run.py) through [`slurm/run.sbatch`](../../slurm/run.sbatch):

```sh
sbatch slurm/run.sbatch wording-train --arms select12,select12x3,select3x3 --seeds 41,42,43
python torch_run.py manifest --out runs/torch-sources.json
sbatch --time=04:00:00 --mem=64G slurm/run.sbatch wording-panel \
  --manifest runs/torch-sources.json --split test --seed 41 \
  --policies clean,verify,select,select12,select12x3
```

Anthropic's Claude supported the design, code, analysis and drafting of this study.
