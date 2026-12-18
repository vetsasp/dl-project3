# Post-freeze diagnostics

Exploratory analyses of archived predictions. Brackets: paired 95% scene bootstrap intervals, 5,000 draws, seed 317, conditional on the fitted models. Training seeds are averaged within scenes; no multiplicity correction.

All 3,020 rendered RGB arrays across the six splits have distinct SHA-256 digests. Counting 4-connected nonwhite regions recovers every label. This simple baseline depends on the generator's white background and separated shapes.

## When did the answer change?

Test: 500 scenes. All ten policies were initially correct on 260 (212 with 1–5 shapes). Percentages average seeds within each method. ‘Already’ is the share of all trials matching the false claim both before and after the caption. On the common subset, every caption match is a switch.

| Method | Image | Caption | Neither | Already | Shared: image | Shared: caption | Shared: neither | Shared: image vs base (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 25.2 | 56.6 | 18.2 | 4.4 | 46.5 | 45.8 | 7.7 | — |
| sft | 47.5 | 36.1 | 16.4 | 0.9 | 67.6 | 29.6 | 2.8 | 21.0 [16.2, 25.8] |
| grpo | 30.1 | 55.5 | 14.4 | 1.6 | 49.4 | 46.9 | 3.7 | 2.8 [-0.8, 6.3] |
| matched_lr | 49.9 | 33.1 | 16.9 | 0.8 | 67.6 | 28.8 | 3.6 | 21.0 [15.6, 26.2] |

## Is more colored area enough?

Pair every n-shape scene with every (n+1)-shape scene for n = 1…9. Score a success only when the second prediction is strictly larger (ties and invalid answers fail). The same scenes appear in many pairs; these are descriptive rates.

| Area in larger set | Pairs | Distinct scenes | base | sft | grpo | matched_lr |
|---|---:|---:|---:|---:|---:|---:|
| Less | 5819 | 461 | 71.5 | 91.5 | 81.2 | 91.6 |
| More | 16681 | 500 | 78.7 | 91.5 | 83.9 | 90.3 |

Equal-area pairs excluded: 0.

## Does tiling help on busier scenes?

Normal accuracy (%) on paired test scenes, seed 41, four crops vs full image.

| Method | Counts | Scenes | Full | Tiled | Fixed | Lost | Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 1–5 | 250 | 86.4 | 61.6 | 14 | 76 | -24.8 [-31.6, -18.4] |
| base | 6–10 | 250 | 32.0 | 31.6 | 54 | 55 | -0.4 [-8.4, 7.6] |
| grpo | 1–5 | 250 | 92.8 | 61.2 | 10 | 89 | -31.6 [-38.4, -24.8] |
| grpo | 6–10 | 250 | 69.6 | 28.8 | 27 | 129 | -40.8 [-48.8, -32.4] |

A fragment is a connected region in a crop of the original mask, before resizing. The last column requires **every** local answer to match its crop's fragment count, a stronger check than agreement of the sums.

| Method | Grid | Split scenes | Local matches | Overcounts | All match & over |
|---|---:|---:|---:|---:|---:|
| base | 2×2 | 310 | 1824/2000 | 264 | 180 |
| grpo | 2×2 | 310 | 1830/2000 | 275 | 182 |
| base | 3×3 | 409 | 4237/4500 | 398 | 229 |
| grpo | 3×3 | 409 | 4248/4500 | 402 | 237 |

See the [review notes](README.md) for sources, interpretation and limitations.
