# Discovery: one false caption per scene

Exploratory reanalysis of the archived 6–10 shape test subset. Different
images contribute to different distances. Agreement is in %. Switches count
matches among correct uncaptioned replies. Trained rows pool three seeds
on the same images; the denominator counts decisions, not distinct scenes.

| Policy | Absolute error | Scenes | Agreement | Switches |
|---|---:|---:|---:|---:|
| base | 1 | 55 | 100.0 | 21/21 |
| base | 2 | 44 | 100.0 | 15/15 |
| base | 3–4 | 66 | 62.1 | 9/16 |
| base | 5+ | 85 | 32.9 | 5/28 |
| sft | 1 | 55 | 100.0 | 143/143 |
| sft | 2 | 44 | 82.6 | 92/112 |
| sft | 3–4 | 66 | 21.7 | 37/168 |
| sft | 5+ | 85 | 0.0 | 0/209 |
| grpo | 1 | 55 | 100.0 | 120/120 |
| grpo | 2 | 44 | 97.7 | 85/87 |
| grpo | 3–4 | 66 | 57.6 | 71/130 |
| grpo | 5+ | 85 | 27.8 | 49/184 |
| matched_lr | 1 | 55 | 94.5 | 139/146 |
| matched_lr | 2 | 44 | 63.6 | 69/111 |
| matched_lr | 3–4 | 66 | 14.6 | 25/169 |
| matched_lr | 5+ | 85 | 0.0 | 0/203 |

See [the follow-up protocol](protocol.md) for the within-image design.
