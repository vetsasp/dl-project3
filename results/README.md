# Experiment ledger

All costs are USD before credits. Track cumulative usage with `modal billing report --for today --show-resources --json` filtered to `dl-project3` and the relevant dates. Billing can lag.

| Date | Run | Commit | Command | Modal app | Metered |
|---|---|---|---|---|---:|
| Dec 17 | Cache weights on CPU | setup | `modal run modal_app.py::warm` | `ap-MH1ltK41DLiUd0AzwNO5bj` | $0.0068 |
| Dec 17 | [Native pilot](pilot-native/summary.json) | `6e3950c` | `make pilot` | `ap-AbibmUH13Kv6N7JA1OBU3A` | $0.0207 |

The smoke split is for debugging, not final accuracy estimates. On the first 20 scenes, the
native 2×2 grid used 252-pixel crops and 3×3 used 168-pixel crops. All 18 empty 252-pixel
crops produced zero, but all 76 empty 168-pixel crops produced one. This motivated crossing
grid and crop resolution in a second pilot. Both runs use the same scenes, not independent samples.
