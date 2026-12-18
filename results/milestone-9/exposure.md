# Training inputs: exposure audit

Generated on CPU. Counts refer to examples, not model predictions.

| Mixture | No claim | True | False | Off by 1 | Mean absolute error |
|---|---:|---:|---:|---:|---:|
| clean | 2000 | 0 | 0 | 0 | — |
| aligned | 1000 | 1000 | 0 | 0 | — |
| random | 1000 | 500 | 500 | 105 | 3.55 |
| hard | 1000 | 500 | 500 | 500 | 1.00 |
| curriculum | 1000 | 500 | 500 | 105 | 3.55 |

## False captions by claimed number

| Mixture | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 25 | 75 | 50 | 50 | 50 | 50 | 50 | 50 | 75 | 25 |
| hard | 25 | 75 | 50 | 50 | 50 | 50 | 50 | 50 | 75 | 25 |
| curriculum | 25 | 75 | 50 | 50 | 50 | 50 | 50 | 50 | 75 | 25 |

## Mean absolute error of false claims by block of 400 training images

| Seed | Mixture | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| 41 | random | 3.46 | 3.78 | 3.49 | 3.60 | 3.44 |
| 41 | curriculum | 6.16 | 4.90 | 3.38 | 2.21 | 1.18 |
| 42 | random | 3.36 | 3.30 | 3.88 | 3.48 | 3.73 |
| 42 | curriculum | 6.14 | 4.99 | 3.50 | 2.01 | 1.18 |
| 43 | random | 3.54 | 3.32 | 3.68 | 3.45 | 3.77 |
| 43 | curriculum | 6.35 | 4.71 | 3.49 | 2.30 | 1.15 |

See the [design notes](README.md) for the matching rules.
