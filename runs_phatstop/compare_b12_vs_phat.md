| δ′ | Training stop rule | Training stop step | Stopped by | p̂ at stop | Test error (wrong / total) | Avg stopping time (± 95% CI) | Max stopping time | Avg wall-clock (ms / trajectory) |
|---|---|---|---|---|---|---|---|---|
| 0.1 | Prop. B.12 / B.13 test | 11,610 | certified (T = 162) | 0.9350 | 49 / 500 = 0.0980 | 10.31 ± 0.56 | 92 | 20.3 |
| 0.1 | p̂ > 1 − δ′ (p̂ only) | 361 | p̂ crossed | 0.9050 | 7 / 500 = 0.0140 | 93.59 ± 0.13 | 98 | 197.0 |
| 0.1 | TaS (reference, no training) | — | — | — | 2 / 500 = 0.0040 | 27.54 ± 1.02 | 70 | 6.2 |
| 0.05 | Prop. B.12 / B.13 test | 11,930 | certified (T = 194) | 0.9500 | 4 / 500 = 0.0080 | 15.32 ± 0.90 | 99 | 28.7 |
| 0.05 | p̂ > 1 − δ′ (p̂ only) | 613 | p̂ crossed | 0.9533 | 3 / 500 = 0.0060 | 90.92 ± 0.15 | 96 | 186.0 |
| 0.05 | TaS (reference, no training) | — | — | — | 0 / 500 = 0.0000 | 32.07 ± 1.12 | 93 | 7.2 |
| 0.01 | Prop. B.12 / B.13 test | 60,000 | NOT certified (budget) | 0.9855 | 4 / 500 = 0.0080 | 273.81 ± 1.23 | 300 | 492.8 |
| 0.01 | p̂ > 1 − δ′ (p̂ only) | 20,776 | p̂ crossed | 0.9905 | 9 / 500 = 0.0180 | 269.52 ± 1.28 | 300 | 543.5 |
| 0.01 | TaS (reference, no training) | — | — | — | 0 / 500 = 0.0000 | 41.15 ± 1.28 | 119 | 8.1 |
