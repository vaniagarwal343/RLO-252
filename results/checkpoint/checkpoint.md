# RLO-252 pre-exam checkpoint (Codex)

Keenable-trained models (seeds [20261121, 20261122, 20261123]) and the untrained model; conditions ['keenable', 'no_search']. Nothing here compares vendors. Percentage points [95% interval].

## pooled

| Condition | Model | Accuracy | Gain over untrained |
|---|---|---|---|
| keenable | untrained | 56.0 [50.0, 61.9] | — |
| keenable | keenable-s20261121 | 61.5 [55.6, 67.1] | 5.6 [1.2, 9.9] |
| keenable | keenable-s20261122 | 64.3 [58.3, 69.8] | 8.3 [4.4, 12.7] |
| keenable | keenable-s20261123 | 63.9 [58.3, 69.4] | 7.9 [4.0, 12.3] |
| keenable | keenable, mean of seeds | 63.2 [57.4, 68.9] | 7.3 [3.2, 11.6] |
| no_search | untrained | 15.9 [11.9, 20.2] | — |
| no_search | keenable-s20261121 | 18.7 [14.3, 23.0] | 2.8 [0.8, 4.8] |
| no_search | keenable-s20261122 | 18.7 [14.3, 23.4] | 2.8 [0.8, 4.8] |
| no_search | keenable-s20261123 | 19.0 [14.7, 23.8] | 3.2 [1.2, 5.6] |
| no_search | keenable, mean of seeds | 18.8 [14.4, 23.4] | 2.9 [1.1, 5.0] |

## hotpotqa

| Condition | Model | Accuracy | Gain over untrained |
|---|---|---|---|
| keenable | untrained | 72.2 [64.3, 80.2] | — |
| keenable | keenable-s20261121 | 76.2 [68.3, 83.3] | 4.0 [-1.6, 10.3] |
| keenable | keenable-s20261122 | 77.0 [69.8, 84.1] | 4.8 [-0.8, 10.3] |
| keenable | keenable-s20261123 | 77.8 [70.6, 84.9] | 5.6 [0.0, 11.9] |
| keenable | keenable, mean of seeds | 77.0 [69.6, 84.1] | 4.8 [-0.8, 10.6] |
| no_search | untrained | 28.6 [20.6, 36.5] | — |
| no_search | keenable-s20261121 | 32.5 [24.6, 41.3] | 4.0 [0.8, 7.9] |
| no_search | keenable-s20261122 | 32.5 [24.6, 41.3] | 4.0 [0.8, 7.9] |
| no_search | keenable-s20261123 | 33.3 [25.4, 42.1] | 4.8 [1.6, 8.7] |
| no_search | keenable, mean of seeds | 32.8 [24.6, 41.3] | 4.2 [1.1, 7.9] |

## musique

| Condition | Model | Accuracy | Gain over untrained |
|---|---|---|---|
| keenable | untrained | 39.7 [31.0, 48.4] | — |
| keenable | keenable-s20261121 | 46.8 [38.1, 55.6] | 7.1 [1.6, 13.5] |
| keenable | keenable-s20261122 | 51.6 [42.9, 60.3] | 11.9 [6.3, 18.3] |
| keenable | keenable-s20261123 | 50.0 [41.3, 58.7] | 10.3 [4.8, 15.9] |
| keenable | keenable, mean of seeds | 49.5 [40.7, 58.2] | 9.8 [4.0, 15.9] |
| no_search | untrained | 3.2 [0.8, 6.3] | — |
| no_search | keenable-s20261121 | 4.8 [1.6, 8.7] | 1.6 [0.0, 4.0] |
| no_search | keenable-s20261122 | 4.8 [1.6, 8.7] | 1.6 [0.0, 4.0] |
| no_search | keenable-s20261123 | 4.8 [1.6, 8.7] | 1.6 [0.0, 4.0] |
| no_search | keenable, mean of seeds | 4.8 [1.6, 8.7] | 1.6 [0.0, 4.0] |

## Seed-to-seed spread (pooled)

| Condition | Raw SD across seeds | tau_hat (noise removed) |
|---|---|---|
| keenable | 1.5 [0.5, 3.1] | 1.2 [0.0, 2.9] |
| no_search | 0.2 [0.0, 1.0] | 0.0 [0.0, 0.9] |

Spread flag (tau_hat, keenable condition, pooled): 1.2 points; above 2 points: False. Plan: a seed-to-seed spread above 2 points means the design is unlikely to detect a vendor spread under 8 points (plan section 11).

Note: the 2-point line is a guide for the user's decision, not a rule; read it with the raw SD beside it and the gain over the untrained model with its interval. On simulated data with no true spread, tau_hat was above 2 points in 17% of replicates and the raw SD in 45%; three seeds give two degrees of freedom. This is an early reading (one arm, its own tool plus no_search), not the same quantity as section 11's spread (plan 4.3).

Codex needs_review: 5. Missing answers: 0.
