# RLO-252 analysis output

Grader of record: Codex. Bootstrap 10000 (seed 20261201); permutations 10000 (seed 20261202). Seeds: [20261121, 20261122, 20261123]. Models: 22. Primary vendors: ['exa', 'serper', 'perplexity', 'keenable', 'parallel']; secondary: [].

The answers of the Keenable-trained models and the untrained model under the keenable and no_search conditions were produced first, for the pre-exam checkpoint [P4], and are part of this exam; they were not regenerated. Checkpoint decision: continue with the full exam (2026-11-27): With Keenable search, training raised accuracy by 7.3 points [3.2, 11.6] over the untrained model. The seed-to-seed spread estimate is 1.2 points, below the 2-point guide. Codex and Jev agreed on 97.9% of answers and no answer was missing.

## Table 1

### Table 1 (pooled, 252 questions)

Percentage points; 95% bootstrap intervals in brackets; — = no own tool or no model.

| Training arm | Own tool | Own-tool accuracy | Other-tools accuracy | Own-tool gain | Other-tools gain |
|---|---|---|---|---|---|
| exa | exa | 72.0 [66.7, 77.1] | 62.5 [58.0, 66.9] | 9.7 [5.3, 14.3] | 8.0 [4.8, 11.6] |
| serper | serper | 47.0 [41.3, 52.6] | 65.8 [61.1, 70.5] | 3.3 [-1.6, 8.3] | 6.7 [3.6, 10.2] |
| perplexity | perplexity | 66.3 [60.7, 71.8] | 63.3 [58.9, 67.7] | 9.1 [4.8, 13.5] | 7.5 [4.3, 11.0] |
| keenable | keenable | 63.2 [57.4, 68.9] | 64.6 [60.1, 68.9] | 7.3 [3.2, 11.6] | 8.5 [5.4, 11.8] |
| parallel | parallel | 68.7 [63.4, 73.8] | 62.7 [58.1, 67.3] | 7.5 [3.2, 11.9] | 7.9 [4.7, 11.4] |
| no_search | no_search | 19.8 [15.3, 24.5] | 59.9 [55.2, 64.5] | 4.0 [1.7, 6.5] | 3.8 [1.6, 6.3] |
| offline_pool | — | — | 65.3 [60.8, 69.6] | — | 9.2 [5.9, 12.9] |
| untrained | — | — | 56.0 [51.3, 60.8] | 0 (reference) | 0 (reference) |

## Table 2

### Table 2a: accuracy (pooled)

Rows: trained on. Columns: tested with. **Bold** = own-tool cell. Percentage points [95% interval].

| Trained on | exa | serper | perplexity | keenable | parallel | no_search |
|---|---|---|---|---|---|---|
| exa | **72.0 [66.7, 77.1]** | 50.1 [44.7, 55.7] | 67.1 [61.2, 72.8] | 62.0 [56.5, 67.6] | 70.8 [65.3, 76.2] | 18.4 [14.2, 22.9] |
| serper | 69.2 [63.6, 74.6] | **47.0 [41.3, 52.6]** | 64.4 [58.7, 70.1] | 62.7 [57.1, 68.3] | 67.1 [61.6, 72.5] | 18.3 [13.9, 22.8] |
| perplexity | 71.3 [65.9, 76.6] | 49.2 [43.4, 55.0] | **66.3 [60.7, 71.8]** | 63.5 [57.8, 69.0] | 69.2 [63.8, 74.5] | 18.3 [13.9, 22.9] |
| keenable | 72.9 [67.3, 78.3] | 48.7 [43.3, 54.2] | 66.3 [60.7, 71.8] | **63.2 [57.4, 68.9]** | 70.4 [64.9, 75.7] | 18.8 [14.4, 23.4] |
| parallel | 72.0 [66.0, 77.8] | 49.5 [44.0, 55.2] | 65.6 [60.2, 71.0] | 63.6 [58.2, 69.0] | **68.7 [63.4, 73.8]** | 17.7 [13.5, 22.2] |
| no_search | 67.2 [61.6, 72.8] | 46.6 [40.9, 52.2] | 62.4 [56.5, 68.3] | 58.6 [52.8, 64.4] | 64.6 [58.9, 70.1] | **19.8 [15.3, 24.5]** |
| offline_pool | 72.0 [66.7, 77.1] | 50.3 [44.7, 55.7] | 67.9 [62.4, 73.3] | 63.6 [58.1, 69.2] | 72.6 [66.5, 78.7] | 19.4 [14.6, 24.6] |
| untrained | 62.3 [56.3, 68.3] | 43.7 [37.7, 49.6] | 57.1 [51.2, 63.1] | 56.0 [50.0, 61.9] | 61.1 [55.6, 66.7] | 15.9 [11.9, 20.2] |

### Table 2b: gain over the untrained model (pooled)

Rows: trained on. Columns: tested with. **Bold** = own-tool cell. Percentage points [95% interval].

| Trained on | exa | serper | perplexity | keenable | parallel | no_search |
|---|---|---|---|---|---|---|
| exa | **9.7 [5.3, 14.3]** | 6.5 [1.8, 11.2] | 9.9 [5.3, 14.9] | 6.1 [1.1, 11.1] | 9.7 [5.3, 14.2] | 2.5 [0.9, 4.4] |
| serper | 6.9 [3.3, 10.8] | **3.3 [-1.6, 8.3]** | 7.3 [3.4, 11.5] | 6.7 [2.5, 11.1] | 6.0 [2.0, 9.9] | 2.4 [0.8, 4.2] |
| perplexity | 9.0 [5.2, 13.2] | 5.6 [0.1, 11.0] | **9.1 [4.8, 13.5]** | 7.5 [2.8, 12.3] | 8.1 [3.7, 12.6] | 2.4 [0.4, 4.8] |
| keenable | 10.6 [6.6, 14.9] | 5.0 [0.0, 10.1] | 9.1 [5.2, 13.2] | **7.3 [3.2, 11.6]** | 9.3 [5.2, 13.5] | 2.9 [1.1, 5.0] |
| parallel | 9.7 [4.9, 14.7] | 5.8 [0.8, 10.8] | 8.5 [4.4, 12.7] | 7.7 [3.2, 12.3] | **7.5 [3.2, 11.9]** | 1.9 [0.4, 3.6] |
| no_search | 4.9 [2.2, 7.9] | 2.9 [-1.3, 7.1] | 5.3 [2.4, 8.7] | 2.6 [-1.3, 6.7] | 3.4 [-0.0, 7.1] | **4.0 [1.7, 6.5]** |
| offline_pool | 9.7 [5.4, 14.3] | 6.6 [1.2, 11.9] | 10.7 [6.1, 15.6] | 7.7 [2.6, 12.8] | 11.5 [6.1, 17.5] | 3.6 [0.9, 7.0] |

## Sensitivity check (reported before the primary test) [P3]

| Comparison | Points [95%] |
|---|---|
| vendor_vs_untrained | 7.7 [4.9, 10.9] |
| vendor_vs_no_search | 3.9 [1.5, 6.7] |
| vendor_vs_offline_pool | -1.5 [-3.6, 0.2] |

Pooled interval includes zero: False

## Primary test (confirmatory) [P2]

- Vendors in the test: ['exa', 'serper', 'perplexity', 'keenable', 'parallel']
- Real spread (max − min other-tools score): 1.8 points
- Fraction of 10000 shuffled spreads below the real spread: 0.4655
- Permutation p: 0.5345465453454654
- Verdict (computed): Inconclusive
- Verdict (reported, after the sensitivity rule [P3.2]): Inconclusive
- Equivalence bound ±4 points (rule 2.5). Section 11.6: reachable only when the seed-to-seed spread is at most about 1 point (55% of null replicates at 0, 14% at 1, 0% at 2 or more).

| Vendor pair (a − b) | Other-tools score difference, points [95%] | Within ±4 |
|---|---|---|
| exa − serper | 1.3 [-1.3, 4.2] | False |
| exa − perplexity | 0.5 [-1.6, 2.9] | True |
| exa − keenable | -0.5 [-2.4, 1.6] | True |
| exa − parallel | 0.1 [-2.1, 2.5] | True |
| serper − perplexity | -0.8 [-3.2, 1.4] | True |
| serper − keenable | -1.8 [-4.1, 0.5] | False |
| serper − parallel | -1.2 [-3.7, 1.0] | True |
| perplexity − keenable | -1.0 [-2.7, 0.8] | True |
| perplexity − parallel | -0.4 [-2.2, 1.5] | True |
| keenable − parallel | 0.6 [-1.5, 2.7] | True |

## Secondary (labelled secondary) [P6]

### Vendor pairs, Holm-corrected intervals [P6.1]

| Pair | Points | Holm interval | Level | p | Holm p |
|---|---|---|---|---|---|
| serper − keenable | -1.8 | [-5.4, 1.4] | 0.9950 | 0.1116 | 1.0000 |
| perplexity − keenable | -1.0 | [-3.7, 1.5] | 0.9950 | 0.2666 | 1.0000 |
| serper − parallel | -1.2 | [-5.0, 2.0] | 0.9950 | 0.3120 | 1.0000 |
| exa − serper | 1.3 | [-2.3, 5.9] | 0.9950 | 0.3266 | 1.0000 |
| serper − perplexity | -0.8 | [-4.5, 2.5] | 0.9950 | 0.4772 | 1.0000 |
| keenable − parallel | 0.6 | [-2.6, 4.0] | 0.9950 | 0.5721 | 1.0000 |
| exa − keenable | -0.5 | [-3.3, 2.8] | 0.9950 | 0.6201 | 1.0000 |
| exa − perplexity | 0.5 | [-2.6, 4.1] | 0.9950 | 0.6859 | 1.0000 |
| perplexity − parallel | -0.4 | [-3.2, 2.4] | 0.9950 | 0.6967 | 1.0000 |
| exa − parallel | 0.1 | [-3.3, 3.9] | 0.9950 | 0.9401 | 1.0000 |

### Vendors with fewer than 3 clean seeds [P6.9]

Vendors and seeds: none


### Test-time effect [P6.2]

| Exam tool | Untrained accuracy | All-models mean accuracy | Chars per result |
|---|---|---|---|
| exa | 62.3 [56.3, 68.3] | 70.5 [65.5, 75.4] | 903 |
| serper | 43.7 [37.7, 49.6] | 48.5 [43.7, 53.4] | 139 |
| perplexity | 57.1 [51.2, 63.1] | 65.3 [60.3, 70.3] | 989 |
| keenable | 56.0 [50.0, 61.9] | 62.2 [57.0, 67.2] | 796 |
| parallel | 61.1 [55.6, 66.7] | 68.7 [63.8, 73.5] | 1590 |
| no_search | 15.9 [11.9, 20.2] | 18.5 [14.3, 22.9] |  |

### Home advantage, primary vendors [P6.3]

| Vendor | Points [95%] |
|---|---|
| exa | -0.2 [-2.2, 1.6] |
| serper | -0.3 [-2.5, 1.9] |
| perplexity | 0.2 [-1.8, 2.1] |
| keenable | -0.4 [-2.4, 1.7] |
| parallel | -0.7 [-2.7, 1.3] |
| mean | -0.3 [-1.3, 0.7] |

### hotpotqa only [P6.4]

### Table 1, hotpotqa

Percentage points; 95% bootstrap intervals in brackets; — = no own tool or no model.

| Training arm | Own tool | Own-tool accuracy | Other-tools accuracy | Own-tool gain | Other-tools gain |
|---|---|---|---|---|---|
| exa | exa | 83.1 [76.5, 89.2] | 74.1 [68.3, 80.0] | 9.3 [4.0, 15.3] | 5.9 [1.4, 10.8] |
| serper | serper | 59.5 [51.6, 67.7] | 78.8 [72.9, 84.5] | 4.0 [-3.2, 11.4] | 6.0 [2.1, 10.6] |
| perplexity | perplexity | 77.2 [69.8, 84.1] | 74.9 [69.2, 80.6] | 6.6 [0.5, 12.7] | 5.9 [1.5, 10.8] |
| keenable | keenable | 77.0 [69.6, 84.1] | 75.5 [69.5, 81.0] | 4.8 [-0.8, 10.6] | 6.8 [2.5, 11.5] |
| parallel | parallel | 78.8 [70.6, 86.5] | 73.8 [67.9, 79.7] | 4.2 [-2.4, 11.1] | 5.8 [1.4, 10.6] |
| no_search | no_search | 33.9 [25.9, 42.3] | 72.2 [65.7, 78.5] | 5.3 [1.6, 9.8] | 2.9 [-0.4, 6.8] |
| offline_pool | — | — | 76.4 [70.7, 81.9] | — | 7.0 [2.6, 11.9] |
| untrained | — | — | 69.4 [62.7, 75.9] | 0 (reference) | 0 (reference) |

| Vendor pair | Points [95%] |
|---|---|
| exa − serper | -0.1 [-2.8, 2.6] |
| exa − perplexity | -0.0 [-2.6, 2.8] |
| exa − keenable | -0.9 [-3.6, 1.7] |
| exa − parallel | 0.1 [-2.0, 2.5] |
| serper − perplexity | 0.1 [-2.6, 2.8] |
| serper − keenable | -0.8 [-3.4, 1.8] |
| serper − parallel | 0.3 [-2.1, 2.6] |
| perplexity − keenable | -0.9 [-3.6, 1.6] |
| perplexity − parallel | 0.1 [-2.2, 2.4] |
| keenable − parallel | 1.1 [-1.6, 3.8] |

### musique only [P6.4]

### Table 1, musique

Percentage points; 95% bootstrap intervals in brackets; — = no own tool or no model.

| Training arm | Own tool | Own-tool accuracy | Other-tools accuracy | Own-tool gain | Other-tools gain |
|---|---|---|---|---|---|
| exa | exa | 60.8 [52.4, 68.8] | 50.9 [44.0, 57.5] | 10.1 [3.4, 16.9] | 10.2 [5.5, 15.3] |
| serper | serper | 34.4 [26.7, 42.1] | 52.8 [45.5, 60.1] | 2.6 [-3.7, 9.0] | 7.4 [3.0, 12.3] |
| perplexity | perplexity | 55.3 [46.6, 64.0] | 51.7 [44.6, 58.3] | 11.6 [4.8, 18.5] | 9.2 [4.6, 14.1] |
| keenable | keenable | 49.5 [40.7, 58.2] | 53.6 [46.8, 60.1] | 9.8 [4.0, 15.9] | 10.2 [5.8, 14.9] |
| parallel | parallel | 58.5 [49.5, 66.9] | 51.5 [44.6, 58.3] | 10.8 [3.7, 18.5] | 10.1 [5.4, 15.1] |
| no_search | no_search | 5.8 [2.4, 10.3] | 47.5 [40.5, 54.4] | 2.6 [0.0, 5.6] | 4.8 [1.6, 8.4] |
| offline_pool | — | — | 54.1 [47.1, 60.9] | — | 11.4 [6.6, 16.8] |
| untrained | — | — | 42.7 [35.6, 49.7] | 0 (reference) | 0 (reference) |

| Vendor pair | Points [95%] |
|---|---|
| exa − serper | 2.8 [-1.7, 7.6] |
| exa − perplexity | 1.0 [-2.2, 5.0] |
| exa − keenable | -0.0 [-2.9, 3.2] |
| exa − parallel | 0.1 [-3.4, 3.8] |
| serper − perplexity | -1.8 [-5.5, 1.8] |
| serper − keenable | -2.8 [-6.7, 1.0] |
| serper − parallel | -2.6 [-6.9, 1.0] |
| perplexity − keenable | -1.0 [-3.6, 1.5] |
| perplexity − parallel | -0.9 [-3.8, 2.0] |
| keenable − parallel | 0.1 [-3.0, 3.2] |

### Efficiency, descriptive only [P6.5]

| Arm | Exam tool | Searches/question | Tokens/question |
|---|---|---|---|
| exa | exa | 0.99 | 46 |
| exa | keenable | 1.00 | 47 |
| exa | no_search | 0.00 | 12 |
| exa | parallel | 0.98 | 48 |
| exa | perplexity | 1.00 | 48 |
| exa | serper | 1.01 | 40 |
| keenable | exa | 0.99 | 48 |
| keenable | keenable | 1.00 | 48 |
| keenable | no_search | 0.00 | 13 |
| keenable | parallel | 0.99 | 49 |
| keenable | perplexity | 0.99 | 49 |
| keenable | serper | 1.03 | 41 |
| no_search | exa | 0.88 | 47 |
| no_search | keenable | 0.89 | 49 |
| no_search | no_search | 0.00 | 21 |
| no_search | parallel | 0.88 | 47 |
| no_search | perplexity | 0.88 | 49 |
| no_search | serper | 0.91 | 41 |
| offline_pool | exa | 0.99 | 49 |
| offline_pool | keenable | 1.00 | 50 |
| offline_pool | no_search | 0.00 | 14 |
| offline_pool | parallel | 0.99 | 50 |
| offline_pool | perplexity | 0.99 | 52 |
| offline_pool | serper | 1.02 | 44 |
| parallel | exa | 1.00 | 45 |
| parallel | keenable | 1.01 | 46 |
| parallel | no_search | 0.00 | 12 |
| parallel | parallel | 0.99 | 47 |
| parallel | perplexity | 1.00 | 48 |
| parallel | serper | 1.03 | 39 |
| perplexity | exa | 1.01 | 47 |
| perplexity | keenable | 1.02 | 48 |
| perplexity | no_search | 0.00 | 12 |
| perplexity | parallel | 1.00 | 48 |
| perplexity | perplexity | 1.01 | 49 |
| perplexity | serper | 1.06 | 43 |
| serper | exa | 0.96 | 44 |
| serper | keenable | 0.97 | 44 |
| serper | no_search | 0.00 | 12 |
| serper | parallel | 0.95 | 47 |
| serper | perplexity | 0.96 | 46 |
| serper | serper | 0.99 | 38 |
| untrained | exa | 0.83 | 39 |
| untrained | keenable | 0.85 | 38 |
| untrained | no_search | 0.00 | 11 |
| untrained | parallel | 0.83 | 38 |
| untrained | perplexity | 0.83 | 40 |
| untrained | serper | 0.85 | 32 |

| Run | Status | Searches/attempt (training) | Learning: last 5 − first 5 updates, mean reward |
|---|---|---|---|
| keenable-s20261121 | complete | 0.852 | -0.028 |
| keenable-s20261122 | complete | 0.961 | +0.078 |
| keenable-s20261123 | complete | 0.947 | +0.016 |
| exa-s20261121 | complete | 0.948 | +0.116 |
| serper-s20261121 | complete | 0.861 | +0.075 |
| perplexity-s20261121 | complete | 0.979 | +0.150 |
| parallel-s20261121 | complete | 0.940 | +0.097 |
| no_search-s20261121 | complete | 0.000 | -0.066 |
| offline_pool-s20261121 | complete | 0.935 | +0.275 |
| exa-s20261122 | complete | 0.935 | +0.141 |
| serper-s20261122 | complete | 0.943 | +0.100 |
| perplexity-s20261122 | complete | 0.938 | +0.131 |
| parallel-s20261122 | complete | 0.936 | +0.172 |
| no_search-s20261122 | complete | 0.000 | +0.003 |
| offline_pool-s20261122 | complete | 0.960 | -0.050 |
| exa-s20261123 | complete | 0.930 | +0.009 |
| serper-s20261123 | complete | 0.944 | +0.081 |
| perplexity-s20261123 | complete | 0.941 | +0.016 |
| parallel-s20261123 | complete | 0.935 | +0.025 |
| no_search-s20261123 | complete | 0.000 | -0.009 |
| offline_pool-s20261123 | complete | 0.932 | +0.106 |

### Blocked hits per backend, by tier [P6.8]

| Backend | Calls | Blocked | Tier A | Tier B | Untiered | Calls without tier fields |
|---|---|---|---|---|---|---|
| keenable | 5426 | 237 | 220 | 17 | 0 | 0 |
| exa | 5363 | 175 | 104 | 71 | 0 | 0 |
| serper | 5533 | 274 | 182 | 92 | 0 | 0 |
| perplexity | 5384 | 2018 | 2014 | 4 | 0 | 0 |
| parallel | 5334 | 231 | 231 | 0 | 0 | 0 |

## Robustness (always reported) [P7]

| Grading | Verdict (reported) | Changes vs Codex | Spread | Fraction below |
|---|---|---|---|---|
| jev | Inconclusive | False | 2.2 | 0.77 |
| exact_match | Uninformative: the benchmark could not detect a training effect at this scale | True | 3.7 | 0.1079 |
| codex_needs_review_correct | Inconclusive | False | 1.7 | 0.4005 |

| Judges | n | Agree (correct vs not) | Agree (3-way) |
|---|---|---|---|
| codex_vs_jev | 33264 | 0.974 | 0.973 |
| codex_vs_exact_match | 33264 | 0.658 |  |
| jev_vs_exact_match | 33264 | 0.647 |  |

Needs_review counts: {'codex': 52, 'jev': 16}
Missing exam answers (counted not correct): 0 in 0 cells

| Exam tool | Searches | Failed | Failure rate | Blocked results |
|---|---|---|---|---|
| keenable | 5426 | 2 | 0.0004 | 237 |
| no_search | 0 | 0 |  | 0 |
| exa | 5363 | 0 | 0.0000 | 175 |
| parallel | 5334 | 0 | 0.0000 | 231 |
| perplexity | 5384 | 0 | 0.0000 | 2018 |
| serper | 5533 | 0 | 0.0000 | 274 |

Incomplete or failed runs: []
Missing runs: []
Skipped vendors: []
- Excluded attempt failed/parallel-s20261122.attempt1: exit 3, paused_null_rewards (Jev HTTP 400 'Unknown model' 2026-11-26T00:33:56Z-00:33:58Z); replaced by parallel-s20261122 (session 2, from update 0)
- Excluded attempt failed/no_search-s20261122.attempt1: exit 3, paused_null_rewards (Jev HTTP 400 'Unknown model' 2026-11-26T00:35:36Z-00:35:41Z); replaced by no_search-s20261122 (session 2, from update 0)

### Seed-to-seed spread [P7.6] (other-tools accuracy; controls: all live tools; Codex, pooled)

The bootstrap intervals resample 3 seeds with replacement, so they under-cover once the seed-to-seed spread reaches about 2 points (section 11.7). The permutation test does not depend on this.

| Arm | Seeds | Raw SD [95%] | tau_hat [95%] |
|---|---|---|---|
| exa | 3 | 0.7 [0.2, 2.0] | 0.0 [0.0, 1.9] |
| serper | 3 | 1.3 [0.4, 2.7] | 1.0 [0.0, 2.5] |
| perplexity | 3 | 0.5 [0.2, 1.7] | 0.0 [0.0, 1.5] |
| keenable | 3 | 0.2 [0.1, 1.5] | 0.0 [0.0, 1.3] |
| parallel | 3 | 0.9 [0.2, 2.4] | 0.1 [0.0, 2.2] |
| no_search | 3 | 0.9 [0.2, 2.1] | 0.6 [0.0, 1.9] |
| offline_pool | 3 | 1.1 [0.3, 2.3] | 0.7 [0.0, 2.2] |

Primary vendors, root mean square tau_hat: 0.4 points

Per-seed values for every cell: per_seed_cells.csv

## Exploratory [P8]

None computed by this script.
