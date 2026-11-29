# RLO-252 disclosure log (plan 9.7)

## 2026-11-27, after the checkpoint (plan 9.7; disclosure only, no analysis rule changed)

Written into the plan on 2026-11-27 (commit 5a65cca) and moved here on 2026-11-29 (user), so that
`analysis/ANALYSIS_PLAN.md` is again byte for byte the hashed text (commit 92930ab, analysis hash 6a517350f1c2…).

Checkpoint numbers seen by the user on 2026-11-27 (`analyze.py checkpoint`, graded by Codex; percentage points
[95% interval]; 2,016 answers, 0 missing):

| Scope | Condition | Untrained | s20261121 | s20261122 | s20261123 | Mean of seeds | Mean gain |
|---|---|---|---|---|---|---|---|
| pooled | keenable | 56.0 [50.0, 61.9] | 61.5 [55.6, 67.1] | 64.3 [58.3, 69.8] | 63.9 [58.3, 69.4] | 63.2 [57.4, 68.9] | 7.3 [3.2, 11.6] |
| pooled | no_search | 15.9 [11.9, 20.2] | 18.7 [14.3, 23.0] | 18.7 [14.3, 23.4] | 19.0 [14.7, 23.8] | 18.8 [14.4, 23.4] | 2.9 [1.1, 5.0] |
| hotpotqa | keenable | 72.2 [64.3, 80.2] | 76.2 [68.3, 83.3] | 77.0 [69.8, 84.1] | 77.8 [70.6, 84.9] | 77.0 [69.6, 84.1] | 4.8 [−0.8, 10.6] |
| hotpotqa | no_search | 28.6 [20.6, 36.5] | 32.5 [24.6, 41.3] | 32.5 [24.6, 41.3] | 33.3 [25.4, 42.1] | 32.8 [24.6, 41.3] | 4.2 [1.1, 7.9] |
| musique | keenable | 39.7 [31.0, 48.4] | 46.8 [38.1, 55.6] | 51.6 [42.9, 60.3] | 50.0 [41.3, 58.7] | 49.5 [40.7, 58.2] | 9.8 [4.0, 15.9] |
| musique | no_search | 3.2 [0.8, 6.3] | 4.8 [1.6, 8.7] | 4.8 [1.6, 8.7] | 4.8 [1.6, 8.7] | 4.8 [1.6, 8.7] | 1.6 [0.0, 4.0] |

Per-seed gains over the untrained model, pooled: keenable 5.6 [1.2, 9.9], 8.3 [4.4, 12.7], 7.9 [4.0, 12.3];
no_search 2.8 [0.8, 4.8], 2.8 [0.8, 4.8], 3.2 [1.2, 5.6]. Per dataset: hotpotqa keenable 4.0 [−1.6, 10.3],
4.8 [−0.8, 10.3], 5.6 [0.0, 11.9]; hotpotqa no_search 4.0 [0.8, 7.9], 4.0 [0.8, 7.9], 4.8 [1.6, 8.7]; musique
keenable 7.1 [1.6, 13.5], 11.9 [6.3, 18.3], 10.3 [4.8, 15.9]; musique no_search 1.6 [0.0, 4.0] for each seed.
Seed-to-seed spread, pooled: keenable raw SD 1.5 [0.5, 3.1], τ̂ 1.2 [0.0, 2.9]; no_search raw SD 0.2 [0.0, 1.0],
τ̂ 0.0 [0.0, 0.9]. Spread flag (τ̂, keenable, pooled): 1.2 points, not above 2. Codex needs_review 5.
Also seen: Codex–Jev agreement 1,973 of 2,016 (97.9%; 98.2% of the 2,009 rows where both gave correct or incorrect,
kappa 0.963); Jev needs_review 2; no null grade; 43 Codex–Jev disagreements, 15 of them shown with answers.
Decision record (`analysis/checkpoint_decision.json`, user, 2026-11-27): decision "continue with the full exam";
reason "With Keenable search, training raised accuracy by 7.3 points [3.2, 11.6] over the untrained model. The
seed-to-seed spread estimate is 1.2 points, below the 2-point guide. Codex and Jev agreed on 97.9% of answers and no
answer was missing."
