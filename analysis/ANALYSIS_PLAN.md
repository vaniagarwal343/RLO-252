# RLO-252 analysis plan

Status: final. Approved by the user on 2026-11-24 (section 10) and, with the changes marked **[2026-11-27]**, on
2026-11-27, after the training queue ended (21 of 21 runs clean) and the exam-side amendment went in
(`config/AMENDMENTS.md` row 1; settings hash 0021d6ee3d90…, 46 files). The **[2026-11-27]** changes only bring the
plan in line with the amendment's formats and facts. This file is `analysis/ANALYSIS_PLAN.md`. It and the analysis
scripts are covered by the analysis hash (rule 0.16, `analysis/analysis.sha256.json`), made, committed and pushed to
the private repo before any exam answer was generated. Any later change is a new, dated amendment of this plan.
Items marked **[Claude]** are Claude's choices, approved by the user.

## 0. Sources and fixed facts

0.1 Every structural fact comes from `config/rlo.draft.json`, under the training freeze and amendment 1 recorded in
`config/AMENDMENTS.md` and `config/settings.sha256.json`. Config fields used: `arms`, `live_search_backends`,
`seeds.values`, `exam` (`conditions`, `questions`, `answers`, `scores`, `codex_needs_review`, `reporting`),
`questions.final_counts`, `questions.exam.per_dataset`, `queue.caps`. The script reads them from the config at run
time.
0.2 Training arms (`arms`): exa, serper, perplexity, keenable, parallel, no_search, offline_pool.
0.3 Vendor arms: the arms that are also `live_search_backends`: exa, serper, perplexity, keenable, parallel (5).
0.4 Control arms: no_search, offline_pool.
0.5 Seeds (`seeds.values`): 20261121, 20261122, 20261123. Three seeds, no extension. Any later seeds would be a
separate, newly declared follow-up, not part of this analysis.
0.6 Models (`exam.models`): at most 22 = 21 trained + 1 untrained (Qwen/Qwen3-4B-Instruct-2507, pinned revision);
fewer if some runs never finish cleanly (0.15). **[2026-11-27]** All 21 runs finished 30/30 cleanly
(`private/reports/clean_runs.json`, `exam.models_examined`), so 22 models are examined and all 5 vendors are primary
unless that file changes.
0.7 Exam conditions (`exam.conditions`): exa, serper, perplexity, keenable, parallel, no_search. offline_pool is not
an exam condition.
0.8 Live exam tools: the exam conditions that are live backends: exa, serper, perplexity, keenable, parallel.
0.9 Questions (`questions.final_counts.exam`): 126 HotpotQA + 126 MuSiQue = 252; one answer per model × condition ×
question; 33,264 answers with all 22 models (`exam.answers`).
0.10 Graders (`exam.scores`): Codex GPT-6.2 Sol (`gpt-6.2-sol`), grader of record, grades every exam answer; Jev
`jev-1.13.0`, second; normalized exact match, third.
0.11 Scripts: `analyze.py` (all numbers), `convert.py` (graded exam rows to analysis rows), `simulate.py` and
`precision_estimate.py` (section 11), `analysis_hash.py` (0.16), and their tests. Python 3.11.5 (`.venv`),
standard library only. Location (user, 2026-11-24): `analysis/` (drafted in `private/drafts/analysis_next/`; moved
after the training queue ended), with this plan as `analysis/ANALYSIS_PLAN.md`. The analysis hash covers those
tracked files.
0.12 Input. The exam writes one row per answer in `rlo/rl/exam.py`'s format: its KEEP fields plus `model_label`,
`condition` and `mode`. The grading step (`rlo/rl/exam_grading.py`, `exam.grading`) adds `jev` (Jev's grade:
`choice`, `p_chosen`, `probabilities`, `confidence`, `model`, `attempts`; null when Jev still fails after retries),
`codex` (`{"verdict", "reason"}`) and `exact_match` (true, false or null; `rlo/judges/exact_match.py`). A row
without a final answer is graded with an empty candidate answer. `convert.py` turns each graded row into the
analysis row: `question_id`, `dataset`, `arm` (`untrained` for the base model), `seed` (null for untrained),
`condition`, `status`, `codex`, `jev`, `exact_match`, `jev_p_chosen`, `searches`, `search_failures`,
`blocked_results`, `chars_delivered`, `generated_tokens`, `mode`, `model_label`, `attempt_id`, `attempt_seed`.
The conversion checks these facts about exam.py rows and refuses a row that breaks one:
- exam.py's `arm` is the exam condition;
- exam.py's `seed` is the per-attempt seed (kept as `attempt_seed`);
- the training arm and seed come only from `model_label`, which must read `untrained` or `<arm>-s<seed>`;
- `attempt_id` matches `model_label`, condition and question;
- every row has a Codex verdict. A Codex batch that failed leaves its rows' `codex` null; they are graded again
  (`regrade_codex`) before conversion.
**[2026-11-27]** The format is now fixed by amendment 1 (`exam.grading.row_format`). The tests convert rows written by
the real `run_exam_cell` and graded by the real `grade_rows` (with fake judges).
0.13 Question list: the 252 IDs and datasets from the exam question file. The script reads only `id` and `dataset`.
It stops if a dataset count differs from 0.9.
0.14 The script stops on any of these:
- a duplicate answer (same model, condition and question);
- an unknown question, arm, condition or seed;
- a missing untrained model;
- an answer from a run that did not finish cleanly (0.15).
0.15 Which models are examined:
- Only training runs that finished 30/30 updates cleanly are examined. Clean retries count. The list of clean runs
  is an input (`--runs`).
- A missing run may be rerun from update 0 before the exam.
- **Primary vendors:** vendors with 3 clean seeds.
- **Secondary vendors:** vendors with 1 or 2 clean seeds. They are left out of the primary test and reported under
  6.9.
- The primary test needs at least 3 primary vendors. With fewer, every result is exploratory, and the reported
  verdict is "Exploratory only".
0.16 Analysis hash, separate from the training settings hash. One SHA-256 over three things: this plan, the
analysis scripts and tests (0.11), and the exam question ID list. The ID list is one line `<dataset>\t<id>` per
question, in file order; no question text. It is computed by `analysis_hash.py` and written to
`analysis/analysis.sha256.json`. The exam gate (`exam.gate`) opens only when that file exists with a 64-hex
`sha256` and `exam_questions` = 252. Local git history is left as it is.
0.17 **[2026-11-27]** Input files:
- questions: `private/data/questions/exam.jsonl` (only `id` and `dataset` are read);
- graded exam rows: from `runs/exam/<stage>/` (`exam.outputs.laptop`), checkpoint and full stages together,
  converted by `convert.py`;
- exam search ledger: the stages' `ledger.jsonl` (`exam.search_ledger`; stage `exam`);
- clean runs: `private/reports/clean_runs.json` (`--runs`); its excluded attempts are listed under 7.3;
- training metrics for 6.5, 6.6 and 7.4: `analyze.py collect-training` over the run folders (`--training`);
- checkpoint decision: `analysis/checkpoint_decision.json` (4.4).
0.18 **[2026-11-27]** Exam facts from amendment 1 that the analysis states but does not change:
- Per-answer sampling seed: September's rule (`exam.seed_use`). It leaves out model and condition, so every model
  shares the seed on a question under every condition. Paired comparisons therefore share sampling seeds where the
  models' token choices agree; the bootstrap treats each answer as given, as before.
- Decoding as September's exam: temperature 1, top_p 1, top_k 0 (`exam.sampling`).
- Live conditions run question by question across models, in a seeded order per question (`exam.order`).
- Exam caps: 6 pod-hours for the checkpoint, 70 for the full exam; at most 3 searches per question.
- An answer missing because a cap, a guard or a crash stopped a stage is first recovered by resuming the stage
  (`exam.resume`). Only answers still missing when the analysis runs count as not correct (D1), and they are counted
  per cell in 7.3.

## D. Definitions

D1 Correct: the grader's verdict is `correct` (exact match: `true`). Everything else is not correct: `incorrect`,
`needs_review`, null (a failed or unanswered attempt), or no row at all. **[2026-11-27]** An unanswered row is now
graded with an empty answer (incorrect); a Jev grade that failed after retries is null, so not correct in the Jev
variant (7.1).
D2 Cell: (training arm, seed, exam condition). The untrained model has one cell per condition.
D3 Accuracy of a cell: correct answers ÷ 252 (pooled), or ÷ 126 (per dataset). The denominator never changes.
D4 Arm accuracy on a condition: the mean over that arm's clean seeds of cell accuracy.
D5 Gain of a trained model on condition t: its accuracy on t minus the untrained model's accuracy on t, on the same
252 questions.
D6 Own tool: the exam condition with the same name as the training arm. For vendors, their own vendor; for the
no_search arm, the no_search condition. offline_pool and the untrained model have none.
D7 Other tools of an arm: the live exam tools (0.8) minus its own tool. Vendors have 4; controls and the untrained
model have all 5.
D8 Other-tools score of a vendor: the mean over its seeds of the mean gain over its 4 other tools. **This is the
headline score.**
D9 Own-tool score of a vendor: the mean over its seeds of its gain on its own tool.
D10 Spread: the highest minus the lowest other-tools score among the primary vendors.
D11 Points: percentage points. Internally, proportions.
D12 Interval: a 95% percentile bootstrap interval (2.5th and 97.5th percentiles, linear interpolation between order
statistics) from 10,000 resamples (rule 2.8).

## 1. Scores

1.1 Grader of record: Codex.
1.2 `needs_review` counts as not correct. A missing or failed answer counts as not correct (D1).
1.3 No exam question is dropped (D3).
1.4 Gain: D5. Other-tools score: D8 (headline). Own-tool score: D9.
1.5 Every score is reported pooled (252) and per dataset (126 + 126) (`exam.reporting`).

## 2. Primary test (the only confirmatory test)

2.1 Question: does the training vendor matter? Compared: the primary vendors' other-tools scores (D8, 0.15), graded
by Codex, pooled. Needs at least 3 primary vendors (0.15).
2.2 Statistic: the spread (D10).
2.3 Permutation:
- Within each seed, shuffle the primary-vendor labels among that seed's primary-vendor models.
- Recompute every other-tools score with the shuffled labels. A model's other tools follow its shuffled label.
- Recompute the spread.
- 10,000 shuffles, random seed 20261202 **[Claude]**.
2.4 "The training vendor matters": the real spread is strictly larger than more than 95% of the shuffled spreads,
i.e. the fraction of shuffled spreads strictly below the real one is above 0.95. Ties count as not below
**[Claude]**. Also reported: p = (1 + shuffles at or above) ÷ 10,001.
2.5 "No meaningful difference": every primary-vendor pair interval (D12, not corrected) lies within −4 to +4 points.
Per section 11.6, this bound can be reached only if the seed-to-seed spread is at most about 1 point: 55% of null
replicates at a spread of 0, 14% at 1, and 0% at 2 or more.
2.6 "Inconclusive": anything else.
2.7 Precedence: "matters" is checked first, then "no meaningful difference", then "inconclusive" **[Claude]**.
2.8 Intervals:
- Each resample draws 126 questions with replacement within each dataset (HotpotQA, then MuSiQue), and 3 seeds with
  replacement.
- The same draw applies to every arm and every condition (paired). The untrained model has no seed.
- 10,000 resamples, random seed 20261201 **[Claude]**. Python `random` (Mersenne Twister), `.venv` Python 3.11.5.
- Disclosed: with 3 seeds, these intervals under-cover once the seed-to-seed spread reaches about 2 points (section
  11.7). The measured spread is reported (7.6). The permutation test (2.3) does not depend on it.
2.9 The reported verdict follows rule 3.2.

## 3. Sensitivity check (reported before the primary test)

3.1 Pooled training effect: the mean over the primary vendors of their other-tools scores (vendor-trained models
against the untrained model, on live exam tools they did not train on), with its interval.
3.2 Applies only when the computed verdict (rule 2) is not "The training vendor matters". If the 3.1 interval
includes zero, the write-up says the benchmark could not detect a training effect at this scale. Vendor
comparisons are then reported as uninformative, never as "no difference", and the reported verdict becomes
"Uninformative". The computed verdict is still shown. If the computed verdict is "matters", it is reported as it
is, even when the 3.1 interval includes zero (some vendors may help while others hurt).
3.3 Vendor-trained models against each control:
- For each primary vendor and seed: the mean over the vendor's 4 other tools of (vendor model accuracy minus the
  control model's accuracy, same seed, same tool).
- Then the mean over seeds, then over vendors, with its interval. Only seeds that have both models are used.
- Computed once for no_search and once for offline_pool.

## 4. Pre-exam checkpoint

4.1 First, exam answers are generated and graded only for the three Keenable-trained models and the untrained
model, under the keenable and no_search conditions: 4 × 2 × 252 = 2,016 answers. No paid search calls:
- the no_search condition makes none;
- the keenable condition (at most 4 × 252 × 3 = 3,024 Keenable calls) stays inside Keenable's free allowance under
  the Keenable guard (`exam.keenable_guard`). Cap: 6 pod-hours.
4.2 Reported, graded by Codex, pooled and per dataset, each with its interval (`analyze.py checkpoint`):
- the Keenable-trained accuracy per seed, under keenable and under no_search;
- the gain of each Keenable-trained seed over the untrained model, and the mean gain over seeds;
- the seed-to-seed spread: the raw SD across the 3 seeds, and τ̂, the same SD with answer-level noise removed.
  τ̂ is the quantity called τ in section 11. Method of moments: τ̂² = raw variance − ½ × the mean over seed pairs of
  the variance of their paired difference, floored at 0.
Intervals:
- per-seed values and the spread: questions resampled within dataset, seeds fixed;
- means over seeds: rule 2.8.
4.3 The plan states: a seed-to-seed spread above 2 points means the design is unlikely to detect a vendor spread
under 8 points (section 11.5).
- The figure compared with 2 points is τ̂ under the keenable condition, pooled (user, 2026-11-24). The raw SD is
  shown beside it, and the no_search spread next to both.
- The 2-point line is a guide for the user's decision, not a rule.
- The gain over the untrained model, with its interval (4.2), is read alongside it.
- False flags: on simulated data with no true seed-to-seed spread (10.1), τ̂ was above 2 points in 17% of
  replicates and the raw SD in 45%. With three seeds, the spread has two degrees of freedom.
- The checkpoint is an early reading, not the same quantity as section 11's spread: it comes from one arm
  (Keenable) on its own tool plus no_search, while section 11's τ is the spread for any model on the vendor
  comparison's other tools.
4.4 The user then decides whether to run the rest of the exam. The decision and its reason are recorded with a date
(file `analysis/checkpoint_decision.json`: `date`, `decision`, `reason`) before any further exam answer. The full
exam stage (`scripts/exam.py stage full`) and the full analysis both refuse to run without that record.
4.5 These answers are part of the final exam and are not regenerated. The report says they were produced first.
4.6 Nothing in the checkpoint compares vendors. The script refuses any other arm or condition.

## 5. The two tables every report leads with

5.1 Table 1, one row per training arm: exa, serper, perplexity, keenable, parallel, no_search, offline_pool,
untrained.
- Columns: own-tool accuracy, other-tools accuracy, own-tool gain, other-tools gain, each with its interval.
- A dash where a row has no own tool or no model.
- Secondary vendors (0.15) are marked as such.
- Untrained row: other-tools accuracy is the mean over all 5 live tools; its gains read "0 (reference)" **[Claude]**.
5.2 Table 2, the full grid:
- Rows: trained on (the 7 arms + untrained). Columns: tested with (the 6 exam conditions).
- Cell: arm accuracy (D4) with its interval. Own-tool cells are bold.
- A second grid gives the gains.
5.3 Both tables come pooled first; the per-dataset versions are in the secondary section (6.4).
5.4 Files: `table1.csv`, `table1.md`, `table2.csv`, `table2.md`. The CSVs have a `scope` column (pooled, hotpotqa,
musique).

## 6. Secondary (labelled secondary)

6.1 All primary-vendor pairs on the other-tools score (ten with 5 primary vendors), with Holm-corrected intervals.
Exa vs Serper is one of them, with no special status. Holm procedure **[Claude]**:
- Bootstrap two-sided p per pair = min(1, 2 × (min(#draws ≤ 0, #draws ≥ 0) + 1) ÷ 10,001).
- Pairs are ranked by p; m is the number of pairs.
- While every earlier pair was rejected, the pair at rank i gets a percentile interval at level 1 − 0.05/(m − i + 1).
- From the first non-rejected rank i* on, every pair gets level 1 − 0.05/(m − i* + 1).
- Holm-adjusted p = the running maximum of min(1, (m − i + 1) p_(i)).
6.2 Test-time effect: accuracy by exam tool, for the untrained model and averaged over all examined models (equal
weight per model), with intervals. Shown next to characters delivered per result for that tool: total delivered
characters ÷ total delivered results, over the exam search ledger's successful calls.
6.3 Home advantage, on the primary-vendor grid (primary vendors × their live tools, gain): each own-tool cell minus
its row mean minus its column mean plus the grand mean. Given per vendor and as the mean over vendors, with
intervals.
6.4 HotpotQA and MuSiQue separately: Table 1, Table 2 and the vendor pairs per dataset.
6.5 Efficiency, descriptive only:
- exam searches per question and generated tokens per question, per arm × exam tool;
- training searches per attempt, per run.
6.6 Learning during training, descriptive only: per run, the mean Jev reward (`mean_raw_reward_per_update`) over the
last five updates minus the mean over the first five. Null updates are skipped. Training rewards are unsealed when
this plan is hashed (`pilot.reward_numbers`).
6.7 Required by the config (`vendor_notes.serper`): whether trained models search more than the untrained model
(from 6.5).
6.8 Required by the config (`search.reporting`):
- characters per delivered result for every backend (6.2);
- blocked hits per backend, split by tier, from the exam search ledger's `blocked_a` and `blocked_b` fields.
Calls without those fields are counted and shown (`exam.search_ledger.tiers`).
6.9 Secondary vendors (0.15): their seeds, their other-tools score with its interval, and their pairs with every
other vendor. Labelled secondary. Their intervals use only the bootstrap draws that include at least one of their
seeds.

## 7. Robustness (always reported)

7.1 The primary test (rules 2 and 3.2) is rerun three ways:
- graded by Jev;
- graded by exact match;
- graded by Codex with `needs_review` counted as correct. This is the other bound from 1.2; pairing is kept.
For each: the verdict, and whether it differs from the Codex verdict.
7.2 Judge agreement on the exam, over answers that both judges graded:
- Codex vs Jev (three-way, and correct vs not);
- Codex vs exact match, and Jev vs exact match (correct vs not).
Overall and per exam tool. `needs_review` counts per judge (`exam.codex_needs_review`).
7.3 Listed in full: every incomplete or failed training run, every missing run, every rerun, every skipped vendor,
and every missing exam answer (count per cell). **[2026-11-27]** The two excluded attempts in `clean_runs.json`
(parallel-s20261122 and no_search-s20261122, attempt 1, paused on a Jev outage; both trained again from update 0)
are listed with their reason.
7.4 Search failure rate per vendor:
- exam: failed searches ÷ searches, per exam tool;
- training: per run.
7.5 Per-seed values for every cell (every grader variant, pooled and per dataset): `per_seed_cells.csv`.
7.6 Measured seed-to-seed spread, Codex, pooled:
- per arm with at least 2 clean seeds, on other-tools accuracy (vendors) or all live tools (controls);
- given as the raw SD and as τ̂ (method of 4.2), with question-bootstrap intervals;
- plus the root-mean-square τ̂ over the primary vendors, set next to section 11.
The permutation test (2.3) does not depend on this figure.

## 8. Everything else is exploratory and labelled as such.

## 9. Disclosure: result numbers already seen (as of 2026-11-24)

9.1 September (formal-v2-001; Claude-judged, one seed per arm; 150 exam questions; exam conditions Keenable, Valyu,
no search). Written 2026-09-30 and seen by the user then; read by Claude on 2026-11-23:
- Exam accuracy (Keenable / Valyu / no search): original 43.8 / 36.6 / 18.2; trained-none 44.3 / 37.4 / 18.2;
  trained-exa 49.7 / 39.7 / 18.7; trained-serper 49.3 / 39.5 / 18.1; trained-perplexity_search 57.0 / 40.0 / 18.1.
- Contrasts (bounds): search-trained minus trained-none +3.6 to +6.3; exa − none +2.0 to +5.7; serper − none +2.0 to
  +5.0; perplexity − none +6.7 to +8.3. Against the original: exa +1.7 to +7.0, serper +1.7 to +6.3, perplexity
  +6.3 to +9.7, none −1.7 to +2.7. No-search condition within about ±1.5.
- Development (40 questions, own provider): exa 57.5 → 66.7, perplexity 62.5 → 67.5, serper 40.0 → 52.5,
  none 12.5 → 10.0.
- Jev pass: agreement 2147/2250 (95.4%); search-trained − none +4.3 (+1.0, +7.8); exa − none +3.0 (−0.9, +6.7);
  serper − none +3.0 (−0.6, +6.7); perplexity − none +7.0 (+2.3, +12.1). Against the original: exa +3.7 (−0.8,
  +7.8), serper +3.7 (−0.7, +8.1), perplexity +7.7 (+2.7, +12.8), none +0.7 (−1.8, +3.3).
- Valyu search_unavailable per checkpoint: 5, 6, 5, 6, 4 of 150.
- Training no-signal groups, pooled over 4 arms (seen by the user 2026-11-23 at about 04:00Z): HotpotQA 172 all
  correct / 207 all not correct / 100 mixed; MuSiQue 83 / 304 / 93. One exa group had no resolved case (208 if
  counted as not correct).
- For the precision estimate (2026-11-23): September exam verdicts on the live conditions, per dataset. Mean
  accuracy HotpotQA 0.583, MuSiQue 0.277; per-question correct counts out of 10; ANOVA mean squares (in
  `precision_estimate.json`).
9.2 Stage 2 (2026-11-22; untrained model only, training questions, not the exam set). In `stage2_report.json` and
`stage2_tables.md`, written by Claude. The batched comparison is quoted in the config (`exam.generation.basis`).
- Untrained accuracy by tool, Codex (n): exa 0.625 (40), keenable 0.500 (90), no_search 0.24 (100), offline_pool
  0.45 (40), parallel 0.55 (40), perplexity 0.65 (40), serper 0.475 (40); overall 0.459 (390). Jev and exact-match
  versions are in the same file.
- Batched vs sequential: no_search 0.24 vs 0.24 (50); keenable 0.44 vs 0.28 (25). HTTP 429 on 13 of 26 batched
  Keenable searches; Keenable searches per attempt 1.04.
- Characters delivered per result (probe means): Serper 140, offline_pool 546, Exa 776, Keenable 801, Perplexity
  940, Parallel 1,537.
- Judge agreement (390 answers): Codex–Jev 0.967, Codex–exact match 0.774, Jev–exact match 0.787.
- Calibration (300 September exam answers): Codex 106 correct / 178 incorrect / 16 needs_review. The pairwise
  agreement table is in HANDOFF §1.
9.3 Shakedown Keenable runs (pilot attempt 3c, 2026-11-22/23; never counted as the Keenable arm):
- No-signal groups (seen by the user 2026-11-23 at about 04:00Z): HotpotQA 124 all correct / 34 all not correct;
  MuSiQue 62 / 96.
- Operations report (2026-11-23):
  - s20261121: 23/30 updates; searches per attempt 0.965 (first 5: 0.997, last 5: 0.997); 5 updates with no
    learning signal; 152 of 184 zero-signal groups; 1,483 Keenable calls.
  - s20261122: 24/30 updates; searches per attempt 0.912 (0.791 / 1.019); 7 updates with no learning signal; 164 of
    192 zero-signal groups; 1,459 Keenable calls.
- Incident: 5 Jev needs_review on one question (5 of 8 attempts gave the same 18-character answer after 1 search).
9.4 Stays sealed until the plan is hashed (6.6):
- `private/reports/pilot_sealed_rewards*.json` (the shakedown runs' per-update mean reward and their all-correct /
  all-wrong / mixed counts);
- every training-queue reward and accuracy number;
- the per-arm split of September's no-signal groups (computed in an earlier session, not shown to the user).
No exam answer exists.
9.5 Counted as already seen (user, 2026-11-24): the reward-derived operations numbers, i.e. zero-signal groups and
updates with no learning signal, in the shakedown reports (above) and the training-queue reports (as the other
session reports them; added here with dates).
Training queue, from `private/reports/pilot_operations.md` (operations report, written 2026-11-27 after the queue
finished; read by Claude 2026-11-27). Per run: updates with no learning signal (of 30); zero-signal groups (of 240);
Jev needs_review.

| Run | s20261121 | s20261122 | s20261123 |
|---|---|---|---|
| exa | 4; 193; 0 | 12; 206; 0 | 8; 204; 0 |
| serper | 1; 165; 1 | 2; 163; 3 | 2; 170; 2 |
| perplexity | 6; 199; 0 | 5; 201; 0 | 10; 204; 0 |
| keenable | 6; 203; 0 | 8; 202; 0 | 10; 206; 0 |
| parallel | 4; 189; 0 | 9; 203; 0 | 6; 200; 0 |
| no_search | 12; 214; 0 | 8; 211; 0 | 16; 224; 0 |
| offline_pool | 10; 208; 0 | 8; 206; 0 | 11; 215; 0 |

Excluded attempts: parallel-s20261122 attempt 1 (24/30 updates; 4 updates with no learning signal; 157 of 192
zero-signal groups), no_search-s20261122 attempt 1 (0/30). The same report also gives, not reward-derived: searches
per attempt (all updates; first 5 / last 5), search failures (0 for every run), null rewards (0), Jev failed calls
(0 for clean runs), seconds per update, peak GPU memory, Keenable calls and credits, search calls
per run, pod hours (72.5) and cost. Rewards and accuracies stay sealed until the plan is hashed (9.4).
9.6 Not checked: earlier sessions' transcripts were not searched. This list comes from HANDOFF, the reports and the
config. Numbers the training-queue session shows the user from now on are added here with dates.
**[2026-11-27]** This session did not read `private/reports/pilot_operations.md` (the queue's operations report,
rewards sealed) and did not open `runs/`. It read `private/reports/clean_runs.json` (operations facts only, no reward
numbers). The amendment's smoke test answered 60 training questions (not exam questions); whether its grades were
shown to the user is not checked here.
9.7 The checkpoint numbers (section 4) are shown to the user before the rest of the exam. They are listed here with
their date, together with the decision record.

## 10. Decisions (user, 2026-11-24)

| Item | Decision |
|---|---|
| A1 | No settings hash quoted; points to `config/settings.sha256.json` (0.1). |
| A2 | Plan hashed, committed and pushed to the private repo before any exam answer (preamble). |
| A3 | Moot (rule 4 dropped). |
| A4 | 30/30 clean runs only, clean retries included; reruns from update 0 allowed before the exam; a vendor short of 3 clean seeds is secondary; the primary test needs ≥ 3 vendors, otherwise everything is exploratory; home advantage on the primary vendors (0.15, 6.3, 6.9). |
| B1 | Seed extension dropped; three seeds; later seeds would be a separate, newly declared follow-up (0.5). |
| B2 | Codex grades every exam answer; exam.py is changed in the exam-side amendment (0.10, list item 1). |
| B3 | The plan names the config fields it uses (0.1); wording fixes are in the exam-side list (item 3). |
| B4 | Blocked hits by tier: exam-side list (item 2); graded-row format fixed then; plan hashed after (0.12, 6.8). |
| B5 | Training rewards unsealed when the plan is hashed (6.6, 9.4). |
| B6 | Separate analysis hash over plan, scripts and exam question ID list; local history left alone (0.16). |
| C1 | no_search arm's own tool = no_search condition (D6). |
| C2 | Rule 3.2 applies only when the computed verdict isn't "matters" (3.2). |
| C3 | ±4 kept, with section 11.6 stated next to it (2.5). |
| C4 | Seed resampling kept and disclosed; measured spread reported; permutation test independent of it (2.8, 7.6). |
| C5 | Other bound: needs_review counted as correct (7.1). |
| C6 | Claude's choices approved; graded-row format built from exam.py's real rows with a tested conversion (0.12). |
| C7 | Reward-derived operations numbers count as seen (9.5). |
| New | Pre-exam checkpoint (section 4). |

Decided 2026-11-24 (user; these were Claude's drafting choices):
10.1 The checkpoint's 2-point comparison uses τ̂ (noise removed) under the keenable condition, pooled, with the raw
SD shown beside it (4.3). The line is a guide for the user's decision, not a rule; the gain over the untrained model
is read alongside it. Basis, checked on simulated data (`simulate.py` additive model, τ = 0, Keenable 3 seeds +
untrained, 60 replicates, 2026-11-24):
- the raw SD averages 2.0 points and is above 2 points in 45% of replicates;
- the answer-level noise SD per model is 2.4 points;
- τ̂ averages 0.7 points and is still above 2 points in 17% of replicates.
So the flag can fire with no true seed-to-seed spread. With 3 seeds, τ̂ has 2 degrees of freedom, and its
question-bootstrap interval does not include that seed uncertainty.
10.2 As drafted: the checkpoint spread comes from one arm (Keenable) on its own tool plus no_search. Section 11's τ
is the spread for any model on the vendor comparison's other tools. The checkpoint is an early reading, not the same
quantity (stated in 4.3).
10.3 As drafted: secondary-vendor intervals (6.9) use only the bootstrap draws that include one of their seeds.
10.4 As drafted: reruns before the exam (0.15) are training runs under the frozen settings, from update 0. Whether
to run them, and their pod time, is the user's call at the time. `queue.caps` covers the queue session only.
10.6 Final location of the scripts and the plan: 0.11 and the preamble.
10.7 **[2026-11-27, Claude; approved by the user 2026-11-27]** Alignment with amendment 1: 0.6, 0.12, 0.16, 0.17, 0.18, D1, 4.1, 4.4,
6.8, 7.3, 9.6. No rule, test, threshold or seed of the analysis changed.

10.5 Statistical notes on the rules as given:
- (a) With 3 seeds, resampling seeds with replacement gives only 10 distinct seed sets and shrinks seed variance by
  2/3. Intervals therefore under-cover when the seed-to-seed spread is real (section 11; disclosed under 2.8).
- (b) In the permutation test a shuffled label moves the excluded tool, so a model's own-tool cell enters its
  shuffled score. With a home advantage, this widens the shuffled spreads (conservative).

## 11. Precision estimate (before any exam data)

11.1 Source: September formal-v2-001 exam verdicts (Claude; needs_review = not correct), 5 checkpoints × {Keenable,
Valyu} × 75 questions per dataset. Script `precision_estimate.py`; output `private/drafts/precision_estimate.json`
(produced by the 2026-11-23 version of the scripts; that version's bootstrap and permutation code is unchanged in
`analysis_next/`).
11.2 Model: latent threshold (probit). The question, question × tool and question × model SDs, plus the mean, were
fitted to September's mean squares per dataset. Check on the unfitted residual mean square: HotpotQA, model 0.075
vs September 0.050; MuSiQue, 0.052 vs 0.044. The model is noisier than September, so the widths below lean
conservative.
11.3 Design simulated: 5 vendors × 3 seeds + untrained, 5 live tools, 126 + 126 questions, no true vendor
difference, +3-point training gain. Seed-to-seed spread τ = the SD of a model's accuracy offset across seeds.
200 replicates × 1,000 resamples (rule 2.8 bootstrap).

| τ (points) | Mean 95% width, one vendor pair (points) | Coverage of true 0 | P(all 10 pairs within ±4) | Pair difference detectable at 80% power (≈ 0.71 × width) |
|---|---|---|---|---|
| 0 | 4.7 | 0.99 | 0.55 | 3.4 |
| 1 | 5.4 | 0.97 | 0.14 | 3.9 |
| 2 | 6.8 | 0.90 | 0.00 | 4.9 |
| 3 | 8.6 | 0.84 | 0.00 | 6.1 |

11.4 Primary permutation test: the share of 100 replicates that give "matters" (1,000 shuffles each). Δ = the true
spread. Each cell shows two layouts: one vendor Δ above four equal ones / five vendors evenly spaced over Δ.

| τ | Δ=0 | Δ=2 | Δ=4 | Δ=6 | Δ=8 | Δ=10 |
|---|---|---|---|---|---|---|
| 0 | 0.06 / 0.06 | 0.30 / 0.21 | 0.78 / 0.52 | 0.90 / 0.76 | 0.97 / 0.89 | 0.98 / 0.96 |
| 1 | 0.03 / 0.03 | 0.16 / 0.15 | 0.51 / 0.38 | 0.78 / 0.64 | 0.95 / 0.85 | 0.98 / 0.94 |
| 2 | 0.06 / 0.06 | 0.10 / 0.10 | 0.33 / 0.21 | 0.58 / 0.36 | 0.77 / 0.62 | 0.86 / 0.78 |
| 3 | 0.08 / 0.08 | 0.07 / 0.04 | 0.15 / 0.15 | 0.24 / 0.23 | 0.48 / 0.39 | 0.72 / 0.51 |

11.5 Smallest spread likely to be detected (≥ 80% power), as one vendor apart / evenly spread:
- τ = 0: about 5 / 7–8 points;
- τ = 1: about 6–7 / 8;
- τ = 2: about 8 / over 10;
- τ = 3: over 10.
Hence the checkpoint statement (4.3): a spread above 2 points makes a vendor spread under 8 points unlikely to be
detected.
11.6 "No meaningful difference" (rule 2.5) is reachable only with τ ≤ 1: 55% of null replicates at τ = 0, 14% at
τ = 1, 0% at τ ≥ 2.
11.7 With 3 seeds the interval under-covers once τ ≥ 2 (0.90 at τ = 2, 0.84 at τ = 3), as noted in 10.5(a).
11.8 Not known:
- the real τ (September had one seed per arm; the checkpoint gives the first reading, 4.2);
- Codex vs Claude grading;
- that RLO-252's questions passed an extra screen.
Monte Carlo error: ±0.05 on the power shares.
11.9 Simulated with 5 primary vendors. With 3 or 4 primary vendors (0.15), power is lower; this was not simulated.
