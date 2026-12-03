# WO-21 PRECOMMIT_AMEND1 (fill train for Slice 2)

Written 2026-12-03 15:16 ICT, after the saved-cell Slice 2 result was known (no pair in the ±0.02 band; see `slice2.csv`) and before any fill job id exists. Amends `PRECOMMIT.md` (sha256 c4a2918b21cc7dcb7af83c9ac08d854b8d4cf1d90d95980b07316a694d070938). Nothing in PRECOMMIT.md is changed: the band stays ±0.02, the estimand, the panels, the verdict rule, the degraded rule (ID bal acc < 0.25) and the grid G = {42,52,62,72,82} stay as locked.

## What the saved cells say (read before this amendment; all from `leakage_ladder.csv`)
- (c) within-class held-out leakage, grid means: r12 prior100 λ0.5 0.6175, λ2 0.6185; r12 prior0 λ0.5 0.5652, λ2 0.5569. Gap 0.052 to 0.062 > 0.02.
- (c) at λ=0 (no alignment, prior irrelevant) is 0.7467 (r12 baseline), so prior0 (c) must fall from 0.7467 at λ=0 to about 0.56 at λ≥0.5. Assuming (c) is continuous in λ, the prior0 curve crosses the interval [0.5975, 0.6385] (prior100 λ0.5 and λ2, each ± 0.02) at some λ in (0, 0.5). That crossing is not in a saved cell; the fill tests it. If (c) is not monotone or the crossing falls between the ladder points, the result is "band not reached" and nothing is widened.

## Fill (only r12 prior0 cells; same protocol, recipe, batch, epochs and hygiene as r12; wrapper `code/wo21_fill_train.py` calls the repo's `r12_reweight_train.run_one` with output redirected to `~/midl_rev/wo21/fill_runs`)
- Stage F1: prior0, seed 42, λ ∈ {0.05, 0.1, 0.2} (3 runs).
- Selection between F1 and F2 uses within-class leakage (c) of the three seed-42 runs ONLY (`code/fill_select.py`). No AUROC of any fill run is read at that point. TARGET = 0.6180 (mean of the two saved prior100 grid means, rounded). The two λ with the smallest |(c)_seed42 − 0.6180| are kept (ties to the smaller λ). Fewer than 2 clean F1 runs: F2 is not submitted and the result is "fill incomplete".
- Stage F2: the two selected λ × seeds {52,62,72,82} (8 runs). Each selected λ then has the full grid G.
- Total at most 11 runs; r12 dual runs took about 2.0 to 2.3 GPU-h, so about 24 GPU-h; hard cap 32 GPU-h (sum of `wall_seconds`); any job left after the cap is not submitted.
- Hygiene: node002 excluded; any run with NaN or max|z|>1000 in any of the 8 feature files is rejected (CORRUPT_FEATURES.json) and never read; degraded runs (ID bal acc < 0.25) are removed from both arms of a pair.

## Evaluation after F2 (no change to PRECOMMIT.md)
- A fill cell λ_f is in band against a prior100 comparator (λ0.5 and λ2, 5 seeds on G) iff |mean_G(c)(prior0, λ_f) − mean_G(c)(prior100, comparator)| ≤ 0.02, on the same non-degraded seeds in both arms (≥4 common seeds).
- Only for in-band pairs: pooled and class-macro AUROC contrasts (prior0 − prior100) on Fitzpatrick17k, MED-NODE, SD-198 (primary), pad_heldout and SCIN (secondary), with seed-level t-intervals (n−1 df) on the per-seed paired difference; inverted = seed-level interval upper end < 0.5 for each arm.
- If no pair is in band: "band not reached" is reported for slice 2, with the (c) values of the fill cells, and no AUROC contrast is made.
- Fill AUROCs are read only after the (c)-based in-band decision is written to `slice2_fill.csv`.

## Scheduling (user rule: nothing is cancelled; no slot is taken from a queued or running WO-17 / wo07-chk job)
- `code/fill_watch.sh` polls squeue every 5 minutes and submits F1 (`--array=0-2%2 --exclude=node002`, 1 GPU, 4 CPU each, so at most 2 GPUs) and the selector job (afterany F1) only when no job named wo17-* or wo07-chk is queued or running (2 consecutive polls). The selector submits F2 (`--array=0-7%2`). Each submission is logged with the full sbatch command in `logs/fill_watch.log`; job ids go to STATUS when they exist.
