# WO-08 REPORT: label-shift contrasts paired by seed, six-cell regression, run-to-run noise (paper B, DANN)

Code: `~/midl_rev/wo08/wo08.py` (copy in `work_orders/midl_rev/wo08/`). 2026-12-03 ICT. Read-only on saved results.
Sources: `results/paperB/r6/r1/cur/summary.csv` (cells shift 0/50/100%, lambda 0.5 and 2, seeds 42..82), `results/paperB/r5/t1last/features_last` via `~/midl_rev/wo02/t1last_recomputed_per_run.csv` (Table 1 sweep, lambda 2), `results/paperB/r9/e1/runs/*/summary.json` (six-class), `results/paperB/r6/r1/cur/leakage_matched/pool.csv` (regression pool). Degraded run excluded as in the paper: shift 0%, lambda 2, seed 52, ID balanced accuracy 0.1388.

## Acceptance: Table 3 / Table 11 cell means reproduce? **match**
All 30 printed means of Table 3 (5 sets x 6 cells) and its leakage column agree to 3 decimals with the means of the saved per-run values (`table3_cell_means_from_runs.csv`); Table 11 means and s.d. were checked in WO-02 (35/35).

## Step 1: where 0.361 / 0.243 / 0.372 come from (lambda 2; shift 0% minus shift 100%)

| set | paired seeds | paired mean | seed-bootstrap 95% | shift-0% mean (n) | shift-100% mean (n) | difference of table means |
|---|---|---|---|---|---|---|
| pad_heldout | 42 62 72 82 | **0.0935** | [0.0821, 0.1088] | 0.4584 (4) | 0.3679 (5) | 0.0905 |
| fitzpatrick17k | 42 62 72 82 | **0.3611** | [0.3233, 0.3989] | 0.6909 (4) | 0.3397 (5) | 0.3513 |
| mednode | 42 62 72 82 | **0.2430** | [0.2152, 0.2628] | 0.5408 (4) | 0.2980 (5) | 0.2427 |
| sd198 | 42 62 72 82 | **0.3723** | [0.3307, 0.4138] | 0.6937 (4) | 0.3253 (5) | 0.3683 |
| scin | 42 62 72 82 | **0.2177** | [0.1804, 0.2790] | 0.7317 (4) | 0.5195 (5) | 0.2122 |

Text says 0.361 / 0.243 / 0.372 (Fitzpatrick17k, MED-NODE, SD-198) and +0.093 (pad_heldout): **match** the paired values over the four seeds 42, 62, 72, 82 (0.3611, 0.2430, 0.3723, 0.0935). The table means differ (0.3513, 0.2427, 0.3683, 0.0905) because shift 0% has four seeds and shift 100% has five, as the preliminary read said. What is missing in the paper is only the label 'paired over the four common seeds'; the seed-bootstrap intervals are in the table above.

Lambda 0.5 (all five seeds in both cells, so paired = table difference): pad_heldout 0.1379 [0.0999, 0.1706]; fitzpatrick17k 0.2871 [0.2711, 0.3090]; mednode 0.2145 [0.1713, 0.2569]; sd198 0.2990 [0.2780, 0.3274]; scin 0.1839 [0.1521, 0.2144]. Shift 50% contrasts (0-50, 50-100) are in `paired_labelshift.csv` with per-seed values.

## Step 2: run-to-run noise, lambda 2, shift-100% runs of Table 3 minus Table 1 sweep (same seeds 42, 52, 62, 72, 82, trained separately)

| set | mean Table 3 runs | mean Table 1 runs | mean diff | s.d. of diff | min / max | six-class minus shift 100% (Table 13 gap) |
|---|---|---|---|---|---|---|
| pad_heldout | 0.3679 | 0.3805 | **-0.0126** | 0.0330 | -0.0455 / +0.0400 | +0.0045 |
| fitzpatrick17k | 0.3397 | 0.4049 | **-0.0652** | 0.0528 | -0.1320 / +0.0116 | +0.0221 |
| mednode | 0.2980 | 0.2882 | **+0.0098** | 0.0554 | -0.0636 / +0.0780 | +0.0141 |
| sd198 | 0.3253 | 0.3755 | **-0.0502** | 0.0560 | -0.1122 / +0.0372 | +0.0138 |
| scin | 0.5195 | 0.5510 | **-0.0315** | 0.0725 | -0.1118 / +0.0848 | -0.0230 |

- 0.368 vs 0.381 on pad_heldout is the mean of the five per-seed differences: -0.0126 (s.d. 0.0330; per seed 42:-0.0342 52:-0.0154 62:-0.0081 72:+0.0400 82:-0.0455). **match**
- The same-recipe, same-seed gap is -0.0652 on Fitzpatrick17k (s.d. 0.0528), -0.0502 on SD-198 and -0.0315 on SCIN: larger than the six-class gaps of +0.0221, +0.0138 and -0.0230. On Fitzpatrick17k and SD-198 the six-class vs shift-100% difference (0.022, 0.014) is smaller than the run-to-run difference of the identical recipe (0.065, 0.050), and on MED-NODE (0.014 vs 0.010) they are the same size. The statement 'at most 0.022' is true; the noise floor for a retrained recipe is above it on two of the three sets, so the six-class result says 'no detectable effect', not 'effect of at most 0.022'.
- Paired seed-bootstrap intervals of the run-to-run difference: pad_heldout [-0.0364, 0.0179]; fitzpatrick17k [-0.1061, -0.0246]; mednode [-0.0337, 0.0513]; sd198 [-0.0922, -0.0026]; scin [-0.0813, 0.0299] (Fitzpatrick17k and SD-198 exclude 0).

## Step 3: label-shift coefficient on the six identifying cells (lambda {0.5, 2} x shift {0, 0.5, 1})

n = 6 cells, 29 runs (not 79). Leakage = `leakage` of `pool.csv` (the one used for Table 12). Shift coded 0, 0.5, 1 (1 = ISIC's own mix). No recipe term (one recipe). Intervals: six cell means: OLS t-interval (3 df with leakage, 4 df without); 29 runs: pairs bootstrap with the 5 seeds as clusters, and the paper's wild cluster bootstrap (Webb) with the 6 cells as clusters, 2000 draws each.

| set | printed Table 12 (n=79) | 6 cell means, shift + leakage | 29 runs, seed-cluster bootstrap | 29 runs, wild Webb 6 cells | 6 cell means, shift only |
|---|---|---|---|---|---|
| fitzpatrick17k | -0.167 [-0.217, -0.116] (n=79) | -0.169 [-0.323, -0.015] | -0.233 [-0.289, -0.153] | -0.233 [-0.296, -0.168] | -0.319 [-0.436, -0.203] |
| mednode | -0.108 [-0.150, -0.065] (n=79) | +0.006 [-0.059, +0.070] | -0.109 [-0.138, -0.066] | -0.109 [-0.138, -0.080] | -0.229 [-0.393, -0.065] |
| sd198 | -0.173 [-0.222, -0.124] (n=79) | -0.146 [-0.296, +0.005] | -0.233 [-0.294, -0.133] | -0.233 [-0.303, -0.164] | -0.334 [-0.474, -0.194] |
| pad_heldout | +0.034 [-0.062, +0.126] (n=79) | -0.247 [-0.355, -0.140] | -0.163 [-0.213, -0.141] | -0.163 [-0.192, -0.134] | -0.114 [-0.213, -0.015] |

What this says (no interpretation beyond the numbers):
- Fitzpatrick17k: six-cell coefficient -0.169 [-0.323, -0.015], close to the printed -0.167, but the interval is wide (3 df) and only just excludes 0.
- MED-NODE: with leakage in the model the six-cell coefficient is +0.006 [-0.058, +0.070]; the printed -0.108 does not appear on the six cells. Without leakage it is -0.229 [-0.392, -0.065].
- SD-198: -0.146 [-0.296, +0.005] on the six cell means (includes 0); printed -0.173.
- pad_heldout: the six cells give -0.247 [-0.355, -0.140] (cell means) and -0.163 on 29 runs, both excluding 0; printed Table 12 says +0.034 [-0.062, +0.126] ('not counted'). The 79-run pool and the six cells disagree in sign for pad_heldout. This is a mismatch with the printed row, reported as is.
- With 29 runs and a seed-cluster or cell-cluster wild bootstrap the shift coefficient is -0.23 on Fitzpatrick17k and SD-198 and -0.11 on MED-NODE with intervals that exclude 0 (Webb over 6 clusters is known to be unreliable; reported next to the pairs bootstrap).

## Step 4: single statements
- 'all-PAD leakage 0.791 vs 0.634' (lambda 2, shift 0% vs 100%): `leakage` mean 0.7905 (4 seeds, s.d. 0.0076) vs 0.6341 (5 seeds, s.d. 0.0536) in `r6/r1/cur/summary.csv` (identical in `pool.csv`): **match**.
- 'paired difference +0.093 on pad_heldout': 0.0935 [0.0821, 0.1088] over seeds 42, 62, 72, 82: **match**.

## Files
`paired_labelshift.csv`, `runtorun_noise.csv`, `regression_six_cells.csv`, `table3_cell_means_from_runs.csv`, `leakage_check_*.csv`, `degraded_excluded.json`, `wo08.py`, `report.py`.
