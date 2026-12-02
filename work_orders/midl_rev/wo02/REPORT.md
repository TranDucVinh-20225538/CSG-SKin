# WO-02 REPORT: seed-level intervals and 'inverted' recomputed on them (paper B, DANN)

Run: `~/midl_rev/wo02/wo02.py` (2026-12-03, ICT). Code and outputs are in `~/midl_rev/wo02/` and `work_orders/midl_rev/wo02/`.

## Method
- Per-seed Mahalanobis AUROC (class-conditional, OOD-positive) from raw run files, never from the number stores.
  - Table 1 (pad_heldout, Fitzpatrick17k), last checkpoint: `results/paperB/r5/t1last/summary.csv` (rows `checkpoint==last`).
  - Table 9 (MED-NODE, SD-198, SCIN), same runs: NOT saved per seed, so recomputed from `results/paperB/r5/t1last/features_last/<run>/*.npz` with the r5_common Mahalanobis (shared covariance + 1e-3 I, min over classes). The same code also re-derives pad_heldout and Fitzpatrick17k for all 35 runs and agrees with the saved csv to 5e-5 (`t1last_recomputed_per_run.csv`).
  - Table 2 A4 (last.ckpt): `results/paperB/r5/p8/summary.csv`. DINOv2-S/14 dual: `results/paperB/r7/t1/BOOTSTRAP.json` (`per_seed[..].point`).
  - Table 11 and Table 3 (Table 3 prints only means of the same cells): `results/paperB/r6/r1/cur/summary.csv`. Table 13 six-class: `results/paperB/r9/e1/runs/*/summary.json` (`metrics.ood.<set>.mahalanobis_classcond`).
- Per cell: n, mean, sd (n-1), min, max; (a) t-interval of the mean, n-1 df; (b) percentile bootstrap over seeds, 2000 draws, `numpy.default_rng(crc32(cell id) xor 20261203)`.
- inverted_seed = upper end of (a) < 0.5. `inverted_seed_boot` = upper end of (b) < 0.5 (extra column). inverted_paper = the printed bold / `yes` / `met` marker, parsed from `paper/midl/paper_b.tex`.
- Degraded run excluded, as in the paper: Table 11, shift 0%, lambda 2, seed 52, ID balanced accuracy 0.1388 (<0.25). So that cell has n=4 (`degraded_excluded.json`).
- Seeds: {42,52,62,72,82} at lambda 0 and 2, {42..46} elsewhere in Tables 1/9; Table 11 and 13 use 5 seeds per cell (4 for shift 0%, lambda 2).

## Acceptance check: printed mean and s.d. reproduced? **match**
- T1: 14 cells; mean matches printed value (3 decimals) in 14/14; s.d. in 14/14.
- T9: 21 cells; mean matches printed value (3 decimals) in 21/21; s.d. in 21/21.
- T2: 30 cells; mean matches printed value (3 decimals) in 30/30; s.d. in 0/0.
- T3: 35 cells; mean matches printed value (3 decimals) in 35/35; s.d. in 0/0.
- T11: 35 cells; mean matches printed value (3 decimals) in 35/35; s.d. in 35/35.
- T13: 10 cells; mean matches printed value (3 decimals) in 10/10; s.d. in 10/10.
- Every cell of Table 11 is in `cells_seed_ci.csv` (35 rows: 5 sets x 7 cells).

## Verdict changes (paper rule -> seed-level t rule); 9 cells, none in Tables 1, 9, 13

| table | set | recipe | lam | shift | n | mean | t-interval | boot interval | k/n | paper | seed t | seed boot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T2 | fitzpatrick17k | A4 | 2 | 100 | 5 | 0.4578 | [0.3819, 0.5338] | [0.4086, 0.5043] | 3/5 | yes | no | no |
| T2 | sd198 | A4 | 2 | 100 | 5 | 0.4301 | [0.3546, 0.5055] | [0.3836, 0.4745] | 5/5 | yes | no | yes |
| T2 | pad_heldout | DINOv2 | 2 | 100 | 5 | 0.4477 | [0.3924, 0.5029] | [0.4201, 0.4858] | 4/5 | yes | no | yes |
| T2 | fitzpatrick17k | DINOv2 | 2 | 100 | 5 | 0.4719 | [0.3884, 0.5554] | [0.4221, 0.5234] | 3/5 | yes | no | no |
| T2 | sd198 | DINOv2 | 2 | 100 | 5 | 0.4610 | [0.3789, 0.5430] | [0.4191, 0.5172] | 4/5 | yes | no | no |
| T11 | pad_heldout | R1 | 2 | 50 | 5 | 0.4686 | [0.4350, 0.5021] | [0.4513, 0.4931] | 4/5 | yes | no | yes |
| T11 | fitzpatrick17k | R1 | 0.5 | 50 | 5 | 0.4550 | [0.3118, 0.5983] | [0.3746, 0.5455] | 4/5 | yes | no | no |
| T11 | fitzpatrick17k | R1 | 2 | 50 | 5 | 0.4566 | [0.3796, 0.5337] | [0.4055, 0.4959] | 3/5 | yes | no | yes |
| T11 | sd198 | R1 | 0.5 | 50 | 5 | 0.4283 | [0.2989, 0.5576] | [0.3564, 0.5107] | 4/5 | yes | no | no |

Named by the reviewer, checked:
- Table 11, fitzpatrick17k, shift 50%, lambda 0.5: n=5, mean 0.4550, sd 0.1154, min 0.3506, max 0.6341; t [0.3118, 0.5983]; boot [0.3746, 0.5455]; printed [0.443, 0.468], k/n 4/5, paper **yes**, seed rule **no** -> VERDICT CHANGES.
- Table 11, fitzpatrick17k, shift 100%, lambda 2: n=5, mean 0.3397, sd 0.0654, min 0.2454, max 0.4111; t [0.2584, 0.4209]; boot [0.2902, 0.3877]; printed [0.328, 0.352], k/n 5/5, paper **yes**, seed rule **yes** -> verdict holds.
  (Source: `results/paperB/r6/r1/cur/summary.csv`, printed values `paper_b.tex` Table 11.)

Cells that keep their verdict but only just (seed t upper end between 0.40 and 0.50, 'yes' in both): 
- T1 main pad_heldout lam 0.25 shift 100: n=5 mean 0.4446, t_hi 0.4720, boot_hi 0.4631, k/n 4/5
- T1 main pad_heldout lam 4 shift 100: n=5 mean 0.4160, t_hi 0.4576, boot_hi 0.4437, k/n 5/5
- T1 main pad_heldout lam 8 shift 100: n=5 mean 0.4388, t_hi 0.4635, boot_hi 0.4520, k/n 5/5
- T2 A4 pad_heldout lam 2 shift 100: n=5 mean 0.4518, t_hi 0.4696, boot_hi 0.4627, k/n 4/5
- T11 R1 pad_heldout lam 2 shift 0: n=4 mean 0.4584, t_hi 0.4628, boot_hi 0.4606, k/n 4/4
- T11 R1 sd198 lam 2 shift 50: n=5 mean 0.4323, t_hi 0.4906, boot_hi 0.4668, k/n 4/5

## The numbers for the abstract (seeds 42, 52, 62, 72, 82; `abstract_numbers.json`)
1. pad_heldout, lambda 2 mean = **0.3805**, seed s.d. 0.0229. Seed-level 95% t-interval **[0.3521, 0.4090]**; seed bootstrap interval **[0.3621, 0.3959]**. Printed bracket [0.358, 0.404] = the saved patient bootstrap (`r5/t1last/BOOTSTRAP.json`, 0.3583, 0.4035) and at the same time mean -/+ s.d. (0.3576, 0.4035): the two agree to 3 decimals, so the WO statement holds numerically; it is not a seed-level interval of the mean.
2. Paired lambda 2 minus lambda 0, EfficientNet-B3, pad_heldout: **-0.4442** [-0.4654, -0.4174] seed bootstrap (t-interval [-0.4816, -0.4069]); paper -0.444 [-0.465, -0.417]: **match**. Fitzpatrick17k: -0.3067 [-0.3339, -0.2794] vs paper -0.307 [-0.334, -0.275]: lower end matches, upper end here is -0.2794 (paper -0.275): **close, differs in the third decimal of the upper end** (the bootstrap of 5 seeds is discrete, so the 97.5th percentile moves with the random draws; the mean matches).
3. DINOv2-S/14 dual, pad_heldout: **-0.3834** [-0.4278, -0.3292] (t [-0.4606, -0.3062]); paper -0.383 [-0.428, -0.329]: **match**. Other sets: Fitzpatrick17k -0.3064 [-0.3609, -0.2445], MED-NODE -0.2178 [-0.2533, -0.1827], SD-198 -0.3291 [-0.3714, -0.2699].
4. ID balanced accuracy paired change (abstract -0.009 [-0.026, +0.006]): -0.0091 [-0.0260, 0.0064] seed bootstrap; t-interval [-0.0348, 0.0166]: **match**; the t-interval is wider and includes zero as well.
5. Unseen datasets in the abstract, seed-level (lambda 2, n=5): Fitzpatrick17k 0.4049 t [0.3669, 0.4428] boot [0.3811, 0.4286]; MED-NODE 0.2882 t [0.2545, 0.3219] boot [0.2665, 0.3099]; SD-198 0.3755 t [0.3438, 0.4073] boot [0.3564, 0.3954]. All three upper ends are below 0.5.

## Table 2 brackets: what is each printed bracket? (`table2_bracket_type.csv`)

| recipe | set | mean | s.d. | printed | the bracket is |
|---|---|---|---|---|---|
| main | pad_heldout | 0.3805 | 0.0229 | [0.358, 0.404] | resampling interval of the seed mean, unit: patient; ALSO equals mean -/+ seed s.d. at 3 decimals |
| main | fitzpatrick17k | 0.4049 | 0.0306 | [0.392, 0.419] | resampling interval of the seed mean, unit: P13 cluster_union |
| main | mednode | 0.2882 | 0.0271 | [0.263, 0.315] | resampling interval of the seed mean, unit: image; also equals unit: group(=image) |
| main | sd198 | 0.3755 | 0.0256 | [0.362, 0.388] | resampling interval of the seed mean, unit: cluster_union |
| main | scin | 0.5510 | 0.0390 | [0.538, 0.564] | resampling interval of the seed mean, unit: image; also equals unit: case |
| A4 | pad_heldout | 0.4518 | 0.0143 | [0.425, 0.478] | resampling interval of the seed mean, unit: patient |
| A4 | fitzpatrick17k | 0.4578 | 0.0612 | [0.445, 0.471] | resampling interval of the seed mean, unit: P13 cluster_union |
| A4 | mednode | 0.2981 | 0.0380 | [0.271, 0.326] | resampling interval of the seed mean, unit: P7a group column |
| A4 | sd198 | 0.4301 | 0.0608 | [0.419, 0.441] | resampling interval of the seed mean, unit: P7a group column |
| A4 | scin | 0.6586 | 0.0734 | [0.648, 0.67] | resampling interval of the seed mean, unit: P7a group column |
| DINOv2 | pad_heldout | 0.4477 | 0.0445 | [0.425, 0.471] | resampling interval of the seed mean, unit: pooled (r7 bootstrap) |
| DINOv2 | fitzpatrick17k | 0.4719 | 0.0672 | [0.459, 0.486] | resampling interval of the seed mean, unit: pooled (r7 bootstrap) |
| DINOv2 | mednode | 0.3626 | 0.0448 | [0.335, 0.389] | resampling interval of the seed mean, unit: pooled (r7 bootstrap) |
| DINOv2 | sd198 | 0.4610 | 0.0661 | [0.449, 0.474] | resampling interval of the seed mean, unit: pooled (r7 bootstrap) |
| DINOv2 | scin | 0.5514 | 0.0637 | [0.538, 0.565] | resampling interval of the seed mean, unit: pooled (r7 bootstrap) |

Only main pad_heldout looks like mean -/+ s.d. (and it also equals the patient bootstrap). Every other bracket is a resampling interval and none is a seed-level interval; the DINOv2 brackets come from `r7/t1/BOOTSTRAP.json` `pooled_ci` (unit not recorded in the file; the paper says patient / cluster / case / image per set).

## Other read-outs
- Table 1 and Table 9 (all 35 lambda x set cells): no verdict changes; every 'inverted' cell has t upper end < 0.5 (largest: Table 1 pad_heldout lambda 0.25 mean 0.4446, t_hi 0.4720; 4/5 seeds).
- Table 2 (30 cells): 5 verdicts change under the t rule (A4 Fitzpatrick17k, A4 SD-198, DINOv2 pad_heldout, DINOv2 Fitzpatrick17k, DINOv2 SD-198); under the bootstrap-over-seeds rule 2 of them still hold (A4 SD-198, DINOv2 pad_heldout) because the discrete 5-seed bootstrap is narrower.
- Table 11 (35 cells): 4 verdicts change under the t rule, all at shift 50%: pad_heldout lambda 2, Fitzpatrick17k lambda 0.5 and 2, SD-198 lambda 0.5 (under the seed-bootstrap rule pad_heldout lambda 2 and Fitzpatrick17k lambda 2 still hold, the other two do not). Shift 100% lambda 2 Fitzpatrick17k (0.3397 +/- 0.0654) keeps its verdict (t_hi 0.4209). Shift 0% cells are 'not met' and stay so, except lambda 2 pad_heldout with n=4 (0.4584, t [0.4540, 0.4628], 4/4, stays 'yes').
- Table 13 (10 cells, no paper verdict printed): six-class control: inverted by the seed rule on pad_heldout, Fitzpatrick17k, MED-NODE and SD-198 for lambda 0.5 and 2, not on SCIN (t_hi 0.5518 / 0.5990).

## Files
`cells_seed_ci.csv` (145 rows; Table 3 repeats the Table 11 cells with its printed means), `verdict_changes.csv`, `abstract_numbers.json`, `table2_bracket_type.csv`, `t1last_recomputed_per_run.csv`, `degraded_excluded.json`, `wo02.py`, `report.py`.
