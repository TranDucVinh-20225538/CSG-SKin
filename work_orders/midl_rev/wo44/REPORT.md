# WO-44 REPORT (partial — in progress)

Dates Asia/Saigon. Source `work_orders/midl_rev/wo44/WO44.md` (commit 904797e).
Cluster work under `~/midl_rev/wo44/`; repo copies under `work_orders/midl_rev/wo44/`.

## Step 0 — tái lập số đã lưu
- match / mismatch / not run: **match** (20/20, |diff| ≤ 1e-3).
- File: `step0_results.csv`.

| item | config | ckpt | lam | seed/mean | saved | recomputed | abs_diff | match |
|---|---|---|---:|---|---:|---:|---:|---|
| maha_pad_heldout | five_head | last | 2 | 42 | 0.4313 | 0.4313 | 0.0000 | yes |
| id_ece | five_head | last | 0 | 42 | 0.1847 | 0.1847 | 0.0000 | yes |
| id_ece_mean | five_head | last | 0 | mean5 | 0.1850 | 0.1850 | 0.0000 | yes |
| id_ece_mean | five_head | last | 2 | mean5 | 0.1860 | 0.1860 | 0.0000 | yes |
| pad6_acc_mean | five_head | last | 0 | mean5 | 0.2380 | 0.2380 | 0.0000 | yes |
| pad6_acc_mean | five_head | last | 2 | mean5 | 0.2230 | 0.2229 | 0.0001 | yes |
| pad6_acc_mean | single_head | last | 0 | mean5 | 0.3030 | 0.3028 | 0.0002 | yes |
| pad6_acc_mean | single_head | last | 2 | mean5 | 0.2230 | 0.2235 | 0.0005 | yes |
| maha_pad_heldout_mean | single_head | epoch29 | 0 | mean5 | 0.8215 | 0.8215 | 0.0000 | yes |
| maha_fitz_mean | single_head | epoch29 | 0 | mean5 | 0.7598 | 0.7598 | 0.0000 | yes |
| maha_pad_heldout_mean | single_head | epoch29 | 2 | mean5 | 0.5138 | 0.5138 | 0.0000 | yes |
| maha_fitz_mean | single_head | epoch29 | 2 | mean5 | 0.5205 | 0.5205 | 0.0000 | yes |
| ood_ece_pad_mean | single_head | last | 0 | mean5 | 0.2120 | 0.2124 | 0.0004 | yes |
| fitz_MEL_nv09_mean | single_head | last | 0 | mean5 | 0.0580 | 0.0578 | 0.0002 | yes |
| sd198_MEL_nv09_mean | single_head | last | 0 | mean5 | 0.0800 | 0.0796 | 0.0004 | yes |
| ood_ece_pad_mean | single_head | last | 2 | mean5 | 0.5560 | 0.5564 | 0.0004 | yes |
| fitz_MEL_nv09_mean | single_head | last | 2 | mean5 | 0.2270 | 0.2265 | 0.0005 | yes |
| sd198_MEL_nv09_mean | single_head | last | 2 | mean5 | 0.3190 | 0.3186 | 0.0004 | yes |
| fitz_MEL_nv09_mean | five_head | last | 0 | mean5 | 0.0800 | 0.0795 | 0.0005 | yes |
| fitz_MEL_nv09_mean | five_head | last | 2 | mean5 | 0.4720 | 0.4723 | 0.0003 | yes |

## Step 0b — dry_run config vs λ=2
- match / mismatch / not run: **match** (five-head and single-head; only `lambda_adv` / tag / paths allowed to differ).
- File: `step0b_results.json`.
- Note for Mục E: `train_wo41.py` appends `r5_recipe.tag(recipe)` even when `--run_tag` is set. Passing `--run_tag ..._recp8` yields `..._recp8_recp8`. E will use `--run_tag` **without** `_recp8` so the final tag matches `wo41C_single_k16_s07_ladv<λ>_s<s>_recp8`.

## Mục A — semantic OOD same modality
- match / mismatch / not run: **match**.
- Milk out=102 in=4211; A_auroc_summary rows=32.
- Files: `A_dedup_log.csv`, `A_counts.csv`, `A_auroc_per_run.csv`, `A_auroc_summary.csv`, `A_out_vs_in.csv`, `A_acceptance.csv`.

| config | ckpt | lam | set | runs | mean | CI | k | rule |
|---|---|---:|---|---|---:|---|---:|---|
| five_head | bestval | 0 | milk_in | all | 0.7268 | [0.7148,0.7394] | 0/5 | above |
| five_head | bestval | 0 | milk_out | all | 0.7636 | [0.7342,0.7916] | 0/5 | above |
| five_head | bestval | 2 | milk_in | all | 0.7354 | [0.7225,0.7478] | 0/5 | above |
| five_head | bestval | 2 | milk_out | all | 0.7397 | [0.7065,0.7706] | 0/5 | above |
| five_head | last | 0 | milk_in | all | 0.7272 | [0.7156,0.7391] | 0/5 | above |
| five_head | last | 0 | milk_out | all | 0.7537 | [0.7163,0.7885] | 0/5 | above |
| five_head | last | 2 | milk_in | all | 0.7147 | [0.7025,0.7265] | 0/5 | above |
| five_head | last | 2 | milk_out | all | 0.7224 | [0.6841,0.7599] | 0/5 | above |
| single_head | epoch29 | 0 | milk_in | all | 0.7465 | [0.7341,0.7586] | 0/5 | above |
| single_head | epoch29 | 0 | milk_out | all | 0.7842 | [0.7540,0.8152] | 0/5 | above |
| single_head | epoch29 | 2 | milk_in | all | 0.7217 | [0.7095,0.7341] | 0/5 | above |
| single_head | epoch29 | 2 | milk_out | all | 0.7104 | [0.6751,0.7460] | 0/5 | above |
| single_head | last | 0 | milk_in | all | 0.7463 | [0.7341,0.7583] | 0/5 | above |
| single_head | last | 0 | milk_out | all | 0.7782 | [0.7491,0.8074] | 0/5 | above |
| single_head | last | 2 | milk_in | all | 0.6739 | [0.6617,0.6861] | 0/5 | above |
| single_head | last | 2 | milk_out | all | 0.6823 | [0.6443,0.7203] | 0/5 | above |


## Mục B — epoch 29 + pad6
- match / mismatch / not run: **match** (CPU; epoch29 packs in `~/midl_rev/wo44/scores_epoch29/`).
- Files: `B_single_epoch29_per_run.csv`, `B_single_epoch29_by_model.csv`, `B_pad6_acc_all_configs.csv`, `B_pad6_acc_summary.csv`.

| config | ckpt | lam | pad6_acc | pad6_bal_acc | n_gate |
|---|---|---:|---:|---:|---:|
| single_head | epoch29 | 0 | 0.2953 | 0.3549 | 5/5 |
| single_head | epoch29 | 2 | 0.2159 | 0.2967 | 5/5 |
| single_head | epoch29 | delta_2-0 | -0.0793 | -0.0582 | 5/5 |
| single_head | last | 0 | 0.3028 | 0.3439 | 5/5 |
| single_head | last | 2 | 0.2235 | 0.3098 | 5/5 |
| single_head | last | delta_2-0 | -0.0793 | -0.0342 | 5/5 |
| five_head | last | 0 | 0.2380 | 0.3131 | 5/5 |
| five_head | last | 2 | 0.2229 | 0.3003 | 5/5 |
| five_head | last | delta_2-0 | -0.0151 | -0.0128 | 5/5 |
| five_head | bestval | 0 | 0.2302 | 0.2557 | 3/5 |
| five_head | bestval | 2 | 0.2547 | 0.3154 | 2/5 |
| five_head | bestval | delta_2-0 | 0.0246 | 0.0598 | 1/5 |

single-head epoch29 (all runs):
| lam | id_bal | id_ece | ood_ece_pad | pad6_acc | fitz MEL→NV | sd MEL→NV |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.5796 | 0.1580 | 0.2260 | 0.2953 | 0.0506 | 0.0708 |
| 2 | 0.5845 | 0.1366 | 0.5060 | 0.2159 | 0.1036 | 0.1239 |
| delta_2-0 | 0.0049 | -0.0214 | 0.2800 | -0.0793 | 0.0530 | 0.0531 |
| 0 | 0.6027 | 0.1178 | 0.2124 | 0.3028 | 0.0578 | 0.0796 |
| 2 | 0.5855 | 0.1730 | 0.5564 | 0.2235 | 0.2265 | 0.3186 |
| delta_2-0 | -0.0172 | 0.0552 | 0.3440 | -0.0793 | 0.1687 | 0.2389 |
| 0 | 0.5740 | 0.1850 | 0.2362 | 0.2380 | 0.0795 | 0.1416 |
| 2 | 0.5611 | 0.1860 | 0.7182 | 0.2229 | 0.4723 | 0.6372 |
| delta_2-0 | -0.0129 | 0.0010 | 0.4819 | -0.0151 | 0.3928 | 0.4956 |
| 0 | 0.5267 | 0.0825 | 0.1038 | 0.2302 | 0.0193 | 0.0265 |
| 2 | 0.5199 | 0.0707 | 0.4392 | 0.2547 | 0.0940 | 0.0973 |
| delta_2-0 | -0.0068 | -0.0118 | 0.3354 | 0.0246 | 0.0747 | 0.0708 |


## Mục C — mechanism on z
- match / mismatch / not run: **match** (CPU; A-sets included after re-run of `run_C.py` post-score).
- Files: `C_spectrum_*.csv`, `C_mean_maha_*.csv`, `C_hist_*.csv`, `C_accept_by_predclass.csv`.
- Rows: spectrum_per_run=80, mean_maha_per_run=280.


## Mục D — melanoma
- match / mismatch / not run: **match** (CPU; MED-NODE 70 MEL; Wilson + image bootstrap).
- Files: `D_melanoma_per_run.csv`, `D_melanoma_summary.csv`, `D_isic_mel_accept.csv`, `D_ece_isic_test.csv`.
- D_melanoma_summary n_rows=72.

| config | ckpt | lam | dataset | nv09_rate_mean |
|---|---|---:|---|---:|
| five_head | last | 0 | fitzpatrick17k | 0.0795 |
| five_head | last | 2 | fitzpatrick17k | 0.4723 |
| five_head | last | delta_2-0 | fitzpatrick17k | 0.3928 |
| five_head | last | 0 | fitzpatrick17k | 0.0795 |
| five_head | last | 2 | fitzpatrick17k | 0.4723 |
| five_head | last | delta_2-0 | fitzpatrick17k | 0.3928 |
| five_head | last | 0 | sd198 | 0.1416 |
| five_head | last | 2 | sd198 | 0.6372 |
| five_head | last | delta_2-0 | sd198 | 0.4956 |
| five_head | last | 0 | sd198 | 0.1416 |
| five_head | last | 2 | sd198 | 0.6372 |
| five_head | last | delta_2-0 | sd198 | 0.4956 |


## Mục E — dose-response λ
- match / mismatch / not run: **submitted** — train array `90120` (0-29%1; five-head λ∈{0.5,0.1,1} then single-head); pending behind wo43/A. Eval CSVs after runs finish.

## Files / jobs
- Step0: `step0_results.csv`, `step0b_results.json`
- B/C/D CSVs under `work_orders/midl_rev/wo44/`
- A: archive `90117`, forward `90118`, score `90119`; milk redo `90114`
- E: `90120`
- GPU-h so far: 0.0 (A/E GPU pending QOS CPU)
