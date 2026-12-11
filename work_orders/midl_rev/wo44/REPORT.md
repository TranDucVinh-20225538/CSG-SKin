# WO-44 REPORT (final)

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
- Note for Mục E: `train_wo41.py` appends `r5_recipe.tag(recipe)` even when `--run_tag` is set. Passing `--run_tag ..._recp8` yields `..._recp8_recp8`. E used `--run_tag` **without** `_recp8` so the final tag matches `wo41C_single_k16_s07_ladv<λ>_s<s>_recp8`.

## Mục A — semantic OOD same modality
- match / mismatch / not run: **match**.
- Milk out=102 in=4211; archive out=2411, archive_2019test=314 (ambiguous=2); A_auroc_summary rows=64 (milk+archive × all/gate).
- Files: `A_dedup_log.csv`, `A_counts.csv`, `A_auroc_per_run.csv`, `A_auroc_summary.csv`, `A_out_vs_in.csv`, `A_acceptance.csv`, `A_archive_summary.json`, `A_milk_summary.json`.

Milk (all runs):

| config | ckpt | lam | set | runs | mean | CI | k | rule |
|---|---|---:|---|---|---:|---|---:|---|
| five_head | bestval | 0 | milk_in | all | 0.7268 | [0.7148,0.7394] | 0/3 | above |
| five_head | bestval | 0 | milk_out | all | 0.7636 | [0.7342,0.7916] | 0/3 | above |
| five_head | bestval | 2 | milk_in | all | 0.7354 | [0.7225,0.7478] | 0/2 | above |
| five_head | bestval | 2 | milk_out | all | 0.7397 | [0.7065,0.7706] | 0/2 | above |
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

Archive out (all runs):

| config | ckpt | lam | set | runs | mean | CI | k | rule |
|---|---|---:|---|---|---:|---|---:|---|
| five_head | bestval | 0 | archive_out | all | 0.7620 | [0.7492,0.7743] | 0/3 | above |
| five_head | bestval | 2 | archive_out | all | 0.6502 | [0.6358,0.6645] | 0/2 | above |
| five_head | last | 0 | archive_out | all | 0.7194 | [0.7053,0.7327] | 0/5 | above |
| five_head | last | 2 | archive_out | all | 0.6306 | [0.6159,0.6451] | 0/5 | above |
| single_head | epoch29 | 0 | archive_out | all | 0.7755 | [0.7623,0.7880] | 0/5 | above |
| single_head | epoch29 | 2 | archive_out | all | 0.6587 | [0.6440,0.6731] | 0/5 | above |
| single_head | last | 0 | archive_out | all | 0.7671 | [0.7546,0.7793] | 0/5 | above |
| single_head | last | 2 | archive_out | all | 0.6169 | [0.6029,0.6307] | 0/5 | above |

Archive 2019test (all runs):

| config | ckpt | lam | set | runs | mean | CI | k | rule |
|---|---|---:|---|---|---:|---|---:|---|
| five_head | bestval | 0 | archive_2019test | all | 0.7963 | [0.7812,0.8109] | 0/3 | above |
| five_head | bestval | 2 | archive_2019test | all | 0.8007 | [0.7838,0.8170] | 0/2 | above |
| five_head | last | 0 | archive_2019test | all | 0.7747 | [0.7551,0.7940] | 0/5 | above |
| five_head | last | 2 | archive_2019test | all | 0.7792 | [0.7579,0.7982] | 0/5 | above |
| single_head | epoch29 | 0 | archive_2019test | all | 0.8020 | [0.7850,0.8187] | 0/5 | above |
| single_head | epoch29 | 2 | archive_2019test | all | 0.7814 | [0.7629,0.7993] | 0/5 | above |
| single_head | last | 0 | archive_2019test | all | 0.8018 | [0.7853,0.8174] | 0/5 | above |
| single_head | last | 2 | archive_2019test | all | 0.7537 | [0.7340,0.7723] | 0/5 | above |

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

single-head epoch29 / last / five last / five bestval (all runs):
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
- Mục-A sets in C: archive_2019test, archive_out, milk_in, milk_out.

## Mục D — melanoma
- match / mismatch / not run: **match** (CPU; MED-NODE 70 MEL; Wilson + image bootstrap).
- Files: `D_melanoma_per_run.csv`, `D_melanoma_summary.csv`, `D_isic_mel_accept.csv`, `D_ece_isic_test.csv`.
- D_melanoma_summary n_rows=72.

| config | ckpt | lam | dataset | nv09_rate_mean |
|---|---|---:|---|---:|
| five_head | last | 0 | fitzpatrick17k | 0.0795 |
| five_head | last | 2 | fitzpatrick17k | 0.4723 |
| five_head | last | delta_2-0 | fitzpatrick17k | 0.3928 |
| five_head | last | 0 | sd198 | 0.1416 |
| five_head | last | 2 | sd198 | 0.6372 |
| five_head | last | delta_2-0 | sd198 | 0.4956 |

## Mục E — dose-response λ
- match / mismatch / not run: **match** (train array `90120` 0–29 COMPLETED; eval 50 rows = wo44 30 + wo17/wo41 λ∈{0,2} baselines 20; gate 50/50).
- Files: `E_training_log.csv`, `E_dose_response_per_run.csv`, `E_dose_response_summary.csv`.
- Train GPU-h (wo44 new λ∈{0.1,0.5,1} × both heads): **20.5247** (job `90120`).
- Eval tag fix: `lam_str` maps λ=1.0 → `ladv1` (not `ladv1.0`).

| config | lam | n | n_gate | id_bal | id_bal t-CI | pad_heldout | fitz | mednode | sd198 | scin |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| five_head | 0 | 5 | 5 | 0.5740 | [0.5485,0.5995] | 0.8223 | 0.7311 | 0.5675 | 0.7260 | 0.7598 |
| five_head | 0.1 | 5 | 5 | 0.5622 | [0.5461,0.5783] | 0.6482 | 0.5927 | 0.4246 | 0.5921 | 0.6327 |
| five_head | 0.5 | 5 | 5 | 0.5584 | [0.5449,0.5720] | 0.4870 | 0.5009 | 0.3685 | 0.4846 | 0.5321 |
| five_head | 1 | 5 | 5 | 0.5613 | [0.5368,0.5857] | 0.4562 | 0.4698 | 0.3640 | 0.4288 | 0.4809 |
| five_head | 2 | 5 | 5 | 0.5611 | [0.5506,0.5717] | 0.4309 | 0.4372 | 0.3323 | 0.4140 | 0.5070 |
| single_head | 0 | 5 | 5 | 0.6027 | [0.5714,0.6340] | 0.8192 | 0.7840 | 0.5708 | 0.7779 | 0.8115 |
| single_head | 0.1 | 5 | 5 | 0.5764 | [0.5613,0.5915] | 0.6600 | 0.6416 | 0.4524 | 0.6404 | 0.6949 |
| single_head | 0.5 | 5 | 5 | 0.5899 | [0.5685,0.6113] | 0.5605 | 0.6390 | 0.4103 | 0.6305 | 0.7277 |
| single_head | 1 | 5 | 5 | 0.5790 | [0.5574,0.6007] | 0.5143 | 0.5463 | 0.4532 | 0.5497 | 0.6550 |
| single_head | 2 | 5 | 5 | 0.5855 | [0.5771,0.5939] | 0.4896 | 0.4769 | 0.3715 | 0.5010 | 0.6525 |

Paired Δ pad_heldout (λ2−λ0): five_head −0.3914; single_head −0.3296. Dose-response is monotonic-ish downward on pad as λ increases for both heads; ID bal stays ≥0.528 on all 50 runs.

## Files / jobs
- Step0: `step0_results.csv`, `step0b_results.json`
- A–E CSVs under `work_orders/midl_rev/wo44/`
- A: milk `90114`; archive prep + fwd `90117`/`90178`; score packs=40
- E: train `90120` (30/30 COMPLETED); eval local after `lam_str` fix
- GPU-h: E train **20.5247** (A forward GPU earlier; CPU score/B/C/D)
