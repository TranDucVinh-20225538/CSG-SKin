# WO-42 REPORT

Dates Asia/Saigon. Source `work_orders/midl_rev/wo42/WO42.md` (commit d00d585).
Mục 1 job `89967` node=node004 elapsed_h=0.091 GPU-h=0.0.
Scores under `~/midl_rev/wo42/scores/` (not committed); index `scores_index.csv`.

## Step 0 — tái lập số đã lưu
- match / mismatch / not run: **match** (9/9).
- File: `step0_results.csv`.

| item | config | ckpt | lam | seed/mean | saved | recomputed | abs_diff | match |
|---|---|---|---:|---|---:|---:|---:|---|
| <bound method IndexOpsMixin.item of item                                                 maha_pad_heldout
config                                                      five_head
checkpoint                                                       last
lam                                                                 2
seed_or_mean                                                       42
saved_value                                                    0.4313
recomputed_value                                             0.431348
abs_diff                                                     0.000048
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo17/runs/st...
Name: 0, dtype: object> | five_head | last | 2 | 42 | 0.4313 | 0.4313 | 0.0000 | yes |
| <bound method IndexOpsMixin.item of item                                                   maha_scin_mean
config                                                      five_head
checkpoint                                                       last
lam                                                                 0
seed_or_mean                                                    mean5
saved_value                                                      0.76
recomputed_value                                             0.759763
abs_diff                                                     0.000237
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo17/stage2_...
Name: 1, dtype: object> | five_head | last | 0 | mean5 | 0.7600 | 0.7598 | 0.0002 | yes |
| <bound method IndexOpsMixin.item of item                                                   maha_scin_mean
config                                                      five_head
checkpoint                                                       last
lam                                                                 2
seed_or_mean                                                    mean5
saved_value                                                     0.507
recomputed_value                                             0.506984
abs_diff                                                     0.000016
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo17/stage2_...
Name: 2, dtype: object> | five_head | last | 2 | mean5 | 0.5070 | 0.5070 | 0.0000 | yes |
| <bound method IndexOpsMixin.item of item                                            maha_pad_heldout_mean
config                                                      five_head
checkpoint                                                       last
lam                                                                 0
seed_or_mean                                                    mean5
saved_value                                                     0.822
recomputed_value                                             0.822331
abs_diff                                                     0.000331
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo17/stage2_...
Name: 3, dtype: object> | five_head | last | 0 | mean5 | 0.8220 | 0.8223 | 0.0003 | yes |
| <bound method IndexOpsMixin.item of item                                            maha_pad_heldout_mean
config                                                    single_head
checkpoint                                                       last
lam                                                                 0
seed_or_mean                                                    mean5
saved_value                                                     0.819
recomputed_value                                             0.819188
abs_diff                                                     0.000188
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo41/partC_t...
Name: 4, dtype: object> | single_head | last | 0 | mean5 | 0.8190 | 0.8192 | 0.0002 | yes |
| <bound method IndexOpsMixin.item of item                                            maha_pad_heldout_mean
config                                                    single_head
checkpoint                                                       last
lam                                                                 2
seed_or_mean                                                    mean5
saved_value                                                      0.49
recomputed_value                                             0.489581
abs_diff                                                     0.000419
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo41/partC_t...
Name: 5, dtype: object> | single_head | last | 2 | mean5 | 0.4900 | 0.4896 | 0.0004 | yes |
| <bound method IndexOpsMixin.item of item                                               fitz_MEL_nv09_mean
config                                                      five_head
checkpoint                                                       last
lam                                                                 0
seed_or_mean                                                    mean5
saved_value                                                      0.08
recomputed_value                                             0.079518
abs_diff                                                     0.000482
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo40/clinica...
Name: 6, dtype: object> | five_head | last | 0 | mean5 | 0.0800 | 0.0795 | 0.0005 | yes |
| <bound method IndexOpsMixin.item of item                                               fitz_MEL_nv09_mean
config                                                      five_head
checkpoint                                                       last
lam                                                                 2
seed_or_mean                                                    mean5
saved_value                                                     0.472
recomputed_value                                             0.472289
abs_diff                                                     0.000289
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo40/clinica...
Name: 7, dtype: object> | five_head | last | 2 | mean5 | 0.4720 | 0.4723 | 0.0003 | yes |
| <bound method IndexOpsMixin.item of item                                            maha_pad_heldout_mean
config                                                      five_head
checkpoint                                                       last
lam                                                                 2
seed_or_mean                                                    mean5
saved_value                                                    0.4309
recomputed_value                                             0.430939
abs_diff                                                     0.000039
match                                                            True
source_file         /data2/cmdir/home/toandq/midl_rev/wo17/stage2_...
Name: 8, dtype: object> | five_head | last | 2 | mean5 | 0.4309 | 0.4309 | 0.0000 | yes |

## Mục 1.0 — per-image scores
- match / mismatch / not run: **match** (30 checkpoint packs; source=saved_features).
- Total size on disk: 0.08 GB under `~/midl_rev/wo42/scores/` (not in git).

## Mục 1a — failure detection on PAD held-out
- match / mismatch / not run: **match** (`failure_detection_pad.csv`, `failure_detection_pad_summary.csv`).
- Ranking: Mahalanobis ascending (low = familiar = kept). Wrong = argmax among PAD 6 classes ≠ label.
- τ = percentile 95 Mahalanobis on ISIC val (and ISIC test as `_testthr`).

| config | ckpt | lam | aurc | eaurc | misclf_auroc | misclf_auroc_conf | accept_rate_pad | err_rate_accepted | conf_err_rate_accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| five_head | bestval | 0 | 0.7158 | 0.2803 | 0.5441 | nan | 0.8941 | 0.7662 | 0.0069 |
| five_head | bestval | 2 | 0.7412 | 0.3423 | 0.4671 | nan | 0.9324 | 0.7559 | 0.1139 |
| five_head | last | 0 | 0.6809 | 0.2595 | 0.5447 | 0.1659 | 0.9299 | 0.7635 | 0.0338 |
| five_head | last | 2 | 0.8010 | 0.3579 | 0.4649 | 0.2671 | 0.9609 | 0.7776 | 0.6587 |
| single_head | last | 0 | 0.6154 | 0.2798 | 0.5706 | 0.4756 | 0.8830 | 0.6928 | 0.0384 |
| single_head | last | 2 | 0.8123 | 0.3690 | 0.4089 | 0.3588 | 0.9779 | 0.7791 | 0.2708 |

Paired λ2−λ0 (seed t-interval):
- five_head/bestval/aurc: 0.0255 [0.0025, 0.0484]
- five_head/bestval/eaurc: 0.0620 [0.0023, 0.1216]
- five_head/bestval/misclf_auroc: -0.0769 [-0.1660, 0.0122]
- five_head/bestval/misclf_auroc_conf: nan [nan, nan]
- five_head/bestval/accept_rate_pad: 0.0383 [-0.0963, 0.1729]
- five_head/bestval/err_rate_accepted: -0.0103 [-0.0448, 0.0242]
- five_head/bestval/conf_err_rate_accepted: 0.1070 [-0.1806, 0.3946]
- five_head/bestval/accept_rate_pad_testthr: 0.0282 [-0.0772, 0.1337]
- five_head/bestval/err_rate_accepted_testthr: -0.0116 [-0.0488, 0.0256]
- five_head/bestval/conf_err_rate_accepted_testthr: 0.1071 [-0.1810, 0.3952]
- five_head/last/aurc: 0.1201 [0.0695, 0.1708]
- five_head/last/eaurc: 0.0984 [0.0293, 0.1675]
- five_head/last/misclf_auroc: -0.0799 [-0.1674, 0.0077]
- five_head/last/misclf_auroc_conf: 0.1012 [0.0445, 0.1579]
- five_head/last/accept_rate_pad: 0.0310 [-0.0236, 0.0856]
- five_head/last/err_rate_accepted: 0.0141 [-0.0326, 0.0609]
- five_head/last/conf_err_rate_accepted: 0.6249 [0.5983, 0.6514]
- five_head/last/accept_rate_pad_testthr: 0.0254 [-0.0235, 0.0743]
- five_head/last/err_rate_accepted_testthr: 0.0134 [-0.0340, 0.0608]
- five_head/last/conf_err_rate_accepted_testthr: 0.6239 [0.5970, 0.6508]
- single_head/last/aurc: 0.1969 [0.1245, 0.2693]
- single_head/last/eaurc: 0.0892 [0.0685, 0.1099]
- single_head/last/misclf_auroc: -0.1617 [-0.2233, -0.1001]
- single_head/last/misclf_auroc_conf: -0.1167 [-0.5124, 0.2790]
- single_head/last/accept_rate_pad: 0.0950 [-0.0053, 0.1953]
- single_head/last/err_rate_accepted: 0.0863 [0.0474, 0.1253]
- single_head/last/conf_err_rate_accepted: 0.2324 [0.1505, 0.3143]
- single_head/last/accept_rate_pad_testthr: 0.0885 [0.0134, 0.1637]
- single_head/last/err_rate_accepted_testthr: 0.0843 [0.0428, 0.1259]
- single_head/last/conf_err_rate_accepted_testthr: 0.2336 [0.1528, 0.3144]

## Mục 1b — common threshold accept / FPR95
- match / mismatch / not run: **match**.
- Definition: FPR95 = accept_rate at τ = ISIC-val 95th Mahalanobis percentile (OOD positive, high score = OOD).

| config | ckpt | lam | dataset | accept_rate (val thr) | accept_rate (test thr) |
|---|---|---:|---|---:|---:|
| five_head | bestval | 0 | fitzpatrick17k | 0.7891 | 0.8024 |
| five_head | bestval | 0 | isic_test | 0.9475 | 0.9499 |
| five_head | bestval | 0 | mednode | 0.9706 | 0.9753 |
| five_head | bestval | 0 | pad_heldout | 0.8941 | 0.9064 |
| five_head | bestval | 0 | scin | 0.7012 | 0.7135 |
| five_head | bestval | 0 | sd198 | 0.7830 | 0.7954 |
| five_head | bestval | 2 | fitzpatrick17k | 0.9341 | 0.9328 |
| five_head | bestval | 2 | isic_test | 0.9511 | 0.9499 |
| five_head | bestval | 2 | mednode | 0.9941 | 0.9941 |
| five_head | bestval | 2 | pad_heldout | 0.9324 | 0.9346 |
| five_head | bestval | 2 | scin | 0.9287 | 0.9269 |
| five_head | bestval | 2 | sd198 | 0.9521 | 0.9510 |
| five_head | last | 0 | fitzpatrick17k | 0.9424 | 0.9476 |
| five_head | last | 0 | isic_test | 0.9468 | 0.9499 |
| five_head | last | 0 | mednode | 0.9906 | 0.9918 |
| five_head | last | 0 | pad_heldout | 0.9299 | 0.9377 |
| five_head | last | 0 | scin | 0.9179 | 0.9244 |
| five_head | last | 0 | sd198 | 0.9454 | 0.9505 |
| five_head | last | 2 | fitzpatrick17k | 0.9675 | 0.9685 |
| five_head | last | 2 | isic_test | 0.9459 | 0.9499 |
| five_head | last | 2 | mednode | 0.9988 | 1.0000 |
| five_head | last | 2 | pad_heldout | 0.9609 | 0.9631 |
| five_head | last | 2 | scin | 0.9541 | 0.9572 |
| five_head | last | 2 | sd198 | 0.9785 | 0.9798 |
| single_head | last | 0 | fitzpatrick17k | 0.8730 | 0.8737 |
| single_head | last | 0 | isic_test | 0.9486 | 0.9499 |
| single_head | last | 0 | mednode | 0.9647 | 0.9718 |
| single_head | last | 0 | pad_heldout | 0.8830 | 0.8891 |
| single_head | last | 0 | scin | 0.8404 | 0.8430 |
| single_head | last | 0 | sd198 | 0.8807 | 0.8819 |
| single_head | last | 2 | fitzpatrick17k | 0.9491 | 0.9501 |
| single_head | last | 2 | isic_test | 0.9494 | 0.9499 |
| single_head | last | 2 | mednode | 0.9847 | 0.9847 |
| single_head | last | 2 | pad_heldout | 0.9779 | 0.9777 |
| single_head | last | 2 | scin | 0.8338 | 0.8365 |
| single_head | last | 2 | sd198 | 0.9520 | 0.9529 |

## Mục 1c — label-space split (r11_x1 mapping)
- match / mismatch / not run: **match**.
- Counts (`label_space_counts.csv`):
  - fitzpatrick17k: in=586 out=3241 amb=60 total=3887 share_in=0.1508
  - sd198: in=525 out=5950 amb=109 total=6584 share_in=0.0797 (p7a mapped share=0.1574)
- Bootstrap 2000 / rng 20261005; Fitz near-dup clusters; SD-198 image units.

| config | ckpt | lam | dataset | subset | mean | pooled CI | k | rule |
|---|---|---:|---|---|---:|---|---:|---|
| five_head | bestval | 0 | fitzpatrick17k | in_scope | 0.8293 | [0.8165, 0.8409] | 0/5 | above |
| five_head | bestval | 0 | fitzpatrick17k | out_of_scope | 0.8372 | [0.8272, 0.8468] | 0/5 | above |
| five_head | bestval | 0 | sd198 | in_scope | 0.8288 | [0.8155, 0.8411] | 0/5 | above |
| five_head | bestval | 0 | sd198 | out_of_scope | 0.8325 | [0.8227, 0.8422] | 0/5 | above |
| five_head | bestval | 2 | fitzpatrick17k | in_scope | 0.6729 | [0.6539, 0.6921] | 0/5 | above |
| five_head | bestval | 2 | fitzpatrick17k | out_of_scope | 0.5533 | [0.5384, 0.5675] | 1/5 | above |
| five_head | bestval | 2 | sd198 | in_scope | 0.5031 | [0.4823, 0.5239] | 1/5 | C |
| five_head | bestval | 2 | sd198 | out_of_scope | 0.5380 | [0.5242, 0.5511] | 1/5 | above |
| five_head | last | 0 | fitzpatrick17k | in_scope | 0.7636 | [0.7472, 0.7791] | 0/5 | above |
| five_head | last | 0 | fitzpatrick17k | out_of_scope | 0.7265 | [0.7125, 0.7400] | 0/5 | above |
| five_head | last | 0 | sd198 | in_scope | 0.7395 | [0.7216, 0.7563] | 0/5 | above |
| five_head | last | 0 | sd198 | out_of_scope | 0.7255 | [0.7128, 0.7386] | 0/5 | above |
| five_head | last | 2 | fitzpatrick17k | in_scope | 0.5045 | [0.4817, 0.5263] | 0/5 | C |
| five_head | last | 2 | fitzpatrick17k | out_of_scope | 0.4259 | [0.4125, 0.4390] | 4/5 | A |
| five_head | last | 2 | sd198 | in_scope | 0.3804 | [0.3605, 0.4003] | 5/5 | A |
| five_head | last | 2 | sd198 | out_of_scope | 0.4178 | [0.4056, 0.4298] | 5/5 | A |
| single_head | last | 0 | fitzpatrick17k | in_scope | 0.7948 | [0.7797, 0.8088] | 0/5 | above |
| single_head | last | 0 | fitzpatrick17k | out_of_scope | 0.7831 | [0.7713, 0.7950] | 0/5 | above |
| single_head | last | 0 | sd198 | in_scope | 0.7539 | [0.7372, 0.7698] | 0/5 | above |
| single_head | last | 0 | sd198 | out_of_scope | 0.7808 | [0.7693, 0.7925] | 0/5 | above |
| single_head | last | 2 | fitzpatrick17k | in_scope | 0.5190 | [0.5002, 0.5388] | 1/5 | above |
| single_head | last | 2 | fitzpatrick17k | out_of_scope | 0.4705 | [0.4576, 0.4831] | 2/5 | B |
| single_head | last | 2 | sd198 | in_scope | 0.4894 | [0.4691, 0.5098] | 1/5 | C |
| single_head | last | 2 | sd198 | out_of_scope | 0.5029 | [0.4910, 0.5146] | 1/5 | C |

## Mục 1d — clinical single-head
- match / mismatch / not run: **match** (single-head recomputed; five-head rows copied from wo40).
- Five-head locked check vs WO text (from `wo40/clinical_by_model.csv`): see STATUS / log.

| config | ckpt | lam | source | id_bal | ece_pad | xfer6 | MEL_nv09 Fitz | MEL_nv09 SD | pad_accept_test |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| five_head | bestval | 0 | wo40/clinical_by_model.csv | 0.5267 | 0.1038 | 0.2557 | 0.0193 | 0.0265 | 0.9064 |
| five_head | bestval | 2 | wo40/clinical_by_model.csv | 0.5199 | 0.4392 | 0.3154 | 0.0940 | 0.0973 | 0.9346 |
| five_head | last | 0 | wo40/clinical_by_model.csv | 0.5740 | 0.2362 | 0.3131 | 0.0795 | 0.1416 | 0.9377 |
| five_head | last | 2 | wo40/clinical_by_model.csv | 0.5611 | 0.7182 | 0.3003 | 0.4723 | 0.6372 | 0.9631 |
| single_head | last | 0 | wo42_recomputed | 0.6027 | 0.2124 | nan | 0.0578 | 0.0796 | 0.8891 |
| single_head | last | 2 | wo42_recomputed | 0.5855 | 0.5564 | nan | 0.2265 | 0.3186 | 0.9777 |

## Mục 2 — backbone 1536 / relative Mahalanobis
- match / mismatch / not run: **not run** (optional; after partial push).

## Files
`step0_results.csv`, `scores_index.csv`, `failure_detection_pad*.csv`, `acceptance_common_threshold*.csv`, `label_space_*.csv`, `clinical_single_head_*.csv`, `code/`, `REPORT.md`. Large npz in `~/midl_rev/wo42/scores/` only.
