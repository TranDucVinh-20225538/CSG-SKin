# WO-42 REPORT

Dates Asia/Saigon. Source `work_orders/midl_rev/wo42/WO42.md` (commit d00d585).
Mục 1 job `89967` node=node004 elapsed_h=0.091 GPU-h=0.0.
Scores under `~/midl_rev/wo42/scores/` (not committed); index `scores_index.csv`.

## Step 0 — tái lập số đã lưu
- match / mismatch / not run: **match** (9/9).
- File: `step0_results.csv`.

| item | config | ckpt | lam | seed/mean | saved | recomputed | abs_diff | match |
|---|---|---|---:|---|---:|---:|---:|---|
| maha_pad_heldout | five_head | last | 2 | 42 | 0.4313 | 0.4313 | 0.0000 | yes |
| maha_scin_mean | five_head | last | 0 | mean5 | 0.7600 | 0.7598 | 0.0002 | yes |
| maha_scin_mean | five_head | last | 2 | mean5 | 0.5070 | 0.5070 | 0.0000 | yes |
| maha_pad_heldout_mean | five_head | last | 0 | mean5 | 0.8220 | 0.8223 | 0.0003 | yes |
| maha_pad_heldout_mean | single_head | last | 0 | mean5 | 0.8190 | 0.8192 | 0.0002 | yes |
| maha_pad_heldout_mean | single_head | last | 2 | mean5 | 0.4900 | 0.4896 | 0.0004 | yes |
| fitz_MEL_nv09_mean | five_head | last | 0 | mean5 | 0.0800 | 0.0795 | 0.0005 | yes |
| fitz_MEL_nv09_mean | five_head | last | 2 | mean5 | 0.4720 | 0.4723 | 0.0003 | yes |
| maha_pad_heldout_mean | five_head | last | 2 | mean5 | 0.4309 | 0.4309 | 0.0000 | yes |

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
- match / mismatch / not run: **match** (forward job `89982`, score job `89983`; GPU-h≈1.30; score CPU-h≈1.50).
- Feature space: `z16` (saved) and `backbone1536` (forwarded, pooled EffB3 before Linear→16).
- Scores: class-cond Maha and relative Maha; `reg_eps` ∈ {1e-3, 1e-2, 1e-1}. Rule A bootstrap on eps=1e-3 (pooled CI in t_lo/t_hi columns for those rows).
- Files: `maha_variants.csv`, `maha_variants_summary.csv`; feats `~/midl_rev/wo42/feat1536/` (not committed).

| config | ckpt | lam | space | score | eps | dataset | mean | CI/t_lo–t_hi | k | rule |
|---|---|---:|---|---|---:|---|---:|---|---:|---|
| five_head | bestval | 0 | backbone1536 | maha_classcond | 0.001 | fitzpatrick17k | 0.9445 | [0.9389, 0.9499] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | maha_classcond | 0.001 | mednode | 0.7876 | [0.7651, 0.8105] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | maha_classcond | 0.001 | pad_heldout | 0.8416 | [0.8281, 0.8546] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | maha_classcond | 0.001 | scin | 0.9730 | [0.9699, 0.9760] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | maha_classcond | 0.001 | sd198 | 0.9354 | [0.9295, 0.9411] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | relative_maha | 0.001 | fitzpatrick17k | 0.7966 | [0.7879, 0.8056] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | relative_maha | 0.001 | mednode | 0.6620 | [0.6346, 0.6896] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | relative_maha | 0.001 | pad_heldout | 0.8140 | [0.8023, 0.8260] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | relative_maha | 0.001 | scin | 0.8300 | [0.8219, 0.8382] | 0/5 | above |
| five_head | bestval | 0 | backbone1536 | relative_maha | 0.001 | sd198 | 0.8077 | [0.7997, 0.8158] | 0/5 | above |
| five_head | bestval | 0 | z16 | maha_classcond | 0.001 | fitzpatrick17k | 0.8355 | [0.8254, 0.8454] | 0/5 | above |
| five_head | bestval | 0 | z16 | maha_classcond | 0.001 | mednode | 0.6583 | [0.6340, 0.6837] | 0/5 | above |
| five_head | bestval | 0 | z16 | maha_classcond | 0.001 | pad_heldout | 0.8506 | [0.8390, 0.8618] | 0/5 | above |
| five_head | bestval | 0 | z16 | maha_classcond | 0.001 | scin | 0.8631 | [0.8543, 0.8714] | 0/5 | above |
| five_head | bestval | 0 | z16 | maha_classcond | 0.001 | sd198 | 0.8321 | [0.8224, 0.8418] | 0/5 | above |
| five_head | bestval | 0 | z16 | relative_maha | 0.001 | fitzpatrick17k | 0.7685 | [0.7601, 0.7770] | 0/5 | above |
| five_head | bestval | 0 | z16 | relative_maha | 0.001 | mednode | 0.6662 | [0.6382, 0.6930] | 0/5 | above |
| five_head | bestval | 0 | z16 | relative_maha | 0.001 | pad_heldout | 0.7552 | [0.7455, 0.7653] | 1/5 | above |
| five_head | bestval | 0 | z16 | relative_maha | 0.001 | scin | 0.8141 | [0.8069, 0.8211] | 0/5 | above |
| five_head | bestval | 0 | z16 | relative_maha | 0.001 | sd198 | 0.7634 | [0.7561, 0.7704] | 0/5 | above |
| five_head | bestval | 2 | backbone1536 | maha_classcond | 0.001 | fitzpatrick17k | 0.6773 | [0.6637, 0.6906] | 1/5 | above |
| five_head | bestval | 2 | backbone1536 | maha_classcond | 0.001 | mednode | 0.4566 | [0.4288, 0.4865] | 2/5 | B |
| five_head | bestval | 2 | backbone1536 | maha_classcond | 0.001 | pad_heldout | 0.5681 | [0.5409, 0.5946] | 1/5 | above |
| five_head | bestval | 2 | backbone1536 | maha_classcond | 0.001 | scin | 0.7187 | [0.7068, 0.7309] | 0/5 | above |
| five_head | bestval | 2 | backbone1536 | maha_classcond | 0.001 | sd198 | 0.6450 | [0.6317, 0.6581] | 1/5 | above |
| five_head | bestval | 2 | backbone1536 | relative_maha | 0.001 | fitzpatrick17k | 0.6236 | [0.6112, 0.6359] | 0/5 | above |
| five_head | bestval | 2 | backbone1536 | relative_maha | 0.001 | mednode | 0.4576 | [0.4286, 0.4860] | 2/5 | B |
| five_head | bestval | 2 | backbone1536 | relative_maha | 0.001 | pad_heldout | 0.5634 | [0.5441, 0.5814] | 0/5 | above |
| five_head | bestval | 2 | backbone1536 | relative_maha | 0.001 | scin | 0.6510 | [0.6398, 0.6632] | 0/5 | above |
| five_head | bestval | 2 | backbone1536 | relative_maha | 0.001 | sd198 | 0.6104 | [0.5990, 0.6224] | 0/5 | above |
| five_head | bestval | 2 | z16 | maha_classcond | 0.001 | fitzpatrick17k | 0.5707 | [0.5566, 0.5846] | 1/5 | above |
| five_head | bestval | 2 | z16 | maha_classcond | 0.001 | mednode | 0.4163 | [0.3907, 0.4440] | 4/5 | A |
| five_head | bestval | 2 | z16 | maha_classcond | 0.001 | pad_heldout | 0.5439 | [0.5204, 0.5672] | 0/5 | above |
| five_head | bestval | 2 | z16 | maha_classcond | 0.001 | scin | 0.5635 | [0.5509, 0.5767] | 1/5 | above |
| five_head | bestval | 2 | z16 | maha_classcond | 0.001 | sd198 | 0.5340 | [0.5205, 0.5478] | 1/5 | above |
| five_head | bestval | 2 | z16 | relative_maha | 0.001 | fitzpatrick17k | 0.6113 | [0.5994, 0.6232] | 0/5 | above |
| five_head | bestval | 2 | z16 | relative_maha | 0.001 | mednode | 0.4804 | [0.4512, 0.5092] | 2/5 | C |
| five_head | bestval | 2 | z16 | relative_maha | 0.001 | pad_heldout | 0.5475 | [0.5292, 0.5650] | 0/5 | above |
| five_head | bestval | 2 | z16 | relative_maha | 0.001 | scin | 0.6257 | [0.6146, 0.6378] | 0/5 | above |
| five_head | bestval | 2 | z16 | relative_maha | 0.001 | sd198 | 0.6088 | [0.5977, 0.6203] | 0/5 | above |
| five_head | last | 0 | backbone1536 | maha_classcond | 0.001 | fitzpatrick17k | 0.8519 | [0.8412, 0.8628] | 0/5 | above |
| five_head | last | 0 | backbone1536 | maha_classcond | 0.001 | mednode | 0.6494 | [0.6216, 0.6770] | 0/5 | above |
| five_head | last | 0 | backbone1536 | maha_classcond | 0.001 | pad_heldout | 0.8253 | [0.8106, 0.8397] | 0/5 | above |
| five_head | last | 0 | backbone1536 | maha_classcond | 0.001 | scin | 0.9065 | [0.8989, 0.9145] | 0/5 | above |
| five_head | last | 0 | backbone1536 | maha_classcond | 0.001 | sd198 | 0.8398 | [0.8287, 0.8510] | 0/5 | above |
| five_head | last | 0 | backbone1536 | relative_maha | 0.001 | fitzpatrick17k | 0.7819 | [0.7697, 0.7939] | 0/5 | above |
| five_head | last | 0 | backbone1536 | relative_maha | 0.001 | mednode | 0.6397 | [0.6089, 0.6706] | 0/5 | above |
| five_head | last | 0 | backbone1536 | relative_maha | 0.001 | pad_heldout | 0.8759 | [0.8633, 0.8875] | 0/5 | above |
| five_head | last | 0 | backbone1536 | relative_maha | 0.001 | scin | 0.7815 | [0.7690, 0.7939] | 0/5 | above |
| five_head | last | 0 | backbone1536 | relative_maha | 0.001 | sd198 | 0.7754 | [0.7630, 0.7878] | 0/5 | above |
| five_head | last | 0 | z16 | maha_classcond | 0.001 | fitzpatrick17k | 0.7311 | [0.7177, 0.7443] | 0/5 | above |
| five_head | last | 0 | z16 | maha_classcond | 0.001 | mednode | 0.5675 | [0.5384, 0.5980] | 0/5 | above |
| five_head | last | 0 | z16 | maha_classcond | 0.001 | pad_heldout | 0.8223 | [0.8073, 0.8367] | 0/5 | above |
| five_head | last | 0 | z16 | maha_classcond | 0.001 | scin | 0.7598 | [0.7468, 0.7729] | 0/5 | above |
| five_head | last | 0 | z16 | maha_classcond | 0.001 | sd198 | 0.7260 | [0.7127, 0.7394] | 0/5 | above |
| five_head | last | 0 | z16 | relative_maha | 0.001 | fitzpatrick17k | 0.7578 | [0.7458, 0.7700] | 0/5 | above |
| five_head | last | 0 | z16 | relative_maha | 0.001 | mednode | 0.6230 | [0.5937, 0.6525] | 0/5 | above |
| five_head | last | 0 | z16 | relative_maha | 0.001 | pad_heldout | 0.8630 | [0.8503, 0.8746] | 0/5 | above |
| five_head | last | 0 | z16 | relative_maha | 0.001 | scin | 0.7736 | [0.7621, 0.7853] | 0/5 | above |
| five_head | last | 0 | z16 | relative_maha | 0.001 | sd198 | 0.7578 | [0.7457, 0.7699] | 0/5 | above |
| five_head | last | 2 | backbone1536 | maha_classcond | 0.001 | fitzpatrick17k | 0.5415 | [0.5269, 0.5567] | 1/5 | above |
| five_head | last | 2 | backbone1536 | maha_classcond | 0.001 | mednode | 0.3464 | [0.3196, 0.3750] | 5/5 | A |
| five_head | last | 2 | backbone1536 | maha_classcond | 0.001 | pad_heldout | 0.4577 | [0.4308, 0.4837] | 4/5 | A |
| five_head | last | 2 | backbone1536 | maha_classcond | 0.001 | scin | 0.6582 | [0.6455, 0.6708] | 0/5 | above |
| five_head | last | 2 | backbone1536 | maha_classcond | 0.001 | sd198 | 0.5260 | [0.5126, 0.5397] | 0/5 | above |
| five_head | last | 2 | backbone1536 | relative_maha | 0.001 | fitzpatrick17k | 0.5155 | [0.5009, 0.5298] | 1/5 | above |
| five_head | last | 2 | backbone1536 | relative_maha | 0.001 | mednode | 0.3986 | [0.3702, 0.4268] | 5/5 | A |
| five_head | last | 2 | backbone1536 | relative_maha | 0.001 | pad_heldout | 0.4648 | [0.4432, 0.4844] | 5/5 | A |
| five_head | last | 2 | backbone1536 | relative_maha | 0.001 | scin | 0.5658 | [0.5518, 0.5801] | 0/5 | above |
| five_head | last | 2 | backbone1536 | relative_maha | 0.001 | sd198 | 0.4992 | [0.4849, 0.5136] | 2/5 | C |
| five_head | last | 2 | z16 | maha_classcond | 0.001 | fitzpatrick17k | 0.4372 | [0.4236, 0.4506] | 4/5 | A |
| five_head | last | 2 | z16 | maha_classcond | 0.001 | mednode | 0.3323 | [0.3046, 0.3612] | 5/5 | A |
| five_head | last | 2 | z16 | maha_classcond | 0.001 | pad_heldout | 0.4309 | [0.4067, 0.4544] | 5/5 | A |
| five_head | last | 2 | z16 | maha_classcond | 0.001 | scin | 0.5070 | [0.4942, 0.5194] | 1/5 | C |
| five_head | last | 2 | z16 | maha_classcond | 0.001 | sd198 | 0.4140 | [0.4021, 0.4264] | 5/5 | A |
| five_head | last | 2 | z16 | relative_maha | 0.001 | fitzpatrick17k | 0.4773 | [0.4635, 0.4912] | 3/5 | A |
| five_head | last | 2 | z16 | relative_maha | 0.001 | mednode | 0.3874 | [0.3591, 0.4165] | 5/5 | A |
| five_head | last | 2 | z16 | relative_maha | 0.001 | pad_heldout | 0.4388 | [0.4172, 0.4583] | 5/5 | A |
| five_head | last | 2 | z16 | relative_maha | 0.001 | scin | 0.5390 | [0.5257, 0.5524] | 0/5 | above |
| five_head | last | 2 | z16 | relative_maha | 0.001 | sd198 | 0.4626 | [0.4496, 0.4762] | 4/5 | A |
| single_head | last | 0 | backbone1536 | maha_classcond | 0.001 | fitzpatrick17k | 0.9111 | [0.9026, 0.9192] | 0/5 | above |
| single_head | last | 0 | backbone1536 | maha_classcond | 0.001 | mednode | 0.6609 | [0.6316, 0.6894] | 0/5 | above |
| single_head | last | 0 | backbone1536 | maha_classcond | 0.001 | pad_heldout | 0.7948 | [0.7786, 0.8103] | 0/5 | above |
| single_head | last | 0 | backbone1536 | maha_classcond | 0.001 | scin | 0.9382 | [0.9316, 0.9446] | 0/5 | above |
| single_head | last | 0 | backbone1536 | maha_classcond | 0.001 | sd198 | 0.9026 | [0.8943, 0.9109] | 0/5 | above |
| single_head | last | 0 | backbone1536 | relative_maha | 0.001 | fitzpatrick17k | 0.7746 | [0.7626, 0.7861] | 0/5 | above |
| single_head | last | 0 | backbone1536 | relative_maha | 0.001 | mednode | 0.6161 | [0.5872, 0.6450] | 0/5 | above |
| single_head | last | 0 | backbone1536 | relative_maha | 0.001 | pad_heldout | 0.8461 | [0.8323, 0.8593] | 0/5 | above |
| single_head | last | 0 | backbone1536 | relative_maha | 0.001 | scin | 0.8077 | [0.7965, 0.8187] | 0/5 | above |
| single_head | last | 0 | backbone1536 | relative_maha | 0.001 | sd198 | 0.7850 | [0.7732, 0.7966] | 0/5 | above |
| single_head | last | 0 | z16 | maha_classcond | 0.001 | fitzpatrick17k | 0.7840 | [0.7722, 0.7959] | 0/5 | above |
| single_head | last | 0 | z16 | maha_classcond | 0.001 | mednode | 0.5708 | [0.5423, 0.5986] | 0/5 | above |
| single_head | last | 0 | z16 | maha_classcond | 0.001 | pad_heldout | 0.8192 | [0.8040, 0.8339] | 0/5 | above |
| single_head | last | 0 | z16 | maha_classcond | 0.001 | scin | 0.8115 | [0.8009, 0.8222] | 0/5 | above |
| single_head | last | 0 | z16 | maha_classcond | 0.001 | sd198 | 0.7779 | [0.7664, 0.7895] | 0/5 | above |
| single_head | last | 0 | z16 | relative_maha | 0.001 | fitzpatrick17k | 0.7863 | [0.7760, 0.7962] | 0/5 | above |
| single_head | last | 0 | z16 | relative_maha | 0.001 | mednode | 0.6362 | [0.6065, 0.6662] | 0/5 | above |
| single_head | last | 0 | z16 | relative_maha | 0.001 | pad_heldout | 0.8794 | [0.8673, 0.8907] | 0/5 | above |
| single_head | last | 0 | z16 | relative_maha | 0.001 | scin | 0.8075 | [0.7981, 0.8172] | 0/5 | above |
| single_head | last | 0 | z16 | relative_maha | 0.001 | sd198 | 0.7913 | [0.7812, 0.8013] | 0/5 | above |
| single_head | last | 2 | backbone1536 | maha_classcond | 0.001 | fitzpatrick17k | 0.6188 | [0.6055, 0.6316] | 1/5 | above |
| single_head | last | 2 | backbone1536 | maha_classcond | 0.001 | mednode | 0.3838 | [0.3577, 0.4125] | 4/5 | A |
| single_head | last | 2 | backbone1536 | maha_classcond | 0.001 | pad_heldout | 0.5070 | [0.4848, 0.5293] | 1/5 | C |
| single_head | last | 2 | backbone1536 | maha_classcond | 0.001 | scin | 0.8062 | [0.7976, 0.8146] | 0/5 | above |
| single_head | last | 2 | backbone1536 | maha_classcond | 0.001 | sd198 | 0.6518 | [0.6405, 0.6628] | 1/5 | above |
| single_head | last | 2 | backbone1536 | relative_maha | 0.001 | fitzpatrick17k | 0.5636 | [0.5486, 0.5787] | 1/5 | above |
| single_head | last | 2 | backbone1536 | relative_maha | 0.001 | mednode | 0.4003 | [0.3758, 0.4264] | 5/5 | A |
| single_head | last | 2 | backbone1536 | relative_maha | 0.001 | pad_heldout | 0.5784 | [0.5558, 0.6003] | 0/5 | above |
| single_head | last | 2 | backbone1536 | relative_maha | 0.001 | scin | 0.6825 | [0.6692, 0.6956] | 0/5 | above |
| single_head | last | 2 | backbone1536 | relative_maha | 0.001 | sd198 | 0.5661 | [0.5517, 0.5808] | 1/5 | above |
| single_head | last | 2 | z16 | maha_classcond | 0.001 | fitzpatrick17k | 0.4769 | [0.4641, 0.4894] | 2/5 | B |
| single_head | last | 2 | z16 | maha_classcond | 0.001 | mednode | 0.3715 | [0.3493, 0.3969] | 5/5 | A |
| single_head | last | 2 | z16 | maha_classcond | 0.001 | pad_heldout | 0.4896 | [0.4696, 0.5089] | 1/5 | C |
| single_head | last | 2 | z16 | maha_classcond | 0.001 | scin | 0.6525 | [0.6416, 0.6633] | 0/5 | above |
| single_head | last | 2 | z16 | maha_classcond | 0.001 | sd198 | 0.5010 | [0.4898, 0.5129] | 1/5 | C |
| single_head | last | 2 | z16 | relative_maha | 0.001 | fitzpatrick17k | 0.5417 | [0.5274, 0.5561] | 1/5 | above |
| single_head | last | 2 | z16 | relative_maha | 0.001 | mednode | 0.3838 | [0.3600, 0.4092] | 5/5 | A |
| single_head | last | 2 | z16 | relative_maha | 0.001 | pad_heldout | 0.5675 | [0.5455, 0.5875] | 0/5 | above |
| single_head | last | 2 | z16 | relative_maha | 0.001 | scin | 0.6720 | [0.6593, 0.6842] | 0/5 | above |
| single_head | last | 2 | z16 | relative_maha | 0.001 | sd198 | 0.5501 | [0.5366, 0.5641] | 1/5 | above |

Paired λ2−λ0 (eps=1e-3, seed t) for pad_heldout:
- five_head/bestval/backbone1536/maha_classcond: -0.2735 [-0.3506, -0.1964]
- five_head/bestval/backbone1536/relative_maha: -0.2506 [-0.4298, -0.0714]
- five_head/bestval/z16/maha_classcond: -0.3067 [-0.3465, -0.2669]
- five_head/bestval/z16/relative_maha: -0.2077 [-0.5493, 0.1338]
- five_head/last/backbone1536/maha_classcond: -0.3676 [-0.3977, -0.3374]
- five_head/last/backbone1536/relative_maha: -0.4111 [-0.4321, -0.3902]
- five_head/last/z16/maha_classcond: -0.3914 [-0.4135, -0.3693]
- five_head/last/z16/relative_maha: -0.4242 [-0.4482, -0.4002]
- single_head/last/backbone1536/maha_classcond: -0.2878 [-0.3469, -0.2287]
- single_head/last/backbone1536/relative_maha: -0.2678 [-0.3039, -0.2317]
- single_head/last/z16/maha_classcond: -0.3296 [-0.4068, -0.2524]
- single_head/last/z16/relative_maha: -0.3119 [-0.4042, -0.2196]
## Files
`step0_results.csv`, `scores_index.csv`, `failure_detection_pad*.csv`, `acceptance_common_threshold*.csv`, `label_space_*.csv`, `clinical_single_head_*.csv`, `code/`, `REPORT.md`. Large npz in `~/midl_rev/wo42/scores/` only.
