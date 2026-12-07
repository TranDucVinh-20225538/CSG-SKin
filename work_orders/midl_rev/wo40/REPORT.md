# WO-40 REPORT

Dates Asia/Saigon. PRECOMMIT sha256 `51a465c748eacc72ea7c679f2d54cd654bb7f0d1f26252c40e6774e1d905a5dc`.
Sources: `~/midl_rev/wo17/` stage2 last features/ckpts; `~/midl_rev/wo40/runs_bestval/` best-val forwards; `results/paperB/r6/r1/cur/leakage_matched/pool.csv`; `results/paperB/r5/posthoc/clinical_t1last/results.json`; `work_orders/midl_rev/wo21/slice1.csv`.

## Step 0 — reproduction
- match / mismatch / not run: **match** (95/95; a 64, b 12, c 19; stop=False).
- Job `85552`. Files: `step0_results.json`, `step0_results.csv`.

## Mục 1 — best-val forward (GPU)
- match / mismatch / not run: **match** (10/10 best ckpts forwarded; sanity last λ0/λ2 s42 AUROC |Δ|≤1e-3).
- Files: `bestval_per_run.csv`, `bestval_bootstrap.json`, `bestval_seed_ci.csv`, `bestval_paired_delta.csv`, `last_vs_best.csv`, `sanity_last.json`.

### Gate at best-val (ID bal ≥ 0.528)
- λ=0: meets 3/5; below: s52=0.4968, s82=0.5007
- λ=2: meets 2/5; below: s42=0.5053, s52=0.5103, s62=0.4777

### Best-val Mahalanobis (λ × panel): mean, pooled bootstrap CI, k, Rule A
| λ | panel | mean | CI lo | CI hi | k_below | Rule A |
|---|---|---:|---:|---:|---:|---|
| 0 | pad_heldout | 0.8506 | 0.8390 | 0.8618 | 0 | no |
| 0 | fitzpatrick17k | 0.8355 | 0.8254 | 0.8454 | 0 | no |
| 0 | mednode | 0.6583 | 0.6340 | 0.6837 | 0 | no |
| 0 | sd198 | 0.8321 | 0.8224 | 0.8418 | 0 | no |
| 0 | scin | 0.8631 | 0.8543 | 0.8714 | 0 | no |
| 2 | pad_heldout | 0.5439 | 0.5204 | 0.5672 | 0 | no |
| 2 | fitzpatrick17k | 0.5707 | 0.5566 | 0.5846 | 1 | no |
| 2 | mednode | 0.4163 | 0.3907 | 0.4440 | 4 | inverts |
| 2 | sd198 | 0.5340 | 0.5205 | 0.5478 | 1 | no |
| 2 | scin | 0.5635 | 0.5509 | 0.5767 | 1 | no |

- Locked read: **không đảo ở best-val** on pad_heldout at λ=2 (Rule A).

### Seed t-interval (λ=2)
- pad_heldout: 0.5439 [0.4907, 0.5971] inverted_seed_t=False
- fitzpatrick17k: 0.5707 [0.4894, 0.6521] inverted_seed_t=False
- mednode: 0.4163 [0.3556, 0.4771] inverted_seed_t=True
- sd198: 0.5340 [0.4680, 0.6001] inverted_seed_t=False
- scin: 0.5635 [0.4633, 0.6636] inverted_seed_t=False

### Paired λ2−λ0 (best-val)
- pad_heldout: -0.3067 [-0.3465, -0.2669]
- fitzpatrick17k: -0.2647 [-0.3596, -0.1699]
- mednode: -0.2420 [-0.3153, -0.1688]
- sd198: -0.2981 [-0.3874, -0.2088]
- scin: -0.2996 [-0.4214, -0.1778]
- id_bal: -0.0068 [-0.0726, 0.0590]

### last − best (pad_heldout, Fitzpatrick17k) per seed
- λ=0 pad_heldout: s42 Δ=-0.0522 (best_ep=6); s52 Δ=-0.0196 (best_ep=3); s62 Δ=-0.0263 (best_ep=30); s72 Δ=-0.0476 (best_ep=11); s82 Δ=0.0042 (best_ep=3)
- λ=2 pad_heldout: s42 Δ=-0.1694 (best_ep=5); s52 Δ=-0.1057 (best_ep=6); s62 Δ=-0.1395 (best_ep=4); s72 Δ=-0.0776 (best_ep=17); s82 Δ=-0.0727 (best_ep=8)
- λ=0 fitzpatrick17k: s42 Δ=-0.1651 (best_ep=6); s52 Δ=-0.0721 (best_ep=3); s62 Δ=-0.0669 (best_ep=30); s72 Δ=-0.0952 (best_ep=11); s82 Δ=-0.1223 (best_ep=3)
- λ=2 fitzpatrick17k: s42 Δ=-0.1033 (best_ep=5); s52 Δ=-0.1030 (best_ep=6); s62 Δ=-0.2227 (best_ep=4); s72 Δ=-0.0562 (best_ep=17); s82 Δ=-0.1826 (best_ep=8)
- No seed has best-epoch = 39.

## Mục 2 — melanoma→nevus / clinical
- match / mismatch / not run: **match** (last from wo17 features; bestval from runs_bestval).
- Files: `clinical_by_model.csv`, `clinical_per_run_last.csv`, `clinical_per_run_bestval.csv`, `mel_by_skintype.csv`.

| model | ckpt | λ | gate | MEL nv09 Fitz mean [boot] | MEL nv09 SD-198 mean [boot] | pad accept@test95 |
|---|---|---:|---|---|---|---|
| single_encoder_stage2 | last | 0.0 | meets 0.528 (WO-17 stage2) | 0.0795 [0.0386, 0.1205] | 0.1416 [0.1239, 0.1664] | 0.9377 |
| single_encoder_stage2 | last | 2.0 | meets 0.528 (WO-17 stage2) | 0.4723 [0.4337, 0.5205] | 0.6372 [0.6177, 0.6584] | 0.9631 |
| dual_encoder_t1last | last | 0.0 | below gate (dual) | 0.1253 [0.0753, 0.1765] | 0.1292 [0.0885, 0.1717] | nan |
| dual_encoder_t1last | last | 2.0 | below gate (dual) | 0.5108 [0.4141, 0.6095] | 0.8142 [0.7593, 0.8655] | nan |
| single_encoder_stage2 | bestval | 0.0 | bestval id_bal>=0.528: 3/5 | 0.0193 [0.0000, 0.0530] | 0.0265 [0.0035, 0.0584] | 0.9064 |
| single_encoder_stage2 | bestval | 2.0 | bestval id_bal>=0.528: 2/5 | 0.0940 [0.0000, 0.2771] | 0.0973 [0.0000, 0.2850] | 0.9346 |

## Mục 3 — label-shift regression variants
- match / mismatch / not run: **match** for R0–R3/R5 as applicable; R4 noted below.
- Files: `regression_variants.csv`, `regression_cells.csv`, `regression_notes.json`.
- Caveat (locked): shift coefficient is identified from the 6 R1 cells; other runs mainly change the leakage slope; n is small; Webb on 6 clusters is not reliable. Do not write “label shift causes”.
- R4: not run: V1 missing for r1_cur_shift0_ladv0p5_s42, r1_cur_shift0_ladv0p5_s52, r1_cur_shift0_ladv0p5_s62, r1_cur_shift0_ladv0p5_s72, r1_cur_shift0_ladv0p5_s82, r1_cur_shift0_ladv2_s42, r1_cur_shift0_ladv2_s62, r1_cur_shift0_ladv2_s72, r1_cur_shift0_ladv2_s82, r1_cur_shift100_ladv0p5_s42, r1_cur_shift100_ladv0p5_s52, r1_cur_shift100_ladv0p5_s62, r1_cur_shift100_ladv0p5_s72, r1_cur_shift100_ladv0p5_s82, r1_cur_shift100_ladv2_s42, r1_cur_shift100_ladv2_s52, r1_cur_shift100_ladv2_s62, r1_cur_shift100_ladv2_s72, r1_cur_shift100_ladv2_s82, r1_cur_shift50_ladv0p5_s42, r1_cur_shift50_ladv0p5_s52, r1_cur_shift50_ladv0p5_s62, r1_cur_shift50_ladv0p5_s72, r1_cur_shift50_ladv0p5_s82, r1_cur_shift50_ladv2_s42, r1_cur_shift50_ladv2_s52, r1_cur_shift50_ladv2_s62, r1_cur_shift50_ladv2_s72, r1_cur_shift50_ladv2_s82, main_ladv0_s42, main_ladv0_s52, main_ladv0_s62, main_ladv0_s72, main_ladv0_s82, main_ladv0p5_s42, main_ladv0p5_s52, main_ladv0p5_s62, main_ladv0p5_s72, main_ladv0p5_s82, main_ladv2_s42, main_ladv2_s52, main_ladv2_s62, main_ladv2_s72, main_ladv2_s82.

| variant | ood | n | coef_shift | Webb CI | pairs CI | coef_leak | VIF shift|leak | status |
|---|---|---:|---:|---|---|---:|---:|---|
| R0 | fitzpatrick17k | 79 | -0.1672 | [-0.2173, -0.1164] | [-0.2210, -0.1094] | 0.9724 | 1.0320 | ok |
| R0 | mednode | 79 | -0.1081 | [-0.1498, -0.0648] | [-0.1525, -0.0689] | 0.7590 | 1.0320 | ok |
| R0 | sd198 | 79 | -0.1729 | [-0.2222, -0.1237] | [-0.2287, -0.1129] | 1.0218 | 1.0320 | ok |
| R0 | pad_heldout | 79 | 0.0342 | [-0.0625, 0.1264] | [-0.0089, 0.0793] | 0.9984 | 1.0320 | ok |
| R1 | fitzpatrick17k | 69 | -0.2288 | [-0.3121, -0.1457] | [-0.2945, -0.1425] | 0.5692 | 1.2521 | ok |
| R1 | mednode | 69 | -0.1327 | [-0.2007, -0.0638] | [-0.1905, -0.0677] | 0.5981 | 1.2521 | ok |
| R1 | sd198 | 69 | -0.2376 | [-0.3217, -0.1519] | [-0.3043, -0.1486] | 0.5988 | 1.2521 | ok |
| R1 | pad_heldout | 69 | -0.0703 | [-0.1548, 0.0140] | [-0.1407, 0.0042] | 0.3146 | 1.2521 | ok |
| R2 | fitzpatrick17k | 29 | -0.2331 | [-0.2978, -0.1683] | [-0.2891, -0.1479] | 0.5408 | 2.6934 | ok |
| R2 | mednode | 29 | -0.1087 | [-0.1368, -0.0801] | [-0.1384, -0.0628] | 0.7547 | 2.6934 | ok |
| R2 | sd198 | 29 | -0.2328 | [-0.3046, -0.1612] | [-0.2948, -0.1375] | 0.6302 | 2.6934 | ok |
| R2 | pad_heldout | 29 | -0.1634 | [-0.1918, -0.1342] | [-0.2080, -0.1395] | -0.2943 | 2.6934 | ok |
| R3 | fitzpatrick17k | 29 | -0.3158 | [-0.3667, -0.2648] | [-0.3362, -0.2940] | nan | nan | ok |
| R3 | mednode | 29 | -0.2241 | [-0.2930, -0.1535] | [-0.2580, -0.1827] | nan | nan | ok |
| R3 | sd198 | 29 | -0.3291 | [-0.3870, -0.2705] | [-0.3486, -0.3038] | nan | nan | ok |
| R3 | pad_heldout | 29 | -0.1184 | [-0.1589, -0.0782] | [-0.1343, -0.0966] | nan | nan | ok |
| R4 | fitzpatrick17k | 79 | nan | [nan, nan] | [nan, nan] | nan | nan | not run |
| R4 | mednode | 79 | nan | [nan, nan] | [nan, nan] | nan | nan | not run |
| R4 | sd198 | 79 | nan | [nan, nan] | [nan, nan] | nan | nan | not run |
| R4 | pad_heldout | 79 | nan | [nan, nan] | [nan, nan] | nan | nan | not run |
| R5 | fitzpatrick17k | 29 | -0.2320 | [-0.3600, -0.1046] | [-0.3562, 0.0018] | -1.3081 | 8.5675 | ok |
| R5 | mednode | 29 | -0.1308 | [-0.2916, 0.0360] | [-0.2413, -0.0330] | -1.4553 | 8.5675 | ok |
| R5 | sd198 | 29 | -0.2924 | [-0.4277, -0.1585] | [-0.4270, -0.0395] | -0.5731 | 8.5675 | ok |
| R5 | pad_heldout | 29 | -0.0241 | [-0.1175, 0.0728] | [-0.2126, 0.0550] | -1.4713 | 8.5675 | ok |

## Mục 4 — within-class leakage (a/b/c)
- match / mismatch / not run: **match** (CA.analyse_run with REP=`z` on wo17/bestval features).
- Files: `within_class_leakage.csv`, `within_class_leakage_last.csv`, `within_class_leakage_bestval.csv`.

| cell | n | (a) | (b) | (c) |
|---|---:|---:|---:|---:|
| wo17 stage2 bestval lam=0 | 5 | 0.8875 | 0.9169 | 0.9078 |
| wo17 stage2 bestval lam=2 | 5 | 0.5307 | 0.6208 | 0.6214 |
| wo17 stage2 last lam=0 | 5 | 0.8068 | 0.8459 | 0.7967 |
| wo17 stage2 last lam=2 | 5 | 0.5015 | 0.5637 | 0.6189 |
| r12 prior100 lam=0 | 5 | 0.8021 | 0.7976 | 0.7467 |
| r12 prior100 lam=0.5 | 5 | 0.5102 | 0.6041 | 0.6175 |
| r12 prior100 lam=2 | 5 | 0.5099 | 0.6025 | 0.6185 |

## Kết luận mô tả
1. At best-val, λ=2 meets the 0.528 gate in 2/5 seeds; Rule A on pad_heldout at λ=2 is not met; panels with Rule A at λ=2: mednode.
2. Best epochs at λ=2 are s42→5, s52→6, s62→4, s72→17, s82→8; none were forced to last (=39) unless listed above.
3. At last checkpoint λ=2, single-encoder MEL→NV (p>0.9) is 0.4723 (Fitz) / 0.6372 (SD-198) beside dual-encoder 0.5108 / 0.8142.
4. On pad_heldout, locked regression variants give shift coefs R0=0.0342, R2=-0.1634, R3=-0.1184 (R0 uses 79 runs; R2/R3 the 6 R1 cells); R4 not run if V1 incomplete.
5. Within-class (c) for the gate-passing single-encoder stage2 runs is reported next to r12 prior100 slice1 references in within_class_leakage.csv; no mechanism claim.
6. Last vs best Mahalanobis deltas for pad_heldout and Fitzpatrick17k are in last_vs_best.csv; last and best-val are not pooled into one number.

## Amend sau report

Ghi chú: **fix sau report** (không đổi PRECOMMIT).

### Step0 amend — dual clinical imgboot + pad accept
- match: dual_imgboot_fitzpatrick17k_MEL_lam2 got=[0.4141,0.6095] exp=[0.414,0.61]
- match: dual_imgboot_sd198_MEL_lam2 got=[0.7593,0.8655] exp=[0.759,0.865]
- match: dual_pad_accept_test95_lam0 got=0.9112 exp=0.911
- match: dual_pad_accept_test95_lam2 got=0.9612 exp=0.961
- match: dual_pad_accept_vs_wo07_lam0 got=0.9112 exp=0.9112
- match: dual_pad_accept_vs_wo07_lam2 got=0.9612 exp=0.9612

### Melanoma/malignant imgboot CIs (clinical_t1last code; keep old seed-boot cols)
| model | ckpt | λ | MEL Fitz mean [imgboot] | MEL SD mean [imgboot] | pad accept@test95 |
|---|---|---:|---|---|---|
| single_encoder_stage2 | last | 0.0 | 0.0795 [0.0463, 0.1160] | 0.1416 [0.0956, 0.1894] | 0.9377 |
| single_encoder_stage2 | last | 2.0 | 0.4723 [0.3786, 0.5655] | 0.6372 [0.5681, 0.7062] | 0.9631 |
| dual_encoder_t1last | last | 0.0 | 0.1253 [0.0753, 0.1765] | 0.1292 [0.0885, 0.1717] | 0.9112 |
| dual_encoder_t1last | last | 2.0 | 0.5108 [0.4141, 0.6095] | 0.8142 [0.7593, 0.8655] | 0.9612 |
| single_encoder_stage2 | bestval | 0.0 | 0.0193 [0.0071, 0.0353] | 0.0265 [0.0142, 0.0407] | 0.9064 |
| single_encoder_stage2 | bestval | 2.0 | 0.0940 [0.0706, 0.1190] | 0.0973 [0.0779, 0.1168] | 0.9346 |

### Regression variants R0/R1/R2/R3/R5 × 4 sets
| variant | ood | n | coef_shift | Webb CI | pairs CI | coef_leak | VIF | status |
|---|---|---:|---:|---|---|---:|---:|---|
| R0 | fitzpatrick17k | 79 | -0.1672 | [-0.2173, -0.1164] | [-0.2210, -0.1094] | 0.9724 | 1.0320 | ok |
| R0 | mednode | 79 | -0.1081 | [-0.1498, -0.0648] | [-0.1525, -0.0689] | 0.7590 | 1.0320 | ok |
| R0 | sd198 | 79 | -0.1729 | [-0.2222, -0.1237] | [-0.2287, -0.1129] | 1.0218 | 1.0320 | ok |
| R0 | pad_heldout | 79 | 0.0342 | [-0.0625, 0.1264] | [-0.0089, 0.0793] | 0.9984 | 1.0320 | ok |
| R1 | fitzpatrick17k | 69 | -0.2288 | [-0.3121, -0.1457] | [-0.2945, -0.1425] | 0.5692 | 1.2521 | ok |
| R1 | mednode | 69 | -0.1327 | [-0.2007, -0.0638] | [-0.1905, -0.0677] | 0.5981 | 1.2521 | ok |
| R1 | sd198 | 69 | -0.2376 | [-0.3217, -0.1519] | [-0.3043, -0.1486] | 0.5988 | 1.2521 | ok |
| R1 | pad_heldout | 69 | -0.0703 | [-0.1548, 0.0140] | [-0.1407, 0.0042] | 0.3146 | 1.2521 | ok |
| R2 | fitzpatrick17k | 29 | -0.2331 | [-0.2978, -0.1683] | [-0.2891, -0.1479] | 0.5408 | 2.6934 | ok |
| R2 | mednode | 29 | -0.1087 | [-0.1368, -0.0801] | [-0.1384, -0.0628] | 0.7547 | 2.6934 | ok |
| R2 | sd198 | 29 | -0.2328 | [-0.3046, -0.1612] | [-0.2948, -0.1375] | 0.6302 | 2.6934 | ok |
| R2 | pad_heldout | 29 | -0.1634 | [-0.1918, -0.1342] | [-0.2080, -0.1395] | -0.2943 | 2.6934 | ok |
| R3 | fitzpatrick17k | 29 | -0.3158 | [-0.3667, -0.2648] | [-0.3362, -0.2940] | nan | nan | ok |
| R3 | mednode | 29 | -0.2241 | [-0.2930, -0.1535] | [-0.2580, -0.1827] | nan | nan | ok |
| R3 | sd198 | 29 | -0.3291 | [-0.3870, -0.2705] | [-0.3486, -0.3038] | nan | nan | ok |
| R3 | pad_heldout | 29 | -0.1184 | [-0.1589, -0.0782] | [-0.1343, -0.0966] | nan | nan | ok |
| R5 | fitzpatrick17k | 29 | -0.2320 | [-0.3600, -0.1046] | [-0.3562, 0.0018] | -1.3081 | 8.5675 | ok |
| R5 | mednode | 29 | -0.1308 | [-0.2916, 0.0360] | [-0.2413, -0.0330] | -1.4553 | 8.5675 | ok |
| R5 | sd198 | 29 | -0.2924 | [-0.4277, -0.1585] | [-0.4270, -0.0395] | -0.5731 | 8.5675 | ok |
| R5 | pad_heldout | 29 | -0.0241 | [-0.1175, 0.0728] | [-0.2126, 0.0550] | -1.4713 | 8.5675 | ok |

### Best-val gate-passing seeds only (no pooled bootstrap)
| λ | seed | id_bal | epoch_best | pad | Fitz | MED-NODE | SD-198 | SCIN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 42 | 0.5321 | 6 | 0.9007 | 0.8875 | 0.6754 | 0.8969 | 0.9334 |
| 0 | 62 | 0.5675 | 30 | 0.8495 | 0.7698 | 0.5945 | 0.7649 | 0.8122 |
| 0 | 72 | 0.5366 | 11 | 0.8553 | 0.8118 | 0.6051 | 0.8178 | 0.8380 |
| 2 | 72 | 0.5641 | 17 | 0.5017 | 0.4562 | 0.3925 | 0.4417 | 0.4675 |
| 2 | 82 | 0.5422 | 8 | 0.5105 | 0.6039 | 0.4780 | 0.5514 | 0.5862 |

