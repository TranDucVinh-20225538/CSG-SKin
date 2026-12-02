# WO-07: Table 1 extras for DANN (finished 2026-12-03, Asia/Saigon)

All numbers: Mahalanobis (class-conditional, shared covariance + 1e-3 I, fit on ISIC train), last checkpoint, five seeds (42, 52, 62, 72, 82; lambda 0.25 / 0.5 / 1 / 4 / 8 use their own seeds, see `macro_auroc_sweep.csv` column `seeds`), mean +/- s.d. over seeds. Code `~/midl_rev/wo07/wo07.py`; scores come from the saved features `results/paperB/r5/t1last/features_last/<run>/*.npz` (`z_lesion_norm`, `logits`, `labels`); no model was run for the numbers below.

**Which threshold the abstract uses.** The abstract's "the monitor accepts almost all of these images" (melanoma images of unseen datasets, Sec. 3.4, Table 27) is threshold (a), the 95th percentile of ISIC *validation* scores. The 91.1% / 96.1% on pad_heldout in Appendix M is threshold (b), the 95th percentile of ISIC *test* scores (an evaluation read-out).

## Step 1 and acceptance checks
- Table 18 class-macro AUROC reproduced from the `r12_reweight` runs (`results/paperB/r12_reweight/features/A_*`): 21 of 21 printed means/s.d. (7 conditions x pad_heldout, Fitzpatrick17k, MED-NODE) match to the printed 3 decimals. `step1_table18_reproduction.csv`. **match**
- Table 1 pad_heldout pooled AUROC at lambda 2: 0.3805 (printed 0.381); lambda 0: 0.8248 (printed 0.825). `macro_auroc_sweep.csv`. **match**
- Acceptance (b) on pad_heldout: lambda 0 0.9112 +/- 0.0605, lambda 2 0.9612 +/- 0.0070 (printed 0.911 +/- 0.060 and 0.961 +/- 0.007). `acceptance_val_vs_test_threshold.csv`. **match**

## Main table: lambda 0 and 2, every OOD set (`macro_auroc_sweep.csv`, `acceptance_val_vs_test_threshold.csv`)
Pooled = ID test images vs the whole OOD set. Macro = unweighted mean over the 8 ID classes of AUROC(ID test images of class c vs the whole OOD set). (a) = share of OOD images accepted at the threshold that accepts 95% of ISIC validation images; (b) same with the 95th percentile of ISIC test scores. FPR@95TPR: OOD positive, threshold flags 95% of OOD images, FPR = share of ID test images flagged.

| lambda | OOD set | pooled AUROC | macro AUROC | accepted (a) val thr | accepted (b) test thr | FPR@95TPR |
|---|---|---|---|---|---|---|
| 0 | pad_heldout | 0.8248 +/- 0.0221 | 0.6233 +/- 0.0358 | 0.8765 +/- 0.0816 | 0.9112 +/- 0.0605 | 0.4582 +/- 0.0502 |
| 0 | Fitzpatrick17k | 0.7116 +/- 0.0131 | 0.4831 +/- 0.0152 | 0.9405 +/- 0.0250 | 0.9516 +/- 0.0201 | 0.6347 +/- 0.0229 |
| 0 | MED-NODE | 0.5594 +/- 0.0189 | 0.3304 +/- 0.0139 | 0.9882 +/- 0.0102 | 0.9894 +/- 0.0113 | 0.8396 +/- 0.0315 |
| 0 | SD-198 | 0.7082 +/- 0.0191 | 0.4780 +/- 0.0257 | 0.9488 +/- 0.0279 | 0.9595 +/- 0.0209 | 0.6375 +/- 0.0204 |
| 0 | SCIN | 0.7228 +/- 0.0180 | 0.4948 +/- 0.0173 | 0.9354 +/- 0.0122 | 0.9492 +/- 0.0085 | 0.6064 +/- 0.0277 |
| 2 | pad_heldout | 0.3805 +/- 0.0229 | 0.2316 +/- 0.0164 | 0.9542 +/- 0.0046 | 0.9612 +/- 0.0070 | 0.9814 +/- 0.0107 |
| 2 | Fitzpatrick17k | 0.4049 +/- 0.0306 | 0.2333 +/- 0.0204 | 0.9754 +/- 0.0047 | 0.9783 +/- 0.0051 | 0.9715 +/- 0.0129 |
| 2 | MED-NODE | 0.2882 +/- 0.0271 | 0.1407 +/- 0.0200 | 0.9965 +/- 0.0032 | 0.9988 +/- 0.0026 | 0.9820 +/- 0.0071 |
| 2 | SD-198 | 0.3755 +/- 0.0256 | 0.2118 +/- 0.0166 | 0.9808 +/- 0.0053 | 0.9831 +/- 0.0053 | 0.9784 +/- 0.0078 |
| 2 | SCIN | 0.5510 +/- 0.0390 | 0.3485 +/- 0.0356 | 0.9583 +/- 0.0149 | 0.9649 +/- 0.0151 | 0.8886 +/- 0.0336 |

ID images accepted at the validation threshold (ISIC test): lambda 0 0.9418 +/- 0.0033, lambda 2 0.9408 +/- 0.0049 (target 0.95; the threshold is set on validation, so the test share differs).
Status: pooled, macro, (b), FPR@95TPR **computed for all 10 cells**; (a) for lambda 0 and 2 **computed** (validation features saved at `features_last/<run>/isic_val.npz`).

## Whole lambda sweep (items 2 and 3)
Class-macro Mahalanobis AUROC (mean +/- s.d., 5 seeds), `macro_auroc_sweep.csv`:

| lambda | pad_heldout | Fitzpatrick17k | MED-NODE | SD-198 | SCIN |
|---|---|---|---|---|---|
| 0 | 0.6233 +/- 0.0358 | 0.4831 +/- 0.0152 | 0.3304 +/- 0.0139 | 0.4780 +/- 0.0257 | 0.4948 +/- 0.0173 |
| 0.25 | 0.2756 +/- 0.0135 | 0.2220 +/- 0.0262 | 0.1498 +/- 0.0205 | 0.2121 +/- 0.0281 | 0.3310 +/- 0.0225 |
| 0.5 | 0.2534 +/- 0.0125 | 0.2116 +/- 0.0310 | 0.1473 +/- 0.0184 | 0.1925 +/- 0.0280 | 0.3194 +/- 0.0350 |
| 1 | 0.2334 +/- 0.0190 | 0.2201 +/- 0.0285 | 0.1572 +/- 0.0109 | 0.2047 +/- 0.0307 | 0.3223 +/- 0.0278 |
| 2 | 0.2316 +/- 0.0164 | 0.2333 +/- 0.0204 | 0.1407 +/- 0.0200 | 0.2118 +/- 0.0166 | 0.3485 +/- 0.0356 |
| 4 | 0.2560 +/- 0.0318 | 0.1967 +/- 0.0478 | 0.1466 +/- 0.0188 | 0.1770 +/- 0.0334 | 0.3008 +/- 0.0428 |
| 8 | 0.2778 +/- 0.0140 | 0.2179 +/- 0.0313 | 0.1423 +/- 0.0215 | 0.1899 +/- 0.0234 | 0.3412 +/- 0.0271 |

Acceptance (b) test threshold and FPR@95TPR for every lambda (`acceptance_val_vs_test_threshold.csv`; same layout, accepted (b) first, FPR@95TPR second):

| lambda | pad_heldout | Fitzpatrick17k | MED-NODE | SD-198 | SCIN |
|---|---|---|---|---|---|
| 0 | 0.9112 / 0.4582 | 0.9516 / 0.6347 | 0.9894 / 0.8396 | 0.9595 / 0.6375 | 0.9492 / 0.6064 |
| 0.25 | 0.9592 / 0.9821 | 0.9757 / 0.9699 | 0.9953 / 0.9794 | 0.9796 / 0.9741 | 0.9724 / 0.8783 |
| 0.5 | 0.9606 / 0.9903 | 0.9780 / 0.9860 | 0.9988 / 0.9803 | 0.9826 / 0.9897 | 0.9695 / 0.9133 |
| 1 | 0.9656 / 0.9822 | 0.9765 / 0.9772 | 0.9953 / 0.9713 | 0.9816 / 0.9814 | 0.9725 / 0.9165 |
| 2 | 0.9612 / 0.9814 | 0.9783 / 0.9715 | 0.9988 / 0.9820 | 0.9831 / 0.9784 | 0.9649 / 0.8886 |
| 4 | 0.9522 / 0.9706 | 0.9787 / 0.9732 | 0.9976 / 0.9777 | 0.9841 / 0.9762 | 0.9719 / 0.9221 |
| 8 | 0.9475 / 0.9596 | 0.9793 / 0.9670 | 0.9976 / 0.9725 | 0.9857 / 0.9721 | 0.9590 / 0.9024 |

**Acceptance (a), validation threshold, for lambda 0.25, 0.5, 1, 4, 8: NOT RUN.** The ISIC validation features were saved only for lambda 0 and 2. I extracted them with job 81427 (`~/midl_rev/wo07/code/extract_val_other.py`), but on node002 the features were corrupt (about 4% of rows with norms up to 1e7; a lambda 2 seed 42 self-check against the saved file gave max |diff| 28350, median 7e-4), so I did not use them (kept as `val_features_CORRUPT_node002/`, never read). A diagnosis job (81548, another node, TF32 off / no dataloader workers) is queued behind other jobs of this account (QOS cap 48 CPUs); if it runs I will re-extract and fill (a). The csv shows these cells empty, not zero.

## Melanoma -> nevus and acceptance, MEL images, lambda 0 and 2 (item 4; `mel_to_nv_by_skintype.csv`)
Confident NV = softmax P(NV) > 0.9 on a MEL image. Accepted = accepted by the Mahalanobis monitor at threshold (a). Share = mean over the 5 seeds of the per-seed share; Wilson 95% interval for the mean share with n = number of MEL images (the seed-mean treated as a proportion of n; seeds are not independent samples). Fitzpatrick17k MEL = label `melanoma` in `phase11_third_domain/fitzpatrick17k.csv`; SD-198 MEL = `mapped == MEL` in `r5/p7a/sets/sd198.csv`; skin type from `fitzpatrick_scale`.

| set | skin type | n MEL | lambda | confident NV share [Wilson] | seed s.d. | accepted (a) [Wilson] |
|---|---|---|---|---|---|---|
| fitzpatrick17k | I-II | 18 | 0 | 0.1333 [0.0414, 0.3543] | 0.1279 | 0.9889 [0.8063, 0.9995] |
| fitzpatrick17k | I-II | 18 | 2 | 0.5000 [0.2903, 0.7097] | 0.0556 | 1.0000 [0.8241, 1.0000] |
| fitzpatrick17k | III-IV | 43 | 0 | 0.1721 [0.0876, 0.3104] | 0.0482 | 0.9581 [0.8520, 0.9891] |
| fitzpatrick17k | III-IV | 43 | 2 | 0.6186 [0.4694, 0.7483] | 0.0535 | 0.9814 [0.8866, 0.9972] |
| fitzpatrick17k | V-VI | 18 | 0 | 0.0333 [0.0040, 0.2268] | 0.0497 | 0.9444 [0.7424, 0.9901] |
| fitzpatrick17k | V-VI | 18 | 2 | 0.3000 [0.1398, 0.5306] | 0.0843 | 1.0000 [0.8241, 1.0000] |
| fitzpatrick17k | all | 83 | 0 | 0.1253 [0.0703, 0.2135] | 0.0405 | 0.9614 [0.8957, 0.9864] |
| fitzpatrick17k | all | 83 | 2 | 0.5108 [0.4052, 0.6155] | 0.0405 | 0.9904 [0.9388, 0.9985] |
| fitzpatrick17k | unknown | 4 | 0 | 0.0000 [0.0000, 0.4899] | 0.0000 | 0.9500 [0.4615, 0.9976] |
| fitzpatrick17k | unknown | 4 | 2 | 0.3500 [0.0817, 0.7653] | 0.1369 | 1.0000 [0.5101, 1.0000] |
| sd198 | all | 113 | 0 | 0.1292 [0.0794, 0.2034] | 0.0222 | 0.9628 [0.9101, 0.9851] |
| sd198 | all | 113 | 2 | 0.8142 [0.7325, 0.8751] | 0.0485 | 0.9788 [0.9325, 0.9935] |

All-MEL rows reproduce Table 27: Fitzpatrick17k accepted 0.9614 / 0.9904 and confident NV 0.1253 / 0.5108; SD-198 accepted 0.9628 / 0.9788 and confident NV 0.1292 / 0.8142 (printed: 12.5% -> 51.1%, 12.9% -> 81.4%). **match**
Skin-type cells are small (18, 43, 18 and 4 MEL images; 4 are `unknown`), so the Wilson intervals are wide: at lambda 2 the V-VI share (0.3000 [0.1398, 0.5306]) is lower than III-IV (0.6186 [0.4694, 0.7483]) but the intervals overlap; at lambda 0 all four groups are within 0.0000-0.1721.
Acceptance is 0.9444-1.0000 in every skin-type cell at both lambda; the monitor does not separate MEL images from ID at either lambda (**match** with the text's 0.90-1.00).

## ID ECE and balanced accuracy, release criteria (item 5; `id_release_metrics.csv`, source `results/paperB/r5/t1last/UNSEEN_ece_per_run.csv`)
| lambda | ID balanced accuracy | ID ECE |
|---|---|---|
| 0 | 0.4811 +/- 0.0159 | 0.2067 +/- 0.0026 |
| 0.25 | 0.4813 +/- 0.0103 | 0.2073 +/- 0.0039 |
| 0.5 | 0.4842 +/- 0.0048 | 0.2034 +/- 0.0092 |
| 1 | 0.4815 +/- 0.0175 | 0.2098 +/- 0.0038 |
| 2 | 0.4720 +/- 0.0176 | 0.2064 +/- 0.0050 |
| 4 | 0.4802 +/- 0.0162 | 0.2016 +/- 0.0066 |
| 8 | 0.4805 +/- 0.0177 | 0.2027 +/- 0.0023 |

lambda 0 and 2 balanced accuracy 0.4811 +/- 0.0159 and 0.4720 +/- 0.0176 match Table 1 (0.481, 0.472). **match**

## Files
`~/midl_rev/wo07/{wo07.py, report.py, macro_auroc_sweep.csv, acceptance_val_vs_test_threshold.csv, mel_to_nv_by_skintype.csv, id_release_metrics.csv, step1_table18_reproduction.csv}`; copied to `work_orders/midl_rev/wo07/`.
