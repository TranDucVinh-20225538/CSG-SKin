# WO-18: frozen-latent head refit (finished 2026-12-03, Asia/Saigon)

**Answer.** Refitting only the eight-class head on the frozen 16-d lesion latent does **not** make the dual-encoder competent. ID balanced accuracy goes from
0.4811 +/- 0.0159 to 0.4962 +/- 0.0132 (lambda 0) and from 0.4720 +/- 0.0176 to 0.4963 +/- 0.0235 (lambda 2); the gate is 0.528 and ERM is 0.5585 +/- 0.0219.
No run of the ten reaches 0.528 (best 0.5127). The latent holds too little generalisable class information: the refit head fits ISIC train at 0.9989 / 0.9987 balanced
accuracy but only 0.46-0.48 on validation. MSP/Energy stay inverted at lambda 2 for pad_heldout (0.4343 / 0.4609), and the lambda 2 minus lambda 0 differences keep their sign.

**No GPU was used.** WO-18 step 1 asks to extract latents. They are already saved for exactly these ten checkpoints
(`results/paperB/r5/t1last/features_last/runB_orth1_ladv{0,2}_s{42,52,62,72,82}/{isic_train,isic_val,isic_test,pad_heldout,fitzpatrick17k,mednode,sd198}.npz`,
keys `z_lesion_norm` (= the classifier input, checked), `logits`, `labels`; about 19 MB per run, 190 MB for ten). By the "saved first" rule I read them and did not
submit a GPU job. Code: `~/midl_rev/wo18/wo18.py` (runtime 8 s on the login node).

## Acceptance check (original heads reproduce)
| item | this WO | saved | source | status |
|---|---|---|---|---|
| ID bal acc lambda 0, mean +/- sd over 5 seeds | 0.4811 +/- 0.0159 | 0.481 +/- 0.016 (`summary.csv` id_bal_acc last = 0.4811) | `results/paperB/r5/t1last/summary.csv` | match (max per-run diff 0.0000) |
| ID bal acc lambda 2 | 0.4720 +/- 0.0176 | 0.472 +/- 0.018 | same | match (max per-run diff 0.0000) |
| logits = Linear(z_lesion_norm) | max residual of a least-squares fit 2e-06 | | saved npz | match: the refit head sees the same input as the original |
| MSP / Energy AUROC pad_heldout, original head, per run | max diff to saved 1e-06 | | `summary.csv` pad_heldout_MSP, _Energy_T1 | match |
| Mahalanobis pad_heldout recomputed from the latent, per run | max diff to saved 3e-06 (lambda 0 mean 0.8248, lambda 2 mean 0.3805) | | `summary.csv` | match: unchanged by the head refit (the latent is not touched) |

## Head refit: ID metrics (mean +/- sd over 5 seeds; `head_refit_summary.csv`, per run `head_refit.csv`)
Head = class-weighted multinomial logistic regression (sklearn, lbfgs, balanced weights) on ISIC train, C in {0.001, 0.01, 0.1, 1, 10, 100, 1000} chosen by ISIC val balanced accuracy.
| lambda | head | train bal acc | val bal acc | test bal acc | test ECE (15 bins) |
|---|---|---|---|---|---|
| 0 | original | 0.9969 +/- 0.0006 | 0.4487 +/- 0.0285 | 0.4811 +/- 0.0159 | 0.2067 +/- 0.0026 |
| 0 | refit | 0.9989 +/- 0.0001 | 0.4593 +/- 0.0201 | 0.4962 +/- 0.0132 | 0.2520 +/- 0.0140 |
| 2 | original | 0.9955 +/- 0.0018 | 0.4489 +/- 0.0147 | 0.4720 +/- 0.0176 | 0.2064 +/- 0.0050 |
| 2 | refit | 0.9987 +/- 0.0005 | 0.4786 +/- 0.0158 | 0.4963 +/- 0.0235 | 0.2659 +/- 0.0168 |
| ERM single encoder (EffB3, last) | | | | 0.5585 +/- 0.0219 | `results/paperB/r5/p8/erm_ref/REFERENCE.json` |

Chosen C per run: lambda 0: 1, 1, 0.1, 1, 100 (seeds 42..82); lambda 2: 0.1, 10, 1000, 10, 10. Per-run test bal acc after refit: lambda 0 0.5127, 0.4953, 0.5042, 0.4907, 0.4781; lambda 2 0.5093, 0.4561, 0.4944, 0.5111, 0.5108.
Reaches 0.528: lambda 0 no (0/5), lambda 2 no (0/5), means 0.4962 and 0.4963. The looser Appendix O floor 0.508 is reached by 4 of 10 runs (0.5127, 0.5093, 0.5111, 0.5108), mean of neither lambda. ECE gets worse (0.2520, 0.2659 vs 0.2067, 0.2064).
Verdict: not reachable without touching the encoder; the latent itself is the limit (train 0.999, val 0.45-0.48). Status: **no, the head is not the cause of the competence gap**.

## MSP and Energy AUROC with the new head (OOD positive; `head_refit_summary.csv`)
| OOD set | score | lam 0 original | lam 0 refit | lam 2 original | lam 2 refit |
|---|---|---|---|---|---|
| pad_heldout | MSP | 0.9283 +/- 0.0076 | 0.9053 +/- 0.0084 | 0.4108 +/- 0.0611 | 0.4343 +/- 0.0526 |
| pad_heldout | Energy | 0.9589 +/- 0.0080 | 0.9633 +/- 0.0040 | 0.4250 +/- 0.0821 | 0.4609 +/- 0.0716 |
| Fitzpatrick17k | MSP | 0.7950 +/- 0.0338 | 0.7883 +/- 0.0248 | 0.4512 +/- 0.0550 | 0.4873 +/- 0.0431 |
| Fitzpatrick17k | Energy | 0.8748 +/- 0.0407 | 0.8871 +/- 0.0257 | 0.5096 +/- 0.0813 | 0.5364 +/- 0.0533 |
| MED-NODE | MSP | 0.6741 +/- 0.0158 | 0.6851 +/- 0.0254 | 0.4174 +/- 0.0350 | 0.4565 +/- 0.0326 |
| MED-NODE | Energy | 0.7325 +/- 0.0150 | 0.7473 +/- 0.0284 | 0.4727 +/- 0.0427 | 0.5134 +/- 0.0356 |
| SD-198 | MSP | 0.8056 +/- 0.0264 | 0.7979 +/- 0.0140 | 0.4391 +/- 0.0490 | 0.4734 +/- 0.0457 |
| SD-198 | Energy | 0.8849 +/- 0.0348 | 0.8958 +/- 0.0223 | 0.5034 +/- 0.0716 | 0.5272 +/- 0.0459 |
Mahalanobis (unchanged, checked above): pad_heldout 0.8248 (lambda 0), 0.3805 (lambda 2).

## Do the lambda 2 minus lambda 0 differences keep their sign? (paired by seed, t interval n-1 df; `head_refit_lambda_diff.csv`)
| metric | original head | refit head | status |
|---|---|---|---|
| ID test bal acc | -0.0091 [-0.0348, 0.0166] | +0.0001 [-0.0346, 0.0349] | sign flips, both intervals contain 0 (no ID difference either way) |
| pad_heldout MSP | -0.5176 [-0.5930, -0.4421] | -0.4711 [-0.5464, -0.3958] | keeps sign, 5/5 seeds negative |
| pad_heldout Energy | -0.5340 [-0.6396, -0.4283] | -0.5024 [-0.5906, -0.4142] | keeps sign |
| Fitzpatrick17k MSP | -0.3439 [-0.3759, -0.3119] | -0.3010 [-0.3507, -0.2513] | keeps sign |
| Fitzpatrick17k Energy | -0.3653 [-0.4368, -0.2937] | -0.3507 [-0.3937, -0.3077] | keeps sign |
| MED-NODE MSP | -0.2567 [-0.2853, -0.2281] | -0.2286 [-0.2713, -0.1858] | keeps sign |
| MED-NODE Energy | -0.2598 [-0.2991, -0.2206] | -0.2339 [-0.2693, -0.1984] | keeps sign |
| SD-198 MSP | -0.3665 [-0.4086, -0.3244] | -0.3245 [-0.3783, -0.2706] | keeps sign |
| SD-198 Energy | -0.3815 [-0.4495, -0.3136] | -0.3686 [-0.4035, -0.3336] | keeps sign |
All eight OOD differences are negative for 5/5 seeds with both heads. The refit head raises the lambda 2 means by 0.0235 to 0.0407 on every cell
(pad MSP +0.0235, Energy +0.0359; Fitzpatrick17k +0.0361 / +0.0268; MED-NODE +0.0391 / +0.0407; SD-198 +0.0343 / +0.0238), so Energy on MED-NODE moves from 0.4727 to 0.5134 (below to above 0.5);
Energy on Fitzpatrick17k (0.5096 -> 0.5364) and SD-198 (0.5034 -> 0.5272) were already above 0.5. pad_heldout MSP and Energy stay below 0.5 (0.4343, 0.4609), and
MSP stays below 0.5 on all four sets. This work order did not compute pooled bootstrap intervals, so no "inverted" verdict (Rule A) is given for these cells.

## Files
`~/midl_rev/wo18/{wo18.py, head_refit.csv, head_refit_summary.csv, head_refit_lambda_diff.csv, REPORT.md}`; copied to `work_orders/midl_rev/wo18/`.
