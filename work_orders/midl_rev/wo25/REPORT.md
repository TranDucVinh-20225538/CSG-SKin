# WO-25 REPORT: second dermoscopy source-target pair (status 2026-12-04, Asia/Saigon)

Locked ending applies only if no saved cell passes both gates. One cell passes
(see below), so step 4 ran on that pair's saved checkpoints/features. No new
training, no download, no GPU job; step-4 numbers are the saved R14 bootstrap
(`results/paperB/r14_pair3/CELLS.json`, branch `paperb/r14-pair3`; 2000 draws,
rng 20261005, grouped bootstrap, Mahalanobis primary, Rule A = pooled 95% CI
entirely below 0.5 with >= 3/5 seed CIs entirely below 0.5).

Gate was fixed in `GATE.md` (verbatim from `work_orders/midl_rev/WO-25*.md`)
before the step-4 numbers were read. Competence threshold = (same-pair lambda 0
ID mean) - 0.03; invariance = held-out V1 <= 0.60 seed mean; degraded ID < 0.25;
design checks as in the WO. Feature hygiene: NaN or max|z| > 1000 = rejected.

## 1. Inventory (`pair_inventory.csv`, 55 runs)

- BCN->HAM (r11/x4): 15 runs (lam 0/2 x shift 0/100%, 5 seeds + structure).
- DERM12345 -> MILK10k clinical (R13): 11 submitted summaries of a stopped 20-run
  grid (prior50 seeds 52/62 never finished: STOPPED 2026-11-11).
  Two runs rejected (NaN in `isic_train` features): `A_ladv0_baseline_s42`,
  `A_ladv2_prior100_s52` (also the degenerate IDs 0.1667).
- ISIC 2019 -> MILK10k dermoscopic (R14): 20 runs (lambda 0/2 x prior 100/50/0 x 5
  seeds), from `CELLS.json` on branch `paperb/r14-pair3`.
- ISIC -> PAD main pair, WO-17 single-encoder screen: 9 ok rows (d1 eval only,
  not a result; stage 2 job 82530 pending at inventory time). The main pair is
  not a second pair; it is listed for the single-encoder-first rule only.

BCN->HAM acceptance check (reproduced from files): `results/paperB/r11/x4/RESULTS.json`
cell `lam2|shift100`: ID bal acc 0.3660 +- 0.0166 (paper 0.366), held-out leakage
V1 0.5991 +- 0.0406 (paper 0.599). Match at 4 decimals. BCN -> HAM is excluded
from counting by the WO text regardless of its numbers.

## 2. Gates (`gates.csv`, seed means)

| pair | arm | lam | n | ID mean | competence (>= ERM-0.03, ERM source) | V1 mean | invariance (<= 0.60) | design | both |
|---|---|---|---:|---|---|---|---:|---|---|
| R14 ISIC2019->MILK10k-dermo | prior100 | 2 | 5 | 0.4736 | pass (0.4736 >= 0.4421; ERM = ladv0_prior100 0.4721, CELLS.json) | 0.6040 | fail | pass* | no |
| R14 | prior50 | 2 | 5 | 0.4941 | pass (0.4941 >= 0.4421) | 0.5781 | pass | pass* | YES |
| R14 | prior0 | 2 | 5 | 0.4821 | pass (0.4821 >= 0.4421) | 0.7380 | fail | - | no |
| R14 | prior100 (lambda 0, ERM ref) | 0 | 5 | 0.4721 | - | 0.9136 | fail | - | no (reference cell) |
| R13 DERM12345->MILK10k-clin | prior100 | 2 | 4 (1 NaN seed rejected) | 0.6363 | pass (0.6363 >= 0.5191; ERM = lambda0 non-degraded 4-seed mean 0.5491, runs/*/summary.json) | 0.7826 | fail | fail (modality changed; prior0 not run; STOPPED) | no |
| R13 | prior50 | 2 | 1 | 0.6188 | pass (>= 0.5191) | 0.9002 | fail | fail (1/5 seeds; prior0 missing) | no |
| BCN->HAM | shift100 | 2 | 5 | 0.3660 | pass (0.3660 >= 0.3317; ERM = lam0 shift100 0.3617) | 0.5991 | pass | excluded by WO text | excluded |
| WO-17 single-encoder (main pair) | isic-mix | 2 (screen) | 1 (s09) | 0.5575 | pass on screen (0.5575 >= 0.528) | 0.4998 | pass on screen | not assessable: no prior arms; screen is not a result; stage 2 pending | not a second pair |

* R14 design "pass*": prior shift clear (pi_source NV 0.5083 vs pi_milk_adv
NV 0.0771; NV 0.508->0.081, TV 0.557, `PRIORS.json` on branch); both priors
(prior100/50/0) present; source lesion-disjoint, target split by lesion_id
(70/30, seed 42), last.ckpt (unseen not used for checkpoint choice). Partial
note: MILK10k has no patient_id, so the target split is lesion-disjoint, not
patient-disjoint (disclosed in `decisions/paperB_r14_pair3.md`).

Exactly one cell passes both gates: R14 prior50 lambda 2. R14's own locked
REPORT said "Case C, settles nothing" (its reading order required prior100
first); that lock was R14's, and WO-25's per-cell gate is the operative one
here. Step 4 therefore ran for R14 (no new training needed: features saved,
bootstrap already computed with the PREREGISTER settings).

## 3. Step 4: R14 scoring (`scores.csv`), Mahalanobis, Rule A, 2000-draw grouped bootstrap

Unseen sets: pad_ufes20 (PAD-UFES-20), Fitzpatrick17k, MED-NODE, SD-198, SCIN.
Point estimates match `CELLS.json` to 4 decimals (saved numbers read, not recomputed).

Passing arm prior50, lambda 2 (the gated cell):

| set | AUROC mean [pooled 95% CI] | k seeds CI < 0.5 | rule | verdict |
|---|---:|---:|---|---|
| Fitzpatrick17k | 0.3789 [0.3619, 0.3974] | 5/5 | A | inverts |
| SD-198 | 0.4615 [0.4437, 0.4823] | 3/5 | A | inverts |
| MED-NODE | 0.4621 [0.4289, 0.4972] | 2/5 | B | does not invert (pooled below chance, < 3 seeds) |
| pad_ufes20 | 0.6723 [0.6521, 0.6939] | 0/5 | above | does not invert |
| SCIN | 0.5871 [0.5687, 0.6077] | 0/5 | above | does not invert |

Shifted arm prior100, lambda 2 (reference): Fitz 0.3417 [0.3234, 0.3615] Rule A
inverts; SD-198 0.4341 [0.4144, 0.4573] Rule A inverts; MED-NODE 0.4701
[0.4370, 0.5079] Rule C does not invert; PAD 0.6680, SCIN 0.5656 above.

Balanced arm prior0, lambda 2 (reference): no set inverts (Fitz 0.7259,
MED-NODE 0.6027, SD-198 0.7064, PAD 0.6875, SCIN 0.7602, all Rule above).

Verdict for the second pair (R14, gated arm prior50): **inverts on
Fitzpatrick17k and SD-198; does not invert on MED-NODE (Rule B), PAD-UFES-20
or SCIN.** This is a second source-target pair on the cluster that passes the
locked gates, so the paper may state more than "no pair": inversion replicates
on two of the three primary unseen panels, weakly/absently on MED-NODE.

## 4. Files

`GATE.md`, `pair_inventory.csv` (55 runs), `gates.csv` (7 cells),
`scores.csv` (15 rows), `REPORT.md`, `code/wo25_inventory.py`,
`code/wo25_gates.py`. Sources: `results/paperB/r11/x4/{RESULTS.json,REPORT.md}`,
`results/paperB/r13_pair2/runs/*/summary.json`, `results/paperB/r14_pair3/CELLS.json`
+ `PRIORS.json` (branch `paperb/r14-pair3`), `~/midl_rev/wo17/screen.csv`.
