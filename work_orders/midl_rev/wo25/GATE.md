# WO-25 GATE (fixed before any step-4 reading; verbatim from work_orders/midl_rev/WO-25*.md)

Written 2026-12-04 (Asia/Saigon), before the step-4 scores in `scores.csv` were
read. Criteria are copied from the WO; they were not tuned to any result here.

- Competence: ID test balanced accuracy >= (ERM on the same pair, same backbone,
  same split) - 0.03. For the main pair this is 0.528 (ERM 0.558). If no ERM
  reference exists for a pair, competence is "not assessable" and the pair fails.
- Invariance: held-out unweighted linear leakage <= 0.60 (the Table 1 probe),
  seed mean.
- Not degraded: ID bal acc >= 0.25.
- Design checks: lesion/patient-disjoint split; held-out target patients never
  in the adversary stream; unseen OOD sets not used for checkpoint choice
  (last.ckpt). Both priors (shifted and balanced) must be present. Clear prior
  shift required (about ISIC 50.8% nevus vs PAD 12.3%). One pair only.
  BCN -> HAM does not count.
- Single-encoder first: a single-encoder run that passes the gates is scored
  before any second dual encoder. WO-17 is on the main pair ISIC->PAD (not a
  second pair); its screen is d1 eval only and is not a result. It is listed
  in the inventory for completeness; stage 2 had not finished at inventory
  time (job 82530, 2026-12-04).
- If no cell passes both gates: result is "no pair" and the WO stops. No
  search for / download of a replacement pair. No retraining.
- If a cell passes: score its saved checkpoints with scripts/r5_common.py
  (eval_isic) rules (Mahalanobis primary; Rule A = pooled bootstrap CI with
  >= 3/5 seed CIs entirely below 0.5; bootstrap 2000 draws, rng 20261005,
  grouped by lesion/patient), shifted and balanced arms, pad / Fitzpatrick17k /
  MED-NODE / SD-198 / SCIN as unseen sets. Short GPU extraction allowed only
  if features were missing; R14 features are saved on disk, so scoring is CPU
  on saved features with no new training and no download.
