# WO-17 REPORT: single-encoder DANN with a narrow bottleneck (status 2026-12-05, Asia/Saigon)

**Verdict (stage 2, locked Rule A on pad_heldout at λ = 2): inverts.**

Pooled patient bootstrap 95% CI upper end = 0.4544 < 0.5, and 5/5 seed CIs are entirely below 0.5. The seed-level t-interval (n−1 df) of the mean is [0.4230, 0.4388], also entirely below 0.5. Cap used: 9.59 GPU-h of the 12 GPU-h stage-2 budget (one config, amendment 1).

Locked before any OOD number of this WO was read: `PRECOMMIT.md` sha256 8b2bfe88eaa1d4b36aa8fb14b3f5db2117970ec12cd6598652b6becd1cfb7a68; amendment 1 (one config only, 0.75 GPU-h/run estimate) in `AMENDMENTS.md`. Screen is d1 eval only and is not the invert result. Stage-2 λ2 seed-42 was re-trained (not reused from the screen).

## 0. Acceptance check (same eval code on saved dual-encoder / ERM runs, before new runs were read)
From `reference_reproduction.json` (match at 3 decimals to Table 1 / Appendix O):
- Dual λ0 / λ2 V1: 0.8419 / 0.5071 (Table 1 0.842 / 0.507) — match.
- Dual λ0 / λ2 ID bal acc: 0.4811 / 0.4720 (0.481 / 0.472) — match.
- Dual pad_heldout Mahalanobis λ0 / λ2: 0.8248 / 0.3805 (0.825 / 0.381) — match.
- Single-encoder ERM last-ckpt ID bal acc: 0.5585 ± 0.0219 (0.558 ± 0.022) — match. Gate G2 uses 0.528 = ERM − 1 SD, rounded down.

## 1. Screen (`screen.csv`, `SCREEN_GATE.md`)
10 configs, λ = 2, seed 42, EfficientNet-B3, last.ckpt, eval_mode d1 (no OOD AUROC looked at for the gate).
Gate: V1 ≤ 0.60 AND ID bal ≥ 0.528 AND ID bal ≥ 0.25. 9/10 pass; s03 (K16 T3_strong p8) excluded (corrupt features on node002, max|z| = 1.84e14, not re-evaluated). s01 uses the node004 re-eval (V1 0.5117, ID 0.5974), not the corrupt original.
Passing configs ranked by V1: s09 0.4998, s07 0.5113, s01 0.5117, s10 0.5221, s02 0.5292, s08 0.5297, s06 0.5422, s05 0.5560, s04 0.5754.
Stage 2 (amendment 1): **one** config — s09 = K16, T3_strong_cursched, recipe current (lowest V1). Job 82530 (`sbatch --array=0-9%4 --exclude=node002`), after cancelling 82376 which had landed on node002 without `--exclude`.

## 2. Stage 2 table (`stage2_table1.csv`; config s09; seeds {42,52,62,72,82}; hygiene: all 10 runs max|z| ≤ 45.65, no NaN)

| lam | seed | ID bal | V1 | Maha pad_heldout | Maha Fitz | Maha MED-NODE | Maha SD-198 | Maha SCIN | GPU-h |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 42 | 0.5512 | 0.7957 | 0.8486 | 0.7224 | 0.5712 | 0.7299 | 0.7947 | 0.943 |
| 0 | 52 | 0.6069 | 0.8312 | 0.7950 | 0.7679 | 0.5773 | 0.7526 | 0.7611 | 0.953 |
| 0 | 62 | 0.5765 | 0.7664 | 0.8231 | 0.7028 | 0.5629 | 0.6870 | 0.7274 | 0.939 |
| 0 | 72 | 0.5688 | 0.8580 | 0.8077 | 0.7167 | 0.5419 | 0.7276 | 0.7546 | 0.953 |
| 0 | 82 | 0.5666 | 0.7823 | 0.8373 | 0.7460 | 0.5841 | 0.7329 | 0.7610 | 0.931 |
| 2 | 42 | 0.5573 | 0.5019 | 0.4313 | 0.4762 | 0.3498 | 0.4467 | 0.5103 | 0.979 |
| 2 | 52 | 0.5688 | 0.5008 | 0.4248 | 0.4930 | 0.3429 | 0.4541 | 0.5307 | 0.987 |
| 2 | 62 | 0.5676 | 0.4996 | 0.4365 | 0.3954 | 0.3553 | 0.3949 | 0.4268 | 0.964 |
| 2 | 72 | 0.5482 | 0.5038 | 0.4242 | 0.4000 | 0.2822 | 0.3826 | 0.5367 | 0.969 |
| 2 | 82 | 0.5637 | 0.5016 | 0.4378 | 0.4212 | 0.3315 | 0.3918 | 0.5304 | 0.969 |

Seed means ± sd and seed-level 95% t-interval (`stage2_seed_ci.csv`):

| lam | measure | mean ± sd | t-interval | inverted (t upper < 0.5) |
|---:|---|---|---|---|
| 0 | V1 | 0.8068 ± 0.0373 | [0.7604, 0.8531] | — |
| 0 | ID bal | 0.5740 ± 0.0205 | [0.5485, 0.5995] | — |
| 0 | Maha pad_heldout | 0.8223 ± 0.0216 | [0.7954, 0.8492] | no |
| 0 | Maha Fitzpatrick17k | 0.7311 ± 0.0257 | [0.6991, 0.7631] | no |
| 0 | Maha MED-NODE | 0.5675 ± 0.0163 | [0.5472, 0.5877] | no |
| 0 | Maha SD-198 | 0.7260 ± 0.0239 | [0.6963, 0.7557] | no |
| 0 | Maha SCIN | 0.7598 ± 0.0239 | [0.7300, 0.7895] | no |
| 2 | V1 | 0.5015 ± 0.0015 | [0.4996, 0.5035] | — |
| 2 | ID bal | 0.5611 ± 0.0085 | [0.5506, 0.5717] | — |
| 2 | Maha pad_heldout | 0.4309 ± 0.0064 | [0.4230, 0.4388] | **yes** |
| 2 | Maha Fitzpatrick17k | 0.4372 ± 0.0447 | [0.3816, 0.4928] | **yes** |
| 2 | Maha MED-NODE | 0.3323 ± 0.0294 | [0.2958, 0.3689] | **yes** |
| 2 | Maha SD-198 | 0.4140 ± 0.0336 | [0.3723, 0.4558] | **yes** |
| 2 | Maha SCIN | 0.5070 ± 0.0459 | [0.4500, 0.5640] | no |

Paired λ2 − λ0 (`stage2_paired_delta.csv`): pad_heldout −0.3914 [−0.4135, −0.3693]; Fitz −0.2940 [−0.3346, −0.2533]; MED-NODE −0.2351 [−0.2620, −0.2083]; SD-198 −0.3120 [−0.3479, −0.2761]; SCIN −0.2528 [−0.2988, −0.2067]; V1 −0.3052 [−0.3502, −0.2603]; ID bal −0.0129 [−0.0342, +0.0084] (CI includes 0).

## 3. Rule A bootstrap (`stage2_bootstrap.json`; 2000 draws, rng 20261005; groups as in r5_common / r6_common)
Primary (locked): pad_heldout, patient groups.

| lam | panel | mean | pooled 95% CI | k CI entirely < 0.5 | rule | inverts? |
|---:|---|---:|---|---:|---|---|
| 2 | **pad_heldout** | **0.4309** | **[0.4067, 0.4544]** | **5/5** | **A** | **yes** |
| 2 | Fitzpatrick17k | 0.4372 | [0.4236, 0.4506] | 4/5 | A | yes |
| 2 | MED-NODE | 0.3323 | [0.3046, 0.3612] | 5/5 | A | yes |
| 2 | SD-198 | 0.4140 | [0.4021, 0.4264] | 5/5 | A | yes |
| 2 | SCIN | 0.5070 | [0.4942, 0.5194] | 1/5 | C | no |
| 0 | pad_heldout | 0.8223 | [0.8073, 0.8367] | 0/5 | above | no |

## 4. Reading
A single-encoder EfficientNet-B3 DANN with a 16-d bottleneck (T3_strong adversary, published schedule, main recipe) reaches held-out leakage V1 ≈ 0.50 (seed mean 0.5015) with competent ID accuracy (0.5611 ≥ 0.528) and **inverts** class-conditional Mahalanobis OOD detection on pad_heldout at λ = 2 under the paper's Rule A, and also under the seed-level t-interval. The three primary unseen panels (Fitzpatrick17k, MED-NODE, SD-198) also invert by Rule A; SCIN does not. Compared with the dual-encoder Table 1 (pad_heldout λ2 mean 0.3805), the single-encoder inversion is real but milder (0.4309). Turning the adversary off (λ0) leaves V1 0.8068 and AUROCs well above chance.

## 5. Files
`PRECOMMIT.md`(+sha256), `AMENDMENTS.md`, `screen.csv`, `SCREEN_GATE.md`, `stage2_plan.json`, `stage2_table1.csv`, `stage2_seed_ci.csv`, `stage2_paired_delta.csv`, `stage2_bootstrap.json`, `reference_reproduction.json`, `REPORT.md`, `code/`.
Sources: `~/midl_rev/wo17/runs/stage2/*/summary.json` and `features/*.npz` (key `z`).
