# WO-21 REPORT: prior-slice and matched-leakage (status 2026-12-03 15:30 ICT)

Status: saved-cell part DONE (slice 1 final, slice 2 = "band not reached from saved cells"). Fill train for slice 2 is written (PRECOMMIT_AMEND1.md) and queued behind WO-17 by a watcher; no fill job exists yet. This report is updated when the fill finishes or if it cannot run.

Locked before any number: `PRECOMMIT.md` sha256 c4a2918b21cc7dcb7af83c9ac08d854b8d4cf1d90d95980b07316a694d070938; `PRECOMMIT_AMEND1.md` sha256 in STATUS (latest line: c850c43e69b749e2212db7f5f8863adcb0e3879ecc306daa5e9a20c2a7167614). No new run's OOD AUROC has been read (no new run exists).

## 1. Inventory (`inventory.csv`, 105 cells, from saved last-checkpoint features; code `code/wo21_runs.py`)
- Families: r12 fixed-image reweight (`results/paperB/r12_reweight/features/A_*`), R1 resampling shift 0/50/100% (`results/paperB/r6/r1/cur/features`), Table 1 sweep (`results/paperB/r5/t1last/features_last/runB_orth1_ladv*`).
- Hygiene on isic_train, isic_test, pad_heldout, fitzpatrick17k, mednode, sd198, scin (`z_lesion_norm`): 0 cells rejected (NaN or max|z|>1000).
- Degraded (ID bal acc < 0.25), removed from both arms of its pair: `r1_cur_shift0_ladv2_s52` (ID bal acc 0.1388) only. Listed in `excluded_runs.csv`.
- r12 prior100 cells are bit-identical to R1 shift100 cells (isic_test z_lesion_norm, seed 42, max abs diff 0.0); the two share the same 5 trainings, so they are not independent evidence.

## 2. Measures (as locked)
- Alignment measure = (c) within-class held-out leakage: probe on ISIC test + pad_heldout only, GroupShuffleSplit 70/30 by lesion/patient, probe seeds 42/52/62, classes with ≥20 per side, class-size-weighted mean balanced accuracy (`scripts/r6_class_aware_heldout_probes.py::analyse_run`). No all-PAD probe. λ is not used as alignment strength. The unweighted probe (a) and class-balanced probe (b) are in the CSV as context only.
- AUROC: Mahalanobis (class means, shared covariance + 1e-3 I, fit on ISIC train, min over classes), 16-d `z_lesion_norm`. Pooled = ID test vs the whole OOD set; class-macro = unweighted mean over the 8 ID classes (class c of ID test vs the whole OOD set).
- Inverted = upper end of the seed-level t-interval (n−1 df) < 0.5. Not an image bootstrap.

## 3. Slice 1: prior fixed at the ISIC mix (r12 prior100), only λ changes (`slice1.csv`; grid G = {42,52,62,72,82}, n = 5, all non-degraded)
| cell | ID bal acc | (c) within-class mean ± sd | (a) unweighted (context) |
|---|---|---|---|
| prior100 λ0 | 0.4903 | 0.7467 ± 0.0335 | 0.8021 |
| prior100 λ0.5 | 0.4832 | 0.6175 ± 0.0104 | 0.5102 |
| prior100 λ2 | 0.4863 | 0.6185 ± 0.0034 | 0.5099 |

Mahalanobis AUROC, mean [seed t-interval 95%]; inv = interval upper < 0.5.
| panel | λ0 pooled | λ0.5 pooled | λ2 pooled | λ0 macro | λ0.5 macro | λ2 macro |
|---|---|---|---|---|---|---|
| Fitzpatrick17k | 0.7284 [0.6664,0.7904] no | 0.3852 [0.3560,0.4143] **inv** | 0.3397 [0.2584,0.4209] **inv** | 0.5017 [0.4243,0.5791] no | 0.2164 [0.1977,0.2352] **inv** | 0.1882 [0.1387,0.2377] **inv** |
| MED-NODE | 0.5889 [0.5580,0.6199] no | 0.3104 [0.2422,0.3785] **inv** | 0.2980 [0.2588,0.3372] **inv** | 0.3549 [0.3174,0.3923] **inv** | 0.1531 [0.1066,0.1996] **inv** | 0.1483 [0.1287,0.1678] **inv** |
| SD-198 | 0.7220 [0.6539,0.7902] no | 0.3652 [0.3292,0.4013] **inv** | 0.3253 [0.2397,0.4110] **inv** | 0.4961 [0.4105,0.5817] no | 0.2005 [0.1746,0.2263] **inv** | 0.1779 [0.1220,0.2339] **inv** |
| pad_heldout (aligned, separate) | 0.8059 [0.7628,0.8491] no | 0.3606 [0.3245,0.3967] **inv** | 0.3679 [0.3470,0.3888] **inv** | 0.6025 [0.5369,0.6681] no | 0.2126 [0.1861,0.2391] **inv** | 0.2219 [0.2107,0.2332] **inv** |
| SCIN (secondary) | 0.7139 [0.6568,0.7709] no | 0.5343 [0.5161,0.5525] no | 0.5195 [0.4283,0.6107] no | 0.4823 [0.4122,0.5525] no | 0.3309 [0.3123,0.3495] **inv** | 0.3245 [0.2616,0.3875] **inv** |

Reading: with the prior held at the ISIC mix, turning the adversary on (λ0 to λ0.5 or 2) moves (c) from 0.7467 to 0.6175 / 0.6185 and moves the three primary panels from not inverted to inverted for both pooled and class-macro AUROC. The two λ>0 cells have the same (c) within 0.0010, and their AUROCs differ within the intervals. MED-NODE class-macro is already inverted at λ0 (0.3549 [0.3174,0.3923]); SCIN pooled is not inverted at any λ.

Supplement, labelled, not paired with slice 2 (Table 1 sweep, ISIC-mix prior, different seed sets: λ0.25/0.5/1/4/8 use seeds 42–46, λ0/2 use G; `slice1.csv` rows "Table1 sweep"): (c) = 0.7817 (λ0), 0.6055 (0.25), 0.6091 (0.5), 0.6205 (1), 0.6211 (2), 0.6202 (4), 0.6216 (8). Fitzpatrick17k pooled 0.7116 (λ0) and 0.3540 to 0.4049 for λ 0.25–8, all λ>0 inverted on the three primary panels, pooled and macro. So at the ISIC-mix prior, (c) is on a plateau of 0.6055 to 0.6216 for λ ≥ 0.25: λ changes the inversion only between 0 and 0.25, not within the plateau.

## 4. Slice 2: matched leakage (band ±0.02 on grid-mean (c)), prior100 vs prior0 (`slice2.csv`, `leakage_ladder.csv`)
Verdict from saved cells: **band not reached from saved cells.** No candidate pair is within ±0.02; so no AUROC contrast is reported (locked rule).
| family | prior0 / shift0 arm | prior100 / shift100 arm | seeds | (c) arm0 | (c) arm1 | diff | in band |
|---|---|---|---|---|---|---|---|
| r12 | prior0 λ0.5 | prior100 λ0.5 | 5 (G) | 0.5652 | 0.6175 | −0.0523 | no |
| r12 | prior0 λ0.5 | prior100 λ2 | 5 (G) | 0.5652 | 0.6185 | −0.0533 | no |
| r12 | prior0 λ2 | prior100 λ0.5 | 5 (G) | 0.5569 | 0.6175 | −0.0606 | no |
| r12 | prior0 λ2 | prior100 λ2 | 5 (G) | 0.5569 | 0.6185 | −0.0616 | no |
| R1 | shift0 λ2 | shift100 λ0.5 | 4 (42,62,72,82; s52 degraded) | 0.5548 | 0.6196 | −0.0648 | no |
| R1 | shift0 λ2 | shift100 λ2 | 4 | 0.5548 | 0.6193 | −0.0645 | no |
Other saved cells for context (not in the locked arms): r12 prior50 λ0.5 0.5851, λ2 0.5819; R1 shift50 λ0.5 0.5805, λ2 0.5889; R1 shift0 λ0.5 0.5533.
Interpretation: moving the prior from 100% to 0% lowers (c) by 0.05 to 0.065 at the same λ, so at matched λ the arms are not matched in leakage, and a prior-versus-AUROC comparison at matched λ would mix a prior effect with a leakage effect. The question "does the prior matter at equal leakage" is not answered by the saved cells.

## 5. Fill train (pending; not a result)
- `PRECOMMIT_AMEND1.md`: r12 prior0, seed 42 at λ 0.05/0.1/0.2 (3 runs) → pick 2 λ whose (c) is closest to 0.6180 using (c) only → those 2 λ × seeds 52,62,72,82 (8 runs); ≤ 11 runs, estimate 24 GPU-h, cap 32.
- Not submitted: WO-17 jobs (81676 tasks, gate 81677) and wo07-chk 81591 are queued or running and the user rule forbids taking their slots. `code/fill_watch.sh` (pid in this session) submits F1 + selector once none of them remain. Dry run of `wo21_fill_train.py` (config only, no training) gave the prior0 weights [0.152, 0.194, 2.74, 9.766, 0.977, 0.0, 0.0, 3.22] and tag `A_ladv0p05_prior0_s42`.
- If the fill runs and some λ lands in band: pooled/macro AUROC contrasts prior0 − prior100 with seed-level paired intervals are added here. If not: "band not reached" stays.

## 6. Files
`inventory.csv`, `per_run_cache.jsonl`, `run_inventory.log`, `slice1.csv`, `slice2.csv`, `leakage_ladder.csv`, `excluded_runs.csv`, `PRECOMMIT.md/.sha256`, `PRECOMMIT_AMEND1.md/.sha256`, `code/` (wo21_runs.py, wo21_slices.py, wo21_fill_train.py, fill_select.py, fill_f1.sbatch, fill_f2.sbatch, fill_selector.sbatch, fill_watch.sh).
