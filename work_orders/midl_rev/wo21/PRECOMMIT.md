# WO-21 pre-commitment (written 2026-12-03 15:20 ICT, before any within-class leakage was computed for the r12 cells and before any AUROC of a new run exists)

Context seen before writing: the class-aware held-out probe report `results/paperB/r6/class_aware_heldout/REPORT.md` (R1 shift cells, R2 cells) and the r12 `REPORT.md`
pooled AUROC table. The numbers below (band, grid, rules) do not depend on them.

## Measures
- **Within-class held-out leakage (c)**: `scripts/r6_class_aware_heldout_probes.py::analyse_run` (rep `z_lesion_norm`, ISIC test U pad_heldout, GroupShuffleSplit 70/30 by lesion / patient,
  per-class probe, classes with >= 20 images per side, class-size-weighted mean, probe seeds 42/52/62). Held-out images only. The all-PAD probe is never used. The unweighted probe (a) and the
  class-balanced probe (b) are printed as context columns, never as the alignment measure and never used to pick or condition cells.
- **AUROC**: class-conditional Mahalanobis on `z_lesion_norm` (fit on ISIC train), pooled (ID test vs OOD set) and class-macro (unweighted mean over the 8 ID classes of AUROC(ID test of class c vs whole OOD set)).
  Panels: Fitzpatrick17k, MED-NODE, SD-198 (primary unseen), pad_heldout (aligned panel, reported separately), SCIN (secondary).
- **ID balanced accuracy** (ISIC test, last checkpoint). Degraded runs (ID bal acc < 0.25) are removed from both arms of a pair together (paired removal) and reported.
- **No coverage / acceptance number is reported in this WO.** (If one is added later its 95% threshold comes from ISIC validation scores only.)
- Last checkpoint only.

## "Inverted"
A cell (arm, lambda) is inverted on a panel iff the upper end of the 95% t-interval over seeds (n-1 df) of the per-seed AUROC is < 0.5. The image bootstrap is not used for this verdict.
Pooled and class-macro are reported side by side, verdict given for each.

## Seed grid (one grid for both arms)
G = {42, 52, 62, 72, 82} (the r12_reweight grid; all r12 Block A cells exist on it, none degraded). A pair is only evaluated on seeds that exist and are non-degraded in both arms;
if fewer than 4 seeds are left the pair is "not evaluable". Grids are never mixed within a pair. Table 1 sweep cells with other grids ({42..46}) appear only in the inventory and in a labelled supplementary table, never in a paired contrast.

## Slice 1: prior fixed at the ISIC mix, only lambda changes
Arm = prior100 of the r12 fixed-image protocol (`A_ladv0_baseline`, `A_ladv0p5_prior100`, `A_ladv2_prior100`; with fixed images `prior100` = unweighted DANN on the natural ISIC stream).
Lambda in {0, 0.5, 2} on grid G. Per lambda: (c), (a), (b), ID bal acc, pooled and macro AUROC on every panel, seed mean, sd, t-interval, verdict. Lambda is not read as alignment strength; (c) is the only alignment measure.
Supplement (labelled, own grids, not paired): Table 1 sweep lambda {0, 0.25, 0.5, 1, 2, 4, 8} from `r5/t1last` with the same measures.

## Slice 2: within-class leakage inside +/- 0.02, prior 100% vs prior 0%
Band = absolute difference of the grid-mean (c) between the two arms <= 0.02. Fixed now, never widened.
Candidate pairs (protocol families are never mixed):
 - family r12 (fixed images + loss reweight): arm prior0 = `A_ladv{0p5,2}_prior0`, arm prior100 = `A_ladv{0p5,2}_prior100`; all 2 x 2 lambda combinations (lambda > 0 only; lambda 0 ignores the prior);
 - family R1 (resampling of the adversary stream): arm shift0 = `r6/r1/cur` shift0 lambda 2 (seed 52 degraded, so the grid is G minus 52 = {42, 62, 72, 82}), arm shift100 = shift100 lambda {0.5, 2}.
A pair is "in band" if its (c) difference is within 0.02. Every in-band pair is reported (no selection among them; the number of in-band pairs is the multiplicity). For an in-band pair:
paired seed difference prior0 - prior100 of pooled and macro AUROC per panel, mean, sd, t-interval, number of seeds with a positive difference.
If no candidate pair is in band the slice-2 result is "band not reached from saved cells". Then (and only then) a fill is considered; a fill is a new GPU train and needs
`PRECOMMIT_AMEND1.md` (lambda ladder chosen from (c) of saved cells only, never from an AUROC) with its own sha256 in STATUS.md before any new job id. Cap 32 GPU-h in total, `--exclude=node002`,
never more than 2 GPUs including WO-17, and no job is submitted while it would take a GPU or CPU slot from a queued or running WO-17 job.
If after a fill the pair is still outside the band the result stays "band not reached"; no wider search.

## Feature file hygiene
Every feature file read is rejected if it has NaN or max|z| > 1000; the rejection is listed in `inventory.csv`.

## Acceptance
sha256 of this file in STATUS.md before any new job id and before any new-run AUROC is read; no all-PAD probe; no mixed grids inside a pair; "inverted" = seed interval; band not widened.
