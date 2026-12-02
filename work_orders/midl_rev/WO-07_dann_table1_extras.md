# WO-07: Table 1 extras for DANN: FPR@95 acceptance, class-macro AUROC, melanoma errors by skin type

**Paper:** DANN (#13). **Reviewer point:** R2 (Q4, Q5, fix 2), R1 (Q4, weakness 3, fix 4), R3 (Q6, threshold mix). **Class:** per-image scores saved in the run `.npz` files; light CPU. **Est:** 3-4 h. **Priority:** P2 (P1 for the macro-AUROC and acceptance columns).

## Goal
Add three things beside the pooled Mahalanobis AUROC of Table 1 for every lambda: class-macro AUROC, the share of OOD images accepted at the 95% ID acceptance threshold, and melanoma-to-nevus errors split by Fitzpatrick type.

## Not in the PDF yet
Table 18 gives class-macro AUROC only for the reweighted-adversary runs (lambda 0, 0.5, 2 by prior) and Table 19 for SD-198/SCIN, not for the lambda sweep of Table 1 (0.25, 1, 4, 8). Appendix M prints acceptance 0.911 / 0.961 on pad_heldout with the threshold at the 95th percentile of ISIC TEST scores (an evaluation read-out), and Table 27 prints acceptance for malignant images with the threshold from ISIC VALIDATION scores; there is no acceptance table with the validation threshold on all OOD sets, and none for the sweep. No melanoma-to-nevus table by skin type.

## Inputs (look for)
Per-run raw scores/logits `.npz` under `results/paperB/` (the 24 Nov check read `.npz` with max |diff| 5.8e-6 to the stored AUROCs): runs of Table 1 (lesion-disjoint split, last checkpoint; see `results/paperB/r5/t1last`, `r6/r1/cur/runs`), image ids, OOD set membership, Fitzpatrick17k type labels (`r5/p7a` skin-type files), class labels and label maps of Appendix M. Class-macro definition: Table 18 caption (unweighted mean over the eight ID classes of OOD images against the ID test images of each class). Validation scores are saved per run for the threshold.

## Steps
1. Reproduce one known value per table first (Table 18: lambda 2, prior 100%: pad_heldout 0.222, Fitzpatrick17k 0.188, MED-NODE 0.148; Table 1 pad_heldout 0.381 at lambda 2). Stop and report if not.
2. Class-macro Mahalanobis AUROC for every lambda in {0, 0.25, 0.5, 1, 2, 4, 8} and every OOD set (pad_heldout, Fitzpatrick17k, MED-NODE, SD-198, SCIN), mean +/- s.d. over seeds.
3. Acceptance at 95% ID acceptance, two thresholds in two columns: (a) validation threshold (95% of ISIC validation images accepted, the monitor of Section 3.4 and Table 27), (b) 95th percentile of ISIC test scores (Appendix M read-out). Per OOD set and lambda, mean +/- s.d. over seeds; also FPR@95TPR as usually defined (OOD positive). Say in one line which of the two the abstract uses.
4. Melanoma -> nevus at confidence > 0.9 and acceptance for MEL in Fitzpatrick17k (n = 83) and SD-198 (n = 113), lambda 0 and 2, split by Fitzpatrick type group (1-2, 3-4, 5-6, unknown) for Fitzpatrick17k with n per cell and Wilson intervals. n per cell will be small; report it as it is.
5. For the same runs: ID ECE and ID balanced accuracy at lambda 0 and 2 (the "release criteria" R1 asks about), from the saved ID metrics.

## Outputs
`macro_auroc_sweep.csv`, `acceptance_val_vs_test_threshold.csv`, `mel_to_nv_by_skintype.csv`, `id_release_metrics.csv`, `REPORT.md` (one table: lambda 0 and 2 for each OOD set: pooled AUROC, macro AUROC, acceptance (a), acceptance (b)).

## Acceptance check
Step 1 values reproduce. Acceptance (b) on pad_heldout reproduces 0.911 +/- 0.060 and 0.961 +/- 0.007.

## Rules (same in every work order)

- Go straight to work. Reuse the existing environment and the data, features, scores and checkpoints already on the cluster. No new conda env, no `pip install` (only if an import actually fails, then install into a copy of the existing env and log it). No re-downloads, no copies of datasets.
  - Paper B (DANN): use `/data2/cmdir/home/toandq/CSG-Skin-paperB/.venv/bin/python`; slurm headers in its `slurm/*.sbatch` show the GPU settings.
  - Leakage paper: use whatever env the earlier r6/r9 slurm scripts of `group-overlap-ood-paper` activate (read `slurm/` there).
- Paths below come from the 24 Nov number check and may have moved. If one is missing, find it (`find`, `ls`), say what you used, and carry on. Repos on the cluster: `CSG-Skin-paperB` (branch `paperb/final-numbers`), `group-overlap-ood-paper` (branch `rigor-pack`), `DST-Skin-r11` (results `r5/p1`, `r7/d`, `r11/*`), all under `/data2/cmdir/home/toandq/` (the leakage repo under `scratch/`).
- Read-only on both repos and on every existing result file. Do not edit any `.tex`, script, manifest or result. New files go only to `~/midl_rev/woNN/` (your code, CSV/JSON, `REPORT.md`). Copy a script there before changing it.
- Saved first. Read the already-saved JSON/CSV/NPZ before computing anything. Recompute only a number that is not saved. A raw file that is missing: say which one, use the closest summary, and mark the row `SUMMARY-ONLY`. A cell that was not run is "not run" with the reason, never an estimate.
- Do not change a number to fit the paper. Report every item, including the ones that match and the ones that do not support the paper.
- Reading and small scripts: login or interactive node. Anything longer than about 10 minutes: CPU-only `sbatch` (print the script in the chat first; no need to wait). GPU jobs: submit them directly; print the full sbatch, the GPU-hour estimate, and the job id in STATUS.md and in the chat. Never more than 2 GPUs or 48 CPUs including jobs already running.
- No `git commit`, no push, no branch changes. No login commands, no secrets in any file.
- Code and comments in plain, short, human style. Dates and times in Asia/Saigon.
- Output of each work order: small CSV/JSON files plus `~/midl_rev/woNN/REPORT.md` with the exact numbers (4 decimals), the file paths each number came from, and one line saying match / mismatch / not run for every item. Append one line per finished work order to `~/midl_rev/STATUS.md` (time, WO, result in one line). Paste the REPORT.md text back in chat.
