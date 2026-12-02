# WO-08: label-shift contrasts paired by seed, six-cell regression, run-to-run noise

**Paper:** DANN (#13). **Reviewer point:** R3 (weakness 4 and 5, Q3, fix 3, 4), R2 (Table 12 / label-shift cause). **Class:** read saved per-seed AUROCs. **Est:** 2 h. **Priority:** P2.

## Goal
Show the arithmetic behind "removing label shift raises AUROC by 0.361, 0.243 and 0.372" against the table means (0.691-0.340 = 0.351, 0.541-0.298 = 0.243, 0.694-0.325 = 0.369), put the regression on its six identifying cells instead of n = 79, and size the run-to-run gap (0.368 vs 0.381 on pad_heldout at lambda 2).

## Preliminary read (from a local copy of `results/paperB/r6/r1/cur/summary.csv`; confirm on the cluster)
Shift 0% at lambda 2 has one degraded run (seed 52, ID balanced accuracy 0.139). Paired by seed over the four seeds 42, 62, 72, 82 the shift-0% minus shift-100% differences are 0.361 (Fitzpatrick17k), 0.243 (MED-NODE), 0.372 (SD-198), 0.093 (pad_heldout). The table means differ because shift 100% averages all five seeds (0.340, 0.298, 0.325) while shift 0% averages four. If the cluster files agree, the text is right and only the labelling of the contrast is missing.

## Inputs (look for)
`results/paperB/r6/r1/cur/summary.csv`, `cells.json`, `runs/<tag>/summary.json` (cells "shift 0%", "shift 50%", "shift 100%", lambda 0.5 and 2; seeds 42, 52, 62, 72, 82), the Table 1 sweep runs (same recipe and seeds, trained separately), `results/paperB/r6/r5/*` or wherever the Table 12 regression was made (`wild cluster bootstrap`, `Webb`), `results/paperB/r6/r2_prior`, six-class control (`Table 13`), `r12_reweight/CELLS.json`.

## Steps
1. Paired table: for lambda 0.5 and 2, per OOD set (pad_heldout, Fitzpatrick17k, MED-NODE, SD-198, SCIN): per-seed AUROC for shift 100% and shift 0% (and 50%), the paired differences for the seeds present in both, mean, seed-bootstrap 95% interval, and the same difference computed as a difference of table means over all available seeds. Print both numbers side by side and the seeds used for each.
2. Run-to-run noise: for lambda 2 shift 100% (Table 3 runs) vs lambda 2 of the Table 1 sweep (same seeds 42, 52, 62, 72, 82, trained separately): per-seed differences on pad_heldout, Fitzpatrick17k, MED-NODE, SD-198; mean and s.d. of the difference. State that 0.368 vs 0.381 is the mean of these. Compare with the six-class control gap of 0.022.
3. Regression on six cells: the six cells are (lambda in {0.5, 2}) x (shift in {0, 0.5, 1}) of Table 3. Fit AUROC on shift level (and leakage) using the six cell means, and also the per-seed version with seed as the unit and a seed-level (not image-level) cluster bootstrap. Print the shift coefficient with its interval for Fitzpatrick17k, MED-NODE, SD-198 and pad_heldout, next to the printed Table 12 values (-0.167, -0.108, -0.173, +0.034). Report n = 6 cells and n = 29 runs, not 79.
4. Also reproduce, from files, the single statements "all-PAD leakage 0.791 vs 0.634" and "paired difference +0.093 on pad_heldout".

## Outputs
`paired_labelshift.csv`, `runtorun_noise.csv`, `regression_six_cells.csv`, `REPORT.md`.

## Acceptance check
Table means reproduce Table 3 and Table 11. The paired values reproduce 0.361 / 0.243 / 0.372 or the report says why not.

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
