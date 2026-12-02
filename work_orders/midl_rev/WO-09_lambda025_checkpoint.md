# WO-09: lambda = 0.25 and the checkpoint choice, per seed

**Paper:** DANN (#13). **Reviewer point:** R3 (weakness 3, Q4, fix 2), R2 (Q6). **Class:** read saved run summaries. **Est:** 1 h. **Priority:** P2.

## Goal
Show which checkpoint each run used and what the best-validation checkpoint would have given, per seed and lambda, so the sentence "inverted at all six non-zero weights" can be stated with its checkpoint rule. Table 10 already prints best-validation means (0.525 +/- 0.121 at lambda 0.25 against 0.445 +/- 0.022 last checkpoint); per-seed values and selected epochs are not printed.

## Inputs (look for)
`runs/<tag>/summary.json` keys `primary_checkpoint`, `primary_epoch`, `best_checkpoint`, `best_epoch`, `secondary_bestval.metrics`, for the Table 1 sweep runs (lambda 0 to 8, seeds 42..46 and 42, 52, 62, 72, 82); per-epoch validation curves if saved (`traj`, `r5_p8_traj`, `r5_t1_last`); the decision files `decisions/paperB_r5_t1last.md` and any file that fixes the checkpoint rule, with commit dates (`git log --follow --format='%h %ad %s' --date=iso <file>`).

## Steps
1. Per lambda and seed: epoch of the last checkpoint, epoch of the best-validation checkpoint, validation balanced accuracy of each, pad_heldout and Fitzpatrick17k Mahalanobis AUROC at each (from saved secondary metrics; no new scoring unless a checkpoint evaluation is missing: then list it).
2. For lambda 0.25: the five per-seed values at both checkpoints and the s.d.; which seeds have an earlier best epoch and by how many epochs. If per-epoch AUROC is saved for pad_heldout, the curve for those seeds.
3. For every lambda: inverted yes/no at the last checkpoint and at the best-validation checkpoint (seed-level rule of WO-02 and the paper's rule). Say which lambdas change.
4. Provenance (dates only): the commit date of the file that fixes "last checkpoint" as primary, the date of the first `t1last` result, and the date the best-validation values for lambda 0.25 were first written. Also the date of the first file that computes the majority-class-share statistic (Spearman -0.77, Appendix N) versus the first file with OOD AUROC for the same 64 runs (R1 Q6 asks whether the correlation was computed before looking at OOD AUROC). Report dates and commit hashes only, no interpretation.

## Outputs
`checkpoint_choice.csv`, `lambda025_per_seed.csv`, `provenance_dates.csv`, `REPORT.md`.

## Acceptance check
Best-validation means reproduce Table 10 (0.808, 0.525, 0.426, 0.387, 0.403, 0.433, 0.454) and last-checkpoint means reproduce Table 1.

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
