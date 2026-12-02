# WO-18: can the DANN latent be made "competent" by refitting only the classifier head? (short GPU)

**Paper:** DANN (#13). **Reviewer point:** R1/R2/R3 competence gap (dual encoder 0.481 vs ERM 0.558; margin 0.528; DINOv2 0.095 below ERM). My own idea, not asked for in those words; low priority. **Class:** GPU, short (latent extraction), then CPU. **Est:** 1-1.5 GPU-hours, 3 h wall. **Priority:** P3, but run it. If WO-17 is using both GPUs, queue this job and write the pending sbatch in STATUS.md; do not skip it.

## Goal
Part of the gap may come from the 16-d lesion head, not from the latent. Take the saved lambda 0 and lambda 2 dual-encoder checkpoints, freeze the encoder, refit the eight-class classifier on the frozen lesion latent z_l (ISIC train, class-weighted logistic regression, C chosen on ISIC validation), and measure ID balanced accuracy and the five OOD scores again. The latent, and so Mahalanobis/kNN/cosine, does not change; MSP and Energy do. This says whether "competent" is reachable without touching the adversary, and whether MSP/Energy inversion survives a better head. It does not close the gap if the latent itself holds too little class information; say so if that is what happens.

## Not in the PDF yet
A frozen-latent head refit.

## Inputs (look for)
Checkpoints of the Table 1 runs (`results/paperB/r6/r1/cur/runs/<tag>/summary.json` -> `primary_checkpoint`), `scripts/r5_common.py` (feature extraction and `eval_isic`), ISIC train/val/test lesion-disjoint split, OOD sets as in Table 2.

## Steps
1. Extract z_l (and z_lnorm) for ISIC train, val, test and every OOD set for lambda 0 and lambda 2, seeds 42, 52, 62, 72, 82 (10 checkpoints). Save as float32 `.npy` in `~/midl_rev/wo18/` (print the size first). Print the sbatch (1 GPU, under 1 h), submit it, and write the job id in STATUS.md.
2. On CPU: refit the head (class-weighted multinomial logistic regression, C from a grid on ISIC validation balanced accuracy). ID test balanced accuracy and ECE per run, mean +/- s.d. over seeds, next to the original head and next to ERM 0.558 +/- 0.022.
3. Recompute MSP and Energy AUROC on pad_heldout, Fitzpatrick17k, MED-NODE, SD-198 with the new head; Mahalanobis is unchanged (check that, do not assume).
4. Report whether lambda 0 and lambda 2 with the new head reach 0.528, and whether the lambda 2 minus lambda 0 differences keep their sign.

## Outputs
`head_refit.csv`, `REPORT.md`.

## Acceptance check
With the original heads, the saved ID balanced accuracy (0.481 +/- 0.016, 0.472 +/- 0.018) is reproduced from the extracted latents.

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
