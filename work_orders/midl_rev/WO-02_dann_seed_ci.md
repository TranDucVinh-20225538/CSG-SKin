# WO-02: seed-level intervals for DANN, and "inverted" recomputed on them

**Paper:** DANN (#13). **Reviewer point:** R3 (weakness 1 and 2, Q1, Q2, fix 1), R2 (abstract CI). **Class:** read saved per-seed results (CSV/JSON only). **Est:** 2-3 h. **Priority:** P1.

## Goal
The abstract prints 0.381 with 95% CI [0.358, 0.404]. That bracket equals mean +/- seed s.d. (0.381 +/- 0.023). The "inverted" rule uses an image/lesion cluster bootstrap of the seed mean, which sits below 0.5 whenever the point estimate does. R3 wants a seed-level interval for every cell and "inverted" recomputed from it, and names Fitzpatrick17k shift 50% lambda 0.5 (0.455 +/- 0.115, CI [0.443, 0.468], marked met) and shift 100% lambda 2 (0.340 +/- 0.065).

## Not in the PDF yet
Appendix U has only the paired seed-bootstrap differences (pad_heldout -0.444 [-0.465, -0.417], Fitzpatrick17k -0.307 [-0.334, -0.275] for EfficientNet-B3; five more for DINOv2-S). Tables 1, 2, 3, 9, 11 and 13 print image-sampling intervals or +/- s.d. only.

## Inputs (look for)
Per-seed Mahalanobis AUROC per run, from `results/paperB/r6/r1/cur/summary.csv` (one row per cell/lambda/seed; columns `pad_heldout_mahalanobis_classcond`, `fitzpatrick17k_...`, `mednode_...`, `sd198_...`, `scin_...`), `results/paperB/r6/r1/cur/cells.json`, `runs/<tag>/summary.json`, the Table 1 sweep under `results/paperB/r5/` (look at `t1last`, `p6`, `p9`) and `results/paperB/phase3_sweep`, the DINOv2-S and A4 runs (`r7/t1`, Table 2 recipe), and `results/paperB/r6/writing_r6_number_store.json` only as the "store value" column. Seeds: {42, 52, 62, 72, 82} at lambda 0 and 2; {42..46} elsewhere. One degraded run (shift 0%, lambda 2, seed 52, ID balanced accuracy 0.139) is excluded in the paper; keep that rule and say it.

## Steps
1. List every cell the paper calls inverted or not met: Tables 1, 2, 9, 11, 13 (all recipes, lambdas, shifts, datasets). For each cell take the per-seed AUROCs from raw runs (not from the stores).
2. For each cell write: n seeds, mean, s.d., min, max, seed-level 95% interval two ways: (a) t-interval of the mean (n-1 df), (b) percentile bootstrap over seeds (2,000 draws, fixed rng, state it). Also the paper's existing image-bootstrap interval and k/n.
3. Recompute "inverted" with the seed-level rule: upper end of (a) < 0.5. Also report the paper's rule next to it. List every cell where the verdict changes, and say which ones. Expected at least: Fitzpatrick17k shift 50% lambda 0.5 and the shift 100% lambda 2 cell; check them, do not assume.
4. For the abstract number: pad_heldout lambda 0 vs lambda 2 paired by seed (seeds 42, 52, 62, 72, 82): the paired difference with the seed-bootstrap interval; confirm -0.444 [-0.465, -0.417] and the DINOv2-S -0.383 [-0.428, -0.329]. Also print the seed-level interval of the lambda 2 mean itself (0.381): t-interval [a, b] and bootstrap interval.
5. Table 2 brackets: for each, say whether the printed bracket is an image bootstrap, a cluster bootstrap or mean +/- s.d. (e.g. Fitzpatrick17k 0.405 [0.392, 0.419] is not 0.405 +/- 0.031).

## Outputs
`cells_seed_ci.csv` (table, set, recipe, lambda, shift, n, mean, sd, t_lo, t_hi, boot_lo, boot_hi, paper_lo, paper_hi, k_over_n, inverted_paper, inverted_seed), `verdict_changes.csv`, `abstract_numbers.json`, `REPORT.md` with the short list of changed verdicts and the three numbers for the abstract.

## Acceptance check
Means and s.d. reproduce the printed Table 1 and Table 11 values to 3 decimals; if a cell does not, say so. Every cell of Table 11 appears in `cells_seed_ci.csv`.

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
