# WO-21: class prior vs alignment, two locked slices

**Paper:** DANN (#13). **Locked estimand, 3 Dec 2026.** This is the DANN WO that is needed. **Class:** R + C on saved runs/features first; G only if a locked slice cannot be filled from saved cells. **Priority:** P1. **Cut order:** group 1, the only DANN item in it.

## Why the last reweight did not separate the two
At the same lambda = 2, all-PAD leakage moved to 0.757 vs 0.634. Do **not** take lambda as alignment strength. Do **not** take the unweighted probe as the alignment measure. That probe goes toward 0.5 when classes shift, so conditioning on it assigns the inversion to "already aligned".

## Locked slices (write in PRECOMMIT.md + sha256 before any new train and before reading OOD AUROC of any new run)
1. **Prior fixed at the ISIC mix.** Only change lambda. Record within-class leakage and AUROC.
2. **Keep within-class leakage inside a pre-written band of +/- 0.02.** Compare prior 100% vs prior 0%. Do not widen the band after seeing AUROC.

## Locked analysis rules
- Probe on **held-out** images. Never all-PAD. The all-PAD probe already saw images the adversary learned.
- Report pooled AUROC **and** class-macro AUROC. At lambda = 0, Fitzpatrick macro is already about 0.50 while pooled AUROC is 0.71, because nevus is about half the test set.
- "Inverted" is a **seed-level interval**, not an image bootstrap.
- **One paired seed grid** for both arms. Do not use {42..46} on one arm and {42, 52, ...} on the other. Write the grid in PRECOMMIT. Prefer the r12_reweight grid {42, 52, 62, 72, 82} if both arms exist there; otherwise the grid that actually exists for both, and say which.
- The 95% threshold, if any coverage is reported, comes from validation only.
- Saved cells first. New trains only to fill a locked slice that saved cells do not fill. Do not interpret lambda as "more alignment". If slice 2 cannot be filled inside the band, the result is "band not reached", not a wider search. Cap 32 GPU-hours. `--exclude=node002`. Reject features with max|z| > 1000 or NaN. Never more than 2 GPUs including WO-17.

## Inputs (look for)
`results/paperB/r12_reweight/` (lambda x prior x seeds, fixed images), `results/paperB/r6/r1/cur/`, Table 1 lambda sweep, `results/paperB/r6/class_aware_heldout/`, WO-02/07/08 outputs. Env `/data2/cmdir/home/toandq/CSG-Skin-paperB/.venv/bin/python`. Probes: the class_aware_heldout code, on held-out images.

## Steps
1. Inventory saved runs: prior, lambda, seed, ID bal acc, held-out within-class leakage, held-out unweighted leakage (do not use the unweighted one as alignment), pooled and class-macro AUROC if saved.
2. PRECOMMIT.md + sha256 in STATUS.md: the two slices, the band, the seed grid, the "inverted" = seed-level interval rule.
3. Slice 1 from saved cells. Slice 2 from saved cells if any pair of priors sits in the band. Only then list any new trains required, GPU-hour estimate, and submit if needed.
4. Report both slices. Paired by seed. Class-macro next to pooled.

## Outputs
`inventory.csv`, `PRECOMMIT.md` (+ sha256), `slice1.csv`, `slice2.csv`, `REPORT.md`.

## Acceptance check
PRECOMMIT sha256 is in STATUS.md before any new job id and before any new OOD AUROC is read. No all-PAD probe. No mixed seed grids. Inverted uses the seed interval. Band was not widened.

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
