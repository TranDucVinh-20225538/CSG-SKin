# WO-25: second dermoscopy source-target pair: inventory of what already ran, gate check, and "no pair" if nothing passes

**Paper:** DANN (#13). **Reviewer point:** external review of final12 (experiment 2: repeat on an independent dermoscopy source-target pair with a model that passes a competence gate, patient/lesion-disjoint, held-out target patients, unseen sets not used to pick the checkpoint, shifted and balanced class mix). Limitations already say "one source-target pair" and "a DANN from BCN to HAM did not invert, but it was weak (balanced accuracy 0.366, leakage 0.599)". **Class:** R (read saved runs); C/G short only to score a saved checkpoint that passes both gates. **No new training, no new dataset, no download.** **Est:** 2-4 h. **Priority:** P3. **Cut order: last group. Run only after WO-21 is done (or blocked).**

## Locked ending
If no saved run on the cluster passes both gates below, this work order ends with the result **"no pair"**, and the paper may state exactly that (one source-target pair; the other pairs tried did not reach a competent, invariant model). Do NOT search for, download, or set up a replacement pair, and do not retune any pair to make it pass. Stop. Do not look for a replacement pair.

## Single-encoder first (locked)
If a single-encoder run already on the cluster passed the gates below (including WO-17, but do not treat the K64 screen alone as a result), score that pair **before** any second dual-encoder. The hole in the paper is that inversion has not been seen outside the dual-encoder, not that a second dual-encoder pair is missing.

## Pairs already tried (inventory exactly these, plus any other paper-B pair you find already run on disk)
- BCN -> HAM (ISIC 2019 sub-sources, lesion-disjoint): `results/paperB/r5/audit/a1_bcnham_lesion/` (`REPORT.md`, `results.json`, `summary.csv`), `decisions/paperB_r5_bcnham_maha0.md`; the BCN -> HAM DANN run behind "balanced accuracy 0.366, leakage 0.599" (find it).
- R14: ISIC 2019 -> MILK10k dermoscopic (`results/paperB/r14_pair3/`, `decisions/paperB_r14_pair3.md`; MILK10k images should already be on disk from R14; if not, R14 cannot be rescored and that is the answer): locked as Case C, held-out leakage V1 = 0.604, which misses the invariance gate 0.60.
- R13: DERM12345 -> MILK10k clinical close-up (changed source and modality; V1 never <= 0.60; two degenerate seeds), if its results are on disk.
These may live on other branches or only on the cluster; search `results/paperB/r1[3-4]*`, `decisions/paperB_r1[3-4]*`, and the run JSONs under `checkpoints/`. Do not edit them.

## Gates (fixed here, before reading any OOD number)
- Competence: ID test balanced accuracy >= (ERM on the same pair, same backbone, same split) - 0.03. For the main pair this is 0.528 (ERM 0.558). If no ERM reference exists for a pair, competence is "not assessable" and the pair fails.
- Invariance: held-out unweighted linear leakage <= 0.60 (the Table 1 probe), seed mean.
- Not degraded: ID bal acc >= 0.25.
- Design checks: lesion/patient-disjoint split, held-out target patients never in the adversary stream, unseen OOD sets not used for checkpoint choice (last.ckpt). **Both priors** (shifted and balanced) must be present. The pair must have a clear prior shift, about ISIC 50.8% nevus vs PAD 12.3%. If it does not, a negative result cannot be read; the pair fails. One pair only. BCN -> HAM does not count (acc 0.366, leakage 0.599).
- Gate is written here before any OOD AUROC is read, and is never relaxed.

## Steps
1. `pair_inventory.csv`: one row per saved run (pair, arm, lambda, seed, ID bal acc, ERM reference and its source file, held-out leakage, within-class leakage if saved, degraded yes/no, checkpoint path exists yes/no, feature sanity max|z| < 1000).
2. Gate table per pair x arm x lambda (seed means): competence pass/fail, invariance pass/fail, design checks. Quote the numbers that fail (e.g. R14 V1 0.604 vs 0.60).
3. If no cell passes both gates: write `REPORT.md` with the table and the sentence "No second pair on the cluster meets the competence and invariance gates; result: no pair", plus one line per pair saying which gate failed. Stop. Write nothing about what to try next.
4. Only if a cell passes both gates: score its saved checkpoints with `scripts/r5_common.py` (`eval_isic`) and the same rules as the main pair (Mahalanobis primary; Rule A; bootstrap 2000 draws, rng 20261005), shifted and balanced arms, pad/Fitzpatrick17k/MED-NODE/SD-198/SCIN as unseen sets; short GPU feature extraction allowed (`--exclude=node002`, submit directly, sbatch and job id in STATUS.md). Report "inverts / does not invert" per set.

## Outputs
`pair_inventory.csv`, `gates.csv`, `REPORT.md` (and `scores.csv` only if step 4 ran).

## Acceptance check
BCN -> HAM reproduces 0.366 / 0.599 and R14 reproduces V1 0.604 from files, or the report says which file is missing. No training job and no download were started.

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
