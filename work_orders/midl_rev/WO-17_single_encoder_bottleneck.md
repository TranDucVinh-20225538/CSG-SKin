# WO-17: a single-encoder DANN with a narrow bottleneck, to test the claim in the title (GPU, highest risk)

**Paper:** DANN (#13). **Reviewer point:** R1, R2, R3 all: "the algorithm named in the title was not shown to invert"; 15 single-encoder gradient-reversal runs never reached leakage <= 0.60 (0.685-0.727 EfficientNet-B3, 0.772-0.930 DINOv2-S/14); the inverted models are dual encoders 0.04-0.10 below ERM. **Class:** GPU. **Est:** screen about 8-10 GPU-hours, stage 2 about 7-10 GPU-hours, 2-3 days wall clock with 2 GPUs. **Priority:** P1 for impact, and the only work order that can change the verdict on the title. **Risk: high.** It can fail (leakage stays high, accuracy stays low). A negative result is still usable: it turns "untested" into "tested with a bottleneck, did not reach the target" in the limitations.

## Goal
Everything tried on the single encoder so far (Appendix O, `decisions/paperB_r5_p9.md`, P9 ladder: Ganin schedule, warm-up, head bank with re-init, 5 heads, 80 epochs, advlr, MK-MMD, CORAL) read the 1,536-d (EfficientNet-B3) or 384-d (DINOv2-S/14) pooled feature. The inverted dual encoder reads a 16-d BatchNorm'd lesion latent. The one thing not tried: a single path backbone -> linear bottleneck z (16 or 64 dims, BN) -> classifier head AND gradient-reversal domain head on z, no context encoder, no orthogonality penalty. If this reaches leakage <= 0.60 while keeping ID balanced accuracy near ERM, test whether it inverts.

## Not in the PDF yet
Any single-encoder run with a bottleneck.

## Inputs (look for)
`CSG-Skin-paperB`: `scripts/train_phase15_1_single_dann.py`, `scripts/r5_models.py` (`SingleEncToolboxLit`), `scripts/r5_p9v2.py`, `scripts/train_r5_single_isic.py`, `scripts/train_r5_dual_isic.py` (the dual encoder's lesion latent and BN), `scripts/r5_common.py` (`eval_isic`: leakage probe on held-out images, ID balanced accuracy, Mahalanobis AUROC etc.), `results/paperB/r8/` (the 27-config screen: gates and numbers), `decisions/paperB_r5_p9.md` and the `r8` decision file. Same lesion-disjoint ISIC split, PAD split (`pad_adv` / `pad_heldout`), seeds, 40 epochs, AdamW 1e-4 with adversary x30, domain-balanced batches, as the dual encoder (Section 3.2). ERM single-encoder reference: balanced accuracy 0.558 +/- 0.022 (EfficientNet-B3), so competent = >= 0.528.

## Steps
1. **Write the plan first** to `~/midl_rev/wo17/PRECOMMIT.md` and record its sha256 before any OOD score is computed: configs, gates, stage rule. The screen computes only held-out leakage (linear probe on held-out images, same as Table 1) and ID balanced accuracy, never an OOD AUROC, as in Appendix O.
2. Implement the model as a new class in a copy of the scripts in `~/midl_rev/wo17/code/` (do not edit the repo). Configs (seed 42, lambda_adv fixed at 2, last checkpoint; at most 10):
   - bottleneck 16 and 64; classifier lr x0.2 (main recipe) and x1 with class-weighted loss (A4);
   - adversary: the P9 "T3_strong" head bank (5 heads, 5 inner steps, head lr x10) and the plain GRL head (depth 1);
   - Ganin schedule with 2 warm-up epochs.
   Pick 10 of the 16 combinations in the precommit and say why.
3. Gate (fixed in step 1): pass = held-out leakage <= 0.60 AND ID test balanced accuracy >= 0.528 AND not degraded (< 0.25). Report separately the looser screening gate of Appendix O (ID >= 0.508) so a near miss is visible. Estimated cost per config from Table 28: about 0.7 GPU-hours; print the total.
4. Print the sbatch for the screen (2 GPUs, array), submit it, and write the job id in STATUS.md. After it runs, write `screen.csv` (config, leakage, ID bal acc, gate result, GPU-hours), print the table, then submit stage 2 for passing configs (print that sbatch and job id in STATUS.md as well). Do not wait for a further go-ahead.
5. Stage 2 (only for passing configs, at most 2): lambda_adv in {0, 2} x seeds 42, 52, 62, 72, 82, full Table 1 evaluation: leakage (held-out and all-PAD probe), ID balanced accuracy, ID ECE, Mahalanobis, kNN, cosine, MSP, Energy AUROC on pad_heldout, Fitzpatrick17k, MED-NODE, SD-198, SCIN, seed-level intervals as in WO-02 and the paired lambda 2 minus lambda 0 difference with seed bootstrap. Cap: 12 GPU-hours; stop and report if the estimate is higher.
6. If no config passes the gate: that is the result. Report the best leakage reached, its ID accuracy, and do not loosen the gate afterwards.

## Outputs
`PRECOMMIT.md` (+ sha256), `screen.csv`, `stage2_table1.csv`, `REPORT.md`: one table (config, leakage, ID bal acc, gate) and, if stage 2 ran, the lambda 0 vs 2 AUROC with seed-level intervals and the verdict "inverts / does not invert / test did not take place".

## Acceptance check
The ERM reference and the dual-encoder lambda 0 and lambda 2 numbers of Table 1 are reproduced by the same evaluation code on the saved runs before the new runs are read (e.g. leakage 0.842 / 0.507, ID 0.481 / 0.472, pad_heldout 0.825 / 0.381).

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
