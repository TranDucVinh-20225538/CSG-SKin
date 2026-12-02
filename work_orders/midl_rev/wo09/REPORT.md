# WO-09 REPORT: lambda 0.25 and the checkpoint choice, per seed (paper B, DANN)

Code `~/midl_rev/wo09/wo09.py`, `report.py` (copy in `work_orders/midl_rev/wo09/`). 2026-12-03 ICT. Saved files only; no checkpoint was re-evaluated.
Sources: selected / last epochs `results/paperB/r5/ckpt_audit/table1_selected_epochs.csv`; per-epoch validation `val/acc` (the monitor of the best-val checkpoint) from `results/paperB/r2/item4/runs/<run>/lightning_logs/version_0/metrics.csv`; pad_heldout and Fitzpatrick17k Mahalanobis AUROC at best and last from `results/paperB/r5/t1last/summary.csv` (rows `checkpoint` = best / last); paper rule from `results/paperB/r5/t1last/BOOTSTRAP.json` (pooled CI upper < 0.5 and at least 3 seeds below).
Per-epoch AUROC is not saved (only the validation `val/acc` curve is), so no AUROC-by-epoch curve can be drawn; the two AUROCs exist only at the best and the last epoch. The last epoch is 39 (end of 40 epochs) for all 35 runs.

## Acceptance check: **match**
- Best-val pad_heldout means vs Table 10 (0.808, 0.525, 0.426, 0.387, 0.403, 0.433, 0.454): 0.808, 0.525, 0.426, 0.387, 0.403, 0.433, 0.454.
- Last-checkpoint pad_heldout means vs Table 1 (0.825, 0.445, 0.415, 0.390, 0.381, 0.416, 0.439): 0.825, 0.445, 0.415, 0.390, 0.381, 0.416, 0.439.
- Table 10 prints 0.525 +/- 0.121 at lambda 0.25 (best-val) and Table 1 0.445 +/- 0.022 (last): here 0.5255 +/- 0.1211 and 0.4446 +/- 0.0221.

## Lambda 0.25, per seed (`lambda025_per_seed.csv`)

| seed | best epoch | last epoch | epochs earlier | val/acc best | val/acc last | pad_heldout best | pad_heldout last | Fitz best | Fitz last | ID bal acc best | ID bal acc last |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 6 | 39 | 33 | 0.4667 | 0.4407 | 0.7153 | 0.4761 | 0.7463 | 0.4259 | 0.4885 | 0.4681 |
| 43 | 17 | 39 | 22 | 0.4691 | 0.4392 | 0.4480 | 0.4245 | 0.4120 | 0.3848 | 0.4789 | 0.4844 |
| 44 | 15 | 39 | 24 | 0.4752 | 0.4406 | 0.5774 | 0.4353 | 0.5890 | 0.4349 | 0.4873 | 0.4729 |
| 45 | 39 | 39 | 0 | 0.4632 | 0.4632 | 0.4587 | 0.4587 | 0.3660 | 0.3660 | 0.4916 | 0.4918 |
| 46 | 39 | 39 | 0 | 0.4798 | 0.4798 | 0.4281 | 0.4282 | 0.3682 | 0.3684 | 0.4892 | 0.4892 |

- s.d. of pad_heldout over the five seeds: best 0.1211, last 0.0221. Three seeds (42, 43, 44) have an earlier best epoch (6, 17, 15; i.e. 33, 22, 24 epochs before the end); seeds 45 and 46 select epoch 39, so best = last for them (pad_heldout 0.4587 / 0.4587 and 0.4281 / 0.4282).
- The spread at the best checkpoint comes from seed 42 (epoch 6: pad_heldout 0.7153, Fitzpatrick17k 0.7463, val/acc 0.4667 vs 0.4407 at epoch 39) and seed 44 (epoch 15: 0.5774).

## Per lambda: inverted at the last and at the best-val checkpoint (`lambda_summary.csv`)

| lambda | pad best mean (k/5) | paper / seed rule | pad last mean (k/5) | paper / seed rule | Fitz best mean | paper / seed rule | Fitz last mean | paper / seed rule | mean epochs best before last |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.8076 (0/5) | no / no | 0.8248 (0/5) | no / no | 0.7169 | no / no | 0.7116 | no / no | 12.6 |
| 0.25 | 0.5255 (3/5) | no / no | 0.4446 (4/5) | yes / yes | 0.4963 | no / no | 0.3960 | yes / yes | 15.8 |
| 0.5 | 0.4263 (5/5) | yes / yes | 0.4145 (5/5) | yes / yes | 0.4110 | yes / yes | 0.3770 | yes / yes | 9.4 |
| 1 | 0.3871 (5/5) | yes / yes | 0.3896 (5/5) | yes / yes | 0.3751 | yes / yes | 0.3884 | yes / yes | 13.8 |
| 2 | 0.4026 (5/5) | yes / yes | 0.3805 (5/5) | yes / yes | 0.4015 | yes / yes | 0.4049 | yes / yes | 11.2 |
| 4 | 0.4328 (5/5) | yes / yes | 0.4160 (5/5) | yes / yes | 0.3765 | yes / yes | 0.3540 | yes / yes | 11.6 |
| 8 | 0.4538 (4/5) | yes / no | 0.4388 (5/5) | yes / yes | 0.4117 | yes / yes | 0.3832 | yes / yes | 11.0 |

Seed rule = upper end of the t-interval of the five seed values < 0.5 (as in WO-02); paper rule = rule A of `BOOTSTRAP.json`.
- At the last checkpoint all six non-zero lambdas are inverted on pad_heldout and Fitzpatrick17k under both rules.
- At the best-val checkpoint **lambda 0.25 changes**: pad_heldout 0.5255 and Fitzpatrick17k 0.4963, not inverted under either rule (paper rule: 3/5 seeds, pooled CI upper 0.5463). Lambda 8 on pad_heldout is inverted under the paper rule (4/5 seeds) but not under the seed rule (t upper end above 0.5; mean 0.4538, s.d. 0.0442). All other lambdas keep their verdict at both checkpoints.
- So 'inverted at all six non-zero weights' needs the stated checkpoint rule: it holds at the last checkpoint (decision file 0d57cb7 states it was written before any last.ckpt Table 1 number existed; dates below) and fails for lambda 0.25 at the best-val checkpoint.

## Provenance (dates and commit hashes only; `provenance_dates.csv`)

| item | file | commit | date (ICT) |
|---|---|---|---|
| file that makes last.ckpt primary (P9, with checkpoint audit of Table 1 selected epochs) | decisions/paperB_r5_p9.md, decisions/paperB_r5_p8.md, results/paperB/r5/ckpt_audit/table1_selected_epochs.csv | 8a8e2b1 | 2026-10-15 22:02:11 +0700 |
| t1last decision file (Table 1 at last.ckpt, predictions written before any last.ckpt Table 1 number) | decisions/paperB_r5_t1last.md | 0d57cb7 | 2026-10-15 22:07:27 +0700 |
| first t1last result committed | results/paperB/r5/t1last/{summary.csv,per_run,BOOTSTRAP.json} | f06f590 | 2026-10-17 10:16:19 +0700 (commit date; file mtimes: per_run/runB_orth1_ladv0_s42.json 2026-10-16 08:42:29, summary.csv 2026-10-16 22:19:40) |
| first file with best-val OOD AUROC of lambda 0.25 (lesion-level sweep complete) | results/paperB/r2/item4/sweep_results.json, SWEEP_REPORT.md | d0d105b | 2026-10-10 03:20:18 +0700 |
| lesion Table 1 at n=5 for all lambda (best-val) | results/paperB/r2/item4/sweep_results.json | d55bf02 | 2026-10-12 06:06:20 +0700 |
| best-val and last values of lambda 0.25 side by side (Table 10 source) | results/paperB/r5/t1last/summary.csv | f06f590 | 2026-10-17 10:16:19 +0700 |
| majority-class-share statistic (pred_maj_frac_excess): first mention in a decision file | decisions (prepared, not run) | f9c1a2f | 2026-10-15 08:30:16 +0700 |
| majority-class-share statistic: decisions-first commit of the two-tier warning signal | decisions/paperB_r5_warning.md | ecda1b0 | 2026-10-16 09:46:49 +0700 |
| majority-class-share statistic: script | scripts/r5_warning_signal.py | a34dab9 | 2026-10-16 09:49:20 +0700 |
| majority-class-share statistic: first result files (correlations.csv, summary.csv) | results/paperB/r5/warning/ | f1eef8e | 2026-10-16 10:21:18 +0700 (mtime of correlations.csv now: 2026-10-16 22:27:55, after re-run in 6b86aef 2026-10-16 22:28:05) |
| OOD AUROC for the 35 old-recipe runs of the 64 (first commit) | results/paperB/r2/item4/sweep_results.json | d0d105b | 2026-10-10 03:20:18 +0700 |
| OOD AUROC for the 15 A4 (P8) runs of the 64: first commit with p8 run features/results | results/paperB/r5/p8/main | f1eef8e | 2026-10-16 10:21:18 +0700 (first P8 result of any kind, lambda 0 seed 42 val-bal-acc: a9bd352 2026-10-15 23:26:00; summary.csv/cells.json: f06f590 2026-10-17 10:16:19) |
| OOD AUROC for the 14 R1 shift runs of the 64: first commit | results/paperB/r6/r1/cur/summary.csv | f06f590 | 2026-10-17 10:16:19 +0700 |

Notes: the t1last result files first entered git in `f06f590` (2026-10-17 10:16:19); file modification times on the cluster are earlier (per-run JSON 2026-10-16 08:42, summary.csv 2026-10-16 22:19). The 64 runs of the warning manifest are 35 old-recipe (Table 1 sweep) + 15 A4 (P8) + 9 + 5 R1 shift runs (`results/paperB/r5/warning/manifest.csv`).
