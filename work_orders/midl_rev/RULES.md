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
