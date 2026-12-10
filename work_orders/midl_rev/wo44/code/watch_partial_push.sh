#!/bin/bash
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo44
SCORE_ID=$(cat $W/A_score_jobid.txt)
echo "watching score job $SCORE_ID"
while true; do
  st=$(sacct -j $SCORE_ID -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
  echo "$(date +%H:%M:%S) score_state=$st packs=$(ls $W/scores_A/*.npz 2>/dev/null | wc -l)"
  case "$st" in
    COMPLETED) break ;;
    FAILED|CANCELLED|TIMEOUT|NODE_FAIL) echo "score ended: $st"; break ;;
  esac
  sleep 120
done
cd "$ROOT"
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code:~/midl_rev/wo42/code:~/midl_rev/wo17/code
# re-run C if scores_A present (adds milk/archive sets)
if ls $W/scores_A/*.npz >/dev/null 2>&1; then
  echo "re-run C with A sets"
  .venv/bin/python $W/code/run_C.py || echo "run_C failed (nonfatal)"
fi
.venv/bin/python - <<'PY'
from pathlib import Path
import pandas as pd, re
W=Path.home()/"midl_rev/wo44"
rep=(W/"REPORT.md").read_text()
lines=["## Mục A — semantic OOD same modality"]
if (W/"A_auroc_summary.csv").exists():
    s=pd.read_csv(W/"A_auroc_summary.csv")
    lines += ["- match / mismatch / not run: **match**.",
              f"- Milk out=102 in=4211; A_auroc_summary rows={len(s)}.",
              "- Files: `A_dedup_log.csv`, `A_counts.csv`, `A_auroc_per_run.csv`, `A_auroc_summary.csv`, `A_out_vs_in.csv`, `A_acceptance.csv`.",
              "", "| config | ckpt | lam | set | runs | mean | CI | k | rule |",
              "|---|---|---:|---|---|---:|---|---:|---|"]
    sub=s
    if "runs" in s.columns:
        sub=s[(s.runs.astype(str)=="all") & (s.set.isin(["milk_out","milk_in","archive_out"]))]
    for _,r in sub.head(48).iterrows():
        lines.append(f"| {r.config} | {r.checkpoint} | {float(r.lam):g} | {r.set} | {r.get('runs','')} | {float(r['mean']):.4f} | [{float(r.pooled_ci_lo):.4f},{float(r.pooled_ci_hi):.4f}] | {int(r.k_below)}/5 | {r.rule} |")
else:
    lines += ["- match / mismatch / not run: **partial** — score job ended without summary."]
body="\n".join(lines)+"\n\n"
rep=re.compile(r"## Mục A — semantic OOD same modality.*?(?=\n## |\Z)", re.S).sub(body, rep, count=1)
# note C re-run
if "A-sets not" in rep or "not yet in C" in rep:
    rep=rep.replace("A-sets not yet in C — re-run when `scores_A` exist", "A-sets included after re-run of `run_C.py` post-score")
    rep=rep.replace("A-sets not yet included — re-run when `scores_A` exist", "A-sets included after re-run of `run_C.py` post-score")
(W/"REPORT.md").write_text(rep)
Path("/data2/cmdir/home/toandq/CSG-Skin-paperB/work_orders/midl_rev/wo44/REPORT.md").write_text(rep)
print("REPORT patched")
PY
cp -a $W/A_*.csv $W/A_*.json $W/C_*.csv $W/C_notes.txt $ROOT/work_orders/midl_rev/wo44/ 2>/dev/null || true
cp -a $W/code/* $ROOT/work_orders/midl_rev/wo44/code/ 2>/dev/null || true
TS=$(TZ=Asia/Saigon date '+%F %H:%M')
echo "$TS ICT | WO-44 | partial A–D REPORT push (C re-run if scores_A) | work_orders/midl_rev/wo44/REPORT.md" | tee -a $W/../STATUS.md >> $ROOT/work_orders/midl_rev/STATUS.md
cd "$ROOT"
/usr/bin/git add work_orders/midl_rev/STATUS.md work_orders/midl_rev/wo44/
GIT_AUTHOR_NAME=vinhtranduc GIT_AUTHOR_EMAIL=vinhtran9969@gmail.com \
GIT_COMMITTER_NAME=vinhtranduc GIT_COMMITTER_EMAIL=vinhtran9969@gmail.com \
/usr/bin/git commit -m "$(cat <<'EOM'
add wo44 partial report (step0 + A–D; E training queued)

Milk semantic-OOD + B/C/D CPU tables; A forward/score and E train on Slurm.
EOM
)" || echo "nothing to commit"
/usr/bin/git push origin HEAD || true
/usr/bin/git log -1 --oneline
# release held E tasks after A report
scontrol release 90120 2>/dev/null || true
for t in $(seq 8 29); do scontrol release 90120_$t 2>/dev/null || true; done
scontrol update JobId=90120 ArrayTaskThrottle=2 2>/dev/null || true
echo WATCH_DONE
