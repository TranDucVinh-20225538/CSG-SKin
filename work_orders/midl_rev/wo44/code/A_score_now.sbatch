#!/bin/bash
#SBATCH --job-name=wo44-Ascore2
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip1
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Ascore2_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Ascore2_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo44
cd "$ROOT"
export PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
.venv/bin/python ${W}/code/run_A_score.py
cp -a ${W}/A_auroc*.csv ${W}/A_acceptance.csv ${W}/A_out_vs_in.csv ${ROOT}/work_orders/midl_rev/wo44/
# re-run C
.venv/bin/python ${W}/code/run_C.py || true
cp -a ${W}/C_*.csv ${W}/C_notes.txt ${ROOT}/work_orders/midl_rev/wo44/ 2>/dev/null || true
TS=$(TZ=Asia/Saigon date '+%F %H:%M')
echo "$TS ICT | WO-44 | Mục A score (milk±archive) + C re-run done | A_auroc_summary.csv" | tee -a /data2/cmdir/home/toandq/midl_rev/STATUS.md >> ${ROOT}/work_orders/midl_rev/STATUS.md
