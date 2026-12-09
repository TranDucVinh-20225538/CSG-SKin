#!/bin/bash
#SBATCH --job-name=wo44-Ascore
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip2
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Ascore_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Ascore_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo44
cd "$ROOT"
export PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
n=$(ls ${W}/scores_A/*.npz 2>/dev/null | wc -l)
echo packs=$n
.venv/bin/python ${W}/code/run_A_score.py
cp -a ${W}/A_auroc*.csv ${W}/A_acceptance.csv ${W}/A_out_vs_in.csv ${ROOT}/work_orders/midl_rev/wo44/
TS=$(TZ=Asia/Saigon date '+%F %H:%M')
echo "$TS ICT | WO-44 | Mục A score done (packs=$n) | A_auroc_summary.csv" | tee -a /data2/cmdir/home/toandq/midl_rev/STATUS.md >> ${ROOT}/work_orders/midl_rev/STATUS.md
