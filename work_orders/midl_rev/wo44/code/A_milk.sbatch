#!/bin/bash
#SBATCH --job-name=wo44-Amilk
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip1
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Amilk_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Amilk_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts
echo "=== A milk start $(date) host=$(hostname) ==="
.venv/bin/python /data2/cmdir/home/toandq/midl_rev/wo44/code/prepare_A_milk.py
cp -a /data2/cmdir/home/toandq/midl_rev/wo44/A_*.csv /data2/cmdir/home/toandq/midl_rev/wo44/data/milk_*/manifest.csv \
  ${ROOT}/work_orders/midl_rev/wo44/ 2>/dev/null || true
mkdir -p ${ROOT}/work_orders/midl_rev/wo44/data
cp -a /data2/cmdir/home/toandq/midl_rev/wo44/code/prepare_A_milk.py ${ROOT}/work_orders/midl_rev/wo44/code/
TS=$(TZ=Asia/Saigon date '+%F %H:%M')
echo "$TS ICT | WO-44 | Mục A milk-in/out manifests done | A_dedup_log.csv A_counts.csv" | tee -a /data2/cmdir/home/toandq/midl_rev/STATUS.md >> ${ROOT}/work_orders/midl_rev/STATUS.md
echo "=== A milk done $(date) ==="
