#!/bin/bash
#SBATCH --job-name=wo44-Aarch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip1
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Aarch_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Aarch_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
cd "$ROOT"
export PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
.venv/bin/python /data2/cmdir/home/toandq/midl_rev/wo44/code/prepare_A_archive.py
cp -a /data2/cmdir/home/toandq/midl_rev/wo44/A_ambiguous.csv /data2/cmdir/home/toandq/midl_rev/wo44/A_archive_summary.json \
  ${ROOT}/work_orders/midl_rev/wo44/ 2>/dev/null || true
echo done $(date)
