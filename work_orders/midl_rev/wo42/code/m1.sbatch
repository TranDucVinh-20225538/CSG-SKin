#!/bin/bash
#SBATCH --job-name=wo42-m1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip2
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo42/logs/m1_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo42/logs/m1_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo42
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
echo "=== wo42 m1 start $(date) host=$(hostname) ==="
.venv/bin/python ${W}/code/run_m1.py
echo "=== wo42 m1 done $(date) ==="
