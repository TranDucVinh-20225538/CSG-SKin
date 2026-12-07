#!/bin/bash
#SBATCH --job-name=wo40-final
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo40/logs/final_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo40/logs/final_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo40
cd "$ROOT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code:/data2/cmdir/home/toandq/midl_rev/wo17/code:/data2/cmdir/home/toandq/midl_rev/wo07
echo "=== WO-40 finalize start $(date) host=$(hostname) ==="
.venv/bin/python ${W}/code/aggregate_and_report.py
echo "=== done $(date) ==="
