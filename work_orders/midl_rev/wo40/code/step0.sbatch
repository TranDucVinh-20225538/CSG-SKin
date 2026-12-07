#!/bin/bash
#SBATCH --job-name=wo40-step0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo40/logs/step0_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo40/logs/step0_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo40
cd "$ROOT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code:/data2/cmdir/home/toandq/midl_rev/wo07
echo "=== WO-40 step0 start $(date) host=$(hostname) ==="
.venv/bin/python ${W}/code/step0_reproduce.py
echo "=== WO-40 step0 done $(date) ==="
