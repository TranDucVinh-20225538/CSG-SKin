#!/bin/bash
#SBATCH --job-name=wo21-fillsel
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo21/logs/fillsel_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo21/logs/fillsel_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB; W=/data2/cmdir/home/toandq/midl_rev/wo21
cd "$ROOT"; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts
.venv/bin/python ${W}/code/fill_select.py
