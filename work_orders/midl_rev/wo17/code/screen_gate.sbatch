#!/bin/bash
#SBATCH --job-name=wo17-gate
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --dependency=afterany:81549:81675:81676
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo17/logs/gate_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo17/logs/gate_%j.err
# WO-17: after the screen array (81549 tasks 0-3 and 81676 tasks 4-9, re-eval 81675) ends, write screen.csv / SCREEN_GATE.md and submit stage 2 if a config passes.
set -euo pipefail
ROOT="/data2/cmdir/home/toandq/CSG-Skin-paperB"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts
cd "${ROOT}"
"${ROOT}/.venv/bin/python" /data2/cmdir/home/toandq/midl_rev/wo17/code/screen_gate.py
