#!/bin/bash
#SBATCH --job-name=wo40-report
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo40/logs/report_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo40/logs/report_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo40
cd "$ROOT"
export PYTHONUNBUFFERED=1 WO40_REPORT_ONLY=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code:/data2/cmdir/home/toandq/midl_rev/wo17/code:/data2/cmdir/home/toandq/midl_rev/wo07
echo "=== WO-40 report-only $(date) host=$(hostname) ==="
.venv/bin/python ${W}/code/aggregate_and_report.py
echo "=== done $(date) ==="
