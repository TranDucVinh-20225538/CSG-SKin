#!/bin/bash
#SBATCH --job-name=wo44-Afwd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip2
#SBATCH --array=0-39%1
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Afwd_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo44/logs/Afwd_%A_%a.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo44
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:~/midl_rev/wo17/code:~/midl_rev/wo41/code:${W}/code
echo "=== A forward task=${SLURM_ARRAY_TASK_ID} host=$(hostname) $(date) ==="
# require at least milk manifests
test -s ${W}/data/milk_out/manifest.csv
test -s ${W}/data/milk_in/manifest.csv
.venv/bin/python ${W}/code/run_A_forward.py
echo "=== done $(date) ==="
