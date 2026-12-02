#!/bin/bash
#SBATCH --job-name=wo07-val
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo07/logs/val_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo07/logs/val_%j.err

set -euo pipefail
ROOT="/data2/cmdir/home/toandq/CSG-Skin-paperB"
export PYTHONUNBUFFERED=1
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts
cd "${ROOT}"
"${ROOT}/.venv/bin/python" /data2/cmdir/home/toandq/midl_rev/wo07/code/extract_val_other.py
