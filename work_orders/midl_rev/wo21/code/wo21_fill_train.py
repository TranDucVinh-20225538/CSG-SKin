#!/usr/bin/env python
"""WO-21 fill train (PRECOMMIT_AMEND1.md): one prior0 cell of the r12 protocol (fixed-image adversary reweight, prior0) at a new lambda.
Wraps the repo's r12_reweight_train.run_one without editing it; only the output/checkpoint roots are redirected to ~/midl_rev/wo21/.
usage: wo21_fill_train.py --lam 0.1 --seed 42"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, "/data2/cmdir/home/toandq/CSG-Skin-paperB/scripts")
import r12_reweight_train as T
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--lam", type=float, required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--num_workers", type=int, default=4); a = ap.parse_args()
W = Path(os.path.expanduser("~/midl_rev/wo21"))
T.C.OUT = W / "fill_runs"; T.C.CKPT = W / "fill_ckpt"
job = dict(tag=T.C.tag_a(a.lam, "prior0", a.seed), block="A", role="wo21_fill", lam=a.lam, prior="prior0", seed=a.seed, init="scratch")
args = argparse.Namespace(skip_done=True, dry_run=False, resume=True, batch_size=32, num_workers=a.num_workers)
T.run_one(job, args)
fd = T.C.OUT / "features" / job["tag"]
bad = {}
for n in ("isic_train", "isic_val", "isic_test", "pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"):
    z = np.load(fd / (n + ".npz"))["z_lesion_norm"].astype(float)
    if not np.isfinite(z).all() or np.abs(z).max() > 1000: bad[n] = float(np.nanmax(np.abs(z)))
if bad:
    (T.C.OUT / "runs" / job["tag"] / "CORRUPT_FEATURES.json").write_text(json.dumps(bad, indent=1))
    print("CORRUPT FEATURES", bad, flush=True); raise SystemExit(3)
print("features clean", job["tag"], flush=True)
