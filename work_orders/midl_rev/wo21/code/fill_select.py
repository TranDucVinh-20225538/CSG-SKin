#!/usr/bin/env python
"""WO-21 fill stage F1->F2 selector. Reads ONLY within-class held-out leakage (c) of the F1 seed-42 runs (never an AUROC); picks the 2 lambdas
whose (c) is closest to TARGET (PRECOMMIT_AMEND1.md); writes fill_selection.json and submits F2 (8 tasks)."""
import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/data2/cmdir/home/toandq/CSG-Skin-paperB/scripts")
import r6_class_aware_heldout_probes as CA
import r12_reweight_common as C
W = Path(os.path.expanduser("~/midl_rev/wo21")); TARGET = 0.6180; LAMS = [0.05, 0.1, 0.2]
rows = []
for lam in LAMS:
    tag = C.tag_a(lam, "prior0", 42); fd = W / "fill_runs" / "features" / tag
    if (W / "fill_runs" / "runs" / tag / "CORRUPT_FEATURES.json").exists() or not (fd / "isic_test.npz").exists():
        rows.append(dict(lam=lam, tag=tag, c=None, status="missing_or_corrupt")); continue
    c = CA.analyse_run(W / "fill_runs" / "features", tag)["within_class_c"]["bal_acc_mean"]
    rows.append(dict(lam=lam, tag=tag, c=float(c), dist=abs(float(c) - TARGET), status="ok"))
ok = sorted([r for r in rows if r["status"] == "ok"], key=lambda r: (r["dist"], r["lam"]))
sel = [r["lam"] for r in ok[:2]]
json.dump(dict(target=TARGET, f1=rows, selected_lams=sel), open(W / "fill_selection.json", "w"), indent=1)
print(json.dumps(dict(target=TARGET, f1=rows, selected_lams=sel), indent=1))
if len(sel) < 2: raise SystemExit("fewer than 2 clean F1 runs; F2 not submitted")
cmd = ["sbatch", "--array=0-7%2", "--exclude=node002", "--export=ALL,LAM_A=%g,LAM_B=%g" % tuple(sel), str(W / "code" / "fill_f2.sbatch")]
print("SBATCH:", " ".join(cmd), flush=True); print(subprocess.run(cmd, capture_output=True, text=True).stdout)
