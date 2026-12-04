#!/usr/bin/env python
"""WO-25 step 1: pair_inventory.csv from saved summaries + feature sanity (max|z|).
Read-only: no training, no download. See GATE.md for the locked criteria."""
import csv, json, os
from pathlib import Path
import numpy as np
with open("/data2/cmdir/home/toandq/CSG-Skin-paperB/scripts/r6_common.py") as f: pass  # noqa
ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB/results/paperB")
OUT = Path(os.path.expanduser("~/midl_rev/wo25"))
PANELS = ("isic_train", "isic_test", "pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin")

def maxz(feat_dir, name):
    p = feat_dir / (name + ".npz")
    if not p.exists(): return None
    z = np.load(p, allow_pickle=True)["z_lesion_norm"].astype(float)
    return float(np.abs(z).max()) if np.isfinite(z).all() else float("nan")

rows = []
# --- BCN->HAM (r11/x4): cells from RESULTS.json ---
res = json.load(open(ROOT / "r11/x4/RESULTS.json"))
for key, c in res["cells"].items():
    lam, shift = key.split("|"); lam = float(lam.replace("lam", "")); sh = shift.replace("shift", "")
    for s in c["per_seed"]:
        tag = s["tag"]
        fd = ROOT / "r11/x4/features" / tag
        mx = maxz(fd, "milk_heldout") if fd.exists() else None
        rows.append(dict(pair="BCN->HAM", arm="shift%s" % sh, lam=lam, seed=s["seed"], id_bal=s.get("id_bal"),
            erm_ref="x4 lam0 shift100 mean (RESULTS.json)", erm_id=c["id_bal"]["mean"] if lam == 0 else 0.3617,
            v1=s.get("v1"), degraded=bool((s.get("id_bal") or 1) < 0.25), ckpt_exists=("checkpoints/r11_x4/%s/last.ckpt" % tag),
            source_file="results/paperB/r11/x4/RESULTS.json cell %s" % key, maxz=mx, note="excluded by WO-25: BCN->HAM does not count"))
# --- R13: per-run summaries ---
for f in sorted((ROOT / "r13_pair2/runs").glob("*/summary.json")):
    d = json.load(open(f)); m = d["metrics"]; lk = m.get("leakage_v1_milk_heldout", {})
    fd = Path(d.get("features", ""))
    mx = maxz(fd, "isic_train") if fd.exists() else None
    rows.append(dict(pair="DERM12345->MILK10k-clinical (R13)", arm=d["prior"], lam=d["lambda_adv"], seed=d["seed"],
        id_bal=m.get("id", {}).get("bal_acc"), erm_ref="R13 lambda0 baseline (same pair)", erm_id=0.4726,
        v1=lk.get("bal_acc_mean"), degraded=bool((m.get("id", {}).get("bal_acc") or 1) < 0.25),
        ckpt_exists=d.get("primary_checkpoint"), source_file="results/paperB/r13_pair2/runs/%s/summary.json" % d["tag"],
        maxz=mx, note="target lesion-disjoint only (no patient id); prior0 not run (STOPPED)"))
# --- R14: CELLS.json (branch paperb/r14-pair3, same working tree) ---
cells = json.load(open("/tmp/r14_cells.json"))["cells"]
for key, c in cells.items():
    lam = float(key.split("_")[0].replace("ladv", "")); prior = key.split("_", 1)[1]
    for seed, s in (c.get("per_seed") or {}).items():
        tag = s["tag"]; fd = ROOT / "r14_pair3/features" / tag
        mx = maxz(fd, "isic_train") if fd.exists() else None
        rows.append(dict(pair="ISIC2019->MILK10k-dermoscopic (R14)", arm=prior, lam=lam, seed=int(seed),
            id_bal=s.get("id_bal"), erm_ref="R14 ladv0_prior100 mean (CELLS.json)", erm_id=0.4721,
            v1=s.get("V1"), degraded=bool(s.get("degraded")), ckpt_exists="checkpoints/r14_pair3/%s/last.ckpt" % tag,
            source_file="results/paperB/r14_pair3/CELLS.json cell %s (branch paperb/r14-pair3)" % key, maxz=mx, note=""))
# --- WO17 single-encoder (main pair; screen) ---
import csv as _csv
for r in _csv.DictReader(open(os.path.expanduser("~/midl_rev/wo17/screen.csv"))):
    if r["status"] != "ok": continue
    rows.append(dict(pair="ISIC->PAD (main pair, WO-17 single-encoder screen)", arm="isic-mix (no prior arms)", lam=2, seed=42,
        id_bal=float(r["id_bal"]), erm_ref="main pair ERM 0.558 (WO-25 text)", erm_id=0.558, v1=float(r["v1"]),
        degraded=False, ckpt_exists="ckpt/screen/screen/%s/last.ckpt" % r["tag"],
        source_file="~/midl_rev/wo17/screen.csv row %s" % r["name"], maxz=None,
        note="screen is d1 eval only, not a result; stage2 job 82530 pending at inventory"))
OF = ["pair", "arm", "lam", "seed", "id_bal", "erm_ref", "erm_id", "v1", "degraded", "ckpt_exists", "source_file", "maxz", "note"]
with open(OUT / "pair_inventory.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=OF); w.writeheader(); w.writerows(rows)
print("rows:", len(rows))
