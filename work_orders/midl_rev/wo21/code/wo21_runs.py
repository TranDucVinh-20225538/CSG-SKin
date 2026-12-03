#!/usr/bin/env python
"""WO-21 step 1: per-run table (inventory) from saved last-checkpoint features. Held-out leakage (a)(b)(c) with the repo class-aware probe code,
pooled and class-macro Mahalanobis AUROC on every panel (same Maha/auroc code as WO-07), ID balanced accuracy, feature hygiene (NaN, max|z| > 1000)."""
import glob, json, os, re, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0, "/data2/cmdir/home/toandq/CSG-Skin-paperB/scripts")
sys.path.insert(0, os.path.expanduser("~/midl_rev/wo07"))
import r6_class_aware_heldout_probes as CA
from wo07 import auroc, Maha
RES = "/data2/cmdir/home/toandq/CSG-Skin-paperB/results/paperB"
OUT = os.path.expanduser("~/midl_rev/wo21")
PANELS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
NEED = ["isic_train", "isic_test", "pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]

def lam_of(s): return float(s.replace("p", "."))
cells = []  # family, protocol, lam, prior, seed, root, tag
for d in sorted(glob.glob(RES + "/r12_reweight/features/A_*")):
    t = os.path.basename(d); m = re.fullmatch(r"A_ladv([0-9p]+)_(prior\d+|baseline)_s(\d+)", t)
    if not m: continue
    lam, pr, s = lam_of(m.group(1)), m.group(2), int(m.group(3))
    if pr == "baseline": pr = "prior100"      # lambda 0: plain DANN, prior irrelevant (r12 convention)
    cells.append(("r12", "fixed-image reweight", lam, pr, s, RES + "/r12_reweight/features", t))
for d in sorted(glob.glob(RES + "/r6/r1/cur/features/r1_cur_shift*")):
    t = os.path.basename(d); m = re.fullmatch(r"r1_cur_shift(\d+)_ladv([0-9p]+)_s(\d+)", t)
    if m: cells.append(("r1", "resampling", lam_of(m.group(2)), "shift" + m.group(1), int(m.group(3)), RES + "/r6/r1/cur/features", t))
for d in sorted(glob.glob(RES + "/r5/t1last/features_last/runB_orth1_ladv*")):
    t = os.path.basename(d); m = re.fullmatch(r"runB_orth1_ladv([0-9p]+)_s(\d+)", t)
    if m: cells.append(("t1", "Table 1 sweep", lam_of(m.group(1)), "isic-mix", int(m.group(2)), RES + "/r5/t1last/features_last", t))
print(len(cells), "cells", flush=True)
cache = OUT + "/per_run_cache.jsonl"
done = {}
if os.path.exists(cache):
    for l in open(cache): r = json.loads(l); done[(r["family"], r["tag"])] = r
rows = []
for fam, proto, lam, pr, s, root, tag in cells:
    if (fam, tag) in done: rows.append(done[(fam, tag)]); continue
    t0 = time.time(); fd = root + "/" + tag
    r = dict(family=fam, protocol=proto, lam=lam, prior=pr, seed=s, tag=tag, feat_dir=fd)
    bad = []
    for n in NEED:
        p = "%s/%s.npz" % (fd, n)
        if not os.path.exists(p): bad.append("%s missing" % n); continue
        z = np.load(p)["z_lesion_norm"].astype(float)
        if not np.isfinite(z).all(): bad.append("%s NaN" % n)
        elif np.abs(z).max() > 1000: bad.append("%s max|z|=%.3g" % (n, np.abs(z).max()))
    r["rejected"] = "; ".join(bad)
    if not bad:
        te = np.load(fd + "/isic_test.npz")
        r["id_bal"] = float(balanced_accuracy_score(te["labels"].astype(int), te["logits"].argmax(1)))
        r["degraded"] = bool(r["id_bal"] < 0.25)
        an = CA.analyse_run(__import__("pathlib").Path(root), tag)
        r["leak_a_unweighted"] = an["unweighted_a"]["bal_acc_mean"]; r["leak_b_classbal"] = an["class_balanced_b"]["bal_acc_mean"]
        r["leak_c_withinclass"] = an["within_class_c"]["bal_acc_mean"]; r["c_classes"] = an["within_class_c"]["n_eligible_classes"]
        M = Maha(fd); sid, yid, _ = M.score("isic_test")
        for p in PANELS:
            so, _, _ = M.score(p)
            r[p + "_pooled"] = auroc(sid, so)
            r[p + "_macro"] = float(np.mean([auroc(sid[yid == c], so) for c in range(8) if (yid == c).any()]))
    r["secs"] = round(time.time() - t0, 1)
    open(cache, "a").write(json.dumps(r) + "\n"); rows.append(r)
    print(fam, tag, r.get("id_bal"), r.get("leak_c_withinclass"), r["rejected"], r["secs"], flush=True)
pd.DataFrame(rows).to_csv(OUT + "/inventory.csv", index=False, float_format="%.6f")
