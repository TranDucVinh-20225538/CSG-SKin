#!/usr/bin/env python
"""WO-02: seed-level intervals for every cell of Tables 1, 2, 9, 11, 13 (paper B, DANN).

Per-seed AUROCs come from saved run files. Where a per-seed value is not saved in a
table (MED-NODE / SD-198 / SCIN of the Table 1 sweep) it is recomputed from the saved
features_last/*.npz with the same class-conditional Mahalanobis as r5_common.
Printed values (mean, sd, bracket, k/n, verdict) are read from paper_b.tex.
Nothing in the repo is edited.
"""
import csv
import glob
import json
import math
import os
import re
import sys
import zlib
from collections import defaultdict

import numpy as np
from scipy import stats

REPO = "/data2/cmdir/home/toandq/CSG-Skin-paperB"
RES = REPO + "/results/paperB"
OUT = os.path.expanduser("~/midl_rev/wo02")
TEX = REPO + "/paper/midl/paper_b.tex"
NDRAW = 2000
RNG0 = 20261203
SETS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
UNIT = {"pad_heldout": "patient", "fitzpatrick17k": "near-dup cluster", "mednode": "image",
        "sd198": "near-dup cluster", "scin": "case"}
MC = "_mahalanobis_classcond"


# ---------------------------------------------------------------- tex parsing
tex = open(TEX, encoding="utf-8").read()


def table_rows(label):
    i = tex.index("\\label{%s}" % label)
    j = tex.index("\\end{tabular}", i)
    k = tex.index("\\begin{tabular}", i)
    body = tex[k:j]
    body = body.split("\\midrule", 1)[1] if "\\midrule" in body else body
    rows = []
    for ln in re.split(r"\\\\", body):
        ln = ln.strip()
        if not ln or ln.startswith("\\bottomrule") or ln.startswith("\\multicolumn"):
            ln = ln.replace("\\bottomrule", "").strip()
            if not ln or ln.startswith("\\multicolumn"):
                continue
        ln = ln.replace("\\midrule", "").replace("\\bottomrule", "").strip()
        if not ln:
            continue
        rows.append([c.strip() for c in ln.split("&")])
    return rows


FLOAT = r"-?\d+\.\d+"


def nums(s):
    return [float(x) for x in re.findall(FLOAT, s)]


def setname(s):
    for n in SETS:
        if n.replace("_", "") in s.replace("\\_", "").replace("_", "").replace("\\detokenize{", "").replace("}", "").replace("\\texttt{", "").lower().replace("-", ""):
            return n
    s2 = s.lower().replace("-", "").replace("\\", "").replace("{", "").replace("}", "")
    if "fitz" in s2:
        return "fitzpatrick17k"
    if "mednode" in s2:
        return "mednode"
    if "sd198" in s2:
        return "sd198"
    if "scin" in s2:
        return "scin"
    if "padheldout" in s2 or "pad_heldout" in s2:
        return "pad_heldout"
    return None


# ---------------------------------------------------------------- mahalanobis from npz
def fast_auroc(sid, sood):
    s = np.sort(np.asarray(sid, dtype=np.float64))
    o = np.asarray(sood, dtype=np.float64)
    L = np.searchsorted(s, o, side="left")
    R = np.searchsorted(s, o, side="right")
    return float(0.5 * (L + R).sum() / (len(s) * len(o)))


def maha_auroc(fdir, ood, key="z_lesion_norm", eps=1e-3, ncls=8):
    tr = np.load(fdir + "/isic_train.npz", allow_pickle=True)
    te = np.load(fdir + "/isic_test.npz", allow_pickle=True)
    oo = np.load(fdir + "/%s.npz" % ood, allow_pickle=True)
    z = np.asarray(tr[key], dtype=np.float64)
    y = np.asarray(tr["labels"], dtype=int)
    mu = np.stack([z[y == c].mean(0) for c in range(ncls)])
    cen = z - mu[y]
    cov = cen.T @ cen / len(z) + eps * np.eye(z.shape[1])
    P = np.linalg.inv(cov)

    def d2(Z):
        Z = np.asarray(Z, dtype=np.float64)
        zp = Z @ P
        a = np.einsum("nd,nd->n", zp, Z)
        mp = mu @ P
        b = np.einsum("cd,cd->c", mp, mu)
        return np.maximum(a[:, None] + b[None, :] - 2.0 * (zp @ mu.T), 0.0).min(1)

    return fast_auroc(d2(te[key]), d2(oo[key]))


# ---------------------------------------------------------------- stats
def seed_stats(vals, cid):
    v = np.asarray(vals, dtype=float)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    tcrit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    half = tcrit * sd / math.sqrt(n) if n > 1 else float("nan")
    rng = np.random.default_rng(zlib.crc32(cid.encode()) ^ RNG0)
    idx = rng.integers(0, n, size=(NDRAW, n))
    bm = v[idx].mean(1)
    return dict(n=n, mean=m, sd=sd, vmin=float(v.min()), vmax=float(v.max()),
                t_lo=m - half, t_hi=m + half,
                boot_lo=float(np.percentile(bm, 2.5)), boot_hi=float(np.percentile(bm, 97.5)))


def r3(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else "%.4f" % x


def half_up3(x):
    return math.floor(x * 1000 + 0.5 + 1e-9) / 1000.0


# ---------------------------------------------------------------- per-seed data
import pandas as pd  # noqa: E402

per_seed = {}   # (recipe, set, lam_str, shift_str) -> {seed: value}
extra = {}      # id_bal etc.


def put(recipe, sset, lam, shift, seed, v):
    per_seed.setdefault((recipe, sset, lam, shift), {})[int(seed)] = float(v)


def lamstr(x):
    x = float(x)
    return ("%g" % x)


# main recipe, last checkpoint (Table 1 sweep) -- saved csv for pad/fitz, npz for the rest
t1 = pd.read_csv(RES + "/r5/t1last/summary.csv")
t1 = t1[t1.checkpoint == "last"]
idbal_t1 = {}
for _, r in t1.iterrows():
    L = lamstr(r["lambda"])
    put("main", "pad_heldout", L, "100", r["seed"], r["pad_heldout_mahalanobis_classcond"])
    put("main", "fitzpatrick17k", L, "100", r["seed"], r["fitzpatrick17k_mahalanobis_classcond"])
    idbal_t1[(L, int(r["seed"]))] = float(r["id_bal_acc"])
recomp_rows = []
for _, r in t1.iterrows():
    L = lamstr(r["lambda"])
    tag = "runB_orth1_ladv%s_s%d" % (L.replace(".", "p"), int(r["seed"]))
    fd = RES + "/r5/t1last/features_last/" + tag
    for s in ["mednode", "sd198", "scin"]:
        v = maha_auroc(fd, s)
        put("main", s, L, "100", r["seed"], v)
        recomp_rows.append((tag, s, v))
    # sanity: recompute pad/fitz too and compare with the saved csv
    for s in ["pad_heldout", "fitzpatrick17k"]:
        v = maha_auroc(fd, s)
        recomp_rows.append((tag, s, v))
        saved = per_seed[("main", s, L, "100")][int(r["seed"])]
        if abs(v - saved) > 5e-5:
            print("WARN recompute differs", tag, s, v, saved)
with open(OUT + "/t1last_recomputed_per_run.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "set", "maha_auroc_recomputed_from_npz"])
    for row in recomp_rows:
        w.writerow([row[0], row[1], "%.6f" % row[2]])

# A4 (last.ckpt), lambda 0, 0.5, 2
p8 = pd.read_csv(RES + "/r5/p8/summary.csv")
for _, r in p8[p8.cell == "A4 (last.ckpt)"].iterrows():
    for s in SETS:
        put("A4", s, lamstr(r["lambda"]), "100", r["seed"], r[s + MC])

# DINOv2-S/14 dual encoder (r7/t1)
bt = json.load(open(RES + "/r7/t1/BOOTSTRAP.json"))
for lam in (0, 2):
    d = bt["dual dinov2_vits14|lam%d" % lam]
    for s in SETS:
        for sd_, pv in d[s]["mahalanobis_classcond"]["per_seed"].items():
            put("DINOv2", s, str(lam), "100", sd_, pv["point"])

# Table 3 / 11: r6/r1/cur
r1 = pd.read_csv(RES + "/r6/r1/cur/summary.csv")
r1 = r1[r1.cell.isin(["shift 0%", "shift 50%", "shift 100%", "λ=0 baseline (shift 100%)"])]
degraded = []
for _, r in r1.iterrows():
    if r["id_bal"] < 0.25:
        degraded.append((r["cell"], lamstr(r["lambda"]), int(r["seed"]), float(r["id_bal"])))
        continue
    sh = "100" if "100" in r["cell"] else ("50" if "50" in r["cell"] else "0")
    for s in SETS:
        put("R1", s, lamstr(r["lambda"]), sh, r["seed"], r[s + MC])

# Table 13: six-class control runs (r9/e1)
six_runs = sorted(glob.glob(RES + "/r9/e1/runs/*/summary.json"))
for p in six_runs:
    d = json.load(open(p))
    m = d.get("metrics", d)
    lam = lamstr(d.get("lambda_adv", m.get("lambda_adv")))
    seed = d["seed"]
    for s in SETS:
        put("six", s, lam, "six", seed, m["ood"][s]["mahalanobis_classcond"])

# ---------------------------------------------------------------- printed values from tex
printed = []   # dict(table, recipe, set, lam, shift, pmean, psd, plo, phi, pk, pn, pmet)


def split_ms(c):
    n = nums(c)
    return (n[0], n[1]) if len(n) >= 2 else ((n[0], None) if n else (None, None))


def kn(c):
    m = re.search(r"(\d)\s*/\s*(\d)", c)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


# Table 1 (dial): pad_heldout, fitz
for r in table_rows("tab:dial"):
    L = ("%g" % float(r[0]))
    for s, ci, ki in (("pad_heldout", 3, 4), ("fitzpatrick17k", 5, 6)):
        m, sd = split_ms(r[ci])
        k, n = kn(r[ki])
        printed.append(dict(table="T1", recipe="main", set=s, lam=L, shift="100", pmean=m, psd=sd, plo=None, phi=None,
                            pk=k, pn=n, pmet="mathbf" in r[ci]))
# Table 9 (dialrest)
for r in table_rows("tab:dialrest"):
    L = ("%g" % float(r[0]))
    for s, ci, ki in (("mednode", 1, 2), ("sd198", 3, 4), ("scin", 5, 6)):
        m, sd = split_ms(r[ci])
        k, n = kn(r[ki])
        printed.append(dict(table="T9", recipe="main", set=s, lam=L, shift="100", pmean=m, psd=sd, plo=None, phi=None,
                            pk=k, pn=n, pmet="mathbf" in r[ci]))
# Table 2 (unseen)
for r in table_rows("tab:unseen"):
    if len(r) < 6:
        continue
    rec = r[0].strip()
    rec = {"main": "main", "A4": "A4", "DINOv2": "DINOv2"}.get(rec)
    if rec is None:
        continue
    s = setname(r[1])
    n0 = nums(r[2])
    n2 = nums(r[3])
    k, n = kn(r[4])
    printed.append(dict(table="T2", recipe=rec, set=s, lam="0", shift="100", pmean=n0[0], psd=None, plo=None, phi=None,
                        pk=None, pn=None, pmet=None))
    printed.append(dict(table="T2", recipe=rec, set=s, lam="2", shift="100", pmean=n2[0], psd=None, plo=n2[1], phi=n2[2],
                        pk=k, pn=n, pmet=r[5].strip().startswith("yes")))
# Table 11 (shiftfull)
for r in table_rows("tab:shiftfull"):
    if len(r) < 7:
        continue
    s = setname(r[0])
    sh = re.search(r"(\d+)", r[1]).group(1)
    lam = "%g" % float(r[2])
    m, sd = split_ms(r[3].replace("\\,", "").replace("\\pm", "±"))
    br = nums(r[4])
    k, n = kn(r[5])
    printed.append(dict(table="T11", recipe="R1", set=s, lam=lam, shift=sh, pmean=m, psd=sd, plo=br[0], phi=br[1],
                        pk=k, pn=n, pmet=r[6].strip().startswith("met")))
# Table 13 (sixclass)
for r in table_rows("tab:sixclass"):
    if len(r) < 6:
        continue
    lam = "%g" % float(r[0])
    s = setname(r[1])
    m, sd = split_ms(r[2])
    printed.append(dict(table="T13", recipe="six", set=s, lam=lam, shift="six", pmean=m, psd=sd, plo=None, phi=None,
                        pk=None, pn=None, pmet=None))

# Table 3 (shift): means only; same runs as Table 11
for r in table_rows("tab:shift"):
    if len(r) < 8:
        continue
    lam = "%g" % float(r[0])
    sh = "100" if "--" in r[1] else re.search(r"(\d+)", r[1]).group(1)
    for s, ci in (("pad_heldout", 3), ("fitzpatrick17k", 4), ("mednode", 5), ("sd198", 6), ("scin", 7)):
        printed.append(dict(table="T3", recipe="R1", set=s, lam=lam, shift=sh, pmean=nums(r[ci])[0], psd=None, plo=None, phi=None,
                            pk=None, pn=None, pmet=None))

# ---------------------------------------------------------------- build cells
cells = []
for p in printed:
    key = (p["recipe"], p["set"], p["lam"], p["shift"])
    vals = per_seed.get(key)
    cid = "|".join([p["table"]] + list(key))
    row = dict(table=p["table"], set=p["set"], recipe=p["recipe"], lam=p["lam"], shift=p["shift"],
               paper_mean=p["pmean"], paper_sd=p["psd"], paper_lo=p["plo"], paper_hi=p["phi"],
               k_over_n="" if p["pk"] is None else "%d/%d" % (p["pk"], p["pn"]),
               inverted_paper="" if p["pmet"] is None else ("yes" if p["pmet"] else "no"))
    if not vals:
        row.update(n=0, status="not run / no per-seed file")
        cells.append(row)
        continue
    st = seed_stats(list(vals.values()), cid)
    seeds = sorted(vals)
    row.update(n=st["n"], seeds=" ".join(map(str, seeds)), mean=st["mean"], sd=st["sd"], vmin=st["vmin"], vmax=st["vmax"],
               t_lo=st["t_lo"], t_hi=st["t_hi"], boot_lo=st["boot_lo"], boot_hi=st["boot_hi"])
    row["inverted_seed"] = "yes" if st["t_hi"] < 0.5 else "no"
    row["inverted_seed_boot"] = "yes" if st["boot_hi"] < 0.5 else "no"
    row["mean_matches_print"] = ("" if p["pmean"] is None else
                                 ("ok" if abs(half_up3(st["mean"]) - p["pmean"]) < 6e-4 else "DIFF %.4f" % st["mean"]))
    row["sd_matches_print"] = ("" if p["psd"] is None else
                               ("ok" if abs(half_up3(st["sd"]) - p["psd"]) < 6e-4 else "DIFF %.4f" % st["sd"]))
    if p["plo"] is not None and p["pmean"] is not None:
        # is the printed bracket just mean +/- sd of the seeds?
        eq = abs(st["mean"] - st["sd"] - p["plo"]) < 1.1e-3 and abs(st["mean"] + st["sd"] - p["phi"]) < 1.1e-3
        row["bracket_is_mean_pm_sd"] = "yes" if eq else "no"
    row["unit_ood_in_paper"] = UNIT.get(p["set"], "")
    cells.append(row)

cols = ["table", "set", "recipe", "lam", "shift", "n", "seeds", "mean", "sd", "vmin", "vmax", "t_lo", "t_hi", "boot_lo", "boot_hi",
        "paper_mean", "paper_sd", "paper_lo", "paper_hi", "k_over_n", "inverted_paper", "inverted_seed", "inverted_seed_boot",
        "mean_matches_print", "sd_matches_print", "bracket_is_mean_pm_sd", "unit_ood_in_paper", "status"]
with open(OUT + "/cells_seed_ci.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in cells:
        rr = dict(r)
        for c in ("mean", "sd", "vmin", "vmax", "t_lo", "t_hi", "boot_lo", "boot_hi"):
            if c in rr:
                rr[c] = r3(rr[c])
        w.writerow(rr)

changes = [r for r in cells if r.get("inverted_paper") and r.get("inverted_seed") and
           (r["inverted_paper"] != r["inverted_seed"] or r["inverted_paper"] != r["inverted_seed_boot"])]
with open(OUT + "/verdict_changes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in changes:
        rr = dict(r)
        for c in ("mean", "sd", "vmin", "vmax", "t_lo", "t_hi", "boot_lo", "boot_hi"):
            rr[c] = r3(rr[c])
        w.writerow(rr)

# ---------------------------------------------------------------- abstract numbers
def paired(a, b, cid):
    """b minus a, paired by seed, percentile bootstrap over seeds"""
    seeds = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in seeds])
    rng = np.random.default_rng(zlib.crc32(cid.encode()) ^ RNG0)
    idx = rng.integers(0, len(d), size=(NDRAW, len(d)))
    bm = d[idx].mean(1)
    n = len(d)
    t = stats.t.ppf(0.975, n - 1)
    half = t * d.std(ddof=1) / math.sqrt(n)
    return dict(seeds=seeds, n=n, per_seed_diff=[float(x) for x in d], mean=float(d.mean()), sd=float(d.std(ddof=1)),
                boot_lo=float(np.percentile(bm, 2.5)), boot_hi=float(np.percentile(bm, 97.5)),
                t_lo=float(d.mean() - half), t_hi=float(d.mean() + half))


ab = {"rng_base": RNG0, "n_draws": NDRAW}
lam2 = per_seed[("main", "pad_heldout", "2", "100")]
ab["pad_heldout_lam2_mean_seed_level"] = seed_stats(list(lam2.values()), "abstract|pad|2")
ab["pad_heldout_lam2_mean_seed_level"]["printed_bracket"] = [0.358, 0.404]
ab["pad_heldout_lam2_mean_seed_level"]["note"] = "printed [0.358, 0.404] equals mean -/+ sd (seed s.d.), not a CI"
for s in ("fitzpatrick17k", "mednode", "sd198"):
    ab["%s_lam2_mean_seed_level" % s] = seed_stats(list(per_seed[("main", s, "2", "100")].values()), "abstract|%s|2" % s)
ab["paired_effb3_lam2_minus_lam0"] = {}
for s in ("pad_heldout", "fitzpatrick17k"):
    ab["paired_effb3_lam2_minus_lam0"][s] = paired(per_seed[("main", s, "0", "100")], per_seed[("main", s, "2", "100")], "paired|effb3|" + s)
ab["paired_effb3_lam2_minus_lam0"]["id_bal_acc"] = paired(
    {s: idbal_t1[("0", s)] for s in (42, 52, 62, 72, 82)}, {s: idbal_t1[("2", s)] for s in (42, 52, 62, 72, 82)}, "paired|effb3|idbal")
ab["paired_dinov2_dual_lam2_minus_lam0"] = {}
for s in SETS[:4]:
    ab["paired_dinov2_dual_lam2_minus_lam0"][s] = paired(per_seed[("DINOv2", s, "0", "100")], per_seed[("DINOv2", s, "2", "100")], "paired|dino|" + s)
ab["printed_in_paper_(r7_number_store_d4)"] = json.load(open(RES + "/r7/r7_number_store.json"))["d4"]
json.dump(ab, open(OUT + "/abstract_numbers.json", "w"), indent=1)

json.dump({"degraded_runs_excluded": degraded}, open(OUT + "/degraded_excluded.json", "w"), indent=1)
print("cells", len(cells), "changes", len(changes), "degraded", degraded)
print("no per-seed:", [c for c in cells if c.get("n") == 0][:5])


# ---------------------------------------------------------------- step 5: what is each Table 2 bracket?
saved_ci = {}   # (recipe,set) -> list of (unit, lo, hi, source)
bj = json.load(open(RES + "/r5/t1last/BOOTSTRAP.json"))
for s in ("pad_heldout", "fitzpatrick17k"):
    e = bj["2|last|%s" % s]
    m = e["mahalanobis_classcond"]
    saved_ci.setdefault(("main", s), []).append((e["unit_ood"], m["ci_lo"], m["ci_hi"], "r5/t1last/BOOTSTRAP.json 2|last|%s" % s))
ub = pd.read_csv(RES + "/r5/t1last/UNSEEN_bootstrap.csv")
for _, r in ub[ub["lambda"] == 2.0].iterrows():
    saved_ci.setdefault(("main", r["ood"]), []).append((r["unit"], r["ci_lo"], r["ci_hi"], "r5/t1last/UNSEEN_bootstrap.csv"))
b3 = json.load(open(RES + "/r10b/B3_a4_ci.json"))
for r in b3["rows"]:
    if r["lambda"] == 2.0:
        saved_ci.setdefault(("A4", r["set"]), []).append((r["unit_ood"], r["ci"][0], r["ci"][1], "r10b/B3_a4_ci.json"))
for s in SETS:
    m = bt["dual dinov2_vits14|lam2"][s]["mahalanobis_classcond"]
    saved_ci.setdefault(("DINOv2", s), []).append(("pooled (r7 bootstrap)", m["pooled_ci"][0], m["pooled_ci"][1],
                                                  "r7/t1/BOOTSTRAP.json dual dinov2_vits14|lam2"))
rows5 = []
for r in cells:
    if r["table"] != "T2" or r["lam"] != "2":
        continue
    lo, hi = r["paper_lo"], r["paper_hi"]
    kind = "unmatched"
    src = ""
    for unit, a, b, s_ in saved_ci.get((r["recipe"], r["set"]), []):
        if abs(a - lo) < 1.1e-3 and abs(b - hi) < 1.1e-3:
            kind = "resampling interval of the seed mean, unit: %s" % unit if kind == "unmatched" else kind + " | also equals unit: %s" % unit
            src = s_ if not src else src + "; " + s_
    if abs(r["mean"] - r["sd"] - lo) < 1.1e-3 and abs(r["mean"] + r["sd"] - hi) < 1.1e-3:
        kind += " | ALSO equals mean -/+ seed s.d. at 3 decimals" if kind != "unmatched" else "mean +/- seed s.d."
    rows5.append(dict(recipe=r["recipe"], set=r["set"], mean="%.4f" % r["mean"], sd="%.4f" % r["sd"], printed_lo=lo, printed_hi=hi,
                      bracket_is=kind, source=src))
with open(OUT + "/table2_bracket_type.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows5[0]))
    w.writeheader()
    w.writerows(rows5)
for r in rows5:
    print(r["recipe"], r["set"], r["printed_lo"], r["printed_hi"], "->", r["bracket_is"])
