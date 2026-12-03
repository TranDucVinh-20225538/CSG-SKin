#!/usr/bin/env python
"""WO-21 steps 3-4 from inventory.csv (rules in PRECOMMIT.md)."""
import math, os, sys
import numpy as np, pandas as pd
from scipy import stats
OUT = os.path.expanduser("~/midl_rev/wo21")
G = [42, 52, 62, 72, 82]
PANELS = ["fitzpatrick17k", "mednode", "sd198", "pad_heldout", "scin"]
NAME = {"fitzpatrick17k": "Fitzpatrick17k", "mednode": "MED-NODE", "sd198": "SD-198", "pad_heldout": "pad_heldout (aligned)", "scin": "SCIN"}
inv = pd.read_csv(OUT + "/inventory.csv")
inv["rejected"] = inv["rejected"].fillna("")
use = inv[(inv.rejected == "") & (inv.degraded == False)].copy()

def tci(v):
    v = np.asarray(v, float); n = len(v); m = v.mean(); sd = v.std(ddof=1) if n > 1 else float("nan")
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return m, sd, m - h, m + h

def cell(fam, prior, lam, seeds=None):
    x = use[(use.family == fam) & (use.prior == prior) & (np.isclose(use.lam, lam))]
    if seeds is not None: x = x[x.seed.isin(seeds)]
    return x.sort_values("seed")

def arm_row(x, label, extra=None):
    r = dict(cell=label, n=len(x), seeds=" ".join(map(str, x.seed)))
    for k, c in (("id_bal", "id_bal"), ("c_within", "leak_c_withinclass"), ("a_unweighted_context", "leak_a_unweighted"), ("b_classbal_context", "leak_b_classbal")):
        m, sd, lo, hi = tci(x[c]); r[k + "_mean"] = m; r[k + "_sd"] = sd
    for p in PANELS:
        for kind in ("pooled", "macro"):
            m, sd, lo, hi = tci(x["%s_%s" % (p, kind)])
            r.update({"%s_%s_mean" % (p, kind): m, "%s_%s_sd" % (p, kind): sd, "%s_%s_tlo" % (p, kind): lo, "%s_%s_thi" % (p, kind): hi,
                      "%s_%s_inverted" % (p, kind): bool(hi < 0.5)})
    if extra: r.update(extra)
    return r

# ---------------- slice 1
rows = []
excl = inv[(inv.rejected != "") | (inv.degraded == True)][["family", "tag", "rejected", "degraded", "id_bal"]]
for lam in (0.0, 0.5, 2.0):
    x = cell("r12", "prior100", lam, G)
    rows.append(arm_row(x, "r12 prior100 lam=%g" % lam, dict(grid="G=42,52,62,72,82", role="slice1 primary")))
for lam in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
    x = use[(use.family == "t1") & np.isclose(use.lam, lam)].sort_values("seed")
    rows.append(arm_row(x, "Table1 sweep lam=%g" % lam, dict(grid="own grid (see seeds)", role="supplement, not paired")))
pd.DataFrame(rows).to_csv(OUT + "/slice1.csv", index=False, float_format="%.4f")

# ---------------- slice 2
BAND = 0.02
pairs = []
for lam0 in (0.5, 2.0):
    for lam1 in (0.5, 2.0):
        pairs.append(("r12", "prior0", lam0, "prior100", lam1))
for lam1 in (0.5, 2.0):
    pairs.append(("r1", "shift0", 2.0, "shift100", lam1))
s2 = []; contrasts = []
for fam, p0, l0, p1, l1 in pairs:
    a = cell(fam, p0, l0); b = cell(fam, p1, l1)
    common = sorted(set(a.seed) & set(b.seed))
    a = a[a.seed.isin(common)]; b = b[b.seed.isin(common)]
    if len(common) < 4:
        s2.append(dict(family=fam, arm0="%s lam=%g" % (p0, l0), arm1="%s lam=%g" % (p1, l1), n_seeds=len(common), status="not evaluable (<4 seeds)")); continue
    c0, c1 = a.leak_c_withinclass.mean(), b.leak_c_withinclass.mean()
    d = c0 - c1
    row = dict(family=fam, arm0="%s lam=%g" % (p0, l0), arm1="%s lam=%g" % (p1, l1), seeds=" ".join(map(str, common)), n_seeds=len(common), c_arm0=c0, c_arm1=c1, c_diff=d,
               band=BAND, in_band=bool(abs(d) <= BAND), status="in band" if abs(d) <= BAND else "outside band: no AUROC contrast reported")
    s2.append(row)
    if abs(d) <= BAND:
        for p in PANELS:
            for kind in ("pooled", "macro"):
                dd = a["%s_%s" % (p, kind)].to_numpy() - b["%s_%s" % (p, kind)].to_numpy()
                m, sd, lo, hi = tci(dd)
                contrasts.append(dict(family=fam, arm0=row["arm0"], arm1=row["arm1"], panel=p, kind=kind, diff_prior0_minus_prior100=m, sd=sd, t_lo=lo, t_hi=hi, n_pos=int((dd > 0).sum()), n=len(dd)))
pd.DataFrame(s2).to_csv(OUT + "/slice2.csv", index=False, float_format="%.4f")
if contrasts: pd.DataFrame(contrasts).to_csv(OUT + "/slice2_contrasts.csv", index=False, float_format="%.4f")
# leakage ladder of all cells on their grids, for the report
lad = use.groupby(["family", "prior", "lam"]).agg(n=("seed", "count"), seeds=("seed", lambda s: " ".join(map(str, sorted(s)))), c_mean=("leak_c_withinclass", "mean"), c_sd=("leak_c_withinclass", "std"),
                                                  a_ctx=("leak_a_unweighted", "mean"), b_ctx=("leak_b_classbal", "mean"), id_bal=("id_bal", "mean")).reset_index()
lad.to_csv(OUT + "/leakage_ladder.csv", index=False, float_format="%.4f")
excl.to_csv(OUT + "/excluded_runs.csv", index=False)
print(lad.round(4).to_string()); print(pd.DataFrame(s2).round(4).to_string()); print(excl.to_string())
