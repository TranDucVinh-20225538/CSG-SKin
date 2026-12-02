#!/usr/bin/env python
"""WO-08: label-shift contrasts paired by seed, six-cell regression, run-to-run noise. Reads saved per-seed results only."""
import json, math, os, zlib
import numpy as np
import pandas as pd
from scipy import stats

REPO = "/data2/cmdir/home/toandq/CSG-Skin-paperB"
RES = REPO + "/results/paperB"
OUT = os.path.expanduser("~/midl_rev/wo08")
SETS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
MC = "_mahalanobis_classcond"
NDRAW = 2000
RNG0 = 20261203


def rng_for(cid):
    return np.random.default_rng(zlib.crc32(cid.encode()) ^ RNG0)


r1 = pd.read_csv(RES + "/r6/r1/cur/summary.csv")
r1["lam"] = r1["lambda"].map(lambda x: "%g" % x)
r1c = r1[r1.cell.isin(["shift 0%", "shift 50%", "shift 100%"])].copy()
r1c["shift"] = r1c.cell.str.extract(r"(\d+)").astype(int)
r1c["degraded"] = r1c.id_bal < 0.25
deg = r1c[r1c.degraded][["cell", "lam", "seed", "id_bal"]]
r1c = r1c[~r1c.degraded]


def vals(lam, shift, s):
    x = r1c[(r1c.lam == lam) & (r1c["shift"] == shift)]
    return {int(a): float(b) for a, b in zip(x.seed, x[s + MC])}


def boot_pair(d, cid):
    d = np.asarray(d, float)
    idx = rng_for(cid).integers(0, len(d), size=(NDRAW, len(d)))
    bm = d[idx].mean(1)
    return float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


# ------------------------------------------------------------- step 1: paired contrasts
rows = []
for lam in ("0.5", "2"):
    for s in SETS:
        for (a, b) in ((0, 100), (0, 50), (50, 100)):
            A, B = vals(lam, a, s), vals(lam, b, s)
            both = sorted(set(A) & set(B))
            d = np.array([A[k] - B[k] for k in both])
            lo, hi = boot_pair(d, "pair|%s|%s|%d-%d" % (lam, s, a, b))
            n = len(d); t = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
            rows.append(dict(lam=lam, set=s, contrast="shift %d - shift %d" % (a, b), seeds_paired=" ".join(map(str, both)), n_pairs=n,
                             paired_mean=d.mean(), paired_sd=d.std(ddof=1), paired_boot_lo=lo, paired_boot_hi=hi,
                             paired_t_lo=d.mean() - t, paired_t_hi=d.mean() + t,
                             seeds_A=" ".join(map(str, sorted(A))), n_A=len(A), mean_A=np.mean(list(A.values())),
                             seeds_B=" ".join(map(str, sorted(B))), n_B=len(B), mean_B=np.mean(list(B.values())),
                             diff_of_table_means=np.mean(list(A.values())) - np.mean(list(B.values())),
                             per_seed_A=" ".join("%d:%.4f" % (k, A[k]) for k in sorted(A)),
                             per_seed_B=" ".join("%d:%.4f" % (k, B[k]) for k in sorted(B))))
pd.DataFrame(rows).to_csv(OUT + "/paired_labelshift.csv", index=False, float_format="%.4f")
P = pd.DataFrame(rows)

# ------------------------------------------------------------- step 2: run-to-run noise (same seeds, trained separately)
t1 = pd.read_csv(RES + "/r5/t1last/summary.csv"); t1 = t1[(t1.checkpoint == "last") & (t1["lambda"] == 2.0)]
rec = pd.read_csv(os.path.expanduser("~/midl_rev/wo02/t1last_recomputed_per_run.csv"))
rec["seed"] = rec.run.str.extract(r"_s(\d+)$").astype(int); rec["lam"] = rec.run.str.extract(r"ladv([0-9p]+)_")[0].str.replace("p", ".")
rec = rec[rec.lam == "2"]
six = {}
import glob
for p in sorted(glob.glob(RES + "/r9/e1/runs/*/summary.json")):
    d = json.load(open(p))
    if "%g" % d["lambda_adv"] == "2":
        six[int(d["seed"])] = {s: d["metrics"]["ood"][s]["mahalanobis_classcond"] for s in SETS}
rows = []
for s in SETS:
    T = {int(r.seed): r.maha_auroc_recomputed_from_npz for r in rec[rec.set == s].itertuples()}
    S100 = vals("2", 100, s)
    seeds = sorted(set(T) & set(S100))
    d = np.array([S100[k] - T[k] for k in seeds])
    lo, hi = boot_pair(d, "noise|%s" % s)
    sixm = np.mean([six[k][s] for k in six])
    rows.append(dict(set=s, seeds=" ".join(map(str, seeds)), n=len(d), mean_shift100_runs=np.mean([S100[k] for k in seeds]),
                     mean_table1_sweep_runs=np.mean([T[k] for k in seeds]), diff_mean=d.mean(), diff_sd=d.std(ddof=1),
                     diff_min=d.min(), diff_max=d.max(), diff_boot_lo=lo, diff_boot_hi=hi,
                     per_seed_diff=" ".join("%d:%+.4f" % (k, x) for k, x in zip(seeds, d)),
                     six_class_mean=sixm, six_class_minus_shift100=sixm - np.mean(list(S100.values())), abs_six_gap=abs(sixm - np.mean(list(S100.values())))))
pd.DataFrame(rows).to_csv(OUT + "/runtorun_noise.csv", index=False, float_format="%.4f")
N = pd.DataFrame(rows)

# ------------------------------------------------------------- step 3: regression on six cells
pool = pd.read_csv(RES + "/r6/r1/cur/leakage_matched/pool.csv")
pool = pool[(pool.recipe == "R1") & (~pool.degraded)].copy()
printed12 = {"fitzpatrick17k": (-0.167, -0.217, -0.116), "mednode": (-0.108, -0.150, -0.065), "sd198": (-0.173, -0.222, -0.124),
             "pad_heldout": (0.034, -0.062, 0.126)}


def ols(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, y - X @ b


def design(d, leak=True):
    cols = [np.ones(len(d)), d.shift_level.to_numpy(float)]
    if leak:
        cols.append(d.leakage.to_numpy(float))
    return np.column_stack(cols)


WEBB = np.array([np.sqrt(1.5), -np.sqrt(1.5), 1.0, -1.0, np.sqrt(0.5), -np.sqrt(0.5)])
rows = []
cells = pool.groupby(["lambda", "shift_level"]).agg(n=("seed", "size"), leakage=("leakage", "mean")).reset_index()
print("six cells:", len(cells), "runs:", len(pool))
for ood in ["fitzpatrick17k", "mednode", "sd198", "pad_heldout"]:
    col = "maha_" + ood
    cm = pool.groupby(["lambda", "shift_level"]).agg(y=(col, "mean"), leakage=("leakage", "mean")).reset_index()
    for leak in (True, False):
        spec = "shift + leakage" if leak else "shift only"
        # (a) six cell means
        X = design(cm, leak); y = cm.y.to_numpy(float)
        b, r = ols(X, y); dof = len(y) - X.shape[1]
        s2 = (r @ r) / dof; se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]); tc = stats.t.ppf(0.975, dof)
        rows.append(dict(set=ood, unit="6 cell means", spec=spec, n=len(y), coef_shift=b[1], ci_lo=b[1] - tc * se, ci_hi=b[1] + tc * se,
                         interval="OLS t-interval, %d df" % dof, printed_table12="%+.3f [%+.3f, %+.3f] (n=79)" % printed12[ood]))
        # (b) 29 runs, pairs bootstrap with seeds as clusters
        X = design(pool, leak); y = pool[col].to_numpy(float)
        b, r = ols(X, y)
        seeds = np.array(sorted(pool.seed.unique())); rng = rng_for("reg|%s|%s" % (ood, spec)); bs = []
        for _ in range(NDRAW):
            pick = rng.choice(seeds, size=len(seeds), replace=True)
            dd = pd.concat([pool[pool.seed == k] for k in pick])
            Xb = design(dd, leak); yb = dd[col].to_numpy(float)
            if np.linalg.matrix_rank(Xb) < Xb.shape[1]:
                continue
            bs.append(ols(Xb, yb)[0][1])
        rows.append(dict(set=ood, unit="29 runs", spec=spec, n=len(y), coef_shift=b[1], ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                         interval="pairs bootstrap, clusters = %d seeds" % len(seeds), printed_table12="%+.3f [%+.3f, %+.3f] (n=79)" % printed12[ood]))
        # (c) 29 runs, wild cluster bootstrap (Webb) over the 6 cells, as in r6_r1_leakage_matched.py
        cl = pool.apply(lambda q: "%g|%g" % (q["lambda"], q["shift_level"]), axis=1).to_numpy(); uq = sorted(set(cl))
        rng = rng_for("wild|%s|%s" % (ood, spec)); bw = []
        for _ in range(NDRAW):
            wc = dict(zip(uq, rng.choice(WEBB, size=len(uq))))
            ys = X @ b + np.array([wc[c] for c in cl]) * r
            bw.append(ols(X, ys)[0][1])
        rows.append(dict(set=ood, unit="29 runs", spec=spec, n=len(y), coef_shift=b[1], ci_lo=np.percentile(bw, 2.5), ci_hi=np.percentile(bw, 97.5),
                         interval="wild cluster (Webb), %d cell clusters" % len(uq), printed_table12="%+.3f [%+.3f, %+.3f] (n=79)" % printed12[ood]))
Rg = pd.DataFrame(rows); Rg.to_csv(OUT + "/regression_six_cells.csv", index=False, float_format="%.4f")

# ------------------------------------------------------------- step 4: leakage 0.791 vs 0.634 and +0.093
lk = r1c[(r1c.lam == "2") & (r1c["shift"].isin([0, 100]))].groupby("shift").agg(n=("seed", "size"), leakage=("leakage", "mean"),
                                                                                   leakage_sd=("leakage", "std")).reset_index()
lk2 = pool[pool["lambda"] == 2.0].groupby("shift_pct").agg(n=("seed", "size"), leakage_pool=("leakage", "mean")).reset_index()
lk.to_csv(OUT + "/leakage_check_summary_csv.csv", index=False, float_format="%.4f")
lk2.to_csv(OUT + "/leakage_check_pool_csv.csv", index=False, float_format="%.4f")
cells_tbl = []
for lam in ("0.5", "2"):
    for sh in (0, 50, 100):
        x = r1c[(r1c.lam == lam) & (r1c["shift"] == sh)]
        cells_tbl.append(dict(lam=lam, shift=sh, n=len(x), leakage=x.leakage.mean(), **{s: x[s + MC].mean() for s in SETS}))
pd.DataFrame(cells_tbl).to_csv(OUT + "/table3_cell_means_from_runs.csv", index=False, float_format="%.4f")
json.dump({"degraded_excluded": deg.to_dict("records")}, open(OUT + "/degraded_excluded.json", "w"), indent=1)

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
print(P[(P.contrast == "shift 0 - shift 100")][["lam", "set", "seeds_paired", "paired_mean", "paired_boot_lo", "paired_boot_hi", "n_A", "n_B", "diff_of_table_means"]])
print(N)
print(Rg[["set", "unit", "spec", "n", "coef_shift", "ci_lo", "ci_hi", "interval"]])
print(lk); print(lk2); print(pd.DataFrame(cells_tbl))
