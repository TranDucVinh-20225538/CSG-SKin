#!/usr/bin/env python
"""WO-40 step 0: reproduce (a) stage2, (b) melanoma dual, (c) regression. Writes step0_results.json only under ~/midl_rev/wo40/."""
from __future__ import annotations
import csv, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.linalg import lstsq
from sklearn.metrics import balanced_accuracy_score

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W07 = Path(os.path.expanduser("~/midl_rev/wo07"))
OUT = Path(os.path.expanduser("~/midl_rev/wo40"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(W07))
import r5_common as C5
import r5cpu_common as RC
import wo07 as W7

SEEDS = [42, 52, 62, 72, 82]
TAGS = [f"single_effb3_k16_T3_strong_cursched_ladv{lam}_s{s}" for lam in (0, 2) for s in SEEDS]
PANELS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
TOL_PT, TOL_CI = 1e-4, 2e-3
N_BOOT, RNG = 2000, 20261005
rows = []


def add(section, item, got, exp, tol, note=""):
    d = abs(float(got) - float(exp))
    st = "match" if d <= tol else "mismatch"
    rows.append(dict(section=section, item=item, got=float(got), expected=float(exp),
                     absdiff=d, tol=tol, status=st, note=note))
    print(f"{st.upper():9s} [{section}] {item}: got={got:.6g} exp={exp:.6g} |d|={d:.3e}", flush=True)
    return st == "match"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # ---------- (a) ----------
    print("=== (a) stage2 table + bootstrap ===", flush=True)
    tbl = {}
    for r in csv.DictReader(open(W17 / "stage2_table1.csv")):
        tbl[r["tag"]] = r  # last wins if duplicates
    for tag in TAGS:
        fd = W17 / "runs/stage2" / tag / "features"
        te = np.load(fd / "isic_test.npz")
        id_bal = float(balanced_accuracy_score(te["labels"].astype(int), te["logits"].argmax(1)))
        M = W7.Maha(str(fd), key="z")
        sid, _, _ = M.score("isic_test")
        add("a", f"id_bal.{tag}", id_bal, float(tbl[tag]["id_bal"]), TOL_PT)
        for p in PANELS:
            so, _, _ = M.score(p)
            got = W7.auroc(sid, so)
            add("a", f"maha.{p}.{tag}", got, float(tbl[tag][f"{p}__mahalanobis_classcond"]), TOL_PT)

    gid = C5.isic_test_groups(); g_pad = C5.pad_heldout_groups()
    per = {}
    for s in SEEDS:
        tag = f"single_effb3_k16_T3_strong_cursched_ladv2_s{s}"
        fd = W17 / "runs/stage2" / tag / "features"
        tr = np.load(fd / "isic_train.npz"); te = np.load(fd / "isic_test.npz"); oo = np.load(fd / "pad_heldout.npz")
        det = C5.Detectors(tr["z"], tr["labels"], 8)
        sc_id, _ = det.scores(te["z"], te["logits"])
        lg = oo["logits"] if "logits" in oo.files else np.zeros((len(oo["z"]), 8), np.float32)
        sc_o, _ = det.scores(oo["z"], lg)
        per[s] = (sc_id["mahalanobis_classcond"], sc_o["mahalanobis_classcond"])
    boot = C5.bootstrap_cell(per, gid, g_pad, np.random.default_rng(RNG), N_BOOT)
    exp = json.load(open(W17 / "stage2_bootstrap.json"))["2"]["pad_heldout"]
    add("a", "boot.mean", boot["mean"], exp["mean"], TOL_PT)
    add("a", "boot.ci_lo", boot["pooled_ci"][0], exp["ci_lo"], TOL_CI)
    add("a", "boot.ci_hi", boot["pooled_ci"][1], exp["ci_hi"], TOL_CI)
    add("a", "boot.k_below", boot["k_below"], exp["k_below"], 0)

    # ---------- (b) ----------
    print("=== (b) melanoma->NV dual ===", flush=True)
    RES = str(ROOT / "results/paperB")
    FEAT = ROOT / "results/paperB/r5/t1last/features_last"
    stems = RC.fitz_stems()
    fz = pd.read_csv(RES + "/phase11_third_domain/fitzpatrick17k.csv").drop_duplicates("md5hash").set_index("md5hash").loc[stems]
    sd198 = pd.read_csv(RES + "/r5/p7a/sets/sd198.csv")
    MELMASK = {"fitzpatrick17k": (fz.label.to_numpy() == "melanoma"), "sd198": (sd198.mapped.to_numpy() == "MEL")}
    NV = 1

    def mel_mean(lam):
        out = {"fitzpatrick17k": [], "sd198": []}
        for seed in SEEDS:
            tag = f"runB_orth1_ladv{lam}_s{seed}"
            for sname in out:
                o = np.load(FEAT / tag / f"{sname}.npz")
                logits = o["logits"].astype(float)
                e = np.exp(logits - logits.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
                ismel = MELMASK[sname]
                out[sname].append(float(((p[:, NV] > 0.9) & ismel).sum() / ismel.sum()))
        return {k: float(np.mean(v)) for k, v in out.items()}

    m0, m2 = mel_mean(0), mel_mean(2)
    add("b", "fitz.lam0_share", m0["fitzpatrick17k"], 0.1253, 5e-4, "printed 0.1253 / clinical 0.125301")
    add("b", "fitz.lam2_share", m2["fitzpatrick17k"], 0.5108, 5e-4)
    add("b", "sd.lam0_share", m0["sd198"], 0.1292, 5e-4)
    add("b", "sd.lam2_share", m2["sd198"], 0.8142, 5e-4)
    clin = json.load(open(ROOT / "results/paperB/r5/posthoc/clinical_t1last/results.json"))
    # printed intervals [7.5,17.6], [41.4,61.0], [8.8,17.2], [75.9,86.5] as proportions
    targets = {
        "main_last λ=0": {"fitz": (0.075, 0.176), "sd": (0.088, 0.172)},
        "main_last λ=2": {"fitz": (0.414, 0.610), "sd": (0.759, 0.865)},
    }
    for key, exp_ci in targets.items():
        cell = clin["cells"][key]
        fci = cell["sets"]["fitzpatrick17k"]["classes"]["MEL"]["nv09_ci"]
        sci = cell["sets"]["sd198"]["classes"]["MEL"]["nv09_ci"]
        add("b", f"ci.fitz.{key}.lo", fci[0], exp_ci["fitz"][0], 2e-3, "from clinical_t1last/results.json")
        add("b", f"ci.fitz.{key}.hi", fci[1], exp_ci["fitz"][1], 2e-3)
        add("b", f"ci.sd.{key}.lo", sci[0], exp_ci["sd"][0], 2e-3)
        add("b", f"ci.sd.{key}.hi", sci[1], exp_ci["sd"][1], 2e-3)

    # ---------- (c) ----------
    print("=== (c) regression R0 (79) + WO-08 six cells ===", flush=True)
    pool = pd.read_csv(ROOT / "results/paperB/r6/r1/cur/leakage_matched/pool.csv")
    d = pool[~pool.degraded].copy()

    def design_matrix(df):
        recipes = sorted(df["recipe"].unique()); base = recipes[0]
        X = np.column_stack([np.ones(len(df)), df["leakage"].to_numpy(float), df["shift_level"].to_numpy(float)]
                            + [(df["recipe"] == r).to_numpy(float) for r in recipes if r != base])
        names = ["intercept", "leakage", "shift_level"] + [f"recipe_{r}" for r in recipes if r != base]
        return X, names

    def webb_weights(n, rng):
        vals = np.array([np.sqrt(1.5), -np.sqrt(1.5), 1.0, -1.0, np.sqrt(0.5), -np.sqrt(0.5)])
        return rng.choice(vals, size=n, replace=True)

    def wild_cluster_ci(df, ycol):
        dd = df.dropna(subset=[ycol, "leakage"]).copy()
        dd["cluster"] = dd.apply(lambda r: f"{r['recipe']}|{r['lambda']:g}|{r['shift_level']}", axis=1)
        X, names = design_matrix(dd)
        y = dd[ycol].to_numpy(float)
        beta, _, _, _ = lstsq(X, y, rcond=None)
        resid = y - X @ beta
        clusters = dd["cluster"].to_numpy(); uniq = sorted(set(clusters))
        rng = np.random.default_rng(RNG)
        betas = np.zeros((N_BOOT, len(beta)))
        for b in range(N_BOOT):
            w_c = {c: webb_weights(1, rng)[0] for c in uniq}
            w = np.array([w_c[c] for c in clusters])
            betas[b], _, _, _ = lstsq(X, X @ beta + w * resid, rcond=None)
        i = names.index("shift_level")
        return dict(n=len(dd), coef=float(beta[i]), ci_lo=float(np.percentile(betas[:, i], 2.5)),
                    ci_hi=float(np.percentile(betas[:, i], 97.5)))

    printed = {
        "fitzpatrick17k": (-0.167, -0.217, -0.116),
        "mednode": (-0.108, -0.150, -0.065),
        "sd198": (-0.173, -0.222, -0.124),
        "pad_heldout": (0.034, -0.062, 0.126),
    }
    for ood, (c, lo, hi) in printed.items():
        r = wild_cluster_ci(d, f"maha_{ood}")
        add("c", f"R0.{ood}.n", r["n"], 79, 0)
        add("c", f"R0.{ood}.coef", r["coef"], c, 1e-3)
        add("c", f"R0.{ood}.ci_lo", r["ci_lo"], lo, 1e-3)
        add("c", f"R0.{ood}.ci_hi", r["ci_hi"], hi, 1e-3)

    # WO-08 six-cell OLS on R1 only (pad_heldout -0.247)
    r1 = d[d.recipe == "R1"].copy()
    cells = r1.groupby(["lambda", "shift_level"]).agg(y=("maha_pad_heldout", "mean"), leakage=("leakage", "mean")).reset_index()
    X = np.column_stack([np.ones(len(cells)), cells.shift_level.to_numpy(float), cells.leakage.to_numpy(float)])
    y = cells.y.to_numpy(float)
    beta, _, _, _ = lstsq(X, y, rcond=None)
    # t CI 3 df like wo08
    resid = y - X @ beta; s2 = float((resid @ resid) / (len(y) - 3))
    xtx_inv = np.linalg.inv(X.T @ X)
    se = float(np.sqrt(s2 * xtx_inv[1, 1]))
    from scipy import stats
    tc = float(stats.t.ppf(0.975, len(y) - 3))
    add("c", "wo08.pad.coef", beta[1], -0.247, 1e-3, "6 cell means shift+leakage")
    add("c", "wo08.pad.ci_lo", beta[1] - tc * se, -0.355, 2e-3)
    add("c", "wo08.pad.ci_hi", beta[1] + tc * se, -0.140, 2e-3)

    stop = any(r["status"] == "mismatch" for r in rows)
    summary = {
        "stop": stop,
        "n_checks": len(rows),
        "n_match": sum(r["status"] == "match" for r in rows),
        "n_mismatch": sum(r["status"] == "mismatch" for r in rows),
        "by_section": {
            s: {
                "match": sum(r["status"] == "match" for r in rows if r["section"] == s),
                "mismatch": sum(r["status"] == "mismatch" for r in rows if r["section"] == s),
                "items": [r for r in rows if r["section"] == s and r["status"] == "mismatch"],
            } for s in ("a", "b", "c")
        },
        "checks": rows,
    }
    json.dump(summary, open(OUT / "step0_results.json", "w"), indent=1)
    pd.DataFrame(rows).to_csv(OUT / "step0_results.csv", index=False)
    print("\n=== SUMMARY stop=%s match=%d/%d ===" % (stop, summary["n_match"], summary["n_checks"]), flush=True)
    for s in ("a", "b", "c"):
        b = summary["by_section"][s]
        print(f"  ({s}) match={b['match']} mismatch={b['mismatch']}", flush=True)
    open(OUT / "step0_DONE.flag", "w").write("stop=%s\n" % stop)
    return 2 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
