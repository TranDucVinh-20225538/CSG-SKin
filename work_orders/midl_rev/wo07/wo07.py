#!/usr/bin/env python
"""WO-07: Table 1 extras (class-macro AUROC, acceptance at 95% ID threshold, FPR@95TPR, MEL->NV by skin type, ID metrics).
Reads saved per-image features/logits (npz) of the Table 1 sweep (t1last, last checkpoint). No model is run.
"""
import csv, glob, json, math, os, re, sys
import numpy as np
import pandas as pd

REPO = "/data2/cmdir/home/toandq/CSG-Skin-paperB"
RES = REPO + "/results/paperB"
OUT = os.path.expanduser("~/midl_rev/wo07")
sys.path.insert(0, REPO + "/scripts")
LABELS = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")
MEL, NV = 0, 1
SETS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
LAMS = ["0", "0.25", "0.5", "1", "2", "4", "8"]


def auroc(sid, sood):
    s = np.sort(np.asarray(sid, np.float64)); o = np.asarray(sood, np.float64)
    L = np.searchsorted(s, o, side="left"); R_ = np.searchsorted(s, o, side="right")
    return float(0.5 * (L + R_).sum() / (len(s) * len(o)))


class Maha:
    def __init__(self, fdir, key="z_lesion_norm", eps=1e-3, ncls=8):
        tr = np.load(fdir + "/isic_train.npz", allow_pickle=True)
        z = np.asarray(tr[key], np.float64); y = np.asarray(tr["labels"], int)
        self.mu = np.stack([z[y == c].mean(0) for c in range(ncls)])
        cen = z - self.mu[y]
        self.P = np.linalg.inv(cen.T @ cen / len(z) + eps * np.eye(z.shape[1]))
        self.key = key; self.fdir = fdir
        self.mp = self.mu @ self.P; self.b = np.einsum("cd,cd->c", self.mp, self.mu)

    def score(self, name):
        return self.score_file("%s/%s.npz" % (self.fdir, name))

    def score_file(self, path):
        d = np.load(path, allow_pickle=True)
        Z = np.asarray(d[self.key], np.float64); zp = Z @ self.P
        a = np.einsum("nd,nd->n", zp, Z)
        s = np.maximum(a[:, None] + self.b[None, :] - 2.0 * (zp @ self.mu.T), 0.0).min(1)
        return s, np.asarray(d["labels"], int), np.asarray(d["logits"], np.float64)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def run_metrics(fdir, sets=SETS, extra=False):
    M = Maha(fdir)
    stest, ytest, _ = M.score("isic_test")
    vp = fdir + "/isic_val.npz"
    if not os.path.exists(vp):
        vp = os.path.expanduser("~/midl_rev/wo07/val_features/%s/isic_val.npz" % os.path.basename(fdir))
    if os.path.exists(vp):
        sval = M.score_file(vp)[0]
        tv = float(np.quantile(sval, 0.95))
    else:
        tv = float("nan")
    tt = float(np.quantile(stest, 0.95))
    out = {}
    for s in sets:
        so, yo, lg = M.score(s)
        pooled = auroc(stest, so)
        macro = float(np.mean([auroc(stest[ytest == c], so) for c in range(8) if (ytest == c).any()]))
        t95 = float(np.quantile(so, 0.05))      # OOD positive: 95% of OOD flagged at score >= t95
        out[s] = dict(pooled=pooled, macro=macro, acc_val=(float(np.mean(so <= tv)) if tv == tv else float('nan')), acc_test=float(np.mean(so <= tt)),
                      fpr95tpr=float(np.mean(stest >= t95)), id_acc_at_val_thr=(float(np.mean(stest <= tv)) if tv == tv else float('nan')))
        if extra and s in ("fitzpatrick17k", "sd198"):
            p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            out[s]["_scores"] = so; out[s]["_labels"] = yo; out[s]["_pnv"] = p[:, NV]
            out[s]["_acc_flag"] = so <= tv
    return out


if __name__ == "__main__":
    # ---------------------------------------------------------------- step 1: reproduce known values from r12 runs (Table 18)
    t18 = {("0", "-"): [0.603, 0.502, 0.355], ("0.5", "100"): [0.213, 0.216, 0.153], ("0.5", "50"): [0.319, 0.282, 0.172],
           ("0.5", "0"): [0.398, 0.456, 0.313], ("2", "100"): [0.222, 0.188, 0.148], ("2", "50"): [0.324, 0.267, 0.174],
           ("2", "0"): [0.400, 0.463, 0.318]}
    t18sd = {("0", "-"): [0.053, 0.062, 0.030], ("0.5", "100"): [0.021, 0.015, 0.037], ("0.5", "50"): [0.032, 0.078, 0.033],
             ("0.5", "0"): [0.016, 0.038, 0.068], ("2", "100"): [0.009, 0.040, 0.016], ("2", "50"): [0.030, 0.037, 0.037],
             ("2", "0"): [0.018, 0.039, 0.029]}
    tag = {("0", "-"): "A_ladv0_baseline", ("0.5", "100"): "A_ladv0p5_prior100", ("0.5", "50"): "A_ladv0p5_prior50",
           ("0.5", "0"): "A_ladv0p5_prior0", ("2", "100"): "A_ladv2_prior100", ("2", "50"): "A_ladv2_prior50", ("2", "0"): "A_ladv2_prior0"}
    rows1 = []
    for key, t in tag.items():
        res = [run_metrics(d, sets=SETS[:3]) for d in sorted(glob.glob(RES + "/r12_reweight/features/%s_s*" % t))]
        for j, s in enumerate(SETS[:3]):
            m, sd = ms([r[s]["macro"] for r in res])
            rows1.append(dict(lam=key[0], prior=key[1], set=s, n=len(res), macro_mean=m, macro_sd=sd, printed_mean=t18[key][j],
                              printed_sd=t18sd[key][j], ok=abs(round(m + 1e-9, 3) - t18[key][j]) < 6e-4 and abs(round(sd + 1e-9, 3) - t18sd[key][j]) < 6e-4))
    pd.DataFrame(rows1).to_csv(OUT + "/step1_table18_reproduction.csv", index=False, float_format="%.4f")
    print("step1 ok", sum(r["ok"] for r in rows1), "/", len(rows1))

    # ---------------------------------------------------------------- sweep
    meta = pd.read_csv(RES + "/r5/t1last/summary.csv")
    meta = meta[meta.checkpoint == "last"]
    import r5cpu_common as RC
    stems = RC.fitz_stems()
    fz = pd.read_csv(RES + "/phase11_third_domain/fitzpatrick17k.csv").drop_duplicates("md5hash").set_index("md5hash").loc[stems]
    ftype = fz.fitzpatrick_scale.to_numpy()
    grp = np.where(np.isin(ftype, (1, 2)), "I-II", np.where(np.isin(ftype, (3, 4)), "III-IV", np.where(np.isin(ftype, (5, 6)), "V-VI", "unknown")))
    sd198 = pd.read_csv(RES + "/r5/p7a/sets/sd198.csv")
    MELMASK = {"fitzpatrick17k": (fz.label.to_numpy() == "melanoma"), "sd198": (sd198.mapped.to_numpy() == "MEL")}
    print("MEL n:", {k: int(v.sum()) for k, v in MELMASK.items()})
    allr = {}
    mel_rows = []
    for _, r in meta.iterrows():
        L = "%g" % r["lambda"]; sd = int(r["seed"])
        fd = RES + "/r5/t1last/features_last/runB_orth1_ladv%s_s%d" % (L.replace(".", "p"), sd)
        o = run_metrics(fd, extra=True)
        allr[(L, sd)] = o
        for s in ("fitzpatrick17k", "sd198"):
            e = o[s]; ismel = MELMASK[s]
            conf = (e["_pnv"] > 0.9)
            groups = [("all", np.ones(len(ismel), bool))]
            if s == "fitzpatrick17k":
                groups += [(g, grp == g) for g in ("I-II", "III-IV", "V-VI", "unknown")]
            for g, gm in groups:
                m = ismel & gm
                mel_rows.append(dict(lam=L, seed=sd, set=s, group=g, n=int(m.sum()), n_conf_nv=int((conf & m).sum()),
                                     n_accepted=int((e["_acc_flag"] & m).sum())))
    # ----- macro / pooled sweep
    rows = []; rows2 = []
    for L in LAMS:
        for s in SETS:
            v = [allr[(L, sd)][s] for (l, sd) in allr if l == L]
            sds = sorted(sd for (l, sd) in allr if l == L)
            row = dict(lam=L, set=s, n_seeds=len(v), seeds=" ".join(map(str, sds)))
            for k in ("pooled", "macro"):
                m, sdv = ms([x[k] for x in v]); row[k + "_mean"] = m; row[k + "_sd"] = sdv
                row[k + "_per_seed"] = " ".join("%.4f" % x[k] for x in v)
            rows.append(row)
            row2 = dict(lam=L, set=s, n_seeds=len(v))
            for k in ("acc_val", "acc_test", "fpr95tpr", "id_acc_at_val_thr"):
                m, sdv = ms([x[k] for x in v]); row2[k + "_mean"] = m; row2[k + "_sd"] = sdv
            rows2.append(row2)
    pd.DataFrame(rows).to_csv(OUT + "/macro_auroc_sweep.csv", index=False, float_format="%.4f")
    pd.DataFrame(rows2).to_csv(OUT + "/acceptance_val_vs_test_threshold.csv", index=False, float_format="%.4f")

    # ----- MEL -> NV by skin type
    md = pd.DataFrame(mel_rows)
    out3 = []
    for (L, s, g), x in md.groupby(["lam", "set", "group"], sort=False):
        if L not in ("0", "2"):
            continue
        n = int(x.n.iloc[0])
        sh = x.n_conf_nv / x.n; ac = x.n_accepted / x.n
        pm, psd = ms(sh); am, asd = ms(ac)
        wl = wilson(pm * n, n); wa = wilson(am * n, n)
        out3.append(dict(set=s, group=g, lam=L, n_mel=n, n_seeds=len(x), conf_nv_share_mean=pm, conf_nv_share_sd=psd,
                         conf_nv_wilson_lo=wl[0], conf_nv_wilson_hi=wl[1], accepted_val_thr_mean=am, accepted_sd=asd,
                         accepted_wilson_lo=wa[0], accepted_wilson_hi=wa[1], conf_nv_per_seed=" ".join("%.3f" % v for v in sh)))
    pd.DataFrame(out3).to_csv(OUT + "/mel_to_nv_by_skintype.csv", index=False, float_format="%.4f")

    # ----- ID release metrics
    ece = pd.read_csv(RES + "/r5/t1last/UNSEEN_ece_per_run.csv")
    out4 = []
    for lam, x in ece.groupby("lambda"):
        bm, bs = ms(x.id_bal_acc); em, es = ms(x.id_ece)
        out4.append(dict(lam="%g" % lam, n_seeds=len(x), id_bal_acc_mean=bm, id_bal_acc_sd=bs, id_ece_mean=em, id_ece_sd=es))
    pd.DataFrame(out4).to_csv(OUT + "/id_release_metrics.csv", index=False, float_format="%.4f")
    print("done")
