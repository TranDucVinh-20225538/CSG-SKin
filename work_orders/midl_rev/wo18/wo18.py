#!/usr/bin/env python
"""WO-18: refit only the 8-class head on the frozen 16-d lesion latent of the Table 1 dual-encoder runs (lambda 0, 2; seeds 42..82).
Reads the saved last-checkpoint features (results/paperB/r5/t1last/features_last/<run>/*.npz: z_lesion_norm = the classifier input,
logits of the original head). No model is run. Head: class-weighted multinomial logistic regression on ISIC train, C from a grid on ISIC val balanced accuracy."""
import json, math, os, sys
import numpy as np, pandas as pd
from scipy import stats
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0, os.path.expanduser("~/midl_rev/wo07"))
from wo07 import auroc, Maha, ms  # same AUROC / Mahalanobis code as WO-07 (checked there against Table 18)

RES = "/data2/cmdir/home/toandq/CSG-Skin-paperB/results/paperB"
FD = RES + "/r5/t1last/features_last/runB_orth1_ladv%s_s%d"
SEEDS = (42, 52, 62, 72, 82)
OOD = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198"]
CGRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]


def ece(logits, y, nb=15):  # same as phase15_common.ece_from_logits
    p = softmax(logits, 1); conf = p.max(1); ok = (p.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, nb + 1); e = 0.0
    for i in range(nb):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def scores(lg):
    lg = np.asarray(lg, np.float64)
    return {"MSP": -softmax(lg, 1).max(1), "Energy": -logsumexp(lg, 1)}


def block(lg_id, lg_ood):
    sid = scores(lg_id); out = {}
    for n, lg in lg_ood.items():
        so = scores(lg)
        for k in sid:
            out["%s_%s" % (n, k)] = auroc(sid[k], so[k])
    return out


saved = pd.read_csv(RES + "/r5/t1last/summary.csv"); saved = saved[saved.checkpoint == "last"]
rows = []
for lam in ("0", "2"):
    for s in SEEDS:
        fd = FD % (lam, s); run = "runB_orth1_ladv%s_s%d" % (lam, s)
        L = {n: np.load("%s/%s.npz" % (fd, n)) for n in ["isic_train", "isic_val", "isic_test"] + OOD}
        Z = {n: np.asarray(d["z_lesion_norm"], np.float64) for n, d in L.items()}
        y = {n: np.asarray(L[n]["labels"], int) for n in ("isic_train", "isic_val", "isic_test")}
        lg0 = {n: np.asarray(d["logits"], np.float64) for n, d in L.items()}
        # head input check: logits = Linear(z_lesion_norm)
        X = np.c_[Z["isic_test"], np.ones(len(Z["isic_test"]))]
        resid = float(np.abs(X @ np.linalg.lstsq(X, lg0["isic_test"], rcond=None)[0] - lg0["isic_test"]).max())
        # Mahalanobis unchanged: recompute from the latent, compare with the saved per-run number
        M = Maha(fd); s_id, _, _ = M.score("isic_test"); s_o, _, _ = M.score("pad_heldout")
        maha = auroc(s_id, s_o)
        sv = saved[(saved["lambda"] == float(lam)) & (saved.seed == s)].iloc[0]
        common = dict(run=run, lam=float(lam), seed=s, head_input_lstsq_maxresid=resid, maha_pad_heldout_recomputed=maha,
                      maha_pad_heldout_saved=float(sv.pad_heldout_mahalanobis_classcond),
                      maha_diff=maha - float(sv.pad_heldout_mahalanobis_classcond), id_bal_saved_csv=float(sv.id_bal_acc))
        # original head
        r = dict(common, head="original", C=np.nan,
                 val_bal=balanced_accuracy_score(y["isic_val"], lg0["isic_val"].argmax(1)),
                 test_bal=balanced_accuracy_score(y["isic_test"], lg0["isic_test"].argmax(1)),
                 train_bal=balanced_accuracy_score(y["isic_train"], lg0["isic_train"].argmax(1)),
                 test_ece=ece(lg0["isic_test"], y["isic_test"]))
        r.update(block(lg0["isic_test"], {n: lg0[n] for n in OOD}))
        r["saved_pad_MSP"] = float(sv.pad_heldout_MSP); r["saved_pad_Energy"] = float(sv.pad_heldout_Energy_T1)
        rows.append(r)
        # refit head
        best = None; grid = {}
        for C in CGRID:
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=300, tol=1e-4).fit(Z["isic_train"], y["isic_train"])
            vb = balanced_accuracy_score(y["isic_val"], m.predict(Z["isic_val"])); grid[C] = vb
            if best is None or vb > best[0] + 1e-12:
                best = (vb, C, m)
        vb, C, m = best
        lg1 = {n: m.decision_function(Z[n]) for n in Z}
        r = dict(common, head="refit", C=C, val_bal=vb,
                 test_bal=balanced_accuracy_score(y["isic_test"], lg1["isic_test"].argmax(1)),
                 train_bal=balanced_accuracy_score(y["isic_train"], lg1["isic_train"].argmax(1)),
                 test_ece=ece(lg1["isic_test"], y["isic_test"]))
        r.update(block(lg1["isic_test"], {n: lg1[n] for n in OOD}))
        r["C_grid_val_bal"] = json.dumps({str(k): round(v, 4) for k, v in grid.items()})
        rows.append(r)
        print(run, "orig test", round(rows[-2]["test_bal"], 4), "refit C", C, "val", round(vb, 4), "test", round(r["test_bal"], 4),
              "maha diff", common["maha_diff"], flush=True)
df = pd.DataFrame(rows); df.to_csv("head_refit.csv", index=False, float_format="%.6f")

# summary: mean +- sd over 5 seeds, and lambda 2 - lambda 0 paired by seed
cols = ["val_bal", "train_bal", "test_bal", "test_ece"] + ["%s_%s" % (n, k) for n in OOD for k in ("MSP", "Energy")]
S = []
for head in ("original", "refit"):
    for lam in (0.0, 2.0):
        g = df[(df["head"] == head) & (df.lam == lam)]
        S.append(dict(head=head, lam=lam, n=len(g), **{c + "_mean": g[c].mean() for c in cols}, **{c + "_sd": g[c].std(ddof=1) for c in cols}))
pd.DataFrame(S).to_csv("head_refit_summary.csv", index=False, float_format="%.6f")
D = []
for head in ("original", "refit"):
    a = df[(df["head"] == head) & (df.lam == 2.0)].sort_values("seed"); b = df[(df["head"] == head) & (df.lam == 0.0)].sort_values("seed")
    for c in cols:
        d = a[c].to_numpy() - b[c].to_numpy(); m, sd = d.mean(), d.std(ddof=1); h = stats.t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d))
        D.append(dict(head=head, metric=c, diff_lam2_minus_lam0=m, ci_lo=m - h, ci_hi=m + h, n_pos=int((d > 0).sum()), n=len(d)))
pd.DataFrame(D).to_csv("head_refit_lambda_diff.csv", index=False, float_format="%.6f")
print(pd.DataFrame(S).T.to_string())
