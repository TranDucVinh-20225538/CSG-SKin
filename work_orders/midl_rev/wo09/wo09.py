#!/usr/bin/env python
"""WO-09: checkpoint choice per seed and lambda (Table 1 sweep). Saved files only."""
import csv, json, math, os
import numpy as np, pandas as pd
from scipy import stats

REPO = "/data2/cmdir/home/toandq/CSG-Skin-paperB"; RES = REPO + "/results/paperB"; OUT = os.path.expanduser("~/midl_rev/wo09")
sel = pd.read_csv(RES + "/r5/ckpt_audit/table1_selected_epochs.csv")
t1 = pd.read_csv(RES + "/r5/t1last/summary.csv")
bj = json.load(open(RES + "/r5/t1last/BOOTSTRAP.json"))
rows = []
for r in sel.itertuples():
    mc = pd.read_csv(RES + "/r2/item4/runs/%s/lightning_logs/version_0/metrics.csv" % r.run)
    v = mc[["epoch", "val/acc"]].dropna().groupby("epoch")["val/acc"].last()
    row = dict(run=r.run, lam="%g" % r.lambda_adv, seed=r.seed, best_epoch=r.selected_epoch, last_epoch=r.last_epoch,
               epochs_earlier=r.last_epoch - r.selected_epoch,
               val_acc_best=float(v.loc[r.selected_epoch]), val_acc_last=float(v.loc[r.last_epoch]), val_acc_logged_audit=r.val_acc_logged,
               val_acc_max_over_epochs=float(v.max()), epoch_of_max=int(v.idxmax()))
    for ck in ("best", "last"):
        x = t1[(t1.run == r.run) & (t1.checkpoint == ck)].iloc[0]
        row["epoch_in_t1last_" + ck] = int(x.epoch)
        row["pad_" + ck] = x.pad_heldout_mahalanobis_classcond; row["fitz_" + ck] = x.fitzpatrick17k_mahalanobis_classcond
        row["id_bal_acc_" + ck] = x.id_bal_acc
    rows.append(row)
C = pd.DataFrame(rows); C.to_csv(OUT + "/checkpoint_choice.csv", index=False, float_format="%.6f")

def ms(v): v = np.asarray(v, float); return v.mean(), v.std(ddof=1)
def tint(v):
    v = np.asarray(v, float); n = len(v); h = stats.t.ppf(.975, n - 1) * v.std(ddof=1) / math.sqrt(n); return v.mean() - h, v.mean() + h
T10 = {"0": 0.808, "0.25": 0.525, "0.5": 0.426, "0.5x": 0, "1": 0.387, "2": 0.403, "4": 0.433, "8": 0.454}
lam_rows = []
for lam, g in C.groupby("lam", sort=False):
    lam_rows.append((float(lam), lam, g))
lam_rows.sort()
S = []
for _, lam, g in lam_rows:
    row = dict(lam=lam, n=len(g))
    for ck in ("best", "last"):
        for s in ("pad", "fitz"):
            m, sd = ms(g["%s_%s" % (s, ck)]); lo, hi = tint(g["%s_%s" % (s, ck)])
            row.update({"%s_%s_mean" % (s, ck): m, "%s_%s_sd" % (s, ck): sd, "%s_%s_t_hi" % (s, ck): hi})
            b = bj["%s|%s|%s" % (lam, ck, "pad_heldout" if s == "pad" else "fitzpatrick17k")]["mahalanobis_classcond"]
            row["%s_%s_paper_k" % (s, ck)] = "%d/%d" % (b["k_below"], b["n_seeds"])
            row["%s_%s_paper_ci_hi" % (s, ck)] = b["ci_hi"]
            row["%s_%s_paper_rule" % (s, ck)] = "yes" if (b["ci_hi"] < 0.5 and b["k_below"] >= 3) else "no"
            row["%s_%s_seed_rule" % (s, ck)] = "yes" if hi < 0.5 else "no"
    row["val_acc_best_mean"] = g.val_acc_best.mean(); row["val_acc_last_mean"] = g.val_acc_last.mean()
    row["best_epochs"] = " ".join(map(str, g.best_epoch)); row["mean_epochs_earlier"] = g.epochs_earlier.mean()
    S.append(row)
S = pd.DataFrame(S); S.to_csv(OUT + "/lambda_summary.csv", index=False, float_format="%.6f")

L25 = C[C.lam == "0.25"][["seed", "best_epoch", "last_epoch", "epochs_earlier", "val_acc_best", "val_acc_last", "pad_best", "pad_last", "fitz_best", "fitz_last", "id_bal_acc_best", "id_bal_acc_last"]]
L25.to_csv(OUT + "/lambda025_per_seed.csv", index=False, float_format="%.6f")
pd.set_option("display.width", 250, "display.max_columns", 40)
print(L25.to_string())
print(S[["lam", "pad_best_mean", "pad_best_sd", "T10" if False else "pad_last_mean", "pad_last_sd", "fitz_best_mean", "fitz_last_mean", "pad_best_paper_rule", "pad_last_paper_rule", "pad_best_seed_rule", "pad_last_seed_rule", "fitz_best_paper_rule", "fitz_last_paper_rule", "fitz_best_seed_rule", "fitz_last_seed_rule", "pad_best_paper_k", "pad_last_paper_k", "mean_epochs_earlier"]].to_string())
print(C.groupby("lam", sort=False).apply(lambda g: (g.val_acc_best - g.val_acc_last).mean()))
