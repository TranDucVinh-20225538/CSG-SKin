"""WO-17 acceptance check, before any new run is read: reproduce the Table 1 reference numbers (dual encoder lambda 0 and 2,
last checkpoint: held-out leakage V1, ID balanced accuracy, pad_heldout Mahalanobis) and the single-encoder ERM reference
from the saved files, with the same V1 probe code (r5_p9v2.v1_probe) that the new runs will use."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/data2/cmdir/home/toandq/CSG-Skin-paperB/scripts")
import r5_p9v2 as V
from sklearn.metrics import balanced_accuracy_score
RES = "/data2/cmdir/home/toandq/CSG-Skin-paperB/results/paperB"
G = V.groups()
rows = []
for lam in ("0", "2"):
    for s in (42, 52, 62, 72, 82):
        d = "%s/r5/t1last/features_last/runB_orth1_ladv%s_s%d" % (RES, lam, s)
        te, ho = np.load(d + "/isic_test.npz"), np.load(d + "/pad_heldout.npz")
        assert np.array_equal(te["labels"].astype(int), G["yi"])
        p = V.v1_probe(te["z_lesion_norm"], ho["z_lesion_norm"], G["gi"], G["gp"])
        idb = balanced_accuracy_score(te["labels"], te["logits"].argmax(1))
        rows.append(dict(lam=lam, seed=s, v1=p["bal_acc_mean"], id_bal=idb))
df = pd.DataFrame(rows)
df.to_csv("reference_reproduction_per_run.csv", index=False, float_format="%.6f")
t1 = pd.read_csv(RES + "/r5/t1last/summary.csv"); t1 = t1[t1.checkpoint == "last"]
out = {}
for lam, g in df.groupby("lam"):
    sv = t1[t1["lambda"] == float(lam)]
    out[lam] = dict(v1_mean=g.v1.mean(), v1_sd=g.v1.std(ddof=1), id_bal_mean=g.id_bal.mean(), id_bal_sd=g.id_bal.std(ddof=1),
                    saved_csv_v1=sv.heldout_leakage_V1.mean(), saved_csv_id=sv.id_bal_acc.mean(), saved_pad=sv.pad_heldout_mahalanobis_classcond.mean(),
                    saved_pad_sd=sv.pad_heldout_mahalanobis_classcond.std(ddof=1))
e = json.load(open(RES + "/r5/p8/erm_ref/REFERENCE.json"))
out["erm_single_effb3_last_test_bal_acc"] = e["last_ckpt_test_bal_acc"]
json.dump(out, open("reference_reproduction.json", "w"), indent=1)
print(json.dumps(out, indent=1))
