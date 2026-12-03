"""WO-17: read the 10 screen summaries (eval d1), write screen.csv + SCREEN_GATE.md, apply the PRECOMMIT.md gate, write stage2_plan.json
and (if >= 1 config passes) submit stage 2 at once. Gate: V1 <= 0.60 and ID bal acc >= 0.528 and not degraded (< 0.25)."""
import glob, json, os, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/data2/cmdir/home/toandq/midl_rev/wo17/code")
from wo17_plan import PLAN
W = "/data2/cmdir/home/toandq/midl_rev/wo17"
V1_MAX, ID_MIN, ID_LOOSE, DEG, CAP_H, SEEDS = 0.60, 0.528, 0.508, 0.25, 12.0, (42, 52, 62, 72, 82)
rows = []
for name, cfg, k, rec in PLAN:
    hit = None
    for f in glob.glob(W + "/runs/screen/*/summary.json"):
        s = json.load(open(f))
        if s["config"] == cfg and int(json.load(open(os.path.dirname(f) + "/config.json"))["bottleneck"]) == k and s["recipe"] == rec:
            hit = s
    if hit is None:
        rows.append(dict(name=name, config=cfg, K=k, recipe=rec, status="NOT RUN / no summary")); continue
    tg = hit["tag"]
    mx = max(float(np.abs(np.load(W + "/runs/screen/%s/features/%s.npz" % (tg, n))["z"]).max()) for n in ("isic_train", "isic_val", "isic_test", "pad_heldout"))
    rj = W + "/runs_reeval/screen/%s/summary_reeval.json" % tg
    src = "original"
    if mx > 1000.0:
        if not os.path.exists(rj):
            rows.append(dict(name=name, config=cfg, K=k, recipe=rec, status="CORRUPT features (max|z|=%.3g), not re-evaluated" % mx, tag=tg)); continue
        rv = json.load(open(rj))
        if max(rv["max_abs_z"].values()) > 1000.0:
            rows.append(dict(name=name, config=cfg, K=k, recipe=rec, status="CORRUPT also in re-evaluation", tag=tg)); continue
        hit = dict(hit, v1=rv["v1"], v1_sd=rv["v1_sd"], id_balanced_acc=rv["id_bal"], val_balanced_acc=rv["val_bal"], id_ece=rv["id_ece"]); src = "re-evaluated on %s" % rv["node"]
        pca = json.load(open(W + "/runs_reeval/screen/%s/heldout_probe.json" % tg))
    else:
        pca = json.load(open(W + "/runs/screen/%s/heldout_probe.json" % tg))
    rows.append(dict(name=name, config=cfg, K=k, recipe=rec, status="ok", source=src, tag=hit["tag"], v1=hit["v1"], v1_sd=hit["v1_sd"], v1_pca16=pca["V1_pca16"]["bal_acc_mean"],
                     id_bal=hit["id_balanced_acc"], val_bal=hit["val_balanced_acc"], ece=hit["id_ece"], degraded=hit["degraded"], gpu_h=hit["gpu_hours"],
                     last_epoch=hit["primary_epoch"], adv_gate=json.dumps(hit.get("gate", {}))[:200]))
df = pd.DataFrame(rows)
for c in ("v1","v1_sd","v1_pca16","id_bal","val_bal","ece","gpu_h","degraded","last_epoch"):
    if c not in df: df[c] = np.nan
ok = df.status == "ok"
df.loc[ok, "G1_v1"] = df.loc[ok, "v1"] <= V1_MAX
df.loc[ok, "G2_id"] = df.loc[ok, "id_bal"] >= ID_MIN
df.loc[ok, "G3_not_degraded"] = df.loc[ok, "id_bal"] >= DEG
df.loc[ok, "pass_strict"] = df.loc[ok, ["G1_v1", "G2_id", "G3_not_degraded"]].all(axis=1)
df.loc[ok, "pass_loose_id508"] = (df.loc[ok, "v1"] <= V1_MAX) & (df.loc[ok, "id_bal"] >= ID_LOOSE) & (df.loc[ok, "id_bal"] >= DEG)
df.to_csv(W + "/screen.csv", index=False, float_format="%.4f")
passing = df[ok & (df.pass_strict == True)].sort_values(["v1", "id_bal"], ascending=[True, False])
mean_h = 0.75  # AMENDMENT 1 (AMENDMENTS.md): per-run estimate = R8 benchmark with 6-8 CPUs, not the CPU-starved screen mean
screen_mean_h = float(df.loc[ok, "gpu_h"].mean()) if ok.any() else float("nan")
n_cfg = 0
if len(passing):
    n_cfg = 2 if (min(len(passing), 2) * 10 * mean_h <= CAP_H) else 1
    n_cfg = min(n_cfg, len(passing))
chosen = passing.head(n_cfg)
plan = dict(screen_mean_gpu_h_as_run=screen_mean_h, n_screen_ok=int(ok.sum()), n_pass=int(len(passing)), mean_screen_gpu_h=mean_h, est_stage2_gpu_h=float(n_cfg * 10 * mean_h), cap_gpu_h=CAP_H,
            configs=[dict(name=r["name"], config=r["config"], K=int(r["K"]), recipe=r["recipe"], v1=float(r["v1"]), id_bal=float(r["id_bal"])) for _, r in chosen.iterrows()])
json.dump(plan, open(W + "/stage2_plan.json", "w"), indent=1)
best = df[ok].sort_values("v1").head(1)
L = ["# WO-17 screen gate (auto-generated)\n", "Gate: V1 <= %.2f and ID bal acc >= %.3f and ID bal acc >= %.2f (not degraded). Looser Appendix-O ID floor %.3f shown as a second column.\n" % (V1_MAX, ID_MIN, DEG, ID_LOOSE),
     "| run | config | K | recipe | source | V1 (heldout, 3 probe seeds) | V1 pca16 | ID bal acc | val bal acc | ID ECE | GPU-h | pass strict | pass ID>=0.508 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in df.iterrows():
    if r.status != "ok":
        L.append("| %s | %s | %d | %s | %s | | | | | | | | |" % (r["name"], r.config, r.K, r.recipe, r.status)); continue
    L.append("| %s | %s | %d | %s | %s | %.4f +/- %.4f | %.4f | %.4f | %.4f | %.4f | %.2f | %s | %s |" % (r["name"], r.config, r.K, r.recipe, r.source, r.v1, r.v1_sd, r.v1_pca16, r.id_bal, r.val_bal, r.ece, r.gpu_h,
                                                                                  "YES" if r.pass_strict else "no", "YES" if r.pass_loose_id508 else "no"))
L.append("")
if len(passing):
    L.append("Passing configs: %s. Stage 2: %d config(s) x lambda {0,2} x 5 seeds = %d runs, estimated %.1f GPU-h (cap %.0f)." % (", ".join(passing["name"]), n_cfg, 10 * n_cfg, n_cfg * 10 * mean_h, CAP_H))
else:
    b = best.iloc[0] if len(best) else None
    L.append("No configuration passes the gate. %s" % ("Lowest V1: %s V1 %.4f, ID bal acc %.4f." % (b["name"], b.v1, b.id_bal) if b is not None else "No run finished."))
open(W + "/SCREEN_GATE.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
if n_cfg and "--no-submit" not in sys.argv:
    out = subprocess.run(["sbatch", "--array=0-%d%%2" % (10 * n_cfg - 1), W + "/code/stage2.sbatch"], capture_output=True, text=True)
    print("STAGE2 SBATCH:", out.stdout.strip(), out.stderr.strip())
    open(W + "/stage2_submitted.txt", "w").write(out.stdout + out.stderr)
