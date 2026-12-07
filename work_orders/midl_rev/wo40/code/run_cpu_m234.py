#!/usr/bin/env python3
"""WO-40 CPU: mục 3 (regression variants), mục 2 last (clinical), mục 4 last (within-class)."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.linalg import lstsq
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
RES = ROOT / "results/paperB"
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W21 = Path(os.path.expanduser("~/midl_rev/wo21"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(W17 / "code"))
sys.path.insert(0, os.path.expanduser("~/midl_rev/wo07"))
import r5_common as C5
import r5cpu_common as RC
import r6_class_aware_heldout_probes as CA
import wo07 as W7

SEEDS = [42, 52, 62, 72, 82]
TAGS = [f"single_effb3_k16_T3_strong_cursched_ladv{lam}_s{s}" for lam in (0, 2) for s in SEEDS]
PANELS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
OODS = ["fitzpatrick17k", "mednode", "sd198", "pad_heldout"]
N_BOOT, RNG = 2000, 20261005
NV, MEL = 1, 0
MALIGN = ("MEL", "BCC", "SCC", "AK")
LABELS = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")
WEBB = np.array([np.sqrt(1.5), -np.sqrt(1.5), 1.0, -1.0, np.sqrt(0.5), -np.sqrt(0.5)])


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def ols(X, y):
    beta, _, _, _ = lstsq(X, y, rcond=None)
    return beta, y - X @ beta


def vif_pairwise(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    X = np.column_stack([np.ones(len(b)), b])
    beta, _, _, _ = lstsq(X, a, rcond=None)
    pred = X @ beta
    ss_tot = np.sum((a - a.mean()) ** 2)
    ss_res = np.sum((a - pred) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float("inf") if r2 >= 1.0 else float(1.0 / (1.0 - r2))


def design(df, leak_col, use_leak, use_recipe):
    cols = [np.ones(len(df)), df["shift_level"].to_numpy(float)]
    names = ["intercept", "shift_level"]
    if use_leak:
        cols.append(df[leak_col].to_numpy(float)); names.append("leakage")
    if use_recipe:
        recipes = sorted(df["recipe"].unique()); base = recipes[0]
        for r in recipes:
            if r == base: continue
            cols.append((df["recipe"] == r).to_numpy(float)); names.append(f"recipe_{r}")
    else:
        base = None
    return np.column_stack(cols), names, base


def wild_ci(df, ycol, leak_col, use_leak, use_recipe, cluster_fn):
    d = df.dropna(subset=[ycol, leak_col] if use_leak else [ycol]).copy()
    d["cluster"] = d.apply(cluster_fn, axis=1)
    X, names, base = design(d, leak_col, use_leak, use_recipe)
    y = d[ycol].to_numpy(float)
    beta, resid = ols(X, y)
    clusters = d["cluster"].to_numpy(); uniq = sorted(set(clusters))
    rng = np.random.default_rng(RNG)
    betas = np.zeros((N_BOOT, len(beta)))
    for b in range(N_BOOT):
        w_c = {c: rng.choice(WEBB) for c in uniq}
        w = np.array([w_c[c] for c in clusters])
        betas[b], _ = ols(X, X @ beta + w * resid)
    # pairs bootstrap: seed clusters
    seeds = np.array(sorted(d.seed.unique()))
    rng2 = np.random.default_rng(RNG + 7)
    pair_shift = []
    for _ in range(N_BOOT):
        pick = rng2.choice(seeds, size=len(seeds), replace=True)
        dd = pd.concat([d[d.seed == k] for k in pick], ignore_index=True)
        Xb, _, _ = design(dd, leak_col, use_leak, use_recipe)
        if np.linalg.matrix_rank(Xb) < Xb.shape[1]:
            continue
        yb = dd[ycol].to_numpy(float)
        bb, _ = ols(Xb, yb)
        pair_shift.append(bb[names.index("shift_level")])
    i = names.index("shift_level")
    out = {
        "n": int(len(d)), "n_cluster": len(uniq), "n_seeds": int(len(seeds)),
        "coef_shift": float(beta[i]),
        "ci_webb_lo": float(np.percentile(betas[:, i], 2.5)),
        "ci_webb_hi": float(np.percentile(betas[:, i], 97.5)),
        "ci_pairs_lo": float(np.percentile(pair_shift, 2.5)) if pair_shift else float("nan"),
        "ci_pairs_hi": float(np.percentile(pair_shift, 97.5)) if pair_shift else float("nan"),
    }
    if use_leak and "leakage" in names:
        j = names.index("leakage")
        out.update(coef_leakage=float(beta[j]),
                   leak_ci_webb_lo=float(np.percentile(betas[:, j], 2.5)),
                   leak_ci_webb_hi=float(np.percentile(betas[:, j], 97.5)),
                   vif_shift_leakage=vif_pairwise(d["shift_level"], d[leak_col]))
    else:
        out.update(coef_leakage=float("nan"), vif_shift_leakage=float("nan"))
    if use_recipe:
        out["vif_shift_recipe"] = vif_pairwise(d["shift_level"], pd.Categorical(d["recipe"]).codes.astype(float))
    else:
        out["vif_shift_recipe"] = float("nan")
    return out


def do_m3():
    print("=== mục 3 regression variants ===", flush=True)
    pool = pd.read_csv(RES / "r6/r1/cur/leakage_matched/pool.csv")
    d0 = pool[~pool.degraded].copy()
    assert len(d0) == 79, len(d0)
    # cells descriptive
    cells = (d0.groupby(["recipe", "lambda", "shift_level"], as_index=False)
             .agg(n=("seed", "size"), leakage=("leakage", "mean"),
                  maha_pad_heldout=("maha_pad_heldout", "mean")))
    cells.to_csv(W40 / "regression_cells.csv", index=False, float_format="%.6f")

    # R5: c_within from wo21 for R1
    inv = pd.read_csv(W21 / "inventory.csv")
    r1inv = inv[inv.family == "r1"].copy()
    # map prior shift0/50/100 -> shift_level
    def prior_to_shift(p):
        if str(p).startswith("shift"):
            return float(str(p).replace("shift", "")) / 100.0
        return float("nan")
    r1inv["shift_level"] = r1inv["prior"].map(prior_to_shift)
    r1inv["lambda"] = r1inv["lam"].astype(float)
    # match pool R1 tags via seed/lam/shift
    r1pool = d0[d0.recipe == "R1"].copy()
    merged = r1pool.merge(r1inv[["lambda", "shift_level", "seed", "leak_c_withinclass", "tag"]],
                          on=["lambda", "shift_level", "seed"], how="left", suffixes=("", "_inv"))
    n_r5 = merged["leak_c_withinclass"].notna().sum()

    # R4 V1 availability
    hp = pd.read_csv(RES / "r5/heldout_probes/summary.csv")
    t1 = pd.read_csv(RES / "r5/t1last/summary.csv")
    t1l = t1[t1.checkpoint == "last"][["run", "heldout_leakage_V1"]].rename(columns={"run": "tag", "heldout_leakage_V1": "v1"})
    # Prefer Table1 V1 from t1last; for others use heldout_linear only as candidate — but WO requires Table-1 definition.
    # Saved Table-1-definition V1 is only guaranteed for Table1 tags in t1last; R1/A4 lack heldout_probe V1 in summaries.
    # heldout_probes.heldout_linear overlaps 74/79 but is not identical to Table1 V1 → treat missing exact V1 as not run.
    v1_map = dict(zip(t1l.tag, t1l.v1))
    # Also try wo17-style heldout_probe.json under known run dirs (exact V1)
    missing_v1 = []
    v1_vals = []
    for _, r in d0.iterrows():
        tag = r.tag
        v = v1_map.get(tag)
        if v is None:
            # try heldout_probe.json next to features for R1/A4/Table1
            cands = [
                RES / "r6/r1/cur/runs" / tag / "heldout_probe.json",
                RES / "r5/p8/main/heldout_probe/per_run" / f"{tag}.json",
                RES / "r5/t1last/runs" / tag / "heldout_probe.json",
            ]
            for c in cands:
                if c.exists():
                    j = json.load(open(c))
                    v = j.get("V1", {}).get("bal_acc_mean") or j.get("v1")
                    break
        if v is None:
            missing_v1.append(tag)
            v1_vals.append(float("nan"))
        else:
            v1_vals.append(float(v))
    d0 = d0.copy(); d0["v1"] = v1_vals

    variants = []
    # R0
    variants.append(("R0", d0, "leakage", True, True, lambda r: f"{r['recipe']}|{r['lambda']:g}|{r['shift_level']}"))
    # R1 drop lam0
    d1 = d0[d0["lambda"] != 0].copy()
    variants.append(("R1", d1, "leakage", True, True, lambda r: f"{r['recipe']}|{r['lambda']:g}|{r['shift_level']}"))
    # R2 R1 recipe only
    d2 = d0[d0.recipe == "R1"].copy()
    variants.append(("R2", d2, "leakage", True, False, lambda r: f"{r['lambda']:g}|{r['shift_level']}"))
    # R3 shift only
    variants.append(("R3", d2, "leakage", False, False, lambda r: f"{r['lambda']:g}|{r['shift_level']}"))

    rows = []
    notes = []
    for name, df, leak_col, use_leak, use_recipe, cfn in variants:
        for ood in OODS:
            ycol = f"maha_{ood}"
            r = wild_ci(df, ycol, leak_col, use_leak, use_recipe, cfn)
            r.update(variant=name, ood=ood, status="ok", note="")
            rows.append(r)
            print(f"  {name} {ood}: n={r['n']} shift={r['coef_shift']:.4f} webb=[{r['ci_webb_lo']:.4f},{r['ci_webb_hi']:.4f}]", flush=True)

    # R4
    if missing_v1:
        note = "not run: V1 missing for " + ",".join(missing_v1)
        notes.append(note)
        for ood in OODS:
            rows.append(dict(variant="R4", ood=ood, n=79, n_cluster=None, status="not run", note=note,
                             coef_shift=float("nan"), ci_webb_lo=float("nan"), ci_webb_hi=float("nan"),
                             ci_pairs_lo=float("nan"), ci_pairs_hi=float("nan"),
                             coef_leakage=float("nan"), vif_shift_leakage=float("nan"), vif_shift_recipe=float("nan")))
        print("  R4", note, flush=True)
    else:
        for ood in OODS:
            r = wild_ci(d0, f"maha_{ood}", "v1", True, True, lambda r: f"{r['recipe']}|{r['lambda']:g}|{r['shift_level']}")
            r.update(variant="R4", ood=ood, status="ok", note="")
            rows.append(r)

    # R5
    if n_r5 < 29:
        note = f"not run: c_within available for {n_r5}/29 R1 runs"
        notes.append(note)
        for ood in OODS:
            rows.append(dict(variant="R5", ood=ood, n=n_r5, status="not run", note=note,
                             coef_shift=float("nan"), ci_webb_lo=float("nan"), ci_webb_hi=float("nan"),
                             ci_pairs_lo=float("nan"), ci_pairs_hi=float("nan"),
                             coef_leakage=float("nan"), vif_shift_leakage=float("nan"), vif_shift_recipe=float("nan")))
        print("  R5", note, flush=True)
    else:
        d5 = merged.dropna(subset=["leak_c_withinclass"]).copy()
        d5["c_within"] = d5["leak_c_withinclass"]
        for ood in OODS:
            r = wild_ci(d5, f"maha_{ood}", "c_within", True, False, lambda r: f"{r['lambda']:g}|{r['shift_level']}")
            r.update(variant="R5", ood=ood, status="ok", note="")
            rows.append(r)
            print(f"  R5 {ood}: n={r['n']} shift={r['coef_shift']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(W40 / "regression_variants.csv", index=False, float_format="%.6f")
    json.dump({"notes": notes, "missing_v1": missing_v1, "r5_n": int(n_r5)}, open(W40 / "regression_notes.json", "w"), indent=1)
    print("wrote regression_variants.csv", flush=True)


def feat_key(fd: Path) -> str:
    z = np.load(fd / "isic_train.npz")
    return "z" if "z" in z.files else "z_lesion_norm"


def clinical_one(fd: Path, key: str, fz, sd198, grp, lab_fitz, lab_sd):
    M = W7.Maha(str(fd), key=key)
    sval = M.score("isic_val")[0]
    stest = M.score("isic_test")[0]
    tau_val = float(np.quantile(sval, 0.95))
    tau_test = float(np.quantile(stest, 0.95))
    out = {"tau_val": tau_val, "tau_test": tau_test}
    # pad acceptance at test thr
    spad, _, _ = M.score("pad_heldout")
    out["pad_accept_test_thr"] = float(np.mean(spad <= tau_test))
    for sname, ymap in (("fitzpatrick17k", lab_fitz), ("sd198", lab_sd)):
        so, yo, lg = M.score(sname)
        e = np.exp(lg - lg.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
        accepted = so <= tau_val
        pred = lg.argmax(1)
        pred_nv09 = (pred == NV) & (p[:, NV] > 0.9)
        blk = {}
        for cname in MALIGN:
            c = LABELS.index(cname)
            m = ymap == c
            n = int(m.sum())
            blk[cname] = dict(n=n,
                              share_accepted=float(accepted[m].mean()) if n else float("nan"),
                              share_nv09=float(pred_nv09[m].mean()) if n else float("nan"),
                              k_accepted=int(accepted[m].sum()) if n else 0,
                              k_nv09=int(pred_nv09[m].sum()) if n else 0)
        out[sname] = blk
        if sname == "fitzpatrick17k":
            # MEL by skin type
            ismel = ymap == MEL
            mel_skin = {}
            for gname in ("I-II", "III-IV", "V-VI", "unknown", "all"):
                gm = np.ones(len(ymap), bool) if gname == "all" else (grp == gname)
                m = ismel & gm
                n = int(m.sum())
                mel_skin[gname] = dict(n=n,
                                       share_accepted=float(accepted[m].mean()) if n else float("nan"),
                                       share_nv09=float(pred_nv09[m].mean()) if n else float("nan"),
                                       k_nv09=int(pred_nv09[m].sum()) if n else 0,
                                       k_accepted=int(accepted[m].sum()) if n else 0)
            out["mel_by_skintype"] = mel_skin
    return out


def map_fitz_labels(fz):
    # clinical_t1last map
    mp = {"melanoma": "MEL", "basal cell carcinoma": "BCC", "squamous cell carcinoma": "SCC",
          "actinic keratosis": "AK", "dermatofibroma": "DF", "congenital nevus": "NV"}
    lab = np.full(len(fz), -1, int)
    for i, v in enumerate(fz.label.to_numpy()):
        if v in mp and mp[v] in LABELS:
            lab[i] = LABELS.index(mp[v])
    return lab


def do_m2_last():
    print("=== mục 2 clinical last ===", flush=True)
    stems = RC.fitz_stems()
    fz = pd.read_csv(RES / "phase11_third_domain/fitzpatrick17k.csv").drop_duplicates("md5hash").set_index("md5hash").loc[stems]
    ftype = fz.fitzpatrick_scale.to_numpy()
    grp = np.where(np.isin(ftype, (1, 2)), "I-II", np.where(np.isin(ftype, (3, 4)), "III-IV",
                  np.where(np.isin(ftype, (5, 6)), "V-VI", "unknown")))
    sd198 = pd.read_csv(RES / "r5/p7a/sets/sd198.csv")
    lab_fitz = map_fitz_labels(fz)
    # sd198 mapped already to ISIC labels
    lab_sd = np.array([LABELS.index(x) if x in LABELS else -1 for x in sd198.mapped.to_numpy()])

    per = []
    for tag in TAGS:
        fd = W17 / "runs/stage2" / tag / "features"
        key = feat_key(fd)
        lam = 2.0 if "ladv2_" in tag else 0.0
        seed = int(tag.rsplit("_s", 1)[1])
        rec = clinical_one(fd, key, fz, sd198, grp, lab_fitz, lab_sd)
        # summary.json xfer/ece
        summ = json.load(open(W17 / "runs/stage2" / tag / "summary.json"))
        xfer = summ.get("xfer_pad_heldout_6class", {})
        row = dict(tag=tag, lam=lam, seed=seed, checkpoint="last", gate="meets 0.528",
                   id_bal=summ["id_balanced_acc"],
                   ood_ece_pad=summ.get("ood_ece_pad_heldout"),
                   xfer_pad_6class_bal=xfer.get("balanced_accuracy"),
                   pad_accept_test_thr=rec["pad_accept_test_thr"], tau_val=rec["tau_val"])
        for sname in ("fitzpatrick17k", "sd198"):
            for cname in MALIGN:
                b = rec[sname][cname]
                row[f"{sname}_{cname}_n"] = b["n"]
                row[f"{sname}_{cname}_accept"] = b["share_accepted"]
                row[f"{sname}_{cname}_nv09"] = b["share_nv09"]
                row[f"{sname}_{cname}_k_nv09"] = b["k_nv09"]
                row[f"{sname}_{cname}_k_accept"] = b["k_accepted"]
        for gname, b in rec["mel_by_skintype"].items():
            row[f"fitz_MEL_{gname}_n"] = b["n"]
            row[f"fitz_MEL_{gname}_nv09"] = b["share_nv09"]
            row[f"fitz_MEL_{gname}_accept"] = b["share_accepted"]
            row[f"fitz_MEL_{gname}_k_nv09"] = b["k_nv09"]
        per.append(row)
        print(f"  {tag} MEL nv09 fitz={rec['fitzpatrick17k']['MEL']['share_nv09']:.4f} sd={rec['sd198']['MEL']['share_nv09']:.4f}", flush=True)

    per_df = pd.DataFrame(per)
    per_df.to_csv(W40 / "clinical_per_run_last.csv", index=False, float_format="%.6f")

    # aggregate by lam: mean + Wilson on mean rate*n + seed-pool clinical CI (bootstrap over seeds of rates)
    rows = []
    mel_rows = []
    for lam, g in per_df.groupby("lam"):
        row = dict(model="single_encoder_stage2", checkpoint="last", lam=float(lam), n_seeds=len(g),
                   gate="meets 0.528 (WO-17 stage2)", id_bal_mean=float(g.id_bal.mean()),
                   ood_ece_pad_mean=float(g.ood_ece_pad.mean()),
                   xfer_pad_6class_bal_mean=float(g.xfer_pad_6class_bal.mean()),
                   pad_accept_test_thr_mean=float(g.pad_accept_test_thr.mean()))
        for sname in ("fitzpatrick17k", "sd198"):
            for cname in MALIGN:
                rates = g[f"{sname}_{cname}_nv09"].to_numpy(float)
                acc = g[f"{sname}_{cname}_accept"].to_numpy(float)
                n = int(g[f"{sname}_{cname}_n"].iloc[0])
                m = float(rates.mean()); am = float(acc.mean())
                # Wilson on pooled mean as if m*n events (WO-07 style on mean)
                wl = wilson(m * n, n); wa = wilson(am * n, n)
                # clinical-like: bootstrap mean of seed rates
                rng = np.random.default_rng(RNG)
                boot = [rates[rng.integers(0, len(rates), len(rates))].mean() for _ in range(N_BOOT)]
                boot_a = [acc[rng.integers(0, len(acc), len(acc))].mean() for _ in range(N_BOOT)]
                row[f"{sname}_{cname}_nv09_mean"] = m
                row[f"{sname}_{cname}_nv09_wilson_lo"] = wl[0]
                row[f"{sname}_{cname}_nv09_wilson_hi"] = wl[1]
                row[f"{sname}_{cname}_nv09_boot_lo"] = float(np.percentile(boot, 2.5))
                row[f"{sname}_{cname}_nv09_boot_hi"] = float(np.percentile(boot, 97.5))
                row[f"{sname}_{cname}_accept_mean"] = am
                row[f"{sname}_{cname}_accept_wilson_lo"] = wa[0]
                row[f"{sname}_{cname}_accept_wilson_hi"] = wa[1]
                row[f"{sname}_{cname}_accept_boot_lo"] = float(np.percentile(boot_a, 2.5))
                row[f"{sname}_{cname}_accept_boot_hi"] = float(np.percentile(boot_a, 97.5))
        rows.append(row)
        for gname in ("all", "I-II", "III-IV", "V-VI", "unknown"):
            rates = g[f"fitz_MEL_{gname}_nv09"].to_numpy(float)
            n = int(g[f"fitz_MEL_{gname}_n"].iloc[0])
            m = float(rates.mean()); wl = wilson(m * n, n)
            mel_rows.append(dict(model="single_encoder_stage2", checkpoint="last", lam=float(lam),
                                 group=gname, n_mel=n, nv09_mean=m, wilson_lo=wl[0], wilson_hi=wl[1],
                                 per_seed=" ".join(f"{x:.4f}" for x in rates)))
    # dual encoder from clinical_t1last
    clin = json.load(open(RES / "r5/posthoc/clinical_t1last/results.json"))
    for key, lab in (("main_last λ=0", 0.0), ("main_last λ=2", 2.0)):
        cell = clin["cells"][key]
        row = dict(model="dual_encoder_t1last", checkpoint="last", lam=lab, n_seeds=5,
                   gate="below gate (dual)", id_bal_mean=float("nan"),
                   ood_ece_pad_mean=float("nan"), xfer_pad_6class_bal_mean=float("nan"),
                   pad_accept_test_thr_mean=float("nan"),
                   note="numbers from clinical_t1last/results.json")
        for sname in ("fitzpatrick17k", "sd198"):
            for cname in MALIGN:
                b = cell["sets"][sname]["classes"][cname]
                def _m(x):
                    return float(x["mean"]) if isinstance(x, dict) else float(x)
                row[f"{sname}_{cname}_nv09_mean"] = _m(b["share_pred_nv_conf09"])
                row[f"{sname}_{cname}_nv09_boot_lo"] = b["nv09_ci"][0]
                row[f"{sname}_{cname}_nv09_boot_hi"] = b["nv09_ci"][1]
                row[f"{sname}_{cname}_accept_mean"] = _m(b["share_accepted_id"])
                row[f"{sname}_{cname}_accept_boot_lo"] = b["accepted_ci"][0]
                row[f"{sname}_{cname}_accept_boot_hi"] = b["accepted_ci"][1]
                row[f"{sname}_{cname}_nv09_wilson_lo"] = float("nan")
                row[f"{sname}_{cname}_nv09_wilson_hi"] = float("nan")
        rows.append(row)

    pd.DataFrame(rows).to_csv(W40 / "clinical_by_model.csv", index=False, float_format="%.6f")
    pd.DataFrame(mel_rows).to_csv(W40 / "mel_by_skintype.csv", index=False, float_format="%.6f")
    print("wrote clinical_by_model.csv mel_by_skintype.csv", flush=True)


def do_m4_last():
    print("=== mục 4 within-class last ===", flush=True)
    # monkeypatch REP to z for wo17 features
    old = CA.REP
    CA.REP = "z"
    rows = []
    feat_root = W17 / "runs/stage2"
    # analyse_run expects feat_root/tag/{isic_test,pad_heldout}.npz — but wo17 has features/ subdir
    # so build a shadow root with symlinks features content as tag dirs
    shadow = W40 / "shadow_feat_last"
    shadow.mkdir(parents=True, exist_ok=True)
    for tag in TAGS:
        src = feat_root / tag / "features"
        dst = shadow / tag
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or dst.is_dir():
                pass
        else:
            os.symlink(src, dst)
        an = CA.analyse_run(shadow, tag)
        te = np.load(src / "isic_test.npz")
        id_bal = float(balanced_accuracy_score(te["labels"].astype(int), te["logits"].argmax(1)))
        lam = 2.0 if "ladv2_" in tag else 0.0
        seed = int(tag.rsplit("_s", 1)[1])
        rows.append(dict(
            tag=tag, lam=lam, seed=seed, checkpoint="last",
            id_bal=id_bal,
            a_unweighted=an["unweighted_a"]["bal_acc_mean"],
            b_classbal=an["class_balanced_b"]["bal_acc_mean"],
            c_within=an["within_class_c"]["bal_acc_mean"],
            c_n_eligible=an["within_class_c"]["n_eligible_classes"],
        ))
        print(f"  {tag} a={rows[-1]['a_unweighted']:.4f} b={rows[-1]['b_classbal']:.4f} c={rows[-1]['c_within']:.4f}", flush=True)
    CA.REP = old
    # reference r12 prior100 from slice1
    s1 = pd.read_csv(ROOT / "work_orders/midl_rev/wo21/slice1.csv")
    ref = s1[s1.cell.str.contains("r12 prior100")].copy()
    out = pd.DataFrame(rows)
    # add cell means
    summary = []
    for lam, g in out.groupby("lam"):
        summary.append(dict(cell=f"wo17 stage2 last lam={lam:g}", n=len(g),
                            a_mean=g.a_unweighted.mean(), b_mean=g.b_classbal.mean(), c_mean=g.c_within.mean(),
                            ref_note="compare to r12 prior100 slice1: 0.7467/0.6175/0.6185 at lam 0/0.5/2 for c"))
    for _, r in ref.iterrows():
        summary.append(dict(cell=r.cell, n=r.n, a_mean=r.a_unweighted_context_mean, b_mean=r.b_classbal_context_mean,
                            c_mean=r.c_within_mean, ref_note="r12 prior100 slice1 reference"))
    out.to_csv(W40 / "within_class_leakage_last.csv", index=False, float_format="%.6f")
    pd.DataFrame(summary).to_csv(W40 / "within_class_leakage.csv", index=False, float_format="%.6f")
    # keep main name as last-only for now; aggregate will append bestval
    print("wrote within_class_leakage*.csv", flush=True)


def main():
    W40.mkdir(parents=True, exist_ok=True)
    do_m3()
    do_m2_last()
    do_m4_last()
    (W40 / "cpu_m234_DONE.flag").write_text("ok\n")
    print("=== CPU m2last/m3/m4last DONE ===", flush=True)


if __name__ == "__main__":
    main()
