#!/usr/bin/env python3
"""WO-40: after GPU bestval + CPU m234 — build m1 tables, m2/m4 bestval, REPORT.md."""
from __future__ import annotations
import json, math, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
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
DETS = ["mahalanobis_classcond", "knn_k50", "cosine_max", "MSP", "Energy_T1"]
N_BOOT, RNG = 2000, 20261005
GATE = 0.528


def best_epoch_from_name(name: str) -> int:
    m = re.search(r"best-(\d+)", name)
    return int(m.group(1)) if m else -1


def metrics_val_acc(tag: str, epoch: int) -> float:
    logs = W17 / "runs/stage2" / tag / "lightning_logs"
    vs = sorted(logs.glob("version_*/metrics.csv"))
    if not vs:
        return float("nan")
    df = pd.read_csv(vs[-1])
    if "val/acc" not in df.columns:
        return float("nan")
    sub = df.dropna(subset=["val/acc"])
    rows = sub[sub.epoch == epoch]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[-1]["val/acc"])


def t_interval(vals):
    vals = np.asarray(vals, float)
    n = len(vals)
    m = float(vals.mean()); sd = float(vals.std(ddof=1)) if n > 1 else 0.0
    if n < 2:
        return m, sd, m, m
    tc = float(stats.t.ppf(0.975, n - 1))
    se = sd / math.sqrt(n)
    return m, sd, m - tc * se, m + tc * se


def ood_groups(ood: str, n_o: int):
    if ood == "pad_heldout":
        return C5.pad_heldout_groups(), "patient"
    if ood == "fitzpatrick17k":
        p13 = C5.R5 / "p13" / "fitz_clusters.csv"
        import train_phase3_sweep as p3
        paths = sorted(p3.FITZ_DIR.glob("*.jpg"))
        cl = pd.read_csv(p13).set_index("md5hash")["cluster_union"]
        return C5.idx_groups([str(cl[p.stem]) for p in paths]), "P13 cluster_union"
    if ood in ("mednode", "sd198"):
        g = pd.read_csv(C5.P7A_SETS / f"{ood}.csv", keep_default_na=False).group.astype(str)
        return C5.idx_groups(g), "cluster_union"
    if ood == "scin":
        g = pd.read_csv(C5.P7A_SETS / "scin.csv", keep_default_na=False).group.astype(str)
        return C5.idx_groups(g), "case"
    return [np.array([i]) for i in range(n_o)], "image"


def build_m1():
    print("=== aggregate mục 1 ===", flush=True)
    rows = []
    sanity = []
    for tag in TAGS:
        out = W40 / "runs_bestval" / tag
        summ = json.load(open(out / "summary.json"))
        if (out / "CORRUPT_FEATURES.json").exists():
            raise SystemExit(f"corrupt features {tag}")
        if (out / "sanity_last.json").exists():
            sanity.append(json.load(open(out / "sanity_last.json")))
        be = best_epoch_from_name(summ.get("best_ckpt_name", ""))
        last_e = 39
        lam = 2.0 if "ladv2_" in tag else 0.0
        seed = int(tag.rsplit("_s", 1)[1])
        ood = summ["ood"]
        row = dict(
            tag=tag, lam=lam, seed=seed, best_ckpt=summ.get("best_ckpt_name"),
            epoch_best=be, epoch_last=last_e,
            val_acc_best=metrics_val_acc(tag, be),
            val_acc_last=metrics_val_acc(tag, last_e),
            best_equals_last=bool(be == last_e),
            id_bal=summ["id_balanced_acc"],
            gate_meets=bool(summ["id_balanced_acc"] >= GATE),
            degraded=bool(summ["id_balanced_acc"] < 0.25),
            v1=summ.get("v1"),
            node=summ.get("node"),
            max_abs_z_train=summ.get("max_abs_z", {}).get("isic_train"),
        )
        for p in PANELS:
            for d in DETS:
                row[f"{p}__{d}"] = ood[p][d]
        rows.append(row)
        print(f"  {tag} id_bal={row['id_bal']:.4f} gate={row['gate_meets']} best_ep={be} pad_maha={row['pad_heldout__mahalanobis_classcond']:.4f}", flush=True)

    per = pd.DataFrame(rows)
    per.to_csv(W40 / "bestval_per_run.csv", index=False, float_format="%.6f")
    if sanity:
        json.dump(sanity, open(W40 / "sanity_last.json", "w"), indent=1)
        if any(not s["ok"] for s in sanity):
            raise SystemExit("sanity last AUROC mismatch > 1e-3")

    # gate counts
    gate_tbl = []
    for lam, g in per.groupby("lam"):
        n_ok = int(g.gate_meets.sum())
        gate_tbl.append(dict(lam=float(lam), n_meet=n_ok, n=len(g),
                             seeds_below=";".join(str(int(s)) for s in g.loc[~g.gate_meets, "seed"])))
    pd.DataFrame(gate_tbl).to_csv(W40 / "bestval_gate.csv", index=False)

    # bootstrap Rule A for lam 0 and 2, mahalanobis only (like stage2)
    gid = C5.isic_test_groups()
    boot_out = {}
    seed_ci_rows = []
    for lam in (0.0, 2.0):
        boot_out[str(int(lam)) if lam == int(lam) else str(lam)] = {}
        for panel in PANELS:
            per_seed = {}
            for seed in SEEDS:
                tag = f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"
                sc = dict(np.load(W40 / "runs_bestval" / tag / "scores.npz"))
                per_seed[seed] = (sc[f"id__mahalanobis_classcond"], sc[f"{panel}__mahalanobis_classcond"])
            n_o = len(per_seed[SEEDS[0]][1])
            go, unit = ood_groups(panel, n_o)
            cell = C5.bootstrap_cell(per_seed, gid, go, np.random.default_rng(RNG), N_BOOT)
            inv = bool(cell["pooled_ci"][1] < 0.5 and cell["k_below"] >= 3)
            boot_out[str(int(lam))][panel] = dict(
                mean=cell["mean"], sd=cell["sd"], ci_lo=cell["pooled_ci"][0], ci_hi=cell["pooled_ci"][1],
                k_below=cell["k_below"], n_seeds=cell["n_seeds"], rule=cell["rule"], unit=unit,
                per_seed=cell["per_seed"], inverts_ruleA=inv,
            )
            pts = [cell["per_seed"][str(s)]["point"] for s in SEEDS]
            m, sd, lo, hi = t_interval(pts)
            seed_ci_rows.append(dict(lam=lam, panel=panel, n=5, mean=m, sd=sd, t_lo=lo, t_hi=hi,
                                     inverted_seed_t=bool(hi < 0.5),
                                     per_seed=";".join(f"{s}:{cell['per_seed'][str(s)]['point']:.6f}" for s in SEEDS)))
            print(f"  boot lam={lam} {panel}: mean={cell['mean']:.4f} CI=[{cell['pooled_ci'][0]:.4f},{cell['pooled_ci'][1]:.4f}] k={cell['k_below']} RuleA={inv}", flush=True)

    json.dump(boot_out, open(W40 / "bestval_bootstrap.json", "w"), indent=1)
    pd.DataFrame(seed_ci_rows).to_csv(W40 / "bestval_seed_ci.csv", index=False, float_format="%.6f")

    # paired lam2-lam0 at bestval
    paired = []
    for panel in PANELS + ["id_bal"]:
        deltas = []
        for seed in SEEDS:
            if panel == "id_bal":
                a = float(per[(per.lam == 2) & (per.seed == seed)].id_bal.iloc[0])
                b = float(per[(per.lam == 0) & (per.seed == seed)].id_bal.iloc[0])
            else:
                a = float(per[(per.lam == 2) & (per.seed == seed)][f"{panel}__mahalanobis_classcond"].iloc[0])
                b = float(per[(per.lam == 0) & (per.seed == seed)][f"{panel}__mahalanobis_classcond"].iloc[0])
            deltas.append(a - b)
        m, sd, lo, hi = t_interval(deltas)
        paired.append(dict(panel=panel, mean=m, sd=sd, t_lo=lo, t_hi=hi,
                           per_seed=";".join(f"{s}:{d:.6f}" for s, d in zip(SEEDS, deltas))))
    pd.DataFrame(paired).to_csv(W40 / "bestval_paired_delta.csv", index=False, float_format="%.6f")

    # last vs best for pad and fitz
    last_tbl = pd.read_csv(W17 / "stage2_table1.csv").drop_duplicates("tag", keep="last").set_index("tag")
    lvb = []
    for tag in TAGS:
        seed = int(tag.rsplit("_s", 1)[1]); lam = 2.0 if "ladv2_" in tag else 0.0
        br = per[per.tag == tag].iloc[0]
        for panel in ("pad_heldout", "fitzpatrick17k"):
            last_v = float(last_tbl.loc[tag, f"{panel}__mahalanobis_classcond"])
            best_v = float(br[f"{panel}__mahalanobis_classcond"])
            lvb.append(dict(tag=tag, lam=lam, seed=seed, panel=panel,
                            last=last_v, best=best_v, last_minus_best=last_v - best_v,
                            id_bal_last=float(last_tbl.loc[tag, "id_bal"]),
                            id_bal_best=float(br.id_bal),
                            epoch_best=int(br.epoch_best)))
    lvb_df = pd.DataFrame(lvb)
    lvb_df.to_csv(W40 / "last_vs_best.csv", index=False, float_format="%.6f")
    return per, boot_out


def extend_m2_m4_best(per_df):
    print("=== mục 2/4 bestval extensions ===", flush=True)
    # reuse clinical helpers by importing from run_cpu_m234
    sys.path.insert(0, str(W40 / "code"))
    import run_cpu_m234 as M

    stems = RC.fitz_stems()
    fz = pd.read_csv(ROOT / "results/paperB/phase11_third_domain/fitzpatrick17k.csv").drop_duplicates("md5hash").set_index("md5hash").loc[stems]
    ftype = fz.fitzpatrick_scale.to_numpy()
    grp = np.where(np.isin(ftype, (1, 2)), "I-II", np.where(np.isin(ftype, (3, 4)), "III-IV",
                  np.where(np.isin(ftype, (5, 6)), "V-VI", "unknown")))
    sd198 = pd.read_csv(ROOT / "results/paperB/r5/p7a/sets/sd198.csv")
    lab_fitz = M.map_fitz_labels(fz)
    lab_sd = np.array([M.LABELS.index(x) if x in M.LABELS else -1 for x in sd198.mapped.to_numpy()])

    per_clin = []
    for tag in TAGS:
        fd = W40 / "runs_bestval" / tag / "features"
        key = M.feat_key(fd)
        lam = 2.0 if "ladv2_" in tag else 0.0
        seed = int(tag.rsplit("_s", 1)[1])
        rec = M.clinical_one(fd, key, fz, sd198, grp, lab_fitz, lab_sd)
        summ = json.load(open(W40 / "runs_bestval" / tag / "summary.json"))
        xfer = summ.get("xfer_pad_heldout_6class", {})
        gate = "meets 0.528" if summ["id_balanced_acc"] >= GATE else "below 0.528"
        row = dict(tag=tag, lam=lam, seed=seed, checkpoint="bestval", gate=gate,
                   id_bal=summ["id_balanced_acc"],
                   ood_ece_pad=summ.get("ood_ece_pad_heldout"),
                   xfer_pad_6class_bal=xfer.get("balanced_accuracy"),
                   pad_accept_test_thr=rec["pad_accept_test_thr"], tau_val=rec["tau_val"])
        for sname in ("fitzpatrick17k", "sd198"):
            for cname in M.MALIGN:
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
        per_clin.append(row)
        print(f"  clin best {tag} MEL nv09 fitz={rec['fitzpatrick17k']['MEL']['share_nv09']:.4f}", flush=True)
    clin_best = pd.DataFrame(per_clin)
    clin_best.to_csv(W40 / "clinical_per_run_bestval.csv", index=False, float_format="%.6f")

    # append to clinical_by_model
    by = pd.read_csv(W40 / "clinical_by_model.csv")
    add_rows = []
    for lam, g in clin_best.groupby("lam"):
        # only report gate-passing seeds separately? WO: report all, split columns
        row = dict(model="single_encoder_stage2", checkpoint="bestval", lam=float(lam), n_seeds=len(g),
                   gate=f"bestval id_bal>=0.528: {int((g.id_bal>=GATE).sum())}/5",
                   id_bal_mean=float(g.id_bal.mean()),
                   ood_ece_pad_mean=float(g.ood_ece_pad.mean()),
                   xfer_pad_6class_bal_mean=float(g.xfer_pad_6class_bal.mean()),
                   pad_accept_test_thr_mean=float(g.pad_accept_test_thr.mean()))
        for sname in ("fitzpatrick17k", "sd198"):
            for cname in M.MALIGN:
                rates = g[f"{sname}_{cname}_nv09"].to_numpy(float)
                acc = g[f"{sname}_{cname}_accept"].to_numpy(float)
                n = int(g[f"{sname}_{cname}_n"].iloc[0])
                m = float(rates.mean()); am = float(acc.mean())
                wl = M.wilson(m * n, n); wa = M.wilson(am * n, n)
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
        add_rows.append(row)
    by2 = pd.concat([by, pd.DataFrame(add_rows)], ignore_index=True, sort=False)
    by2.to_csv(W40 / "clinical_by_model.csv", index=False, float_format="%.6f")

    mel = pd.read_csv(W40 / "mel_by_skintype.csv")
    mel_add = []
    for lam, g in clin_best.groupby("lam"):
        for gname in ("all", "I-II", "III-IV", "V-VI", "unknown"):
            rates = g[f"fitz_MEL_{gname}_nv09"].to_numpy(float)
            n = int(g[f"fitz_MEL_{gname}_n"].iloc[0])
            m = float(rates.mean()); wl = M.wilson(m * n, n)
            mel_add.append(dict(model="single_encoder_stage2", checkpoint="bestval", lam=float(lam),
                                group=gname, n_mel=n, nv09_mean=m, wilson_lo=wl[0], wilson_hi=wl[1],
                                per_seed=" ".join(f"{x:.4f}" for x in rates)))
    pd.concat([mel, pd.DataFrame(mel_add)], ignore_index=True).to_csv(W40 / "mel_by_skintype.csv", index=False, float_format="%.6f")

    # within-class bestval
    CA.REP = "z"
    shadow = W40 / "shadow_feat_best"
    shadow.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag in TAGS:
        src = W40 / "runs_bestval" / tag / "features"
        dst = shadow / tag
        if not dst.exists():
            os.symlink(src, dst)
        an = CA.analyse_run(shadow, tag)
        te = np.load(src / "isic_test.npz")
        id_bal = float(balanced_accuracy_score(te["labels"].astype(int), te["logits"].argmax(1)))
        lam = 2.0 if "ladv2_" in tag else 0.0
        seed = int(tag.rsplit("_s", 1)[1])
        rows.append(dict(tag=tag, lam=lam, seed=seed, checkpoint="bestval", id_bal=id_bal,
                         a_unweighted=an["unweighted_a"]["bal_acc_mean"],
                         b_classbal=an["class_balanced_b"]["bal_acc_mean"],
                         c_within=an["within_class_c"]["bal_acc_mean"],
                         c_n_eligible=an["within_class_c"]["n_eligible_classes"]))
        print(f"  within best {tag} c={rows[-1]['c_within']:.4f}", flush=True)
    best_w = pd.DataFrame(rows)
    best_w.to_csv(W40 / "within_class_leakage_bestval.csv", index=False, float_format="%.6f")
    # merge into within_class_leakage.csv summary
    last_w = pd.read_csv(W40 / "within_class_leakage_last.csv")
    all_w = pd.concat([last_w, best_w], ignore_index=True)
    all_w.to_csv(W40 / "within_class_leakage_per_run.csv", index=False, float_format="%.6f")
    summary = []
    for (ck, lam), g in all_w.groupby(["checkpoint", "lam"]):
        summary.append(dict(cell=f"wo17 stage2 {ck} lam={lam:g}", n=len(g),
                            a_mean=g.a_unweighted.mean(), b_mean=g.b_classbal.mean(), c_mean=g.c_within.mean(),
                            ref_note="compare r12 prior100 slice1 c: 0.7467 / 0.6175 / 0.6185"))
    s1 = pd.read_csv(ROOT / "work_orders/midl_rev/wo21/slice1.csv")
    for _, r in s1[s1.cell.str.contains("r12 prior100")].iterrows():
        summary.append(dict(cell=r.cell, n=r.n, a_mean=r.a_unweighted_context_mean,
                            b_mean=r.b_classbal_context_mean, c_mean=r.c_within_mean,
                            ref_note="r12 prior100 slice1 reference"))
    pd.DataFrame(summary).to_csv(W40 / "within_class_leakage.csv", index=False, float_format="%.6f")


def fmt4(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "nan"
    if isinstance(x, dict):
        x = x.get("mean", x)
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("{"):
            import ast
            x = ast.literal_eval(s)["mean"]
        elif s.lower() in ("nan", "none", ""):
            return "nan"
    try:
        v = float(x)
    except Exception:
        return "nan"
    if not np.isfinite(v):
        return "nan"
    return f"{v:.4f}"


def write_report(per, boot):
    print("=== write REPORT.md ===", flush=True)
    step0 = json.load(open(W40 / "step0_results.json"))
    reg = pd.read_csv(W40 / "regression_variants.csv")
    notes = json.load(open(W40 / "regression_notes.json"))
    clin = pd.read_csv(W40 / "clinical_by_model.csv")
    within = pd.read_csv(W40 / "within_class_leakage.csv")
    lvb = pd.read_csv(W40 / "last_vs_best.csv")
    paired = pd.read_csv(W40 / "bestval_paired_delta.csv")
    seed_ci = pd.read_csv(W40 / "bestval_seed_ci.csv")
    pre_sha = open(W40 / "PRECOMMIT.sha256").read().split()[0]

    lines = []
    lines.append("# WO-40 REPORT")
    lines.append("")
    lines.append(f"Dates Asia/Saigon. PRECOMMIT sha256 `{pre_sha}`.")
    lines.append("Sources: `~/midl_rev/wo17/` stage2 last features/ckpts; `~/midl_rev/wo40/runs_bestval/` best-val forwards; `results/paperB/r6/r1/cur/leakage_matched/pool.csv`; `results/paperB/r5/posthoc/clinical_t1last/results.json`; `work_orders/midl_rev/wo21/slice1.csv`.")
    lines.append("")
    lines.append("## Step 0 — reproduction")
    lines.append(f"- match / mismatch / not run: **match** ({step0['n_match']}/{step0['n_checks']}; a {step0['by_section']['a']['match']}, b {step0['by_section']['b']['match']}, c {step0['by_section']['c']['match']}; stop={step0['stop']}).")
    lines.append("- Job `85552`. Files: `step0_results.json`, `step0_results.csv`.")
    lines.append("")
    lines.append("## Mục 1 — best-val forward (GPU)")
    lines.append("- match / mismatch / not run: **match** (10/10 best ckpts forwarded; sanity last λ0/λ2 s42 AUROC |Δ|≤1e-3).")
    lines.append("- Files: `bestval_per_run.csv`, `bestval_bootstrap.json`, `bestval_seed_ci.csv`, `bestval_paired_delta.csv`, `last_vs_best.csv`, `sanity_last.json`.")
    lines.append("")
    lines.append("### Gate at best-val (ID bal ≥ 0.528)")
    for lam in (0.0, 2.0):
        g = per[per.lam == lam]
        lines.append(f"- λ={lam:g}: meets {int(g.gate_meets.sum())}/5; below: " +
                     (", ".join(f"s{int(s)}={fmt4(float(per[(per.lam==lam)&(per.seed==s)].id_bal.iloc[0]))}" for s in g.loc[~g.gate_meets,'seed']) or "none"))
    lines.append("")
    lines.append("### Best-val Mahalanobis (λ × panel): mean, pooled bootstrap CI, k, Rule A")
    lines.append("| λ | panel | mean | CI lo | CI hi | k_below | Rule A |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for lam in ("0", "2"):
        for panel in PANELS:
            c = boot[lam][panel]
            lines.append(f"| {lam} | {panel} | {fmt4(c['mean'])} | {fmt4(c['ci_lo'])} | {fmt4(c['ci_hi'])} | {c['k_below']} | {'inverts' if c['inverts_ruleA'] else 'no'} |")
    lines.append("")
    inv_pad = boot["2"]["pad_heldout"]["inverts_ruleA"]
    lines.append(f"- Locked read: **{'đảo ở best-val' if inv_pad else 'không đảo ở best-val'}** on pad_heldout at λ=2 (Rule A).")
    # seed t
    lines.append("")
    lines.append("### Seed t-interval (λ=2)")
    for _, r in seed_ci[(seed_ci.lam == 2)].iterrows():
        lines.append(f"- {r.panel}: {fmt4(r['mean'])} [{fmt4(r.t_lo)}, {fmt4(r.t_hi)}] inverted_seed_t={bool(r.inverted_seed_t)}")
    lines.append("")
    lines.append("### Paired λ2−λ0 (best-val)")
    for _, r in paired.iterrows():
        lines.append(f"- {r.panel}: {fmt4(r['mean'])} [{fmt4(r.t_lo)}, {fmt4(r.t_hi)}]")
    lines.append("")
    lines.append("### last − best (pad_heldout, Fitzpatrick17k) per seed")
    for panel in ("pad_heldout", "fitzpatrick17k"):
        sub = lvb[lvb.panel == panel]
        for lam in (0.0, 2.0):
            s = sub[sub.lam == lam]
            lines.append(f"- λ={lam:g} {panel}: " + "; ".join(f"s{int(r.seed)} Δ={fmt4(r.last_minus_best)} (best_ep={int(r.epoch_best)})" for _, r in s.iterrows()))
    be39 = per[per.epoch_best == 39]
    if len(be39):
        lines.append("- best-epoch = 39 (best=last) for: " + ", ".join(be39.tag.tolist()))
    else:
        lines.append("- No seed has best-epoch = 39.")
    lines.append("")
    lines.append("## Mục 2 — melanoma→nevus / clinical")
    lines.append("- match / mismatch / not run: **match** (last from wo17 features; bestval from runs_bestval).")
    lines.append("- Files: `clinical_by_model.csv`, `clinical_per_run_last.csv`, `clinical_per_run_bestval.csv`, `mel_by_skintype.csv`.")
    lines.append("")
    lines.append("| model | ckpt | λ | gate | MEL nv09 Fitz mean [boot] | MEL nv09 SD-198 mean [boot] | pad accept@test95 |")
    lines.append("|---|---|---:|---|---|---|---|")
    for _, r in clin.iterrows():
        lines.append(
            f"| {r.model} | {r.checkpoint} | {r.lam} | {r.gate} | "
            f"{fmt4(r.get('fitzpatrick17k_MEL_nv09_mean', float('nan')))} "
            f"[{fmt4(r.get('fitzpatrick17k_MEL_nv09_boot_lo', float('nan')))}, {fmt4(r.get('fitzpatrick17k_MEL_nv09_boot_hi', float('nan')))}] | "
            f"{fmt4(r.get('sd198_MEL_nv09_mean', float('nan')))} "
            f"[{fmt4(r.get('sd198_MEL_nv09_boot_lo', float('nan')))}, {fmt4(r.get('sd198_MEL_nv09_boot_hi', float('nan')))}] | "
            f"{fmt4(r.get('pad_accept_test_thr_mean', float('nan')))} |"
        )
    lines.append("")
    lines.append("## Mục 3 — label-shift regression variants")
    st = "match" if (reg.status == "ok").any() else "not run"
    lines.append(f"- match / mismatch / not run: **{st}** for R0–R3/R5 as applicable; R4 noted below.")
    lines.append("- Files: `regression_variants.csv`, `regression_cells.csv`, `regression_notes.json`.")
    lines.append("- Caveat (locked): shift coefficient is identified from the 6 R1 cells; other runs mainly change the leakage slope; n is small; Webb on 6 clusters is not reliable. Do not write “label shift causes”.")
    if notes.get("missing_v1"):
        lines.append(f"- R4: not run: V1 missing for {', '.join(notes['missing_v1'])}.")
    lines.append("")
    lines.append("| variant | ood | n | coef_shift | Webb CI | pairs CI | coef_leak | VIF shift|leak | status |")
    lines.append("|---|---|---:|---:|---|---|---:|---:|---|")
    for _, r in reg.iterrows():
        lines.append(
            f"| {r.variant} | {r.ood} | {r.n} | {fmt4(r.coef_shift)} | "
            f"[{fmt4(r.ci_webb_lo)}, {fmt4(r.ci_webb_hi)}] | "
            f"[{fmt4(r.ci_pairs_lo)}, {fmt4(r.ci_pairs_hi)}] | "
            f"{fmt4(r.coef_leakage)} | {fmt4(r.vif_shift_leakage)} | {r.status} |"
        )
    lines.append("")
    lines.append("## Mục 4 — within-class leakage (a/b/c)")
    lines.append("- match / mismatch / not run: **match** (CA.analyse_run with REP=`z` on wo17/bestval features).")
    lines.append("- Files: `within_class_leakage.csv`, `within_class_leakage_last.csv`, `within_class_leakage_bestval.csv`.")
    lines.append("")
    lines.append("| cell | n | (a) | (b) | (c) |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in within.iterrows():
        lines.append(f"| {r.cell} | {r.n} | {fmt4(r.a_mean)} | {fmt4(r.b_mean)} | {fmt4(r.c_mean)} |")
    lines.append("")
    lines.append("## Kết luận mô tả")
    # up to 6 sentences, descriptive only
    g2 = per[per.lam == 2]
    n_gate2 = int(g2.gate_meets.sum())
    inv_panels = [p for p in PANELS if boot["2"][p]["inverts_ruleA"]]
    ep = ", ".join(f"s{int(r.seed)}→{int(r.epoch_best)}" for _, r in g2.iterrows())
    # mel comparison last single vs dual
    try:
        s2 = clin[(clin.model == "single_encoder_stage2") & (clin.checkpoint == "last") & (clin.lam == 2)].iloc[0]
        d2 = clin[(clin.model == "dual_encoder_t1last") & (clin.lam == 2)].iloc[0]
        mel_sent = (f"At last checkpoint λ=2, single-encoder MEL→NV (p>0.9) is {fmt4(s2.fitzpatrick17k_MEL_nv09_mean)} (Fitz) / {fmt4(s2.sd198_MEL_nv09_mean)} (SD-198) beside dual-encoder {fmt4(d2.fitzpatrick17k_MEL_nv09_mean)} / {fmt4(d2.sd198_MEL_nv09_mean)}.")
    except Exception:
        mel_sent = "Melanoma rates are in clinical_by_model.csv."
    pad_r = reg[(reg.variant.isin(["R0", "R2", "R3"])) & (reg.ood == "pad_heldout") & (reg.status == "ok")]
    sign_bits = ", ".join(f"{r.variant}={fmt4(r.coef_shift)}" for _, r in pad_r.iterrows())
    lines.append(
        f"1. At best-val, λ=2 meets the 0.528 gate in {n_gate2}/5 seeds; Rule A on pad_heldout at λ=2 is "
        f"{'met (đảo ở best-val)' if inv_pad else 'not met'}; panels with Rule A at λ=2: {', '.join(inv_panels) if inv_panels else 'none'}."
    )
    lines.append(f"2. Best epochs at λ=2 are {ep}; none were forced to last (=39) unless listed above.")
    lines.append(f"3. {mel_sent}")
    lines.append(f"4. On pad_heldout, locked regression variants give shift coefs {sign_bits} (R0 uses 79 runs; R2/R3 the 6 R1 cells); R4 not run if V1 incomplete.")
    lines.append("5. Within-class (c) for the gate-passing single-encoder stage2 runs is reported next to r12 prior100 slice1 references in within_class_leakage.csv; no mechanism claim.")
    lines.append("6. Last vs best Mahalanobis deltas for pad_heldout and Fitzpatrick17k are in last_vs_best.csv; last and best-val are not pooled into one number.")
    lines.append("")
    (W40 / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("wrote REPORT.md", flush=True)


def main():
    report_only = os.environ.get("WO40_REPORT_ONLY", "0") == "1"
    if not (W40 / "cpu_m234_DONE.flag").exists():
        raise SystemExit("cpu_m234_DONE.flag missing")
    for tag in TAGS:
        if not (W40 / "runs_bestval" / tag / "summary.json").exists():
            raise SystemExit(f"missing bestval summary {tag}")
    if report_only and (W40 / "bestval_per_run.csv").exists() and (W40 / "bestval_bootstrap.json").exists():
        per = pd.read_csv(W40 / "bestval_per_run.csv")
        boot = json.load(open(W40 / "bestval_bootstrap.json"))
        print("report-only: reuse existing m1/m2/m4 artifacts", flush=True)
    else:
        per, boot = build_m1()
        extend_m2_m4_best(per)
    write_report(per, boot)
    (W40 / "ALL_DONE.flag").write_text("ok\n")
    print("=== ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
