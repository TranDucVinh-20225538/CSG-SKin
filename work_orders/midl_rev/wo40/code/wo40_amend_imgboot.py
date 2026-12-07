#!/usr/bin/env python3
"""WO-40 amend (post report): clinical image-bootstrap CIs + dual pad-accept@test95.
Does not change PRECOMMIT. Writes clinical_imgboot.csv and patches REPORT.md."""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
W07 = Path(os.path.expanduser("~/midl_rev/wo07"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(W07))
import r5cpu_common as R
import r5_posthoc_scoring as PS
import r2_common as C
import wo07 as W7

SEEDS = [42, 52, 62, 72, 82]
TAGS = [f"single_effb3_k16_T3_strong_cursched_ladv{lam}_s{s}" for lam in (0, 2) for s in SEEDS]
MALIGN = PS.MALIGN
LABELS = PS.LABELS
NV = 1
TOL_CI = 2e-3  # printed 41.4/61.0 as proportions 0.414/0.610


def feat_key(fd: Path) -> str:
    z = np.load(fd / "isic_train.npz")
    return "z_lesion_norm" if "z_lesion_norm" in z.files else "z"


def load_pack(fd: Path, key: str, names):
    out = {}
    for n in names:
        d = dict(np.load(fd / f"{n}.npz"))
        # alias key
        if key not in d and "z" in d:
            d[key] = d["z"]
        if key not in d and "z_lesion_norm" in d:
            d[key] = d["z_lesion_norm"]
        out[n] = d
    return out


def per_run_clinical(fd: Path, key: str, lab_fixed):
    Fs = load_pack(fd, key, ("isic_train", "isic_val", "fitzpatrick17k", "sd198", "pad_heldout", "isic_test"))
    md = PS.StdMaha(Fs["isic_train"][key], Fs["isic_train"]["labels"].astype(int))
    tau_val = float(np.quantile(md.score(Fs["isic_val"][key]), 0.95))
    tau_test = float(np.quantile(md.score(Fs["isic_test"][key]), 0.95))
    pad_accept = float((md.score(Fs["pad_heldout"][key]) <= tau_test).mean())
    rec = {"tau_val": tau_val, "tau_test": tau_test, "pad_accept_test_thr": pad_accept, "sets": {}}
    for ood in ("fitzpatrick17k", "sd198"):
        so = md.score(Fs[ood][key])
        logits = Fs[ood]["logits"]
        conf = R.softmax(logits).max(1)
        pred = logits.argmax(1)
        accepted = so <= tau_val
        pred_nv09 = (pred == NV) & (conf > 0.9)
        yood = lab_fixed[ood]
        blk = {}
        for cname in MALIGN:
            c = LABELS.index(cname)
            m = yood == c
            n = int(m.sum())
            blk[cname] = {
                "n": n,
                "share_accepted_id": float(accepted[m].mean()) if n else None,
                "share_pred_nv_conf09": float(pred_nv09[m].mean()) if n else None,
                "accepted_cls": accepted[m].astype(np.float64) if n else np.array([]),
                "nv09_cls": pred_nv09[m].astype(np.float64) if n else np.array([]),
            }
        rec["sets"][ood] = blk
    return rec


def cell_imgboot(recs, lab_fixed, groups, n_boot, rng_seed):
    """Exact clinical_t1last pooling: resample class images by group, mean over seeds, then quantile."""
    out = {}
    for ood in ("fitzpatrick17k", "sd198"):
        og = groups[ood]
        yood = lab_fixed[ood]
        out[ood] = {}
        for cname in MALIGN:
            c = LABELS.index(cname)
            cls_idx = np.flatnonzero(yood == c)
            n = len(cls_idx)
            if n == 0:
                out[ood][cname] = {"n": 0}
                continue
            g_cls = og[cls_idx]
            rng = np.random.default_rng(int(rng_seed) + LABELS.index(cname) * 13 + (0 if ood.startswith("f") else 99))
            gdraws = R.draws(g_cls, n_boot, rng)
            mat_acc = np.zeros((n_boot, len(recs)))
            mat_nv = np.zeros((n_boot, len(recs)))
            for j, r in enumerate(recs):
                a = r["sets"][ood][cname]["accepted_cls"]
                v = r["sets"][ood][cname]["nv09_cls"]
                for b, dd in enumerate(gdraws):
                    mat_acc[b, j] = a[dd].mean()
                    mat_nv[b, j] = v[dd].mean()
            pooled_acc = mat_acc.mean(1)
            pooled_nv = mat_nv.mean(1)
            acc_ms = PS.ms([r["sets"][ood][cname]["share_accepted_id"] for r in recs])
            nv_ms = PS.ms([r["sets"][ood][cname]["share_pred_nv_conf09"] for r in recs])
            out[ood][cname] = {
                "n": n,
                "share_accepted_id": acc_ms,
                "share_pred_nv_conf09": nv_ms,
                "accepted_ci": [float(np.quantile(pooled_acc, 0.025)), float(np.quantile(pooled_acc, 0.975))],
                "nv09_ci": [float(np.quantile(pooled_nv, 0.025)), float(np.quantile(pooled_nv, 0.975))],
            }
    return out


def step0_dual(lab_fixed, groups, n_boot, rng_seed):
    print("=== step0 dual clinical imgboot ===", flush=True)
    FEAT = ROOT / "results/paperB/r5/t1last/features_last"
    checks = []
    by_lam = {}
    for lam in (0.0, 2.0):
        recs = []
        for seed in SEEDS:
            fd = FEAT / f"runB_orth1_ladv{int(lam)}_s{seed}"
            recs.append(per_run_clinical(fd, "z_lesion_norm", lab_fixed))
        cell = cell_imgboot(recs, lab_fixed, groups, n_boot, rng_seed)
        by_lam[lam] = cell
        pad_acc = float(np.mean([r["pad_accept_test_thr"] for r in recs]))
        by_lam[lam]["_pad_accept_test_thr_mean"] = pad_acc
        print(f"  lam={lam} pad_accept@test95={pad_acc:.4f}", flush=True)
        for ood in ("fitzpatrick17k", "sd198"):
            for cname in MALIGN:
                b = cell[ood][cname]
                print(f"  lam={lam} {ood} {cname}: nv09={b['share_pred_nv_conf09']['mean']:.4f} "
                      f"CI=[{b['nv09_ci'][0]:.4f},{b['nv09_ci'][1]:.4f}]", flush=True)

    # expected printed intervals (proportions)
    targets = {
        (2.0, "fitzpatrick17k", "MEL"): (0.414, 0.610),
        (2.0, "sd198", "MEL"): (0.759, 0.865),
    }
    ok = True
    for (lam, ood, cname), (lo, hi) in targets.items():
        got = by_lam[lam][ood][cname]["nv09_ci"]
        dlo, dhi = abs(got[0] - lo), abs(got[1] - hi)
        st = "match" if dlo <= TOL_CI and dhi <= TOL_CI else "mismatch"
        if st == "mismatch":
            ok = False
        checks.append(dict(item=f"dual_imgboot_{ood}_{cname}_lam{lam:g}", status=st,
                           got_lo=got[0], got_hi=got[1], exp_lo=lo, exp_hi=hi))
        print(f"  {st.upper()} {ood} MEL lam{lam}: got=[{got[0]:.4f},{got[1]:.4f}] exp=[{lo},{hi}]", flush=True)

    # pad accept 91.1 / 96.1
    for lam, exp in ((0.0, 0.911), (2.0, 0.961)):
        got = by_lam[lam]["_pad_accept_test_thr_mean"]
        # also compare to wo07 saved
        st = "match" if abs(got - exp) <= 5e-3 else "mismatch"
        if st == "mismatch":
            ok = False
        checks.append(dict(item=f"dual_pad_accept_test95_lam{lam:g}", status=st, got=got, expected=exp))
        print(f"  {st.upper()} pad_accept lam{lam}: got={got:.4f} exp={exp}", flush=True)

    # wo07 CSV reference
    acc = pd.read_csv(W07 / "acceptance_val_vs_test_threshold.csv")
    for lam, exp_print in ((0.0, 0.9112), (2.0, 0.9612)):
        row = acc[(acc.lam == lam) & (acc.set == "pad_heldout")].iloc[0]
        got = by_lam[lam]["_pad_accept_test_thr_mean"]
        st = "match" if abs(got - float(row.acc_test_mean)) <= 1e-3 else "mismatch"
        checks.append(dict(item=f"dual_pad_accept_vs_wo07_lam{lam:g}", status=st,
                           got=got, expected=float(row.acc_test_mean)))
        print(f"  {st.upper()} vs wo07 lam{lam}: got={got:.6f} wo07={float(row.acc_test_mean):.6f}", flush=True)

    if not ok:
        raise SystemExit("step0 dual clinical mismatch — STOP")
    return by_lam, checks


def run_single(lab_fixed, groups, n_boot, rng_seed):
    print("=== single encoder imgboot last + bestval ===", flush=True)
    rows_out = []
    cells = {}
    for ckpt, root in (("last", W17 / "runs/stage2"), ("bestval", W40 / "runs_bestval")):
        for lam in (0.0, 2.0):
            recs = []
            tags = []
            for seed in SEEDS:
                tag = f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"
                fd = (root / tag / "features") if ckpt == "last" else (root / tag / "features")
                if ckpt == "last":
                    fd = W17 / "runs/stage2" / tag / "features"
                else:
                    fd = W40 / "runs_bestval" / tag / "features"
                key = feat_key(fd)
                r = per_run_clinical(fd, key, lab_fixed)
                r["tag"] = tag; r["seed"] = seed; r["lam"] = lam; r["checkpoint"] = ckpt
                recs.append(r); tags.append(tag)
            cell = cell_imgboot(recs, lab_fixed, groups, n_boot, rng_seed)
            pad_mean = float(np.mean([r["pad_accept_test_thr"] for r in recs]))
            cells[(ckpt, lam)] = cell
            cells[(ckpt, lam, "pad")] = pad_mean
            print(f"  {ckpt} lam={lam} pad_accept={pad_mean:.4f} MEL fitz nv09="
                  f"{cell['fitzpatrick17k']['MEL']['share_pred_nv_conf09']['mean']:.4f} "
                  f"CI={cell['fitzpatrick17k']['MEL']['nv09_ci']}", flush=True)
            row = dict(model="single_encoder_stage2", checkpoint=ckpt, lam=lam, n_seeds=5,
                       pad_accept_test_thr_mean=pad_mean)
            for ood in ("fitzpatrick17k", "sd198"):
                for cname in MALIGN:
                    b = cell[ood][cname]
                    row[f"{ood}_{cname}_nv09_mean"] = b["share_pred_nv_conf09"]["mean"]
                    row[f"{ood}_{cname}_nv09_imgboot_lo"] = b["nv09_ci"][0]
                    row[f"{ood}_{cname}_nv09_imgboot_hi"] = b["nv09_ci"][1]
                    row[f"{ood}_{cname}_accept_mean"] = b["share_accepted_id"]["mean"]
                    row[f"{ood}_{cname}_accept_imgboot_lo"] = b["accepted_ci"][0]
                    row[f"{ood}_{cname}_accept_imgboot_hi"] = b["accepted_ci"][1]
            rows_out.append(row)
    return rows_out, cells


def patch_clinical_csv(single_rows, dual_by_lam):
    clin = pd.read_csv(W40 / "clinical_by_model.csv")
    # map dual into imgboot cols + pad accept
    for lam, cell in dual_by_lam.items():
        if not isinstance(lam, float):
            continue
        if not isinstance(cell, dict) or "fitzpatrick17k" not in cell:
            continue
        mask = (clin.model == "dual_encoder_t1last") & (clin.lam == lam)
        if mask.sum() != 1:
            continue
        idx = clin.index[mask][0]
        clin.at[idx, "pad_accept_test_thr_mean"] = dual_by_lam[lam]["_pad_accept_test_thr_mean"]
        for ood in ("fitzpatrick17k", "sd198"):
            for cname in MALIGN:
                b = cell[ood][cname]
                clin.at[idx, f"{ood}_{cname}_nv09_imgboot_lo"] = b["nv09_ci"][0]
                clin.at[idx, f"{ood}_{cname}_nv09_imgboot_hi"] = b["nv09_ci"][1]
                clin.at[idx, f"{ood}_{cname}_accept_imgboot_lo"] = b["accepted_ci"][0]
                clin.at[idx, f"{ood}_{cname}_accept_imgboot_hi"] = b["accepted_ci"][1]

    for row in single_rows:
        mask = (clin.model == row["model"]) & (clin.checkpoint == row["checkpoint"]) & (clin.lam == row["lam"])
        if mask.sum() != 1:
            print("WARN no row", row["checkpoint"], row["lam"], flush=True)
            continue
        idx = clin.index[mask][0]
        for k, v in row.items():
            if k in ("model", "checkpoint", "lam", "n_seeds"):
                continue
            clin.at[idx, k] = v
    clin.to_csv(W40 / "clinical_by_model.csv", index=False, float_format="%.6f")
    pd.DataFrame(single_rows).to_csv(W40 / "clinical_imgboot_single.csv", index=False, float_format="%.6f")
    print("updated clinical_by_model.csv", flush=True)


def gate_pass_table():
    per = pd.read_csv(W40 / "bestval_per_run.csv")
    # locked seeds from amend text: λ2 s72,s82; λ0 s42,s62,s72
    keep = {
        0.0: {42, 62, 72},
        2.0: {72, 82},
    }
    panels = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
    rows = []
    for lam, seeds in keep.items():
        sub = per[(per.lam == lam) & (per.seed.isin(seeds))].copy()
        # verify gate
        for _, r in sub.iterrows():
            assert bool(r.gate_meets), (lam, r.seed, r.id_bal)
            row = dict(lam=lam, seed=int(r.seed), id_bal=float(r.id_bal), epoch_best=int(r.epoch_best),
                       gate_meets=True)
            for p in panels:
                row[p] = float(r[f"{p}__mahalanobis_classcond"])
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(["lam", "seed"])
    df.to_csv(W40 / "bestval_gatepass_seeds.csv", index=False, float_format="%.6f")
    return df


def patch_report(checks, gate_df):
    report = (W40 / "REPORT.md").read_text()
    # strip previous amend section if re-run
    marker = "\n## Amend sau report"
    if marker in report:
        report = report.split(marker)[0].rstrip() + "\n"

    reg = pd.read_csv(W40 / "regression_variants.csv")
    clin = pd.read_csv(W40 / "clinical_by_model.csv")

    def f4(x):
        try:
            v = float(x)
            return "nan" if not np.isfinite(v) else f"{v:.4f}"
        except Exception:
            return "nan"

    lines = [marker[1:], "", "Ghi chú: **fix sau report** (không đổi PRECOMMIT)."]
    lines += ["", "### Step0 amend — dual clinical imgboot + pad accept"]
    for c in checks:
        if "got_lo" in c:
            lines.append(f"- {c['status']}: {c['item']} got=[{c['got_lo']:.4f},{c['got_hi']:.4f}] exp=[{c['exp_lo']},{c['exp_hi']}]")
        else:
            lines.append(f"- {c['status']}: {c['item']} got={c.get('got', float('nan')):.4f} exp={c.get('expected', float('nan'))}")

    lines += ["", "### Melanoma/malignant imgboot CIs (clinical_t1last code; keep old seed-boot cols)"]
    lines.append("| model | ckpt | λ | MEL Fitz mean [imgboot] | MEL SD mean [imgboot] | pad accept@test95 |")
    lines.append("|---|---|---:|---|---|---|")
    for _, r in clin.iterrows():
        lines.append(
            f"| {r.model} | {r.checkpoint} | {r.lam} | "
            f"{f4(r.get('fitzpatrick17k_MEL_nv09_mean'))} "
            f"[{f4(r.get('fitzpatrick17k_MEL_nv09_imgboot_lo'))}, {f4(r.get('fitzpatrick17k_MEL_nv09_imgboot_hi'))}] | "
            f"{f4(r.get('sd198_MEL_nv09_mean'))} "
            f"[{f4(r.get('sd198_MEL_nv09_imgboot_lo'))}, {f4(r.get('sd198_MEL_nv09_imgboot_hi'))}] | "
            f"{f4(r.get('pad_accept_test_thr_mean'))} |"
        )

    lines += ["", "### Regression variants R0/R1/R2/R3/R5 × 4 sets"]
    lines.append("| variant | ood | n | coef_shift | Webb CI | pairs CI | coef_leak | VIF | status |")
    lines.append("|---|---|---:|---:|---|---|---:|---:|---|")
    for _, r in reg[reg.variant.isin(["R0", "R1", "R2", "R3", "R5"])].iterrows():
        lines.append(
            f"| {r.variant} | {r.ood} | {r.n} | {f4(r.coef_shift)} | "
            f"[{f4(r.ci_webb_lo)}, {f4(r.ci_webb_hi)}] | "
            f"[{f4(r.ci_pairs_lo)}, {f4(r.ci_pairs_hi)}] | "
            f"{f4(r.coef_leakage)} | {f4(r.vif_shift_leakage)} | {r.status} |"
        )

    lines += ["", "### Best-val gate-passing seeds only (no pooled bootstrap)"]
    lines.append("| λ | seed | id_bal | epoch_best | pad | Fitz | MED-NODE | SD-198 | SCIN |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in gate_df.iterrows():
        lines.append(
            f"| {r.lam:g} | {int(r.seed)} | {f4(r.id_bal)} | {int(r.epoch_best)} | "
            f"{f4(r.pad_heldout)} | {f4(r.fitzpatrick17k)} | {f4(r.mednode)} | {f4(r.sd198)} | {f4(r.scin)} |"
        )
    lines.append("")
    (W40 / "REPORT.md").write_text(report.rstrip() + "\n\n" + "\n".join(lines) + "\n")
    print("patched REPORT.md", flush=True)


def main():
    pre = R.prereg()
    n_boot = int(pre["n_resamples"])
    rng_seed = int(pre["rng_seed"])
    assert n_boot == 2000 and rng_seed == 20261005, (n_boot, rng_seed)
    lab_fixed = PS.ood_label_arrays()
    groups = PS.ood_group_arrays()
    dual, checks = step0_dual(lab_fixed, groups, n_boot, rng_seed)
    single_rows, _ = run_single(lab_fixed, groups, n_boot, rng_seed)
    # attach dual pad means into dual dict already
    patch_clinical_csv(single_rows, dual)
    gate_df = gate_pass_table()
    json.dump({"checks": checks}, open(W40 / "amend_step0.json", "w"), indent=1)
    patch_report(checks, gate_df)
    (W40 / "AMEND_DONE.flag").write_text("ok\n")
    print("=== AMEND DONE ===", flush=True)


if __name__ == "__main__":
    main()
