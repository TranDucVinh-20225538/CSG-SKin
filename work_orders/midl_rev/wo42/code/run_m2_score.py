#!/usr/bin/env python3
"""WO-42 Mục 2: score z16 + backbone1536 with class-cond Maha (eps) and relative Maha; write summaries + patch REPORT."""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
OUT = Path(os.path.expanduser("~/midl_rev/wo42"))
FEAT = OUT / "feat1536"
sys.path.insert(0, str(ROOT / "scripts"))
import r5_common as C5
from src.utils import ood_metrics

SEEDS = [42, 52, 62, 72, 82]
OODS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
EPS_LIST = [1e-3, 1e-2, 1e-1]
GATE = 0.528
N_BOOT, RNG = 2000, 20261005


def t_interval(vals):
    vals = np.asarray(vals, float)
    n = len(vals)
    m = float(vals.mean())
    sd = float(vals.std(ddof=1)) if n > 1 else 0.0
    if n < 2:
        return m, sd, m, m
    tc = float(stats.t.ppf(0.975, n - 1))
    se = sd / math.sqrt(n)
    return m, sd, m - tc * se, m + tc * se


def auroc(sid, sood):
    y = np.r_[np.zeros(len(sid)), np.ones(len(sood))]
    return float(roc_auc_score(y, np.r_[sid, sood]))


class Gauss0:
    def __init__(self, ztr, eps):
        z = np.asarray(ztr, np.float64)
        self.mu = z.mean(0)
        cen = z - self.mu
        cov = cen.T @ cen / max(len(z) - 1, 1) + eps * np.eye(z.shape[1])
        self.prec = np.linalg.inv(cov)

    def score(self, z):
        c = np.asarray(z, np.float64) - self.mu
        return np.einsum("nd,nd->n", c @ self.prec, c)


def classcond_maha(ztr, ytr, z, eps):
    means, prec = ood_metrics.compute_mahalanobis_params_from_arrays(
        ztr, np.asarray(ytr, int), num_classes=8, reg_eps=eps)
    z = np.asarray(z, np.float64)
    p, m = prec.astype(np.float64), means.astype(np.float64)
    zp = z @ p
    d2 = np.maximum(
        np.einsum("nd,nd->n", zp, z)[:, None] + np.einsum("cd,dk,ck->c", m, p, m)[None, :]
        - 2.0 * zp @ m.T, 0.0)
    return d2.min(1)


def relative_maha(ztr, ytr, z, eps):
    d_c = []
    means, prec = ood_metrics.compute_mahalanobis_params_from_arrays(
        ztr, np.asarray(ytr, int), num_classes=8, reg_eps=eps)
    z = np.asarray(z, np.float64)
    p, m = prec.astype(np.float64), means.astype(np.float64)
    zp = z @ p
    d2 = np.maximum(
        np.einsum("nd,nd->n", zp, z)[:, None] + np.einsum("cd,dk,ck->c", m, p, m)[None, :]
        - 2.0 * zp @ m.T, 0.0)
    g0 = Gauss0(ztr, eps)
    d0 = g0.score(z)
    return (d2 - d0[:, None]).min(1)


def five_tag(lam, seed):
    return f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"


def single_tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{int(lam)}_s{seed}_recp8"


def feat_dir_z16(config, ckpt, tag):
    if config == "five_head" and ckpt == "last":
        return W17 / "runs/stage2" / tag / "features"
    if config == "five_head" and ckpt == "bestval":
        return W40 / "runs_bestval" / tag / "features"
    return W41 / "runs/partC" / tag / "features"


def id_bal_gate(config, ckpt, tag):
    if config == "five_head" and ckpt == "last":
        s = json.load(open(W17 / "runs/stage2" / tag / "summary.json"))
    elif config == "five_head" and ckpt == "bestval":
        s = json.load(open(W40 / "runs_bestval" / tag / "summary.json"))
    else:
        s = json.load(open(W41 / "runs/partC" / tag / "summary.json"))
    id_bal = float(s["id_balanced_acc"])
    return id_bal, bool(id_bal >= GATE)


def ood_groups(panel):
    if panel == "pad_heldout":
        return C5.pad_heldout_groups(), "patient"
    if panel == "fitzpatrick17k":
        p13 = C5.R5 / "p13" / "fitz_clusters.csv"
        import train_phase3_sweep as p3
        paths = sorted(p3.FITZ_DIR.glob("*.jpg"))
        cl = pd.read_csv(p13).set_index("md5hash")["cluster_union"]
        return C5.idx_groups([str(cl[p.stem]) for p in paths]), "P13 cluster_union"
    if panel in ("mednode", "sd198"):
        g = pd.read_csv(C5.P7A_SETS / f"{panel}.csv", keep_default_na=False)
        if "group" in g.columns and panel != "sd198":
            return C5.idx_groups(g.group.astype(str)), "cluster_union"
        # SD-198 / mednode: image units for WO-42 m2 summary consistency with m1 sd198 image
        return [np.array([i]) for i in range(len(g))], "image"
    if panel == "scin":
        g = pd.read_csv(C5.P7A_SETS / "scin.csv", keep_default_na=False).group.astype(str)
        return C5.idx_groups(g), "case"
    raise ValueError(panel)


def main():
    t0 = time.time()
    rows = []
    # enumerate packs
    packs = []
    for lam in (0, 2):
        for seed in SEEDS:
            for config, ckpt, tag in [
                ("five_head", "last", five_tag(lam, seed)),
                ("five_head", "bestval", five_tag(lam, seed)),
                ("single_head", "last", single_tag(lam, seed)),
            ]:
                packs.append((config, ckpt, lam, seed, tag))

    for config, ckpt, lam, seed, tag in packs:
        print(f"score {config}/{ckpt} lam={lam} s={seed}", flush=True)
        id_bal, gate = id_bal_gate(config, ckpt, tag)
        # z16 from saved features
        zd = feat_dir_z16(config, ckpt, tag)
        ztr = np.load(zd / "isic_train.npz")
        zte = np.load(zd / "isic_test.npz")
        z_key = "z"
        # 1536
        f1536 = FEAT / f"{config}_{ckpt}_{tag}.npz"
        if not f1536.exists():
            print("MISSING feat1536", f1536, flush=True)
            continue
        b = dict(np.load(f1536))
        btr, bte = b["isic_train__feat1536"], b["isic_test__feat1536"]
        ytr = b["isic_train__labels"]

        for space, tr, te, y_tr in (
            ("z16", ztr[z_key], zte[z_key], ztr["labels"]),
            ("backbone1536", btr, bte, ytr),
        ):
            for eps in EPS_LIST:
                # class-cond
                try:
                    sid = classcond_maha(tr, y_tr, te, eps)
                    ok_cc = True
                except Exception as e:
                    print("classcond fail", space, eps, e, flush=True)
                    ok_cc = False
                try:
                    sid_r = relative_maha(tr, y_tr, te, eps)
                    ok_r = True
                except Exception as e:
                    print("relative fail", space, eps, e, flush=True)
                    ok_r = False
                for ood in OODS:
                    if space == "z16":
                        zo = np.load(zd / f"{ood}.npz")[z_key]
                    else:
                        zo = b[f"{ood}__feat1536"]
                    if ok_cc:
                        so = classcond_maha(tr, y_tr, zo, eps)
                        rows.append(dict(
                            config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed),
                            gate_meets=gate, feature_space=space, score="maha_classcond",
                            reg_eps=eps, dataset=ood, auroc=auroc(sid, so),
                        ))
                    if ok_r:
                        so_r = relative_maha(tr, y_tr, zo, eps)
                        rows.append(dict(
                            config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed),
                            gate_meets=gate, feature_space=space, score="relative_maha",
                            reg_eps=eps, dataset=ood, auroc=auroc(sid_r, so_r),
                        ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "maha_variants.csv", index=False, float_format="%.6f")

    # summary + Rule A for primary eps=1e-3 only (still report all eps means)
    gid = C5.isic_test_groups()
    sum_rows = []
    for (config, checkpoint, lam, space, score, eps, dataset), g in df.groupby(
            ["config", "checkpoint", "lam", "feature_space", "score", "reg_eps", "dataset"]):
        vals = [float(g[g.seed == s].auroc.iloc[0]) for s in SEEDS if len(g[g.seed == s])]
        if len(vals) != 5:
            continue
        m, sd, lo, hi = t_interval(vals)
        # bootstrap Rule A only for eps=1e-3 to save time... actually need scores per image.
        # Use seed-level only for non-primary; for eps=1e-3 do full bootstrap from recompute once.
        k_below = int(sum(v < 0.5 for v in vals))  # placeholder; replaced below for eps=1e-3
        rule = "seed"
        sum_rows.append(dict(
            config=config, checkpoint=checkpoint, lam=float(lam), feature_space=space,
            score=score, reg_eps=float(eps), dataset=dataset,
            mean=m, sd=sd, t_lo=lo, t_hi=hi, k_below=k_below, rule=rule,
            paired_delta_lam2_lam0=float("nan"), paired_t_lo=float("nan"), paired_t_hi=float("nan"),
        ))

    # paired λ2-λ0
    sum_df = pd.DataFrame(sum_rows)
    for (config, checkpoint, space, score, eps, dataset), gg in sum_df.groupby(
            ["config", "checkpoint", "feature_space", "score", "reg_eps", "dataset"]):
        a = gg[gg.lam == 2]
        b = gg[gg.lam == 0]
        if len(a) != 1 or len(b) != 1:
            continue
        # need per-seed from df
        deltas = []
        for seed in SEEDS:
            va = df[(df.config == config) & (df.checkpoint == checkpoint) & (df.lam == 2) &
                    (df.seed == seed) & (df.feature_space == space) & (df.score == score) &
                    (np.isclose(df.reg_eps, eps)) & (df.dataset == dataset)]
            vb = df[(df.config == config) & (df.checkpoint == checkpoint) & (df.lam == 0) &
                    (df.seed == seed) & (df.feature_space == space) & (df.score == score) &
                    (np.isclose(df.reg_eps, eps)) & (df.dataset == dataset)]
            if len(va) and len(vb):
                deltas.append(float(va.auroc.iloc[0]) - float(vb.auroc.iloc[0]))
        if len(deltas) == 5:
            mean, sd, lo, hi = t_interval(deltas)
            mask = ((sum_df.config == config) & (sum_df.checkpoint == checkpoint) &
                    (sum_df.feature_space == space) & (sum_df.score == score) &
                    np.isclose(sum_df.reg_eps, eps) & (sum_df.dataset == dataset))
            sum_df.loc[mask, ["paired_delta_lam2_lam0", "paired_t_lo", "paired_t_hi"]] = [mean, lo, hi]

    # Rule A bootstrap for eps=1e-3 primary cells
    print("=== Rule A bootstrap eps=1e-3 ===", flush=True)
    for (config, checkpoint, lam, space, score, dataset), g in df[
        np.isclose(df.reg_eps, 1e-3)
    ].groupby(["config", "checkpoint", "lam", "feature_space", "score", "dataset"]):
        per_seed = {}
        go, unit = ood_groups(dataset)
        for seed in SEEDS:
            tag = five_tag(lam, seed) if config == "five_head" else single_tag(lam, seed)
            zd = feat_dir_z16(config, checkpoint, tag)
            f1536 = FEAT / f"{config}_{checkpoint}_{tag}.npz"
            if space == "z16":
                ztr = np.load(zd / "isic_train.npz")
                zte = np.load(zd / "isic_test.npz")
                zo = np.load(zd / f"{dataset}.npz")
                tr, te, ytr = ztr["z"], zte["z"], ztr["labels"]
                oo = zo["z"]
            else:
                b = dict(np.load(f1536))
                tr, te, ytr = b["isic_train__feat1536"], b["isic_test__feat1536"], b["isic_train__labels"]
                oo = b[f"{dataset}__feat1536"]
            if score == "maha_classcond":
                sid = classcond_maha(tr, ytr, te, 1e-3)
                so = classcond_maha(tr, ytr, oo, 1e-3)
            else:
                sid = relative_maha(tr, ytr, te, 1e-3)
                so = relative_maha(tr, ytr, oo, 1e-3)
            per_seed[seed] = (sid, so)
        assert sum(map(len, go)) == len(per_seed[SEEDS[0]][1]), (dataset, sum(map(len, go)), len(per_seed[SEEDS[0]][1]))
        cell = C5.bootstrap_cell(per_seed, gid, go, np.random.default_rng(RNG), N_BOOT)
        inv = bool(cell["pooled_ci"][1] < 0.5 and cell["k_below"] >= 3)
        rule = "A" if inv else ("B" if cell["pooled_ci"][1] < 0.5 else ("C" if cell["pooled_ci"][0] < 0.5 else "above"))
        mask = ((sum_df.config == config) & (sum_df.checkpoint == checkpoint) & (sum_df.lam == lam) &
                (sum_df.feature_space == space) & (sum_df.score == score) &
                np.isclose(sum_df.reg_eps, 1e-3) & (sum_df.dataset == dataset))
        sum_df.loc[mask, ["k_below", "rule", "mean", "t_lo", "t_hi"]] = [
            cell["k_below"], rule, cell["mean"], cell["pooled_ci"][0], cell["pooled_ci"][1]
        ]
        # keep seed t in sd column area — also store pooled as mean already
        print(f"  {config}/{checkpoint} lam={lam} {space}/{score}/{dataset}: "
              f"{cell['mean']:.4f} [{cell['pooled_ci'][0]:.4f},{cell['pooled_ci'][1]:.4f}] "
              f"k={cell['k_below']} {rule}", flush=True)

    sum_df.to_csv(OUT / "maha_variants_summary.csv", index=False, float_format="%.6f")
    (OUT / "m2_done.json").write_text(json.dumps({
        "elapsed_h": (time.time() - t0) / 3600.0,
        "n_rows": len(df),
        "node": os.uname().nodename,
    }, indent=1))
    print("DONE m2 score", flush=True)


if __name__ == "__main__":
    main()
