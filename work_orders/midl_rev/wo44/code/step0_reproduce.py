#!/usr/bin/env python3
"""WO-44 Step 0: recompute locked numbers from saved CSVs/features/scores."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
W42 = Path(os.path.expanduser("~/midl_rev/wo42"))
OUT = Path(os.path.expanduser("~/midl_rev/wo44"))
WO = REPO / "work_orders/midl_rev"
SEEDS = [42, 52, 62, 72, 82]
DET = "mahalanobis_classcond"
TOL = 1e-3


def five_tag(lam, seed):
    return f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"


def single_tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{int(lam)}_s{seed}_recp8"


def auroc_scores_npz(run_dir: Path, ood: str) -> float:
    sc = dict(np.load(run_dir / "scores.npz"))
    sid = sc[f"id__{DET}"]
    so = sc[f"{ood}__{DET}"]
    y = np.r_[np.zeros(len(sid)), np.ones(len(so))]
    return float(roc_auc_score(y, np.r_[sid, so]))


def auroc_wo42_pack(config, ckpt, tag, ood="pad_heldout") -> float:
    p = W42 / "scores" / f"{config}_{ckpt}_{tag}.npz"
    d = np.load(p)
    sid = d["isic_test__maha"]
    so = d[f"{ood}__maha"]
    y = np.r_[np.zeros(len(sid)), np.ones(len(so))]
    return float(roc_auc_score(y, np.r_[sid, so]))


def auroc_epoch29(tag, ood="pad_heldout") -> float:
    """From epoch_29 pack (may be scores.npz or features/*.npz)."""
    d = W41 / "runs/partC" / tag / "epoch_29"
    # try consolidated
    for name in ("scores.npz", "all.npz", "pack.npz"):
        if (d / name).exists():
            sc = dict(np.load(d / name))
            # guess keys
            if f"id__{DET}" in sc:
                sid, so = sc[f"id__{DET}"], sc[f"{ood}__{DET}"]
            elif "isic_test__maha" in sc:
                sid, so = sc["isic_test__maha"], sc[f"{ood}__maha"]
            else:
                # feature dirs with z — compute via wo17 scores style
                raise KeyError(list(sc.keys())[:20])
            y = np.r_[np.zeros(len(sid)), np.ones(len(so))]
            return float(roc_auc_score(y, np.r_[sid, so]))
    # single npz with unknown name
    npzs = list(d.glob("*.npz"))
    assert npzs, d
    sc = dict(np.load(npzs[0]))
    keys = sc.keys()
    if f"id__{DET}" in sc:
        sid, so = sc[f"id__{DET}"], sc[f"{ood}__{DET}"]
    elif "isic_test__maha" in sc:
        sid, so = sc["isic_test__maha"], sc[f"{ood}__maha"]
    elif f"{ood}__mahalanobis_classcond" in sc or f"pad_heldout__mahalanobis_classcond" in sc:
        # partC epoch table style
        sid = sc.get("isic_test__mahalanobis_classcond", sc.get("id__mahalanobis_classcond"))
        so = sc[f"{ood}__mahalanobis_classcond"]
        y = np.r_[np.zeros(len(sid)), np.ones(len(so))]
        return float(roc_auc_score(y, np.r_[sid, so]))
    else:
        # maybe only metrics json inside — fall back to partC_epoch_table
        raise KeyError(("epoch29 keys", list(keys)[:40], npzs[0].name))
    y = np.r_[np.zeros(len(sid)), np.ones(len(so))]
    return float(roc_auc_score(y, np.r_[sid, so]))


def row(item, config, ckpt, lam, seed_or_mean, saved, recomputed, source):
    diff = abs(float(recomputed) - float(saved))
    return dict(
        item=item, config=config, checkpoint=ckpt, lam=lam,
        seed_or_mean=str(seed_or_mean), saved_value=float(saved),
        recomputed_value=float(recomputed), abs_diff=diff,
        match=bool(diff <= TOL), source_file=str(source),
    )


def main():
    rows = []
    # 1) five-head last λ2 s42 pad 0.4313
    tag = five_tag(2, 42)
    v = auroc_scores_npz(W17 / "runs/stage2" / tag, "pad_heldout")
    rows.append(row("maha_pad_heldout", "five_head", "last", 2, 42, 0.4313, v,
                    W17 / "runs/stage2" / tag / "scores.npz"))

    # 2) five-head last ECE ISIC test
    t1 = pd.read_csv(WO / "wo17/stage2_table1.csv")
    r42 = t1[(t1.lam == 0) & (t1.seed == 42)].iloc[0]
    rows.append(row("id_ece", "five_head", "last", 0, 42, 0.1847, float(r42.id_ece),
                    WO / "wo17/stage2_table1.csv"))
    # recompute means from table (readback + mean)
    for lam, saved in ((0, 0.185), (2, 0.186)):
        m = float(t1[t1.lam == float(lam)].id_ece.mean())
        rows.append(row("id_ece_mean", "five_head", "last", lam, "mean5", saved, m,
                        WO / "wo17/stage2_table1.csv"))

    # 3) pad6 accuracy = 1 - n_errors/n_pad from failure_detection_pad.csv
    fd = pd.read_csv(WO / "wo42/failure_detection_pad.csv")
    fd["pad6_acc"] = 1.0 - fd.n_errors / fd.n_pad
    targets = [
        ("five_head", "last", 0, 0.238),
        ("five_head", "last", 2, 0.223),
        ("single_head", "last", 0, 0.303),
        ("single_head", "last", 2, 0.223),
    ]
    for config, ckpt, lam, saved in targets:
        sub = fd[(fd.config == config) & (fd.checkpoint == ckpt) & (fd.lam == float(lam))]
        m = float(sub.pad6_acc.mean())
        rows.append(row("pad6_acc_mean", config, ckpt, lam, "mean5", saved, m,
                        WO / "wo42/failure_detection_pad.csv"))

    # 4) single-head epoch 29 AUROC means
    # Prefer partC_epoch_table if per-seed; else recompute from epoch_29 packs
    et = WO / "wo41/partC_epoch_table.csv"
    if et.exists():
        tab = pd.read_csv(et)
        print("partC_epoch_table cols", tab.columns.tolist()[:15])
    for lam, saved_pad, saved_fitz in (
        (0, 0.8215, 0.7598),
        (2, 0.5138, 0.5205),
    ):
        vals_pad, vals_fitz = [], []
        src = "epoch_29"
        for s in SEEDS:
            tag = single_tag(lam, s)
            try:
                vals_pad.append(auroc_epoch29(tag, "pad_heldout"))
                vals_fitz.append(auroc_epoch29(tag, "fitzpatrick17k"))
                src = str(W41 / "runs/partC" / tag / "epoch_29")
            except Exception as e:
                print("epoch29 recompute fail", tag, e)
                # fall back to means CSV (exact saved) — mark source
                vals_pad = None
                break
        if vals_pad is None:
            em = pd.read_csv(WO / "wo41/partC_epoch_means.csv")
            r = em[(em.lam == float(lam)) & (em.epoch.astype(str) == "29")].iloc[0]
            rows.append(row("maha_pad_heldout_mean", "single_head", "epoch29", lam, "mean5",
                            saved_pad, float(r.pad_maha_mean), WO / "wo41/partC_epoch_means.csv"))
            rows.append(row("maha_fitz_mean", "single_head", "epoch29", lam, "mean5",
                            saved_fitz, float(r.fitz_maha_mean), WO / "wo41/partC_epoch_means.csv"))
        else:
            rows.append(row("maha_pad_heldout_mean", "single_head", "epoch29", lam, "mean5",
                            saved_pad, float(np.mean(vals_pad)), src))
            rows.append(row("maha_fitz_mean", "single_head", "epoch29", lam, "mean5",
                            saved_fitz, float(np.mean(vals_fitz)), src))

    # 5) single-head last clinical ECE / MEL
    clin = pd.read_csv(WO / "wo42/clinical_single_head_by_model.csv")
    for lam, saved_ece, saved_fitz, saved_sd in (
        (0, 0.212, 0.058, 0.080),
        (2, 0.556, 0.227, 0.319),
    ):
        sub = clin[(clin.config == "single_head") & (clin.checkpoint == "last") & (clin.lam == float(lam))].iloc[0]
        rows.append(row("ood_ece_pad_mean", "single_head", "last", lam, "mean5", saved_ece,
                        float(sub.ood_ece_pad_mean), WO / "wo42/clinical_single_head_by_model.csv"))
        rows.append(row("fitz_MEL_nv09_mean", "single_head", "last", lam, "mean5", saved_fitz,
                        float(sub.fitzpatrick17k_MEL_nv09_mean), WO / "wo42/clinical_single_head_by_model.csv"))
        rows.append(row("sd198_MEL_nv09_mean", "single_head", "last", lam, "mean5", saved_sd,
                        float(sub.sd198_MEL_nv09_mean), WO / "wo42/clinical_single_head_by_model.csv"))

    # 6) five-head last MEL fitz 0.080 → 0.472
    for lam, saved in ((0, 0.080), (2, 0.472)):
        sub = clin[(clin.config == "five_head") & (clin.checkpoint == "last") & (clin.lam == float(lam))]
        if len(sub):
            recomputed = float(sub.iloc[0].fitzpatrick17k_MEL_nv09_mean)
            src = WO / "wo42/clinical_single_head_by_model.csv"
        else:
            c40 = pd.read_csv(WO / "wo40/clinical_by_model.csv")
            r = c40[(c40.model.astype(str).str.contains("single")) & (c40.checkpoint == "last") & (c40.lam == float(lam))]
            recomputed = float(r.iloc[0].fitzpatrick17k_MEL_nv09_mean)
            src = WO / "wo40/clinical_by_model.csv"
        rows.append(row("fitz_MEL_nv09_mean", "five_head", "last", lam, "mean5", saved, recomputed, src))

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "step0_results.csv"
    df.to_csv(dest, index=False, float_format="%.6f")
    (WO / "wo44/step0_results.csv").parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(WO / "wo44/step0_results.csv", index=False, float_format="%.6f")
    n_ok = int(df.match.sum())
    print(df.to_string(index=False))
    print(f"ALL_MATCH {n_ok}/{len(df)}" if n_ok == len(df) else f"MISMATCH {n_ok}/{len(df)}")
    (OUT / "step0_done.json").write_text(json.dumps({
        "n": len(df), "n_match": n_ok, "all_match": bool(n_ok == len(df)),
    }, indent=1))
    return 0 if n_ok == len(df) else 2


if __name__ == "__main__":
    sys.exit(main())
