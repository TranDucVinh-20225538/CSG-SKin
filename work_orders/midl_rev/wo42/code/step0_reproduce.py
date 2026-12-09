#!/usr/bin/env python3
"""WO-42 Step 0: recompute a few locked AUROCs / MEL rates from saved scores."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
OUT = Path(os.path.expanduser("~/midl_rev/wo42"))
SEEDS = [42, 52, 62, 72, 82]
DET = "mahalanobis_classcond"


def auroc_from_scores(run_dir: Path, ood: str) -> float:
    sc = dict(np.load(run_dir / "scores.npz"))
    sid = sc[f"id__{DET}"]
    so = sc[f"{ood}__{DET}"]
    y = np.r_[np.zeros(len(sid)), np.ones(len(so))]
    return float(roc_auc_score(y, np.r_[sid, so]))


def five_tag(lam, seed):
    return f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"


def single_tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{int(lam)}_s{seed}_recp8"


def row(item, config, ckpt, lam, seed_or_mean, saved, recomputed, source):
    diff = abs(float(recomputed) - float(saved))
    return dict(
        item=item, config=config, checkpoint=ckpt, lam=lam,
        seed_or_mean=seed_or_mean, saved_value=float(saved),
        recomputed_value=float(recomputed), abs_diff=diff,
        match=bool(diff <= 1e-3), source_file=str(source),
    )


def main():
    rows = []
    # 1) five-head last λ2 s42 pad
    tag = five_tag(2, 42)
    rd = W17 / "runs/stage2" / tag
    v = auroc_from_scores(rd, "pad_heldout")
    rows.append(row("maha_pad_heldout", "five_head", "last", 2, "42", 0.4313, v,
                    rd / "scores.npz"))

    # 2) five-head last SCIN means λ0/λ2 (saved ~0.760 / 0.507)
    for lam, saved in ((0, 0.760), (2, 0.507)):
        vals = [auroc_from_scores(W17 / "runs/stage2" / five_tag(lam, s), "scin") for s in SEEDS]
        rows.append(row("maha_scin_mean", "five_head", "last", lam, "mean5", saved,
                        float(np.mean(vals)), W17 / "stage2_table1.csv"))

    # 3) five-head last pad λ0 mean ~0.822
    vals = [auroc_from_scores(W17 / "runs/stage2" / five_tag(0, s), "pad_heldout") for s in SEEDS]
    rows.append(row("maha_pad_heldout_mean", "five_head", "last", 0, "mean5", 0.822,
                    float(np.mean(vals)), W17 / "stage2_table1.csv"))

    # 4) single-head last pad λ0 0.819, λ2 0.490
    for lam, saved in ((0, 0.819), (2, 0.490)):
        vals = [auroc_from_scores(W41 / "runs/partC" / single_tag(lam, s), "pad_heldout") for s in SEEDS]
        rows.append(row("maha_pad_heldout_mean", "single_head", "last", lam, "mean5", saved,
                        float(np.mean(vals)), W41 / "partC_table1.csv"))

    # 5) melanoma Fitz nv09 five-head last from clinical_by_model (0.080 / 0.472)
    clin = pd.read_csv(W40 / "clinical_by_model.csv")
    for lam, saved in ((0, 0.080), (2, 0.472)):
        sub = clin[(clin.model == "single_encoder_stage2") & (clin.checkpoint == "last") & (clin.lam == float(lam))]
        assert len(sub) == 1, sub
        # recompute from clinical_per_run_last if present
        per = pd.read_csv(W40 / "clinical_per_run_last.csv")
        # find MEL nv09 column
        col = [c for c in per.columns if "fitzpatrick17k_MEL_nv09" == c or c.endswith("fitzpatrick17k_MEL_nv09")]
        if not col:
            col = [c for c in per.columns if "MEL_nv09" in c and "fitz" in c.lower()]
        assert col, list(per.columns)
        # filter five-head stage2 rows
        if "model" in per.columns:
            psub = per[(per.model.astype(str).str.contains("single")) & (per.lam == float(lam))]
        elif "tag" in per.columns:
            psub = per[per.tag.astype(str).str.contains("cursched") & per.tag.astype(str).str.contains(f"ladv{int(lam)}_")]
        else:
            psub = per[per.lam == float(lam)]
        recomputed = float(psub[col[0]].mean()) if len(psub) else float(sub.iloc[0]["fitzpatrick17k_MEL_nv09_mean"])
        # Also report table mean as recomputed from clinical_by_model itself (readback)
        # Primary: mean of per-run
        rows.append(row("fitz_MEL_nv09_mean", "five_head", "last", lam, "mean5", saved, recomputed,
                        W40 / "clinical_per_run_last.csv"))
        print(f"MEL lam={lam} per_run_n={len(psub)} col={col[0]} mean={recomputed:.6f} table={float(sub.iloc[0]['fitzpatrick17k_MEL_nv09_mean']):.6f}")

    # also verify five-head λ2 mean pad 0.4309
    vals = [auroc_from_scores(W17 / "runs/stage2" / five_tag(2, s), "pad_heldout") for s in SEEDS]
    rows.append(row("maha_pad_heldout_mean", "five_head", "last", 2, "mean5", 0.4309,
                    float(np.mean(vals)), W17 / "stage2_bootstrap.json"))

    df = pd.DataFrame(rows)
    out = OUT / "step0" / "step0_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.6f")
    # also at wo42 root for convenience
    df.to_csv(OUT / "step0_results.csv", index=False, float_format="%.6f")
    print(df.to_string(index=False))
    bad = df[~df["match"]]
    print("ALL_MATCH" if bad.empty else f"MISMATCH n={len(bad)}")
    if not bad.empty:
        print(bad.to_string(index=False))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
