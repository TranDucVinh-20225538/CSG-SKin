#!/usr/bin/env python3
"""WO-42 Mục 1: per-image scores + failure detection + accept + label-space + clinical single-head."""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/data2/hpcshared/Vinh/CSG-Skin")
import r5_common as C5
import r6_common as R6
from r11_x1_label_space import IN_FITZ, AMB_FITZ, SD_IN, SD_AMB, fitz_buckets, sd_buckets

W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
OUT = Path(os.path.expanduser("~/midl_rev/wo42"))
SCORES = OUT / "scores"
SEEDS = [42, 52, 62, 72, 82]
SETS = ["isic_val", "isic_test", "pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
PAD6 = np.array([0, 1, 2, 3, 4, 7], dtype=int)  # MEL NV BCC AK BKL SCC
NV, MEL = 1, 0
LABELS = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")
N_BOOT, RNG = 2000, 20261005
GATE = 0.528
DET = "mahalanobis_classcond"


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


def softmax(logits):
    x = np.asarray(logits, np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def five_tag(lam, seed):
    return f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"


def single_tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{int(lam)}_s{seed}_recp8"


def run_dirs():
    """List of (config, checkpoint, lam, seed, tag, feat_dir, ckpt_path, source)."""
    rows = []
    for lam in (0, 2):
        for seed in SEEDS:
            tag = five_tag(lam, seed)
            rows.append(("five_head", "last", lam, seed, tag,
                         W17 / "runs/stage2" / tag / "features",
                         W17 / "ckpt/stage2/stage2" / tag / "last.ckpt",
                         "saved_features"))
            rows.append(("five_head", "bestval", lam, seed, tag,
                         W40 / "runs_bestval" / tag / "features",
                         None,  # filled below
                         "saved_features"))
            tag2 = single_tag(lam, seed)
            rows.append(("single_head", "last", lam, seed, tag2,
                         W41 / "runs/partC" / tag2 / "features",
                         W17 / "ckpt/partC/partC" / tag2 / "last.ckpt",
                         "saved_features"))
    # best ckpt paths
    out = []
    for config, ckpt, lam, seed, tag, feat, ckpt_path, src in rows:
        if config == "five_head" and ckpt == "bestval":
            d = W17 / "ckpt/stage2/stage2" / tag
            bests = sorted(d.glob("best-*.ckpt"))
            ckpt_path = bests[0] if bests else None
        out.append((config, ckpt, lam, seed, tag, feat, ckpt_path, src))
    return out


def ckpt_epoch(path):
    if path is None or not Path(path).exists():
        return -1
    import torch
    return int(torch.load(str(path), map_location="cpu", weights_only=False)["epoch"])


def load_feat(feat_dir, name):
    return dict(np.load(feat_dir / f"{name}.npz"))


def build_groups_and_names():
    """Cached metadata arrays aligned to feature order for each set."""
    data = C5.isic_lesion_data()
    meta = {}
    for split, key in (("isic_val", "val"), ("isic_test", "test")):
        df = data[key]
        if "lesion_id" in df.columns:
            grp = df.lesion_id.astype(str).to_numpy()
        else:
            grp = df.path.astype(str).map(lambda p: Path(p).stem).to_numpy()
        meta[split] = dict(
            label_isic=df.label_idx.astype(int).to_numpy(),
            label_name=np.array([LABELS[int(i)] for i in df.label_idx], dtype=object),
            subset=np.array(["in_scope"] * len(df), dtype=object),
            group=grp,
            image_id=df.path.astype(str).map(lambda p: Path(p).stem).to_numpy(),
        )
    pad = data["pad_hold"]
    import re
    pat = re.compile(r"PAT_\d+")
    pids = []
    for p in pad.path.astype(str):
        m = pat.search(p)
        pids.append(m.group(0) if m else Path(p).stem)
    meta["pad_heldout"] = dict(
        label_isic=pad.label_idx.astype(int).to_numpy(),
        label_name=np.array([LABELS[int(i)] for i in pad.label_idx], dtype=object),
        subset=np.array(["in_scope"] * len(pad), dtype=object),
        group=np.array(pids, dtype=object),
        image_id=pad.path.astype(str).map(lambda p: Path(p).stem).to_numpy(),
    )
    # fitz
    buckets, clusters, counts = fitz_buckets()
    frame = pd.read_csv(R6.RES / "r5" / "frozen" / "frames" / "fitzpatrick17k.csv")
    src = pd.read_csv(R6.RES / "phase11_third_domain" / "fitzpatrick17k.csv")
    frame["md5"] = frame.path.map(lambda p: Path(p).stem)
    m = frame.merge(src[["md5hash", "label"]], left_on="md5", right_on="md5hash", how="left")
    paths = sorted(R6.p3.FITZ_DIR.glob("*.jpg"))
    by = m.set_index("md5")
    names = np.array([str(by.loc[p.stem, "label"]).strip() for p in paths], dtype=object)
    subset = np.array([
        "in_scope" if b == "in-ISIC" else ("ambiguous" if b == "ambiguous" else "out_of_scope")
        for b in buckets
    ], dtype=object)
    meta["fitzpatrick17k"] = dict(
        label_isic=np.full(len(paths), -1, dtype=int),
        label_name=names,
        subset=subset,
        group=np.asarray(clusters, dtype=object),
        image_id=np.array([p.stem for p in paths], dtype=object),
        counts=counts,
    )
    # sd198
    buckets, clusters, counts = sd_buckets()
    sd = pd.read_csv(C5.P7A_SETS / "sd198.csv", keep_default_na=False)
    subset = np.array([
        "in_scope" if b == "in-ISIC" else ("ambiguous" if b == "ambiguous" else "out_of_scope")
        for b in buckets
    ], dtype=object)
    meta["sd198"] = dict(
        label_isic=np.full(len(sd), -1, dtype=int),
        label_name=sd.source_label.astype(str).to_numpy(),
        subset=subset,
        group=np.arange(len(sd)).astype(str),  # image unit per WO
        image_id=sd.path.astype(str).map(lambda p: Path(p).stem).to_numpy(),
        counts=counts,
        mapped_n=int((sd.mapped.astype(str).str.len() > 0).sum()),
    )
    # mednode / scin: image / case groups from p7a
    for name, unit_col in (("mednode", None), ("scin", "group")):
        df = pd.read_csv(C5.P7A_SETS / f"{name}.csv", keep_default_na=False)
        if unit_col and unit_col in df.columns:
            grp = df[unit_col].astype(str).to_numpy()
        else:
            grp = np.arange(len(df)).astype(str)
        meta[name] = dict(
            label_isic=np.full(len(df), -1, dtype=int),
            label_name=np.array(["?"] * len(df), dtype=object),
            subset=np.array(["out_of_scope"] * len(df), dtype=object),
            group=grp,
            image_id=df.path.astype(str).map(lambda p: Path(p).stem).to_numpy(),
        )
    return meta


def aurc_eaurc(maha, wrong):
    """Sort by maha ascending (keep familiar first). Risk = error rate among kept."""
    maha = np.asarray(maha, float)
    wrong = np.asarray(wrong, bool)
    n = len(maha)
    order = np.argsort(maha, kind="mergesort")
    w = wrong[order].astype(float)
    # coverage points 1/n ... 1
    cum_err = np.cumsum(w)
    k = np.arange(1, n + 1)
    risk = cum_err / k
    coverage = k / n
    # trapezoid from coverage 0 (risk undefined -> use first) to 1
    # AURC ≈ mean risk over coverage (common: trapz)
    aurc = float(np.trapz(risk, coverage))
    # ideal: all correct first
    n_err = int(wrong.sum())
    n_ok = n - n_err
    if n == 0:
        return float("nan"), float("nan")
    ideal = np.r_[np.zeros(n_ok), np.ones(n_err)]
    cum_i = np.cumsum(ideal)
    risk_i = cum_i / k
    aurc_i = float(np.trapz(risk_i, coverage))
    return aurc, aurc - aurc_i


def pad_errors(logits, labels):
    """Wrong if argmax among PAD6 classes != label (label must be in PAD6)."""
    lg = np.asarray(logits, float)
    y = np.asarray(labels, int)
    # mask logits outside PAD6 to -inf
    masked = np.full_like(lg, -1e9)
    masked[:, PAD6] = lg[:, PAD6]
    pred = masked.argmax(1)
    return pred != y, pred


def write_scores_file(config, ckpt, lam, seed, tag, feat_dir, ckpt_path, source, meta):
    SCORES.mkdir(parents=True, exist_ok=True)
    out_path = SCORES / f"{config}_{ckpt}_{tag}.npz"
    payload = {}
    # maha from sibling scores.npz if present
    run_dir = feat_dir.parent
    sc_path = run_dir / "scores.npz"
    sc = dict(np.load(sc_path)) if sc_path.exists() else None
    # fit detector once if any set missing from scores.npz (isic_val usually)
    det = None
    for name in SETS:
        f = load_feat(feat_dir, name)
        logits = f["logits"]
        sm = softmax(logits)
        if name == "isic_test" and sc is not None and f"id__{DET}" in sc:
            maha = sc[f"id__{DET}"]
        elif sc is not None and f"{name}__{DET}" in sc:
            maha = sc[f"{name}__{DET}"]
        else:
            if det is None:
                tr = load_feat(feat_dir, "isic_train")
                det = C5.Detectors(tr["z"], tr["labels"], 8)
            scores, _ = det.scores(f["z"], logits)
            maha = scores[DET]

        md = meta[name]
        n = len(maha)
        assert len(md["group"]) == n or name in ("isic_val", "isic_test", "pad_heldout"), (
            name, len(md["group"]), n)
        # for isic splits, align by length from features labels
        if name in ("isic_val", "isic_test", "pad_heldout"):
            lab = f["labels"].astype(int)
            assert len(lab) == n
            label_isic = lab
            label_name = np.array([LABELS[int(i)] for i in lab], dtype=object)
            subset = np.array(["in_scope"] * n, dtype=object)
            group = md["group"]
            image_id = md["image_id"]
            assert len(group) == n, (name, len(group), n)
        else:
            label_isic = md["label_isic"]
            label_name = md["label_name"]
            subset = md["subset"]
            group = md["group"]
            image_id = md["image_id"]
            assert len(group) == n, (name, len(group), n)

        payload[f"{name}__logits"] = logits.astype(np.float32)
        payload[f"{name}__softmax"] = sm.astype(np.float32)
        payload[f"{name}__maha"] = np.asarray(maha, np.float64)
        payload[f"{name}__label_isic"] = np.asarray(label_isic, np.int32)
        payload[f"{name}__label_name"] = np.asarray(label_name)
        payload[f"{name}__subset"] = np.asarray(subset)
        payload[f"{name}__group"] = np.asarray(group)
        payload[f"{name}__image_id"] = np.asarray(image_id)

    # taus
    m_val = payload["isic_val__maha"]
    m_te = payload["isic_test__maha"]
    payload["tau_isic_val95"] = np.array([float(np.quantile(m_val, 0.95))])
    payload["tau_isic_test95"] = np.array([float(np.quantile(m_te, 0.95))])
    np.savez_compressed(out_path, **payload)
    ep = ckpt_epoch(ckpt_path) if ckpt_path else -1
    return dict(
        config=config, checkpoint=ckpt, ckpt_epoch=ep, lam=float(lam), seed=int(seed),
        tag=tag, ckpt_path=str(ckpt_path) if ckpt_path else "",
        scores_path=str(out_path), source=source,
        n_isic_val=len(payload["isic_val__maha"]),
        n_isic_test=len(payload["isic_test__maha"]),
        n_pad_heldout=len(payload["pad_heldout__maha"]),
        n_fitzpatrick17k=len(payload["fitzpatrick17k__maha"]),
        n_mednode=len(payload["mednode__maha"]),
        n_sd198=len(payload["sd198__maha"]),
        n_scin=len(payload["scin__maha"]),
        size_bytes=out_path.stat().st_size,
    )


def id_bal_gate(config, ckpt, lam, seed, tag):
    if config == "five_head" and ckpt == "last":
        s = json.load(open(W17 / "runs/stage2" / tag / "summary.json"))
    elif config == "five_head" and ckpt == "bestval":
        s = json.load(open(W40 / "runs_bestval" / tag / "summary.json"))
    else:
        s = json.load(open(W41 / "runs/partC" / tag / "summary.json"))
        if ckpt == "bestval":
            s = s.get("secondary_bestval") or s
    id_bal = float(s["id_balanced_acc"])
    return id_bal, bool(id_bal >= GATE)


def analyse_failure(pack, id_bal, gate):
    lg = pack["pad_heldout__logits"]
    y = pack["pad_heldout__label_isic"]
    maha = pack["pad_heldout__maha"]
    sm = pack["pad_heldout__softmax"]
    wrong, pred = pad_errors(lg, y)
    conf_wrong = wrong & (sm.max(1) > 0.9)
    aurc, eaurc = aurc_eaurc(maha, wrong)
    # misclf AUROC: wrong = positive
    if wrong.any() and (~wrong).any():
        mis = float(roc_auc_score(wrong.astype(int), maha))
    else:
        mis = float("nan")
    if conf_wrong.any() and (~conf_wrong).any():
        misc = float(roc_auc_score(conf_wrong.astype(int), maha))
    else:
        misc = float("nan")
    tau_v = float(pack["tau_isic_val95"][0])
    tau_t = float(pack["tau_isic_test95"][0])

    def at_tau(tau):
        acc = maha <= tau
        n_acc = int(acc.sum())
        return dict(
            accept_rate_pad=float(acc.mean()),
            err_rate_accepted=float(wrong[acc].mean()) if n_acc else float("nan"),
            conf_err_rate_accepted=float(conf_wrong[acc].mean()) if n_acc else float("nan"),
            n_accepted=n_acc,
        )

    a_v = at_tau(tau_v)
    a_t = at_tau(tau_t)
    return dict(
        id_bal=id_bal, gate_meets=gate, n_pad=len(maha),
        n_errors=int(wrong.sum()), n_conf_errors=int(conf_wrong.sum()),
        aurc=aurc, eaurc=eaurc, misclf_auroc=mis, misclf_auroc_conf=misc,
        tau_isic_val95=tau_v,
        accept_rate_pad=a_v["accept_rate_pad"], err_rate_accepted=a_v["err_rate_accepted"],
        conf_err_rate_accepted=a_v["conf_err_rate_accepted"], n_accepted=a_v["n_accepted"],
        tau_isic_test95=tau_t,
        accept_rate_pad_testthr=a_t["accept_rate_pad"],
        err_rate_accepted_testthr=a_t["err_rate_accepted"],
        conf_err_rate_accepted_testthr=a_t["conf_err_rate_accepted"],
    )


def bootstrap_auroc_subset(id_maha, ood_maha, id_groups, ood_groups_labels, ood_idx):
    """Rule A bootstrap on subset indices of OOD."""
    sid = id_maha
    so = ood_maha[ood_idx]
    # groups among subset
    sub_g = np.asarray(ood_groups_labels)[ood_idx]
    gmap = {}
    for i, g in enumerate(sub_g):
        gmap.setdefault(str(g), []).append(i)
    go = [np.array(v, int) for v in gmap.values()]
    gi = id_groups
    per_seed_dummy = {0: (sid, so)}  # single "seed" for point; we'll do per-seed outside
    # just point auroc here
    return float(roc_auc_score(
        np.r_[np.zeros(len(sid)), np.ones(len(so))],
        np.r_[sid, so],
    )), go


def main():
    t0 = time.time()
    print("=== build metadata ===", flush=True)
    meta = build_groups_and_names()
    # label space counts
    fitz_c = meta["fitzpatrick17k"]["counts"]
    sd_c = meta["sd198"]["counts"]
    sd_mapped = meta["sd198"]["mapped_n"]
    counts = pd.DataFrame([
        dict(dataset="fitzpatrick17k", rule="r11_x1", n_total=fitz_c["total"],
             n_in_scope=fitz_c["in-ISIC"], n_out_of_scope=fitz_c["out-of-ISIC"],
             n_ambiguous=fitz_c["ambiguous"],
             share_in_scope=fitz_c["in-ISIC"] / fitz_c["total"],
             share_in_scope_p7a_mapped=float("nan")),
        dict(dataset="sd198", rule="r11_x1", n_total=sd_c["total"],
             n_in_scope=sd_c["in-ISIC"], n_out_of_scope=sd_c["out-of-ISIC"],
             n_ambiguous=sd_c["ambiguous"],
             share_in_scope=sd_c["in-ISIC"] / sd_c["total"],
             share_in_scope_p7a_mapped=sd_mapped / sd_c["total"]),
    ])
    counts.to_csv(OUT / "label_space_counts.csv", index=False, float_format="%.6f")
    print("fitz counts", fitz_c, "sd", sd_c, "mapped", sd_mapped, flush=True)

    index_rows = []
    fail_rows = []
    accept_rows = []
    split_rows = []
    clin_rows = []

    gid = C5.isic_test_groups()

    print("=== scores + analyses ===", flush=True)
    for config, ckpt, lam, seed, tag, feat_dir, ckpt_path, source in run_dirs():
        if not feat_dir.exists():
            print("MISSING features", config, ckpt, tag, flush=True)
            continue
        print(f"  {config} {ckpt} lam={lam} s={seed}", flush=True)
        idx = write_scores_file(config, ckpt, lam, seed, tag, feat_dir, ckpt_path, source, meta)
        index_rows.append(idx)
        pack = dict(np.load(idx["scores_path"], allow_pickle=True))
        id_bal, gate = id_bal_gate(config, ckpt, lam, seed, tag)

        # 1a
        fr = analyse_failure(pack, id_bal, gate)
        fail_rows.append(dict(config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed), **fr))

        # 1b acceptance
        tau_v = float(pack["tau_isic_val95"][0])
        tau_t = float(pack["tau_isic_test95"][0])
        for ds in ("isic_test", "pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"):
            m = pack[f"{ds}__maha"]
            accept_rows.append(dict(
                config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed),
                gate_meets=gate, dataset=ds,
                tau_isic_val95=tau_v, accept_rate=float((m <= tau_v).mean()), fpr95=float((m <= tau_v).mean()),
                tau_isic_test95=tau_t, accept_rate_testthr=float((m <= tau_t).mean()),
            ))

        # 1c label space split
        id_m = pack["isic_test__maha"]
        for ds in ("fitzpatrick17k", "sd198"):
            maha = pack[f"{ds}__maha"]
            subset = pack[f"{ds}__subset"]
            for sub in ("in_scope", "out_of_scope"):
                idx_sub = np.where(subset == sub)[0]
                if len(idx_sub) == 0:
                    auroc = float("nan")
                else:
                    so = maha[idx_sub]
                    auroc = float(roc_auc_score(
                        np.r_[np.zeros(len(id_m)), np.ones(len(so))],
                        np.r_[id_m, so],
                    ))
                split_rows.append(dict(
                    config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed),
                    gate_meets=gate, dataset=ds, subset=sub, n_subset=int(len(idx_sub)), auroc=auroc,
                ))

        # 1d clinical single-head last (+ bestval if features exist — we only listed last for single)
        if config == "single_head" and ckpt == "last":
            summ = json.load(open(W41 / "runs/partC" / tag / "summary.json"))
            ece = summ.get("ood_ece_pad_heldout")
            xfer = summ.get("xfer_pad_heldout_6class", {})
            xfer_bal = xfer.get("bal_acc") if isinstance(xfer, dict) else None
            # MEL rates — same map as wo40 run_cpu_m234 (clinical_t1last)
            sm = pack["fitzpatrick17k__softmax"]
            fitz_names = pack["fitzpatrick17k__label_name"]
            mp = {"melanoma": MEL, "basal cell carcinoma": 2, "squamous cell carcinoma": 7,
                  "actinic keratosis": 3, "dermatofibroma": 5, "congenital nevus": NV}
            y_fitz = np.array([mp.get(str(x).strip().lower(), -1) for x in fitz_names], dtype=int)
            mel_fitz = y_fitz == MEL
            pred = pack["fitzpatrick17k__logits"].argmax(1)
            pnv = sm[:, NV]
            nv09 = (pred == NV) & (pnv > 0.9)
            tau_v = float(pack["tau_isic_val95"][0])
            tau_t = float(pack["tau_isic_test95"][0])
            maha_f = pack["fitzpatrick17k__maha"]
            # SD-198: use p7a mapped column (ISIC label names)
            sd_meta = pd.read_csv(C5.P7A_SETS / "sd198.csv", keep_default_na=False)
            y_sd = np.array([LABELS.index(x) if x in LABELS else -1 for x in sd_meta.mapped.astype(str)], dtype=int)
            assert len(y_sd) == len(pack["sd198__maha"])
            mel_sd = y_sd == MEL
            sm_sd = pack["sd198__softmax"]
            pred_sd = pack["sd198__logits"].argmax(1)
            nv09_sd = (pred_sd == NV) & (sm_sd[:, NV] > 0.9)
            maha_sd = pack["sd198__maha"]
            maha_pad = pack["pad_heldout__maha"]

            def rate(mask, nv09_arr, maha_arr):
                n = int(mask.sum())
                if n == 0:
                    return n, float("nan"), float("nan")
                return n, float(nv09_arr[mask].mean()), float((maha_arr[mask] <= tau_v).mean())

            nf, f_nv, f_acc = rate(mel_fitz, nv09, maha_f)
            ns, s_nv, s_acc = rate(mel_sd, nv09_sd, maha_sd)
            clin_rows.append(dict(
                config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed),
                gate_meets=gate, id_bal=id_bal,
                ood_ece_pad=ece, xfer_pad_6class_bal=xfer_bal,
                fitzpatrick17k_MEL_n=nf, fitzpatrick17k_MEL_nv09=f_nv,
                fitzpatrick17k_MEL_accept=f_acc,
                sd198_MEL_n=ns, sd198_MEL_nv09=s_nv, sd198_MEL_accept=s_acc,
                pad_accept_test_thr=float((maha_pad <= tau_t).mean()),
            ))

    pd.DataFrame(index_rows).to_csv(OUT / "scores_index.csv", index=False)
    pd.DataFrame(fail_rows).to_csv(OUT / "failure_detection_pad.csv", index=False, float_format="%.6f")
    pd.DataFrame(accept_rows).to_csv(OUT / "acceptance_common_threshold.csv", index=False, float_format="%.6f")
    pd.DataFrame(split_rows).to_csv(OUT / "label_space_split.csv", index=False, float_format="%.6f")
    pd.DataFrame(clin_rows).to_csv(OUT / "clinical_single_head_per_run.csv", index=False, float_format="%.6f")

    # ---- summaries ----
    def summarize_metric_df(df, keys, metrics):
        rows = []
        for (config, checkpoint, lam), g in df.groupby(["config", "checkpoint", "lam"]):
            row = dict(config=config, checkpoint=checkpoint, lam=float(lam), n=len(g))
            for m in metrics:
                vals = g[m].astype(float).tolist()
                mean, sd, lo, hi = t_interval(vals)
                row[f"{m}_mean"] = mean
                row[f"{m}_sd"] = sd
                row[f"{m}_t_lo"] = lo
                row[f"{m}_t_hi"] = hi
            # paired λ2-λ0 if both exist — handled later
            rows.append(row)
        out = pd.DataFrame(rows)
        # paired
        paired_rows = []
        for (config, checkpoint), gg in df.groupby(["config", "checkpoint"]):
            for m in metrics:
                deltas = []
                for seed in SEEDS:
                    a = gg[(gg.lam == 2) & (gg.seed == seed)]
                    b = gg[(gg.lam == 0) & (gg.seed == seed)]
                    if len(a) and len(b):
                        deltas.append(float(a[m].iloc[0]) - float(b[m].iloc[0]))
                if len(deltas) == 5:
                    mean, sd, lo, hi = t_interval(deltas)
                    paired_rows.append(dict(
                        config=config, checkpoint=checkpoint, metric=m,
                        paired_delta_lam2_lam0=mean, paired_t_lo=lo, paired_t_hi=hi,
                    ))
        return out, pd.DataFrame(paired_rows)

    fail_df = pd.DataFrame(fail_rows)
    metrics_f = ["aurc", "eaurc", "misclf_auroc", "misclf_auroc_conf",
                 "accept_rate_pad", "err_rate_accepted", "conf_err_rate_accepted",
                 "accept_rate_pad_testthr", "err_rate_accepted_testthr", "conf_err_rate_accepted_testthr"]
    fail_sum, fail_pair = summarize_metric_df(fail_df, ["config", "checkpoint", "lam"], metrics_f)
    fail_sum.to_csv(OUT / "failure_detection_pad_summary.csv", index=False, float_format="%.6f")
    fail_pair.to_csv(OUT / "failure_detection_pad_paired.csv", index=False, float_format="%.6f")

    acc_df = pd.DataFrame(accept_rows)
    acc_sum_rows = []
    acc_pair_rows = []
    for (config, checkpoint, lam, dataset), g in acc_df.groupby(["config", "checkpoint", "lam", "dataset"]):
        for m in ("accept_rate", "accept_rate_testthr"):
            mean, sd, lo, hi = t_interval(g[m].astype(float))
            acc_sum_rows.append(dict(
                config=config, checkpoint=checkpoint, lam=float(lam), dataset=dataset, metric=m,
                mean=mean, sd=sd, t_lo=lo, t_hi=hi,
            ))
    for (config, checkpoint, dataset), gg in acc_df.groupby(["config", "checkpoint", "dataset"]):
        for m in ("accept_rate", "accept_rate_testthr"):
            deltas = []
            for seed in SEEDS:
                a = gg[(gg.lam == 2) & (gg.seed == seed)]
                b = gg[(gg.lam == 0) & (gg.seed == seed)]
                if len(a) and len(b):
                    deltas.append(float(a[m].iloc[0]) - float(b[m].iloc[0]))
            if len(deltas) == 5:
                mean, sd, lo, hi = t_interval(deltas)
                acc_pair_rows.append(dict(
                    config=config, checkpoint=checkpoint, dataset=dataset, metric=m,
                    paired_delta_lam2_lam0=mean, paired_t_lo=lo, paired_t_hi=hi,
                ))
    pd.DataFrame(acc_sum_rows).to_csv(OUT / "acceptance_common_threshold_summary.csv", index=False, float_format="%.6f")
    pd.DataFrame(acc_pair_rows).to_csv(OUT / "acceptance_common_threshold_paired.csv", index=False, float_format="%.6f")

    # 1c summary with bootstrap Rule A
    print("=== label-space bootstrap ===", flush=True)
    split_df = pd.DataFrame(split_rows)
    # need per-image scores for bootstrap — reload from npz
    split_sum = []
    for (config, checkpoint, lam, dataset, subset), g in split_df.groupby(
            ["config", "checkpoint", "lam", "dataset", "subset"]):
        # build per_seed scores
        per_seed = {}
        ood_groups_labels = None
        ood_idx = None
        for seed in SEEDS:
            tag = five_tag(lam, seed) if config == "five_head" else single_tag(lam, seed)
            path = SCORES / f"{config}_{checkpoint}_{tag}.npz"
            pack = dict(np.load(path, allow_pickle=True))
            id_m = pack["isic_test__maha"]
            maha = pack[f"{dataset}__maha"]
            subset_arr = pack[f"{dataset}__subset"]
            groups = pack[f"{dataset}__group"]
            idx_sub = np.where(subset_arr == subset)[0]
            if ood_idx is None:
                ood_idx = idx_sub
                ood_groups_labels = groups
            so = maha[idx_sub]
            per_seed[seed] = (id_m, so)
        # groups in subset local coords
        sub_g = np.asarray(ood_groups_labels)[ood_idx]
        gmap = {}
        for i, gv in enumerate(sub_g):
            gmap.setdefault(str(gv), []).append(i)
        go = [np.array(v, int) for v in gmap.values()]
        cell = C5.bootstrap_cell(per_seed, gid, go, np.random.default_rng(RNG), N_BOOT)
        inv = bool(cell["pooled_ci"][1] < 0.5 and cell["k_below"] >= 3)
        rule = "A" if inv else ("B" if cell["pooled_ci"][1] < 0.5 else ("C" if cell["pooled_ci"][0] < 0.5 else "above"))
        pts = [cell["per_seed"][str(s)]["point"] for s in SEEDS]
        m, sd, lo, hi = t_interval(pts)
        # paired later
        split_sum.append(dict(
            config=config, checkpoint=checkpoint, lam=float(lam), dataset=dataset, subset=subset,
            mean=cell["mean"], pooled_ci_lo=cell["pooled_ci"][0], pooled_ci_hi=cell["pooled_ci"][1],
            k_below=cell["k_below"], rule=rule, seed_t_lo=lo, seed_t_hi=hi,
            paired_delta_lam2_lam0=float("nan"), paired_t_lo=float("nan"), paired_t_hi=float("nan"),
        ))
        print(f"  {config} {checkpoint} lam={lam} {dataset}/{subset}: {cell['mean']:.4f} "
              f"[{cell['pooled_ci'][0]:.4f},{cell['pooled_ci'][1]:.4f}] k={cell['k_below']} {rule}", flush=True)

    split_sum_df = pd.DataFrame(split_sum)
    # fill paired
    for i, r in split_sum_df.iterrows():
        if r.lam != 0:
            continue
        for _, r2 in split_sum_df[
            (split_sum_df.config == r.config) & (split_sum_df.checkpoint == r.checkpoint) &
            (split_sum_df.dataset == r.dataset) & (split_sum_df.subset == r.subset) &
            (split_sum_df.lam == 2)
        ].iterrows():
            # seed points from split_df
            deltas = []
            for seed in SEEDS:
                a = split_df[(split_df.config == r.config) & (split_df.checkpoint == r.checkpoint) &
                             (split_df.lam == 2) & (split_df.seed == seed) &
                             (split_df.dataset == r.dataset) & (split_df.subset == r.subset)].auroc
                b = split_df[(split_df.config == r.config) & (split_df.checkpoint == r.checkpoint) &
                             (split_df.lam == 0) & (split_df.seed == seed) &
                             (split_df.dataset == r.dataset) & (split_df.subset == r.subset)].auroc
                if len(a) and len(b):
                    deltas.append(float(a.iloc[0]) - float(b.iloc[0]))
            if len(deltas) == 5:
                mean, sd, lo, hi = t_interval(deltas)
                split_sum_df.loc[
                    (split_sum_df.config == r2.config) & (split_sum_df.checkpoint == r2.checkpoint) &
                    (split_sum_df.lam == 2) & (split_sum_df.dataset == r2.dataset) &
                    (split_sum_df.subset == r2.subset),
                    ["paired_delta_lam2_lam0", "paired_t_lo", "paired_t_hi"]
                ] = [mean, lo, hi]
                split_sum_df.loc[
                    (split_sum_df.config == r.config) & (split_sum_df.checkpoint == r.checkpoint) &
                    (split_sum_df.lam == 0) & (split_sum_df.dataset == r.dataset) &
                    (split_sum_df.subset == r.subset),
                    ["paired_delta_lam2_lam0", "paired_t_lo", "paired_t_hi"]
                ] = [mean, lo, hi]
    split_sum_df.to_csv(OUT / "label_space_split_summary.csv", index=False, float_format="%.6f")

    # clinical by model
    clin_df = pd.DataFrame(clin_rows)
    by = []
    for (config, checkpoint, lam), g in clin_df.groupby(["config", "checkpoint", "lam"]):
        row = dict(config=config, checkpoint=checkpoint, lam=float(lam), n_seeds=len(g), source="wo42_recomputed")
        for col in ["id_bal", "ood_ece_pad", "xfer_pad_6class_bal", "fitzpatrick17k_MEL_nv09",
                    "fitzpatrick17k_MEL_accept", "sd198_MEL_nv09", "sd198_MEL_accept", "pad_accept_test_thr"]:
            vals = g[col].astype(float)
            m, sd, lo, hi = t_interval(vals)
            row[f"{col}_mean"] = m
            row[f"{col}_t_lo"] = lo
            row[f"{col}_t_hi"] = hi
        by.append(row)
    # append five-head from wo40
    wo40 = pd.read_csv(W40 / "clinical_by_model.csv")
    for _, r in wo40[(wo40.model == "single_encoder_stage2")].iterrows():
        by.append(dict(
            config="five_head", checkpoint=r.checkpoint, lam=float(r.lam), n_seeds=int(r.n_seeds),
            source="wo40/clinical_by_model.csv",
            id_bal_mean=r.id_bal_mean, ood_ece_pad_mean=r.ood_ece_pad_mean,
            xfer_pad_6class_bal_mean=r.xfer_pad_6class_bal_mean,
            fitzpatrick17k_MEL_nv09_mean=r.fitzpatrick17k_MEL_nv09_mean,
            fitzpatrick17k_MEL_accept_mean=r.fitzpatrick17k_MEL_accept_mean,
            sd198_MEL_nv09_mean=r.sd198_MEL_nv09_mean, sd198_MEL_accept_mean=r.sd198_MEL_accept_mean,
            pad_accept_test_thr_mean=r.pad_accept_test_thr_mean,
        ))
    pd.DataFrame(by).to_csv(OUT / "clinical_single_head_by_model.csv", index=False, float_format="%.6f")

    # five-head clinical check vs locked
    print("=== clinical five-head check (from wo40 table, already saved) ===", flush=True)
    for lam, ece, xfer, mel, sdmel in [
        (0, 0.236, 0.313, 0.080, 0.142),
        (2, 0.718, 0.300, 0.472, 0.637),
    ]:
        r = wo40[(wo40.model == "single_encoder_stage2") & (wo40.checkpoint == "last") & (wo40.lam == float(lam))].iloc[0]
        for name, saved, got in [
            ("ece", ece, r.ood_ece_pad_mean),
            ("xfer", xfer, r.xfer_pad_6class_bal_mean),
            ("mel_fitz", mel, r.fitzpatrick17k_MEL_nv09_mean),
            ("mel_sd", sdmel, r.sd198_MEL_nv09_mean),
        ]:
            d = abs(float(got) - float(saved))
            print(f"  lam={lam} {name} saved={saved} got={got:.6f} diff={d:.6f} match={d<=1e-3}", flush=True)

    elapsed = (time.time() - t0) / 3600
    (OUT / "m1_done.json").write_text(json.dumps({
        "elapsed_h": elapsed, "n_scores": len(index_rows), "gpu_h": 0.0,
        "node": os.uname().nodename,
    }, indent=1))
    print(f"DONE m1 elapsed_h={elapsed:.3f}", flush=True)


if __name__ == "__main__":
    main()
