#!/usr/bin/env python3
"""WO-44 B/C/D shared helpers (copied/adapted from wo42/code/run_m1.py)."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
REPO_WO = ROOT / "work_orders/midl_rev"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/data2/hpcshared/Vinh/CSG-Skin")

H = Path(os.path.expanduser("~/midl_rev"))
W17, W40, W41, W42, W44 = (H / f"wo{n}" for n in (17, 40, 41, 42, 44))
SC42 = W42 / "scores"
SC29 = W44 / "scores_epoch29"
SCA = W44 / "scores_A"
OUT = W44
REPO_OUT = REPO_WO / "wo44"
SEEDS = [42, 52, 62, 72, 82]
SETS = ["isic_val", "isic_test", "pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
OOD_SETS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
PAD6 = np.array([0, 1, 2, 3, 4, 7], dtype=int)  # MEL NV BCC AK BKL SCC
NV, MEL = 1, 0
LABELS = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")
N_BOOT, RNG = 2000, 20261005
GATE = 0.528
DET = "mahalanobis_classcond"
MEDNODE_CSV = ROOT / "results/paperB/r5/p7a/sets/mednode.csv"
SD_CSV = ROOT / "results/paperB/r5/p7a/sets/sd198.csv"
CONFIGS = [("five_head", "last"), ("five_head", "bestval"), ("single_head", "last"), ("single_head", "epoch29")]


# ---------------------------------------------------------------- stats helpers (from run_m1)
def t_interval(vals):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    m = float(vals.mean())
    sd = float(vals.std(ddof=1)) if n > 1 else 0.0
    if n < 2:
        return m, sd, float("nan"), float("nan")
    tc = float(stats.t.ppf(0.975, n - 1))
    se = sd / math.sqrt(n)
    return m, sd, m - tc * se, m + tc * se


def softmax(logits):
    x = np.asarray(logits, np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def aurc_eaurc(maha, wrong):
    maha = np.asarray(maha, float)
    wrong = np.asarray(wrong, bool)
    n = len(maha)
    order = np.argsort(maha, kind="mergesort")
    w = wrong[order].astype(float)
    cum_err = np.cumsum(w)
    k = np.arange(1, n + 1)
    risk = cum_err / k
    coverage = k / n
    aurc = float(np.trapz(risk, coverage))
    n_err = int(wrong.sum())
    n_ok = n - n_err
    ideal = np.r_[np.zeros(n_ok), np.ones(n_err)]
    risk_i = np.cumsum(ideal) / k
    aurc_i = float(np.trapz(risk_i, coverage))
    return aurc, aurc - aurc_i


def pad_errors(logits, labels):
    lg = np.asarray(logits, float)
    y = np.asarray(labels, int)
    masked = np.full_like(lg, -1e9)
    masked[:, PAD6] = lg[:, PAD6]
    pred = masked.argmax(1)
    return pred != y, pred


def ece_from_logits(logits, labels, n_bins=15):
    """15-bin equal-width ECE, same as phase15_common.ece_from_logits."""
    p = softmax(logits)
    conf = p.max(1)
    pred = p.argmax(1)
    labels = np.asarray(labels)
    correct = (pred == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, max(len(labels), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def ece_pad6(logits, labels):
    """ECE on the 6 shared PAD classes (softmax restricted to PAD6)."""
    L, y = np.asarray(logits, np.float64), np.asarray(labels).astype(int)
    keep = np.isin(y, PAD6)
    P = softmax(L[keep][:, PAD6])
    pred = PAD6[P.argmax(1)]
    yy = y[keep]
    conf, correct = P.max(1), (pred == yy).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for i in range(15):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def group_index(groups):
    """list of index arrays, one per unique group (order of first occurrence)."""
    gmap = {}
    for i, g in enumerate(np.asarray(groups).astype(str)):
        gmap.setdefault(g, []).append(i)
    return [np.array(v, int) for v in gmap.values()]


def boot_weights(n_groups, rng, n_boot=N_BOOT):
    """(n_boot, n_groups) multiplicity matrix for a cluster bootstrap."""
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))
    W = np.zeros((n_boot, n_groups), np.float64)
    for b in range(n_boot):
        W[b] = np.bincount(idx[b], minlength=n_groups)
    return W


def group_sums(groups_idx, arr):
    """arr: (..., n) -> (..., n_groups) per-group sums."""
    arr = np.asarray(arr, np.float64)
    return np.stack([arr[..., g].sum(-1) for g in groups_idx], axis=-1)


# ---------------------------------------------------------------- run inventory
def five_tag(lam, seed):
    return f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"


def single_tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{int(lam)}_s{seed}_recp8"


def _epoch_table():
    t = pd.read_csv(W41 / "partC_epoch_table.csv")
    return t[t.epoch == 29].set_index("tag")


def list_runs():
    """All 40 runs: dict(config, checkpoint, ckpt_epoch, lam, seed, tag, pack, feat_dir, id_bal, gate_meets, summary)."""
    et = _epoch_table()
    idx = pd.read_csv(W42 / "scores_index.csv")
    ep_map = {(r.config, r.checkpoint, int(r.lam), int(r.seed)): int(r.ckpt_epoch) for r in idx.itertuples()}
    runs = []
    for lam in (0, 2):
        for seed in SEEDS:
            t5, t1 = five_tag(lam, seed), single_tag(lam, seed)
            s_last = json.load(open(W17 / "runs/stage2" / t5 / "summary.json"))
            s_best = json.load(open(W40 / "runs_bestval" / t5 / "summary.json"))
            s_one = json.load(open(W41 / "runs/partC" / t1 / "summary.json"))
            for cfg, ck, tag, feat, summ in (
                ("five_head", "last", t5, W17 / "runs/stage2" / t5 / "features", s_last),
                ("five_head", "bestval", t5, W40 / "runs_bestval" / t5 / "features", s_best),
                ("single_head", "last", t1, W41 / "runs/partC" / t1 / "features", s_one),
            ):
                idb = float(summ["id_balanced_acc"])
                runs.append(dict(config=cfg, checkpoint=ck, ckpt_epoch=ep_map[(cfg, ck, lam, seed)], lam=lam, seed=seed,
                                 tag=tag, pack=SC42 / f"{cfg}_{ck}_{tag}.npz", feat_dir=feat, id_bal=idb,
                                 gate_meets=bool(idb >= GATE), summary=summ))
            idb = float(et.loc[t1, "id_bal"])
            runs.append(dict(config="single_head", checkpoint="epoch29", ckpt_epoch=29, lam=lam, seed=seed, tag=t1,
                             pack=SC29 / f"single_head_epoch29_{t1}.npz",
                             feat_dir=W41 / "runs/partC" / t1 / "epoch_29/features", id_bal=idb,
                             gate_meets=bool(idb >= GATE), summary=None))
    return runs


def load_pack(path):
    return dict(np.load(path, allow_pickle=True))


def keyof(r):
    return (r["config"], r["checkpoint"])


def maybe_A_sets(r):
    """Extra mục-A sets from ~/midl_rev/wo44/scores_A/<config>_<ckpt>_<tag>.npz when present."""
    cands = [SCA / f"{r['config']}_{r['checkpoint']}_{r['tag']}.npz"]
    for p in cands:
        if p.exists():
            return load_pack(p)
    return None


# ---------------------------------------------------------------- generic summarising
def summarize(df, metrics, keys=("config", "checkpoint", "lam"), extra_groups=()):
    """Rows for subset in {all, gate_only}: mean, sd, t_lo, t_hi per metric; n and n_gate."""
    rows = []
    gk = list(keys) + list(extra_groups)
    for gv, g in df.groupby(gk, sort=False):
        gv = gv if isinstance(gv, tuple) else (gv,)
        for subset, gg in (("all", g), ("gate_only", g[g.gate_meets.astype(bool)])):
            row = dict(zip(gk, gv))
            row.update(subset=subset, n=len(gg), n_gate=int(g.gate_meets.astype(bool).sum()), n_total=len(g))
            for m in metrics:
                mean, sd, lo, hi = t_interval(gg[m].astype(float).to_numpy()) if len(gg) else (np.nan,) * 4
                row[f"{m}_mean"], row[f"{m}_sd"], row[f"{m}_t_lo"], row[f"{m}_t_hi"] = mean, sd, lo, hi
            rows.append(row)
    return pd.DataFrame(rows)


def paired_delta(df, metrics, keys=("config", "checkpoint"), extra_groups=()):
    """lam2 - lam0 per seed; subset all (5 seeds) and gate_only (seeds where both runs meet gate)."""
    rows = []
    gk = list(keys) + list(extra_groups)
    for gv, g in df.groupby(gk, sort=False):
        gv = gv if isinstance(gv, tuple) else (gv,)
        for subset in ("all", "gate_only"):
            for m in metrics:
                d = []
                for s in SEEDS:
                    a = g[(g.lam == 2) & (g.seed == s)]
                    b = g[(g.lam == 0) & (g.seed == s)]
                    if len(a) and len(b):
                        if subset == "gate_only" and not (bool(a.gate_meets.iloc[0]) and bool(b.gate_meets.iloc[0])):
                            continue
                        d.append(float(a[m].iloc[0]) - float(b[m].iloc[0]))
                mean, sd, lo, hi = t_interval(d) if d else (np.nan,) * 4
                row = dict(zip(gk, gv))
                row.update(subset=subset, metric=m, n_pairs=len(d), paired_delta_lam2_lam0=mean, paired_t_lo=lo,
                           paired_t_hi=hi)
                rows.append(row)
    return pd.DataFrame(rows)


def write_csv(df, name, float_format="%.6f"):
    OUT.mkdir(parents=True, exist_ok=True)
    REPO_OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False, float_format=float_format)
    df.to_csv(REPO_OUT / name, index=False, float_format=float_format)
    print(f"wrote {name} rows={len(df)}", flush=True)


def append_status(line):
    import time
    ts = time.strftime("%Y-%m-%d %H:%M", time.localtime())
    full = f"{ts} ICT | WO-44 | {line}\n"
    for p in (H / "STATUS.md", REPO_WO / "STATUS.md"):
        with open(p, "a") as f:
            f.write(full)


def summarize_lam(df, metrics, keys=("config", "checkpoint"), extra_groups=()):
    """Wide summary: rows lam=0, lam=2, and lam='delta_2-0' (paired per seed), for subset all / gate_only.
    n = runs used; n_gate = runs meeting gate among the group; delta rows: n = pairs used, n_gate = pairs with both meeting gate."""
    rows = []
    gk = list(keys) + list(extra_groups)
    for gv, g in df.groupby(gk, sort=False):
        gv = gv if isinstance(gv, tuple) else (gv,)
        base = dict(zip(gk, gv))
        for subset in ("all", "gate_only"):
            for lam in (0, 2):
                gl = g[g.lam == lam]
                gg = gl if subset == "all" else gl[gl.gate_meets.astype(bool)]
                row = dict(base, lam=float(lam), subset=subset, n=len(gg), n_gate=int(gl.gate_meets.astype(bool).sum()),
                           n_total=len(gl))
                for m in metrics:
                    mean, sd, lo, hi = t_interval(gg[m].astype(float).to_numpy()) if len(gg) else (np.nan,) * 4
                    row[f"{m}_mean"], row[f"{m}_sd"], row[f"{m}_t_lo"], row[f"{m}_t_hi"] = mean, sd, lo, hi
                rows.append(row)
            # paired
            pairs = []
            for s in SEEDS:
                a = g[(g.lam == 2) & (g.seed == s)]
                b = g[(g.lam == 0) & (g.seed == s)]
                if len(a) and len(b):
                    both = bool(a.gate_meets.iloc[0]) and bool(b.gate_meets.iloc[0])
                    if subset == "gate_only" and not both:
                        continue
                    pairs.append((a.iloc[0], b.iloc[0], both))
            row = dict(base, lam="delta_2-0", subset=subset, n=len(pairs), n_gate=sum(p[2] for p in pairs),
                       n_total=len(pairs))
            for m in metrics:
                d = [float(a[m]) - float(b[m]) for a, b, _ in pairs]
                mean, sd, lo, hi = t_interval(d) if d else (np.nan,) * 4
                row[f"{m}_mean"], row[f"{m}_sd"], row[f"{m}_t_lo"], row[f"{m}_t_hi"] = mean, sd, lo, hi
            rows.append(row)
    return pd.DataFrame(rows)
