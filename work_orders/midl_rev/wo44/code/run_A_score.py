#!/usr/bin/env python3
"""WO-44 A.3 scoring: AUROC / Rule A / acceptance / out-vs-in from scores_A packs."""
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

W17 = Path.home() / "midl_rev/wo17"
W40 = Path.home() / "midl_rev/wo40"
W41 = Path.home() / "midl_rev/wo41"
OUT = Path.home() / "midl_rev/wo44"
SCORES = OUT / "scores_A"
WO = ROOT / "work_orders/midl_rev/wo44"
SEEDS = [42, 52, 62, 72, 82]
N_BOOT, RNG, GATE = 2000, 20261005, 0.528
OOD_SETS = ["milk_out", "milk_in", "archive_out", "archive_2019test"]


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


def five_tag(lam, seed):
    return f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"


def single_tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{int(lam)}_s{seed}_recp8"


def id_bal_gate(config, ckpt, lam, seed, tag):
    if config == "five_head" and ckpt == "last":
        s = json.load(open(W17 / "runs/stage2" / tag / "summary.json"))
        id_bal = float(s["id_balanced_acc"])
    elif config == "five_head" and ckpt == "bestval":
        s = json.load(open(W40 / "runs_bestval" / tag / "summary.json"))
        id_bal = float(s["id_balanced_acc"])
    elif ckpt == "epoch29":
        tab = pd.read_csv(WO.parent / "wo41/partC_epoch_table.csv")
        r = tab[(tab.tag == tag) & (tab.epoch == 29)]
        id_bal = float(r.iloc[0].id_bal) if len(r) else float("nan")
    else:
        s = json.load(open(W41 / "runs/partC" / tag / "summary.json"))
        id_bal = float(s["id_balanced_acc"])
    return id_bal, bool(id_bal >= GATE) if id_bal == id_bal else False


def packs():
    rows = []
    for lam in (0, 2):
        for seed in SEEDS:
            for config, ckpt, tag in (
                ("five_head", "last", five_tag(lam, seed)),
                ("five_head", "bestval", five_tag(lam, seed)),
                ("single_head", "last", single_tag(lam, seed)),
                ("single_head", "epoch29", single_tag(lam, seed)),
            ):
                p = SCORES / f"{config}_{ckpt}_{tag}.npz"
                if p.exists():
                    rows.append((config, ckpt, lam, seed, tag, p))
    return rows


def main():
    t0 = time.time()
    gid = C5.isic_test_groups()
    per, acc, ovi = [], [], []
    for config, ckpt, lam, seed, tag, path in packs():
        d = dict(np.load(path, allow_pickle=True))
        id_m = d["isic_test__maha"]
        tau = float(d["tau_isic_val95"][0])
        id_bal, gate = id_bal_gate(config, ckpt, lam, seed, tag)
        # acceptance ISIC test
        acc.append(dict(config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed),
                        id_bal=id_bal, gate_meets=gate, set="isic_test", n=len(id_m),
                        accept_rate=float((id_m <= tau).mean()), fpr95=float((id_m <= tau).mean()),
                        tau_isic_val95=tau))
        for sname in OOD_SETS:
            if f"{sname}__maha" not in d:
                continue
            so = d[f"{sname}__maha"]
            auroc = float(roc_auc_score(
                np.r_[np.zeros(len(id_m)), np.ones(len(so))],
                np.r_[id_m, so],
            ))
            per.append(dict(config=config, checkpoint=ckpt, ckpt_epoch=(-1 if ckpt != "epoch29" else 29),
                            lam=float(lam), seed=int(seed), id_bal=id_bal, gate_meets=gate,
                            set=sname, n=len(so), auroc=auroc))
            acc.append(dict(config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed),
                            id_bal=id_bal, gate_meets=gate, set=sname, n=len(so),
                            accept_rate=float((so <= tau).mean()), fpr95=float((so <= tau).mean()),
                            tau_isic_val95=tau))
        # out vs in
        if "milk_out__maha" in d and "milk_in__maha" in d:
            so, si = d["milk_out__maha"], d["milk_in__maha"]
            auroc = float(roc_auc_score(
                np.r_[np.zeros(len(si)), np.ones(len(so))],
                np.r_[si, so],
            ))
            ovi.append(dict(config=config, checkpoint=ckpt, lam=float(lam), seed=int(seed),
                            gate_meets=gate, auroc_out_vs_in=auroc, n_out=len(so), n_in=len(si)))

    df = pd.DataFrame(per)
    df.to_csv(OUT / "A_auroc_per_run.csv", index=False, float_format="%.6f")
    pd.DataFrame(acc).to_csv(OUT / "A_acceptance.csv", index=False, float_format="%.6f")
    pd.DataFrame(ovi).to_csv(OUT / "A_out_vs_in.csv", index=False, float_format="%.6f")

    # summary + Rule A (image units for milk/archive)
    sum_rows = []
    for (config, checkpoint, lam, sname), g in df.groupby(["config", "checkpoint", "lam", "set"]):
        for gate_only, label in ((False, "all"), (True, "gate")):
            gg = g[g.gate_meets] if gate_only else g
            if len(gg) == 0:
                continue
            vals = [float(gg[gg.seed == s].auroc.iloc[0]) for s in SEEDS if len(gg[gg.seed == s])]
            if len(vals) < 1:
                continue
            mean, sd, tlo, thi = t_interval(vals)
            # bootstrap pooled from per-seed scores
            per_seed = {}
            go = None
            for seed in SEEDS:
                sub = gg[gg.seed == seed]
                if not len(sub):
                    continue
                tag = five_tag(lam, seed) if config == "five_head" else single_tag(lam, seed)
                path = SCORES / f"{config}_{checkpoint}_{tag}.npz"
                d = dict(np.load(path, allow_pickle=True))
                id_m, so = d["isic_test__maha"], d[f"{sname}__maha"]
                per_seed[seed] = (id_m, so)
                if go is None:
                    go = [np.array([i]) for i in range(len(so))]  # image units
            cell = C5.bootstrap_cell(per_seed, gid, go, np.random.default_rng(RNG), N_BOOT)
            inv = bool(cell["pooled_ci"][1] < 0.5 and cell["k_below"] >= 3)
            rule = "A" if inv else ("B" if cell["pooled_ci"][1] < 0.5 else ("C" if cell["pooled_ci"][0] < 0.5 else "above"))
            # paired λ2-λ0
            paired = paired_lo = paired_hi = float("nan")
            if float(lam) == 2.0:
                deltas = []
                for seed in SEEDS:
                    a = df[(df.config == config) & (df.checkpoint == checkpoint) & (df.lam == 2) & (df.seed == seed) & (df.set == sname)]
                    b = df[(df.config == config) & (df.checkpoint == checkpoint) & (df.lam == 0) & (df.seed == seed) & (df.set == sname)]
                    if gate_only:
                        a = a[a.gate_meets]; b = b[b.gate_meets]
                    if len(a) and len(b):
                        deltas.append(float(a.auroc.iloc[0]) - float(b.auroc.iloc[0]))
                if len(deltas) >= 2:
                    paired, _, paired_lo, paired_hi = t_interval(deltas)
                elif len(deltas) == 1:
                    paired = deltas[0]
            sum_rows.append(dict(
                config=config, checkpoint=checkpoint, lam=float(lam), set=sname,
                runs=label, n_gate=int(gg.gate_meets.sum()) if not gate_only else len(gg),
                mean=cell["mean"], pooled_ci_lo=cell["pooled_ci"][0], pooled_ci_hi=cell["pooled_ci"][1],
                k_below=cell["k_below"], rule=rule, seed_t_lo=tlo, seed_t_hi=thi,
                paired_delta_lam2_lam0=paired, paired_t_lo=paired_lo, paired_t_hi=paired_hi,
            ))
    pd.DataFrame(sum_rows).to_csv(OUT / "A_auroc_summary.csv", index=False, float_format="%.6f")
    for f in ("A_auroc_per_run.csv", "A_auroc_summary.csv", "A_acceptance.csv", "A_out_vs_in.csv"):
        (WO / f).write_bytes((OUT / f).read_bytes())
    print("DONE A score", len(df), "rows", "elapsed_h", (time.time() - t0) / 3600, flush=True)


if __name__ == "__main__":
    main()
