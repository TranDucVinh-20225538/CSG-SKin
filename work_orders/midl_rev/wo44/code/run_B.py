#!/usr/bin/env python3
"""WO-44 Mục B: single-head epoch 29 clinical/failure metrics + pad6 accuracy for all configs (CPU)."""
from __future__ import annotations
import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from wo44_common import *  # noqa
from sklearn.metrics import roc_auc_score, balanced_accuracy_score


def fitz_mel_mask(pack):
    names = [str(x).strip().lower() for x in pack["fitzpatrick17k__label_name"]]
    return np.array([x == "melanoma" for x in names])


def sd_mel_mask(pack):
    sd = pd.read_csv(SD_CSV, keep_default_na=False)
    m = (sd.mapped.astype(str) == "MEL").to_numpy()
    assert len(m) == len(pack["sd198__maha"])
    return m


def per_run_metrics(r, pack):
    tau_v = float(pack["tau_isic_val95"][0])
    tau_t = float(pack["tau_isic_test95"][0])
    lg, y = pack["pad_heldout__logits"], pack["pad_heldout__label_isic"]
    maha, sm = pack["pad_heldout__maha"], pack["pad_heldout__softmax"]
    wrong, pred = pad_errors(lg, y)
    conf_wrong = wrong & (sm.max(1) > 0.9)
    aurc, eaurc = aurc_eaurc(maha, wrong)
    mis = float(roc_auc_score(wrong.astype(int), maha)) if wrong.any() and (~wrong).any() else float("nan")
    misc = (float(roc_auc_score(conf_wrong.astype(int), maha))
            if conf_wrong.any() and (~conf_wrong).any() else float("nan"))
    out = dict(config=r["config"], checkpoint=r["checkpoint"], ckpt_epoch=r["ckpt_epoch"], lam=float(r["lam"]),
               seed=r["seed"], tag=r["tag"], id_bal=r["id_bal"], gate_meets=r["gate_meets"],
               ood_ece_pad=ece_from_logits(lg, y), ood_ece_pad6=ece_pad6(lg, y),
               id_ece_isic_test=ece_from_logits(pack["isic_test__logits"], pack["isic_test__label_isic"]))
    # MEL -> NV >= 0.9
    for ds, mask in (("fitzpatrick17k", fitz_mel_mask(pack)), ("sd198", sd_mel_mask(pack))):
        sm_d = pack[f"{ds}__softmax"]
        p = pack[f"{ds}__logits"].argmax(1)
        nv09 = (p == NV) & (sm_d[:, NV] > 0.9)
        mh = pack[f"{ds}__maha"]
        out[f"{ds}_MEL_n"] = int(mask.sum())
        out[f"{ds}_MEL_nv09"] = float(nv09[mask].mean())
        out[f"{ds}_MEL_accept"] = float((mh[mask] <= tau_v).mean())
    out.update(n_pad=len(maha), n_errors=int(wrong.sum()), n_conf_errors=int(conf_wrong.sum()),
               aurc=aurc, eaurc=eaurc, misclf_auroc=mis, misclf_auroc_conf=misc,
               tau_isic_val95=tau_v, tau_isic_test95=tau_t,
               accept_rate_pad=float((maha <= tau_v).mean()), accept_rate_pad_testthr=float((maha <= tau_t).mean()),
               pad6_acc=float((~wrong).mean()),
               pad6_bal_acc=float(balanced_accuracy_score(y, pred)))
    return out, wrong, pred


METRICS = ["id_bal", "ood_ece_pad", "ood_ece_pad6", "id_ece_isic_test",
           "fitzpatrick17k_MEL_nv09", "fitzpatrick17k_MEL_accept", "sd198_MEL_nv09", "sd198_MEL_accept",
           "aurc", "eaurc", "misclf_auroc", "misclf_auroc_conf", "accept_rate_pad", "accept_rate_pad_testthr",
           "pad6_acc", "pad6_bal_acc"]


def boot_pad6(runs_pred, y, groups, rng_seed=RNG):
    """runs_pred: {(config,ckpt): {(lam,seed): (pred, gate)}}; patient bootstrap, shared draws within a (config,ckpt) cell."""
    gidx = group_index(groups)
    P = len(gidx)
    cls = PAD6
    rows = []
    for key, d in runs_pred.items():
        rng = np.random.default_rng(rng_seed)
        W = boot_weights(P, rng)
        cnt = np.stack([group_sums(gidx, (y == c).astype(float)) for c in cls], 0)       # (6,P)
        den = W @ cnt.T                                                                  # (B,6)
        cell = {}
        for (lam, seed), (pred, gate) in d.items():
            corr = pred == y
            acc = (W @ group_sums(gidx, corr.astype(float))) / (W @ group_sums(gidx, np.ones(len(y))))
            rec = np.stack([group_sums(gidx, ((y == c) & corr).astype(float)) for c in cls], 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                r_c = (W @ rec.T) / den
            bal = np.nanmean(r_c, 1)
            cell[(lam, seed)] = (acc, bal, gate)
        for subset in ("all", "gate_only"):
            def mean_over(lam, seeds_ok=None):
                ks = [k for k in cell if k[0] == lam and (seeds_ok is None or k[1] in seeds_ok)
                      and (subset == "all" or cell[k][2])]
                if not ks:
                    return None, None, 0
                return (np.mean([cell[k][0] for k in ks], 0), np.mean([cell[k][1] for k in ks], 0), len(ks))
            for lam in (0, 2):
                a, b, n = mean_over(lam)
                rows.append(dict(config=key[0], checkpoint=key[1], lam=float(lam), subset=subset, n=n,
                                 pad6_acc_boot_lo=np.quantile(a, .025) if n else np.nan,
                                 pad6_acc_boot_hi=np.quantile(a, .975) if n else np.nan,
                                 pad6_bal_acc_boot_lo=np.quantile(b, .025) if n else np.nan,
                                 pad6_bal_acc_boot_hi=np.quantile(b, .975) if n else np.nan))
            seeds_ok = [s for s in SEEDS if (0, s) in cell and (2, s) in cell
                        and (subset == "all" or (cell[(0, s)][2] and cell[(2, s)][2]))]
            a2, b2, n2 = mean_over(2, seeds_ok)
            a0, b0, n0 = mean_over(0, seeds_ok)
            if n2:
                da, db = a2 - a0, b2 - b0
                rows.append(dict(config=key[0], checkpoint=key[1], lam="delta_2-0", subset=subset, n=n2,
                                 pad6_acc_boot_lo=np.quantile(da, .025), pad6_acc_boot_hi=np.quantile(da, .975),
                                 pad6_bal_acc_boot_lo=np.quantile(db, .025), pad6_bal_acc_boot_hi=np.quantile(db, .975)))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    runs = list_runs()
    rows, preds = [], {}
    y_ref, g_ref = None, None
    for r in runs:
        pack = load_pack(r["pack"])
        m, wrong, pred = per_run_metrics(r, pack)
        rows.append(m)
        y = pack["pad_heldout__label_isic"]
        if y_ref is None:
            y_ref, g_ref = y, pack["pad_heldout__group"]
        assert (y == y_ref).all() and (pack["pad_heldout__group"] == g_ref).all()
        preds.setdefault((r["config"], r["checkpoint"]), {})[(r["lam"], r["seed"])] = (pred, r["gate_meets"])
    df = pd.DataFrame(rows)
    write_csv(df, "B_all_configs_per_run_metrics.csv")

    # ---- Step-0-style cross checks (printed)
    sl = df[(df.config == "single_head") & (df.checkpoint == "last")]
    for lam in (0.0, 2.0):
        print("check single last ood_ece_pad lam", lam, sl[sl.lam == lam].ood_ece_pad.mean(), "(saved 0.212/0.556)")
    fl = df[(df.config == "five_head") & (df.checkpoint == "last")]
    for lam in (0.0, 2.0):
        print("check five last id_ece lam", lam, fl[fl.lam == lam].id_ece_isic_test.mean(), "(saved 0.185/0.186)")
    for _, r in df.iterrows():
        s = [x for x in runs if x["tag"] == r.tag and x["checkpoint"] == r.checkpoint and x["config"] == r.config][0]["summary"]
        if s is not None and abs(s["id_ece"] - r.id_ece_isic_test) > 1e-3:
            print("WARN id_ece mismatch", r.config, r.checkpoint, r.tag, s["id_ece"], r.id_ece_isic_test)

    # ---- B1 epoch 29 per run
    e29 = df[df.checkpoint == "epoch29"].copy()
    write_csv(e29.drop(columns=["tag"]).assign(tag=e29.tag), "B_single_epoch29_per_run.csv")

    # ---- B1 by model (epoch29 next to single last and five-head)
    summ = summarize_lam(df, METRICS)
    src = {("five_head", "last"): "wo17 features -> wo42 scores (recomputed)",
           ("five_head", "bestval"): "wo40 bestval features -> wo42 scores (recomputed)",
           ("single_head", "last"): "wo41 last features -> wo42 scores (recomputed)",
           ("single_head", "epoch29"): "wo41 epoch_29 features -> wo44 scores_epoch29"}
    summ["source"] = [src[(a, b)] for a, b in zip(summ.config, summ.checkpoint)]
    order = {("single_head", "epoch29"): 0, ("single_head", "last"): 1, ("five_head", "last"): 2, ("five_head", "bestval"): 3}
    summ["_o"] = [order[(a, b)] for a, b in zip(summ.config, summ.checkpoint)]
    summ = summ.sort_values(["_o", "subset"], kind="stable").drop(columns="_o")
    write_csv(summ, "B_single_epoch29_by_model.csv")

    # ---- B2 pad6 acc all configs
    cols = ["config", "checkpoint", "lam", "seed", "id_bal", "gate_meets", "pad6_acc", "pad6_bal_acc"]
    write_csv(df[cols], "B_pad6_acc_all_configs.csv")
    s6 = summarize_lam(df, ["pad6_acc", "pad6_bal_acc"])
    bt = boot_pad6(preds, y_ref, g_ref)
    s6["_lam"] = s6.lam.astype(str)
    bt["_lam"] = bt.lam.astype(str)
    s6 = s6.merge(bt.drop(columns=["lam", "n"]), on=["config", "checkpoint", "subset", "_lam"], how="left").drop(columns="_lam")
    s6["boot_unit"] = "patient (pad_heldout, n_patients=%d), %d draws, rng %d" % (len(set(g_ref.astype(str))), N_BOOT, RNG)
    s6["_o"] = [order[(a, b)] for a, b in zip(s6.config, s6.checkpoint)]
    s6 = s6.sort_values(["_o", "subset"], kind="stable").drop(columns="_o")
    write_csv(s6, "B_pad6_acc_summary.csv")
    print(f"B done {(time.time()-t0)/60:.1f} min", flush=True)
    append_status(f"Mục B done (CPU, 0 GPU-h): epoch29 packs built (10) ~/midl_rev/wo44/scores_epoch29/; "
                  f"B_*.csv in work_orders/midl_rev/wo44/ | code/run_B.py")


if __name__ == "__main__":
    main()
