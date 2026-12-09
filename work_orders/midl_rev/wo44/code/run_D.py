#!/usr/bin/env python3
"""WO-44 Mục D: melanoma clinical numbers (CPU)."""
from __future__ import annotations
import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from wo44_common import *  # noqa

DATASETS = ["fitzpatrick17k", "sd198", "mednode"]


def mel_masks(pack):
    names = [str(x).strip().lower() for x in pack["fitzpatrick17k__label_name"]]
    fitz = np.array([x == "melanoma" for x in names])
    sd = (pd.read_csv(SD_CSV, keep_default_na=False).mapped.astype(str) == "MEL").to_numpy()
    mn = (pd.read_csv(MEDNODE_CSV, keep_default_na=False).mapped.astype(str) == "MEL").to_numpy()
    assert len(sd) == len(pack["sd198__maha"]) and len(mn) == len(pack["mednode__maha"])
    return {"fitzpatrick17k": fitz, "sd198": sd, "mednode": mn}


def main():
    t0 = time.time()
    runs = list_runs()
    rows, iacc, ece_rows = [], [], []
    store = {}  # (config,ckpt,ds) -> {(lam,seed): dict(nv09, acc, conf_err_acc, gate)} + groups
    for r in runs:
        pack = load_pack(r["pack"])
        base = dict(config=r["config"], checkpoint=r["checkpoint"], ckpt_epoch=r["ckpt_epoch"], lam=float(r["lam"]),
                    seed=r["seed"], gate_meets=r["gate_meets"], id_bal=r["id_bal"])
        tau_v = float(pack["tau_isic_val95"][0])
        masks = mel_masks(pack)
        for ds in DATASETS:
            mk = masks[ds]
            sm = pack[f"{ds}__softmax"][mk]
            pred = pack[f"{ds}__logits"][mk].argmax(1)
            mh = pack[f"{ds}__maha"][mk]
            nv09 = (pred == NV) & (sm[:, NV] > 0.9)
            acc = mh <= tau_v
            n, k = int(mk.sum()), int(nv09.sum())
            lo, hi = wilson(k, n)
            ce_acc = int((nv09 & acc).sum())
            rows.append(dict(base, dataset=ds, n_mel=n, n_nv09=k, nv09_rate=k / n, wilson_lo=lo, wilson_hi=hi,
                             n_accepted=int(acc.sum()), accept_rate=float(acc.mean()),
                             n_conf_err=k, conf_err_accepted=ce_acc,
                             conf_err_accepted_rate=(ce_acc / k if k > 0 else float("nan")),
                             tau_isic_val95=tau_v, median_maha_mel=float(np.median(mh))))
            store.setdefault((r["config"], r["checkpoint"], ds), {"groups": pack[f"{ds}__group"][mk], "runs": {}})
            store[(r["config"], r["checkpoint"], ds)]["runs"][(r["lam"], r["seed"])] = dict(
                nv09=nv09.astype(float), acc=acc.astype(float), ce=(nv09 & acc).astype(float), gate=r["gate_meets"])
            # groups must be identical across runs of the cell
            assert (store[(r["config"], r["checkpoint"], ds)]["groups"] == pack[f"{ds}__group"][mk]).all()
        # ISIC melanoma accept + median maha
        d = dict(base, tau_isic_val95=tau_v)
        for sp in ("isic_val", "isic_test"):
            m = pack[f"{sp}__label_isic"] == MEL
            mh = pack[f"{sp}__maha"][m]
            d[f"n_mel_{sp}"] = int(m.sum())
            d[f"accept_mel_{sp}"] = float((mh <= tau_v).mean())
            d[f"median_maha_mel_{sp}"] = float(np.median(mh))
        for ds in DATASETS:
            mh = pack[f"{ds}__maha"][masks[ds]]
            d[f"median_maha_mel_{ds}"] = float(np.median(mh))
            d[f"ratio_median_{ds}_over_isic_test_mel"] = d[f"median_maha_mel_{ds}"] / d["median_maha_mel_isic_test"]
            d[f"accept_mel_{ds}"] = float((mh <= tau_v).mean())
        # all-class accept for context
        d["accept_all_isic_val"] = float((pack["isic_val__maha"] <= tau_v).mean())
        d["accept_all_isic_test"] = float((pack["isic_test__maha"] <= tau_v).mean())
        iacc.append(d)
        # ECE
        s = r["summary"]
        e = ece_from_logits(pack["isic_test__logits"], pack["isic_test__label_isic"])
        ece_rows.append(dict(base, id_ece_isic_test=e,
                             id_ece_summary_json=(float(s["id_ece"]) if s is not None else float("nan")),
                             abs_diff=(abs(e - float(s["id_ece"])) if s is not None else float("nan")),
                             id_mean_confidence=float(softmax(pack["isic_test__logits"]).max(1).mean()),
                             id_acc=float((pack["isic_test__logits"].argmax(1) == pack["isic_test__label_isic"]).mean())))
    per = pd.DataFrame(rows)
    write_csv(per, "D_melanoma_per_run.csv")

    # ---- summary (t over seeds) + image-level bootstrap
    METR = ["nv09_rate", "accept_rate", "conf_err_accepted_rate"]
    ssum = summarize_lam(per, METR, keys=("config", "checkpoint"), extra_groups=("dataset",))
    # extra: pooled counts for conf_err_accepted
    pooled = {}
    for (c, k, ds, lam, subset), g in (
            [((c, k, ds, lam, "all"), g) for (c, k, ds, lam), g in per.groupby(["config", "checkpoint", "dataset", "lam"])] +
            [((c, k, ds, lam, "gate_only"), g[g.gate_meets.astype(bool)])
             for (c, k, ds, lam), g in per.groupby(["config", "checkpoint", "dataset", "lam"])]):
        pooled[(c, k, ds, float(lam), subset)] = (int(g.n_conf_err.sum()), int(g.conf_err_accepted.sum()))
    ssum["n_mel"] = [int(per[(per.dataset == d)].n_mel.iloc[0]) for d in ssum.dataset]
    ssum["pooled_n_conf_err"] = [pooled.get((c, k, d, l, s), (np.nan, np.nan))[0] if l != "delta_2-0" else np.nan
                                 for c, k, d, l, s in zip(ssum.config, ssum.checkpoint, ssum.dataset, ssum.lam, ssum.subset)]
    ssum["pooled_conf_err_accepted"] = [pooled.get((c, k, d, l, s), (np.nan, np.nan))[1] if l != "delta_2-0" else np.nan
                                        for c, k, d, l, s in zip(ssum.config, ssum.checkpoint, ssum.dataset, ssum.lam, ssum.subset)]
    ssum["pooled_conf_err_accepted_rate"] = ssum.pooled_conf_err_accepted / ssum.pooled_n_conf_err.replace(0, np.nan)

    boot_rows = []
    for (cfg, ck, ds), st in store.items():
        gidx = group_index(st["groups"])
        rng = np.random.default_rng(RNG)
        W = boot_weights(len(gidx), rng)
        size = np.array([len(g) for g in gidx], float)
        den = W @ size
        mats = {}
        for key, v in st["runs"].items():
            mats[key] = {m: (W @ group_sums(gidx, v[m])) / den for m in ("nv09", "acc")}
        for subset in ("all", "gate_only"):
            def mean_draw(lam, seeds, metric):
                ks = [(lam, s) for s in seeds if (lam, s) in mats]
                return np.mean([mats[k][metric] for k in ks], 0) if ks else None
            for lam in (0, 2):
                seeds = [s for s in SEEDS if (lam, s) in st["runs"] and (subset == "all" or st["runs"][(lam, s)]["gate"])]
                row = dict(config=cfg, checkpoint=ck, dataset=ds, lam=float(lam), subset=subset, n=len(seeds))
                for m, name in (("nv09", "nv09_rate"), ("acc", "accept_rate")):
                    if seeds:
                        dd = mean_draw(lam, seeds, m)
                        pt = np.mean([st["runs"][(lam, s)][m].mean() for s in seeds])
                        row.update({f"{name}_img_mean5": pt, f"{name}_boot_lo": np.quantile(dd, .025),
                                    f"{name}_boot_hi": np.quantile(dd, .975)})
                boot_rows.append(row)
            seeds = [s for s in SEEDS if (0, s) in st["runs"] and (2, s) in st["runs"]
                     and (subset == "all" or (st["runs"][(0, s)]["gate"] and st["runs"][(2, s)]["gate"]))]
            row = dict(config=cfg, checkpoint=ck, dataset=ds, lam="delta_2-0", subset=subset, n=len(seeds))
            if seeds:
                for m, name in (("nv09", "nv09_rate"), ("acc", "accept_rate")):
                    dd = mean_draw(2, seeds, m) - mean_draw(0, seeds, m)
                    pt = np.mean([st["runs"][(2, s)][m].mean() - st["runs"][(0, s)][m].mean() for s in seeds])
                    row.update({f"{name}_img_mean5": pt, f"{name}_boot_lo": np.quantile(dd, .025),
                                f"{name}_boot_hi": np.quantile(dd, .975)})
            boot_rows.append(row)
    bt = pd.DataFrame(boot_rows)
    ssum["_lam"] = ssum.lam.astype(str)
    bt["_lam"] = bt.lam.astype(str)
    ssum = ssum.merge(bt.drop(columns=["lam", "n"]), on=["config", "checkpoint", "dataset", "subset", "_lam"],
                      how="left").drop(columns="_lam")
    ssum["boot_unit"] = ssum.dataset.map({"fitzpatrick17k": "near-duplicate cluster", "sd198": "image", "mednode": "image"}) \
        + f", {N_BOOT} draws, rng {RNG}, mean over seeds (draws shared across seeds and lambda)"
    write_csv(ssum, "D_melanoma_summary.csv")

    ia = pd.DataFrame(iacc)
    write_csv(ia, "D_isic_mel_accept.csv")
    cols = [c for c in ia.columns if c.startswith(("accept_", "median_maha", "ratio_", "n_mel"))]
    isum = summarize_lam(ia, cols, keys=("config", "checkpoint"))
    write_csv(isum, "D_isic_mel_accept_summary.csv")

    ec = pd.DataFrame(ece_rows)
    write_csv(ec, "D_ece_isic_test.csv")
    esum = summarize_lam(ec, ["id_ece_isic_test", "id_mean_confidence", "id_acc"], keys=("config", "checkpoint"))
    write_csv(esum, "D_ece_isic_test_summary.csv")
    bad = ec[ec.abs_diff > 1e-3]
    print("ECE rows differing from summary.json >1e-3:", len(bad))
    print(f"D done {(time.time()-t0)/60:.1f} min", flush=True)
    append_status("Mục D done (CPU, 0 GPU-h): D_melanoma_per_run/summary, D_isic_mel_accept, D_ece_isic_test in work_orders/midl_rev/wo44/ "
                  "(MED-NODE 70 MEL, Wilson + image bootstrap) | code/run_D.py")


if __name__ == "__main__":
    main()
