#!/usr/bin/env python3
"""WO-44 Mục C: mechanism on stored z (CPU): spectra, mean Mahalanobis, histograms, accept by predicted class."""
from __future__ import annotations
import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from wo44_common import *  # noqa

NB_LOG, NB_RANK = 40, 20


def spectrum_rows(z, y):
    z = np.asarray(z, np.float64)
    y = np.asarray(y, int)
    n = len(z)
    out = {}
    # (i) total covariance
    out["total"] = np.cov(z, rowvar=False, ddof=1)
    # (ii) pooled within-class covariance, denominator N-K (as ood_metrics; reg_eps 1e-3 NOT added here)
    mu = np.stack([z[y == c].mean(0) for c in range(8)])
    cen = z - mu[y]
    out["within"] = (cen.T @ cen) / max(n - 8, 1)
    res = {}
    for k, cov in out.items():
        ev = np.sort(np.linalg.eigvalsh((cov + cov.T) / 2))[::-1]
        evc = np.clip(ev, 0, None)
        p = evc / evc.sum()
        pp = p[p > 0]
        res[k] = dict(eig=ev, eff_rank=float(np.exp(-(pp * np.log(pp)).sum())),
                      part_ratio=float(evc.sum() ** 2 / (evc ** 2).sum()),
                      var_top1=float(p[:1].sum()), var_top3=float(p[:3].sum()), var_top5=float(p[:5].sum()),
                      cond=float(ev[0] / ev[-1]) if ev[-1] > 0 else float("inf"))
    return res


def main():
    t0 = time.time()
    runs = list_runs()
    spec_rows, mm_rows, hl_rows, hr_rows, ac_rows = [], [], [], [], []
    a_used = set()
    for r in runs:
        base = dict(config=r["config"], checkpoint=r["checkpoint"], lam=float(r["lam"]), seed=r["seed"],
                    gate_meets=r["gate_meets"])
        pack = load_pack(r["pack"])
        # ---- spectrum
        tr = np.load(r["feat_dir"] / "isic_train.npz")
        for cov_type, d in spectrum_rows(tr["z"], tr["labels"]).items():
            row = dict(base, cov_type=cov_type)
            for i in range(16):
                row[f"eig_{i+1:02d}"] = float(d["eig"][i])
            row.update({k: d[k] for k in ("eff_rank", "part_ratio", "var_top1", "var_top3", "var_top5", "cond")})
            spec_rows.append(row)
        # ---- sets (wo42 sets + optional mục-A sets)
        sets = {s: pack[f"{s}__maha"] for s in SETS}
        logits = {s: pack[f"{s}__logits"] for s in SETS}
        pk_a = maybe_A_sets(r)
        if pk_a is not None:
            for key in pk_a:
                if key.endswith("__maha"):
                    s = key[:-6]
                    if s not in sets:
                        sets[s] = pk_a[key]
                        logits[s] = pk_a[f"{s}__logits"]
                        a_used.add(s)
        tau_v, tau_t = float(pack["tau_isic_val95"][0]), float(pack["tau_isic_test95"][0])
        val = np.sort(sets["isic_val"])
        med_val = float(np.median(val))
        # ---- mean maha
        for s, m in sets.items():
            mm_rows.append(dict(base, set=s, n=len(m), mean_maha=float(m.mean()), median_maha=float(np.median(m)),
                                median_isic_val=med_val, mean_maha_norm=float(m.mean() / med_val),
                                median_maha_norm=float(np.median(m) / med_val)))
        # ---- histograms
        allm = np.concatenate([np.log(np.maximum(m, 1e-12)) for m in sets.values()])
        edges = np.linspace(allm.min(), allm.max(), NB_LOG + 1)
        redges = np.linspace(0, 1, NB_RANK + 1)
        for s, m in sets.items():
            c, _ = np.histogram(np.log(np.maximum(m, 1e-12)), bins=edges)
            for b in range(NB_LOG):
                hl_rows.append(dict(base, set=s, bin=b, lo=edges[b], hi=edges[b + 1], count=int(c[b]),
                                    frac=c[b] / len(m)))
            rk = np.searchsorted(val, m, side="right") / len(val)   # percentile rank vs ISIC val
            c, _ = np.histogram(np.clip(rk, 0, 1), bins=redges)
            for b in range(NB_RANK):
                hr_rows.append(dict(base, set=s, bin=b, lo=redges[b], hi=redges[b + 1], count=int(c[b]),
                                    frac=c[b] / len(m)))
        # ---- accept by predicted class
        for s, m in sets.items():
            if s == "isic_val":
                continue
            pred = logits[s].argmax(1)
            for c in range(8):
                k = pred == c
                n = int(k.sum())
                ac_v = int((m[k] <= tau_v).sum())
                ac_t = int((m[k] <= tau_t).sum())
                ac_rows.append(dict(base, set=s, pred_class=LABELS[c], n=n, n_accepted=ac_v,
                                    accept_rate=(ac_v / n if n else float("nan")),
                                    n_accepted_testthr=ac_t, accept_rate_testthr=(ac_t / n if n else float("nan")),
                                    share_of_set=n / len(m), tau_isic_val95=tau_v, tau_isic_test95=tau_t))
        print("done", r["config"], r["checkpoint"], r["lam"], r["seed"], flush=True)

    spec = pd.DataFrame(spec_rows)
    write_csv(spec, "C_spectrum_per_run.csv", "%.8g")
    mets = ["eff_rank", "part_ratio", "var_top1", "var_top3", "var_top5", "cond"] + [f"eig_{i+1:02d}" for i in range(16)]
    ss = summarize_lam(spec, mets, keys=("config", "checkpoint"), extra_groups=("cov_type",))
    write_csv(ss, "C_spectrum_summary.csv", "%.8g")

    mm = pd.DataFrame(mm_rows)
    write_csv(mm, "C_mean_maha_per_run.csv", "%.8g")
    ms = summarize_lam(mm, ["mean_maha", "median_maha", "mean_maha_norm", "median_maha_norm"],
                       keys=("config", "checkpoint"), extra_groups=("set",))
    write_csv(ms, "C_mean_maha_summary.csv", "%.8g")

    hl = pd.DataFrame(hl_rows)
    write_csv(hl, "C_hist_log_per_run.csv", "%.8g")
    hr = pd.DataFrame(hr_rows)
    write_csv(hr, "C_hist_rank_per_run.csv", "%.8g")
    # mean over seeds of rank hist (all runs and gate-only)
    rows = []
    for subset in ("all", "gate_only"):
        d = hr if subset == "all" else hr[hr.gate_meets.astype(bool)]
        n_runs = d.groupby(["config", "checkpoint", "lam", "set"]).seed.nunique().rename("n_runs").reset_index()
        g = d.groupby(["config", "checkpoint", "lam", "set", "bin", "lo", "hi"], sort=False)[["count", "frac"]].mean().reset_index()
        g = g.merge(n_runs, on=["config", "checkpoint", "lam", "set"])
        g.insert(4, "subset", subset)
        g = g.rename(columns={"count": "count_mean", "frac": "frac_mean"})
        rows.append(g)
    write_csv(pd.concat(rows), "C_hist_rank_mean5.csv", "%.8g")

    ac = pd.DataFrame(ac_rows)
    write_csv(ac, "C_accept_by_predclass.csv", "%.8g")
    # extra: mean over seeds of accept-by-class
    rows = []
    for subset in ("all", "gate_only"):
        d = ac if subset == "all" else ac[ac.gate_meets.astype(bool)]
        g = d.groupby(["config", "checkpoint", "lam", "set", "pred_class"], sort=False).agg(
            n_runs=("seed", "nunique"), n_mean=("n", "mean"), n_accepted_mean=("n_accepted", "mean"),
            accept_rate_mean=("accept_rate", "mean")).reset_index()
        g.insert(5, "subset", subset)
        rows.append(g)
    write_csv(pd.concat(rows), "C_accept_by_predclass_summary.csv", "%.8g")

    note = ("C notes: spectra from isic_train z (16-d). 'total' = covariance of all z (N-1); 'within' = pooled within-class "
            "covariance (N-8; without the +1e-3*I ridge that the Mahalanobis detector adds). Mahalanobis = min over classes "
            "of squared distance (class-conditional, shared precision, reg 1e-3), from wo42 packs / wo44 scores_epoch29. "
            "log-hist: 40 bins, edges shared across all sets of a run, log(max(maha,1e-12)). rank-hist: 20 bins of the "
            "fraction of ISIC-val maha <= x. accept: maha <= tau_isic_val95 (and tau_isic_test95 as _testthr). "
            "Mục-A sets included: %s" % (sorted(a_used) if a_used else "NONE (no scores_A packs / manifests present at run time; "
                                         "re-run run_C.py after mục A scoring to add them)"))
    (OUT / "C_notes.txt").write_text(note + "\n")
    (REPO_OUT / "C_notes.txt").write_text(note + "\n")
    print(note)
    print(f"C done {(time.time()-t0)/60:.1f} min", flush=True)
    append_status("Mục C done (CPU, 0 GPU-h): C_spectrum/mean_maha/hist/accept_by_predclass CSVs in work_orders/midl_rev/wo44/; "
                  "mục-A sets in C: " + ("included " + ",".join(sorted(a_used)) if a_used else "not yet (re-run when scores_A exist)")
                  + " | code/run_C.py")


if __name__ == "__main__":
    main()
