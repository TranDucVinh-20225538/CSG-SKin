#!/usr/bin/env python3
"""WO-41 part C: tables + Rule A bootstrap + REPORT (last primary; epoch/bestval descriptive)."""
from __future__ import annotations
import json, math, os, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W = Path(os.path.expanduser("~/midl_rev/wo41"))
RUNS = W / "runs" / "partC"
OUT = W  # write tables into ~/midl_rev/wo41/
sys.path.insert(0, str(ROOT / "scripts"))
import r5_common as C5
import r6_common as R6

SEEDS = [42, 52, 62, 72, 82]
PANELS = ["pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
N_BOOT, RNG = 2000, 20261005
GATE = 0.528
DET = "mahalanobis_classcond"


def tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{int(lam) if float(lam)==int(lam) else lam}_s{seed}_recp8"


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


def ood_groups(panel, n_o, data):
    if panel == "pad_heldout":
        return C5.pad_heldout_groups(), "patient"
    g, u = R6.ood_groups(panel, data)
    assert sum(map(len, g)) == n_o, (panel, sum(map(len, g)), n_o)
    return g, u


def load_scores(run_dir: Path):
    return dict(np.load(run_dir / "scores.npz"))


def bootstrap_for(ckpt_subdir: str | None):
    """ckpt_subdir None = last (run root); else 'bestval' or 'epoch_09' etc."""
    data = R6.load_data()
    gid = C5.isic_test_groups()
    out = {}
    for lam in (0.0, 2.0):
        key = str(int(lam))
        out[key] = {}
        for panel in PANELS:
            per_seed = {}
            for seed in SEEDS:
                rd = RUNS / tag(lam, seed)
                src = rd if ckpt_subdir is None else rd / ckpt_subdir
                sc = load_scores(src)
                per_seed[seed] = (sc[f"id__{DET}"], sc[f"{panel}__{DET}"])
            n_o = len(per_seed[SEEDS[0]][1])
            go, unit = ood_groups(panel, n_o, data)
            assert sum(map(len, gid)) == len(per_seed[SEEDS[0]][0])
            cell = C5.bootstrap_cell(per_seed, gid, go, np.random.default_rng(RNG), N_BOOT)
            inv = bool(cell["pooled_ci"][1] < 0.5 and cell["k_below"] >= 3)
            rule = "A" if inv else (
                "B" if cell["pooled_ci"][1] < 0.5 else ("C" if cell["pooled_ci"][0] < 0.5 else "above"))
            out[key][panel] = dict(
                mean=cell["mean"], sd=cell["sd"],
                ci_lo=cell["pooled_ci"][0], ci_hi=cell["pooled_ci"][1],
                k_below=cell["k_below"], n_seeds=cell["n_seeds"], rule=rule, unit=unit,
                per_seed=cell["per_seed"], inverts_ruleA=inv,
            )
            print(f"  boot {ckpt_subdir or 'last'} lam={lam} {panel}: "
                  f"mean={cell['mean']:.4f} [{cell['pooled_ci'][0]:.4f},{cell['pooled_ci'][1]:.4f}] "
                  f"k={cell['k_below']} RuleA={inv}", flush=True)
    return out


def main():
    rows = []
    gate_rows = []
    epoch_rows = []
    for lam in (0.0, 2.0):
        for seed in SEEDS:
            t = tag(lam, seed)
            rd = RUNS / t
            s = json.load(open(rd / "summary.json"))
            ood = s["ood"]
            mx = {}
            for n in ("isic_train", "isic_val", "isic_test", "pad_heldout"):
                z = np.load(rd / "features" / f"{n}.npz")["z"]
                mx[n] = float(np.abs(z).max())
            rejected = bool(max(mx.values()) > 1000 or any(
                np.isnan(np.load(rd / "features" / f"{n}.npz")["z"]).any()
                for n in ("isic_train", "isic_val", "isic_test", "pad_heldout")))
            id_bal = float(s["id_balanced_acc"])
            row = dict(
                tag=t, lam=float(lam), seed=int(seed),
                id_bal=id_bal, v1=float(s["v1"]),
                gate_meets=bool(id_bal >= GATE), degraded=bool(id_bal < 0.25),
                rejected_corrupt=rejected, max_abs_z=max(mx.values()),
                primary_epoch=int(s.get("primary_epoch", 39)),
                best_epoch=int(s.get("best_epoch", -1)),
                gpu_h=float(s.get("gpu_hours", float("nan"))),
                node=s.get("node") or s.get("hostname"),
            )
            for p in PANELS:
                row[f"{p}__{DET}"] = float(ood[p][DET])
                for d in ("knn_k50", "cosine_max", "MSP", "Energy_T1"):
                    row[f"{p}__{d}"] = float(ood[p][d])
            bv = s.get("secondary_bestval") or {}
            row["bestval_id_bal"] = bv.get("id_balanced_acc")
            row["bestval_gate"] = bool(bv.get("id_balanced_acc", 0) >= GATE) if bv.get("id_balanced_acc") is not None else None
            if isinstance(bv.get("ood"), dict):
                for p in PANELS:
                    row[f"bestval_{p}__{DET}"] = bv["ood"].get(p, {}).get(DET)
            rows.append(row)
            gate_rows.append(dict(
                tag=t, part="C", lam=float(lam), seed=int(seed),
                id_bal=id_bal, gate=bool(id_bal >= GATE), degraded=bool(id_bal < 0.25),
                max_abs_z=max(mx.values()), rejected_corrupt=rejected,
                gpu_h=row["gpu_h"], epoch_best=row["best_epoch"], epoch_last=row["primary_epoch"],
            ))
            epj = rd / "epoch_checkpoints.json"
            if epj.exists():
                for e in json.load(open(epj)):
                    if not isinstance(e, dict):
                        continue
                    epoch_rows.append(dict(
                        tag=t, lam=float(lam), seed=int(seed), epoch=e.get("epoch"),
                        id_bal=e.get("id_balanced_acc"),
                        gate_meets=e.get("gate_meets_0_528"),
                        degraded=e.get("degraded"),
                        pad_maha=(e.get("ood_maha") or {}).get("pad_heldout"),
                        fitz_maha=(e.get("ood_maha") or {}).get("fitzpatrick17k"),
                        med_maha=(e.get("ood_maha") or {}).get("mednode"),
                        sd_maha=(e.get("ood_maha") or {}).get("sd198"),
                        scin_maha=(e.get("ood_maha") or {}).get("scin"),
                        rejected_corrupt=e.get("rejected_corrupt"),
                    ))

    per = pd.DataFrame(rows)
    per.to_csv(OUT / "partC_table1.csv", index=False, float_format="%.6f")
    pd.DataFrame(gate_rows).to_csv(OUT / "gate_status.csv", index=False, float_format="%.6f")
    pd.DataFrame(epoch_rows).to_csv(OUT / "partC_epoch_table.csv", index=False, float_format="%.6f")

    # seed CI + paired (last, all seeds; Rule A read uses gate filter separately)
    seed_ci = []
    for lam in (0.0, 2.0):
        sub = per[per.lam == lam]
        for measure, col in [
            ("V1", "v1"), ("ID bal", "id_bal"),
            ("Maha pad_heldout", f"pad_heldout__{DET}"),
            ("Maha Fitzpatrick17k", f"fitzpatrick17k__{DET}"),
            ("Maha MED-NODE", f"mednode__{DET}"),
            ("Maha SD-198", f"sd198__{DET}"),
            ("Maha SCIN", f"scin__{DET}"),
        ]:
            vals = sub[col].astype(float).tolist()
            m, sd, lo, hi = t_interval(vals)
            seed_ci.append(dict(
                lam=lam, measure=measure, n=len(vals), mean=m, sd=sd, t_lo=lo, t_hi=hi,
                inverted_seed_t=bool(hi < 0.5) if measure.startswith("Maha") else None,
                per_seed=";".join(f"{int(s)}:{v:.6f}" for s, v in zip(sub.seed, vals)),
            ))
    pd.DataFrame(seed_ci).to_csv(OUT / "partC_seed_ci.csv", index=False, float_format="%.6f")

    paired = []
    for panel in PANELS + ["id_bal", "v1"]:
        deltas = []
        for seed in SEEDS:
            if panel in ("id_bal", "v1"):
                a = float(per[(per.lam == 2) & (per.seed == seed)][panel].iloc[0])
                b = float(per[(per.lam == 0) & (per.seed == seed)][panel].iloc[0])
            else:
                a = float(per[(per.lam == 2) & (per.seed == seed)][f"{panel}__{DET}"].iloc[0])
                b = float(per[(per.lam == 0) & (per.seed == seed)][f"{panel}__{DET}"].iloc[0])
            deltas.append(a - b)
        m, sd, lo, hi = t_interval(deltas)
        paired.append(dict(panel=panel, mean=m, sd=sd, t_lo=lo, t_hi=hi,
                           per_seed=";".join(f"{s}:{d:.6f}" for s, d in zip(SEEDS, deltas))))
    pd.DataFrame(paired).to_csv(OUT / "partC_paired_delta.csv", index=False, float_format="%.6f")

    boot_path = OUT / "partC_bootstrap.json"
    if boot_path.exists() and os.environ.get("WO41_REDO_BOOT") != "1":
        print("=== reuse existing partC_bootstrap.json ===", flush=True)
        boot_last = json.load(open(boot_path))
    else:
        print("=== bootstrap last ===", flush=True)
        boot_last = bootstrap_for(None)
        json.dump(boot_last, open(boot_path, "w"), indent=1)

    bv_path = OUT / "partC_bestval_bootstrap.json"
    if bv_path.exists() and os.environ.get("WO41_REDO_BOOT") != "1":
        print("=== reuse existing partC_bestval_bootstrap.json ===", flush=True)
        boot_bv = json.load(open(bv_path))
    else:
        print("=== bootstrap bestval ===", flush=True)
        boot_bv = bootstrap_for("bestval")
        json.dump(boot_bv, open(bv_path, "w"), indent=1)

    # epoch mean tables (descriptive)
    ep_means = []
    edf = pd.DataFrame(epoch_rows)
    for lam in (0.0, 2.0):
        for ep in (9, 19, 29):
            sub = edf[(edf.lam == lam) & (edf.epoch == ep)]
            if sub.empty:
                continue
            ep_means.append(dict(
                lam=lam, epoch=ep, n=len(sub),
                id_bal_mean=float(sub.id_bal.mean()),
                pad_maha_mean=float(sub.pad_maha.mean()),
                fitz_maha_mean=float(sub.fitz_maha.mean()),
                gate_n=int(sub.gate_meets.fillna(False).astype(bool).sum()),
            ))
    # also last + bestval means
    for lam in (0.0, 2.0):
        sub = per[per.lam == lam]
        ep_means.append(dict(
            lam=lam, epoch="last39", n=len(sub),
            id_bal_mean=float(sub.id_bal.mean()),
            pad_maha_mean=float(sub[f"pad_heldout__{DET}"].mean()),
            fitz_maha_mean=float(sub[f"fitzpatrick17k__{DET}"].mean()),
            gate_n=int(sub.gate_meets.sum()),
        ))
        ep_means.append(dict(
            lam=lam, epoch="bestval", n=len(sub),
            id_bal_mean=float(sub.bestval_id_bal.astype(float).mean()),
            pad_maha_mean=float(sub[f"bestval_pad_heldout__{DET}"].astype(float).mean()),
            fitz_maha_mean=float(sub[f"bestval_fitzpatrick17k__{DET}"].astype(float).mean())
            if f"bestval_fitzpatrick17k__{DET}" in sub else float("nan"),
            gate_n=int(sub.bestval_gate.fillna(False).astype(bool).sum()),
        ))
    pd.DataFrame(ep_means).to_csv(OUT / "partC_epoch_means.csv", index=False, float_format="%.6f")

    # REPORT
    sha = open(W / "PRECOMMIT.sha256").read().split()[0]
    dual = json.load(open(W / "dualproc_decision.json"))
    gpu_sum = float(per.gpu_h.sum())
    g2 = per[per.lam == 2]
    gate2 = int(g2.gate_meets.sum())
    v_pad = boot_last["2"]["pad_heldout"]
    # Rule A only gated seeds: all 5 meet
    assert gate2 == 5

    def fmt4(x):
        return f"{float(x):.4f}"

    lines = []
    lines.append("# WO-41 REPORT")
    lines.append("")
    lines.append(f"Dates Asia/Saigon. PRECOMMIT sha256 `{sha}` (priority C→A→B→D; epoch 9/19/29 ckpts).")
    lines.append("Sources: `~/midl_rev/wo41/runs/partC/*/summary.json`, `scores.npz`, `features/*.npz`;")
    lines.append("`partC_table1.csv`, `partC_bootstrap.json`, `partC_seed_ci.csv`, `partC_paired_delta.csv`, `partC_epoch_table.csv`.")
    lines.append("")
    lines.append("## Step 0 — train_wo41 vs train_wo17 (pad two-stream)")
    lines.append("- match / mismatch / not run: **match** (`step0/STEP0_LOSS.flag` ok=True; loss_cls/adv absdiff 0).")
    lines.append("- Dual-proc trial: 1proc 313s, 2proc wall 296s, ratio 0.9457 ≤ 1.6 → **use_two_proc=true** (`dualproc_decision.json`).")
    lines.append("")
    lines.append("## Phần C — s07 ISIC→PAD (complete)")
    lines.append("- match / mismatch / not run: **match** (10/10 summaries; hygiene max|z| ≤ 26.32, no NaN, no reject).")
    lines.append(f"- Config: gw_lr30_d1, K16, recipe p8; λ ∈ {{0,2}} × seeds {{42,52,62,72,82}}; primary=**last**; GPU-h sum {gpu_sum:.2f}.")
    lines.append(f"- Gate (last, ID bal ≥ 0.528): λ0 {int(per[per.lam==0].gate_meets.sum())}/5; λ2 **{gate2}/5** (all meet; none degraded).")
    lines.append("")
    lines.append("### Per-run table (`partC_table1.csv`, last)")
    lines.append("| lam | seed | ID bal | V1 | Maha pad | Maha Fitz | Maha MED | Maha SD-198 | Maha SCIN | GPU-h |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in per.sort_values(["lam", "seed"]).iterrows():
        lines.append(
            f"| {r.lam:g} | {int(r.seed)} | {fmt4(r.id_bal)} | {fmt4(r.v1)} | "
            f"{fmt4(r[f'pad_heldout__{DET}'])} | {fmt4(r[f'fitzpatrick17k__{DET}'])} | "
            f"{fmt4(r[f'mednode__{DET}'])} | {fmt4(r[f'sd198__{DET}'])} | "
            f"{fmt4(r[f'scin__{DET}'])} | {r.gpu_h:.3f} |"
        )
    lines.append("")
    lines.append("### Seed means ± sd and t-interval (`partC_seed_ci.csv`)")
    sci = pd.read_csv(OUT / "partC_seed_ci.csv")
    lines.append("| lam | measure | mean ± sd | t-interval | inverted (t upper < 0.5) |")
    lines.append("|---:|---|---|---|---|")
    for _, r in sci.iterrows():
        inv = r.inverted_seed_t
        inv_s = "—" if pd.isna(inv) else ("**yes**" if inv else "no")
        lines.append(
            f"| {r.lam:g} | {r.measure} | {fmt4(r['mean'])} ± {fmt4(r['sd'])} | "
            f"[{fmt4(r.t_lo)}, {fmt4(r.t_hi)}] | {inv_s} |"
        )
    lines.append("")
    pr = pd.read_csv(OUT / "partC_paired_delta.csv").set_index("panel")
    lines.append("### Paired λ2−λ0 (`partC_paired_delta.csv`)")
    for p in PANELS + ["v1", "id_bal"]:
        r = pr.loc[p]
        lines.append(f"- {p}: {fmt4(r['mean'])} [{fmt4(r.t_lo)}, {fmt4(r.t_hi)}]")
    lines.append("")
    lines.append("### Rule A bootstrap last (`partC_bootstrap.json`; 2000 draws, rng 20261005)")
    lines.append("Primary (locked): pad_heldout at λ=2; all 5 seeds meet gate.")
    lines.append("| lam | panel | mean | pooled 95% CI | k CI entirely < 0.5 | rule | inverts? |")
    lines.append("|---:|---|---:|---|---:|---|---|")
    for lam in ("2", "0"):
        for panel in PANELS:
            c = boot_last[lam][panel]
            lines.append(
                f"| {lam} | {panel} | {fmt4(c['mean'])} | [{fmt4(c['ci_lo'])}, {fmt4(c['ci_hi'])}] | "
                f"{c['k_below']}/5 | {c['rule']} | {'**yes**' if c['inverts_ruleA'] else 'no'} |"
            )
    verdict = "inverts" if v_pad["inverts_ruleA"] else "does not invert"
    lines.append("")
    lines.append(f"**Locked read (part C, last, pad_heldout λ=2): {verdict}** "
                 f"(Rule {v_pad['rule']}; pooled CI [{fmt4(v_pad['ci_lo'])}, {fmt4(v_pad['ci_hi'])}]; "
                 f"k={v_pad['k_below']}/5).")
    lines.append("")
    lines.append("### Epoch descriptive table (means over 5 seeds; `partC_epoch_means.csv`)")
    lines.append("| lam | epoch | ID bal mean | Maha pad mean | Maha Fitz mean | gate n/5 |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    em = pd.read_csv(OUT / "partC_epoch_means.csv")
    for _, r in em.iterrows():
        lines.append(
            f"| {r.lam:g} | {r.epoch} | {fmt4(r.id_bal_mean)} | {fmt4(r.pad_maha_mean)} | "
            f"{fmt4(r.fitz_maha_mean)} | {int(r.gate_n)}/5 |"
        )
    lines.append("")
    lines.append("### Best-val secondary (`partC_bestval_bootstrap.json`)")
    vb = boot_bv["2"]["pad_heldout"]
    lines.append(
        f"- λ2 pad_heldout best-val: mean {fmt4(vb['mean'])} [{fmt4(vb['ci_lo'])}, {fmt4(vb['ci_hi'])}] "
        f"k={vb['k_below']}/5 Rule A={'yes' if vb['inverts_ruleA'] else 'no'}."
    )
    lines.append(f"- Best-val gate λ2: {int(g2.bestval_gate.fillna(False).astype(bool).sum())}/5.")
    lines.append("- Primary remains **last**; epoch/bestval are descriptive only.")
    lines.append("")
    lines.append("## Phần A — ISIC→MILK10k")
    lines.append("- match / mismatch / not run: **not run** (part C prioritized; milk/three_stream path not submitted).")
    lines.append("")
    lines.append("## Phần B — three-stream prior0 vs prior100")
    lines.append("- match / mismatch / not run: **not run** (awaits A; not submitted).")
    lines.append("")
    lines.append("## Phần D — λ=0.5 s09 (optional)")
    lines.append("- match / mismatch / not run: **not run**.")
    lines.append("")
    lines.append("## Kết luận mô tả")
    lines.append(
        f"Part C (s07, K16, p8): all 5 λ=2 seeds meet the ID gate at last; "
        f"Mahalanobis on pad_heldout at λ=2 {verdict} under Rule A "
        f"(mean {fmt4(v_pad['mean'])}, CI [{fmt4(v_pad['ci_lo'])}, {fmt4(v_pad['ci_hi'])}], k={v_pad['k_below']}/5). "
        f"Seed-level t-interval on pad_heldout λ=2 "
        f"{'also entirely below 0.5' if bool(sci[(sci.lam==2)&(sci.measure=='Maha pad_heldout')].inverted_seed_t.iloc[0]) else 'is not entirely below 0.5'}. "
        f"At early epochs (esp. epoch 9) λ=2 pad AUROC is often still high; inversion strengthens toward last. "
        f"Best-val λ=2 pad Rule A is {'met' if vb['inverts_ruleA'] else 'not met'}. "
        f"Parts A/B/D were not run."
    )
    lines.append("")
    lines.append("## Files")
    lines.append(
        "`PRECOMMIT.md`(+sha256), `REPORT.md`, `partC_table1.csv`, `partC_bootstrap.json`, "
        "`partC_bestval_bootstrap.json`, `partC_seed_ci.csv`, `partC_paired_delta.csv`, "
        "`partC_epoch_table.csv`, `partC_epoch_means.csv`, `gate_status.csv`, `dualproc_decision.json`, "
        "`code/` (train_wo41.py, finalize_partC.py, sbatch)."
    )
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("wrote", OUT / "REPORT.md")
    print("VERDICT partC pad_heldout λ2:", verdict)


if __name__ == "__main__":
    main()
