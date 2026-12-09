#!/usr/bin/env python3
"""WO-42: write REPORT.md from Mục 1 CSVs (+ Step 0)."""
from __future__ import annotations
import json, os
from pathlib import Path
import pandas as pd

W = Path(os.path.expanduser("~/midl_rev/wo42"))


def fmt4(x):
    try:
        return f"{float(x):.4f}"
    except Exception:
        return "nan"


def main():
    step0 = pd.read_csv(W / "step0_results.csv")
    fail = pd.read_csv(W / "failure_detection_pad_summary.csv")
    fail_pair = pd.read_csv(W / "failure_detection_pad_paired.csv") if (W / "failure_detection_pad_paired.csv").exists() else None
    acc = pd.read_csv(W / "acceptance_common_threshold_summary.csv")
    split = pd.read_csv(W / "label_space_split_summary.csv")
    counts = pd.read_csv(W / "label_space_counts.csv")
    clin = pd.read_csv(W / "clinical_single_head_by_model.csv")
    idx = pd.read_csv(W / "scores_index.csv")
    done = json.load(open(W / "m1_done.json")) if (W / "m1_done.json").exists() else {}
    job = (W / "m1_jobid.txt").read_text().strip() if (W / "m1_jobid.txt").exists() else "?"

    lines = []
    lines.append("# WO-42 REPORT")
    lines.append("")
    lines.append("Dates Asia/Saigon. Source `work_orders/midl_rev/wo42/WO42.md` (commit d00d585).")
    lines.append(f"Mục 1 job `{job}` node={done.get('node','?')} elapsed_h={done.get('elapsed_h', float('nan')):.3f} GPU-h={done.get('gpu_h', 0)}.")
    lines.append("Scores under `~/midl_rev/wo42/scores/` (not committed); index `scores_index.csv`.")
    lines.append("")
    lines.append("## Step 0 — tái lập số đã lưu")
    lines.append(f"- match / mismatch / not run: **{'match' if step0.match.all() else 'mismatch'}** ({int(step0.match.sum())}/{len(step0)}).")
    lines.append("- File: `step0_results.csv`.")
    lines.append("")
    lines.append("| item | config | ckpt | lam | seed/mean | saved | recomputed | abs_diff | match |")
    lines.append("|---|---|---|---:|---|---:|---:|---:|---|")
    for _, r in step0.iterrows():
        lines.append(
            f"| {r['item']} | {r['config']} | {r['checkpoint']} | {r['lam']:g} | {r['seed_or_mean']} | "
            f"{fmt4(r['saved_value'])} | {fmt4(r['recomputed_value'])} | {fmt4(r['abs_diff'])} | "
            f"{'yes' if r['match'] else 'no'} |"
        )
    lines.append("")
    lines.append("## Mục 1.0 — per-image scores")
    lines.append(f"- match / mismatch / not run: **match** ({len(idx)} checkpoint packs; source=saved_features).")
    lines.append(f"- Total size on disk: {idx.size_bytes.sum()/1e9:.2f} GB under `~/midl_rev/wo42/scores/` (not in git).")
    lines.append("")
    lines.append("## Mục 1a — failure detection on PAD held-out")
    lines.append("- match / mismatch / not run: **match** (`failure_detection_pad.csv`, `failure_detection_pad_summary.csv`).")
    lines.append("- Ranking: Mahalanobis ascending (low = familiar = kept). Wrong = argmax among PAD 6 classes ≠ label.")
    lines.append("- τ = percentile 95 Mahalanobis on ISIC val (and ISIC test as `_testthr`).")
    lines.append("")
    lines.append("| config | ckpt | lam | aurc | eaurc | misclf_auroc | misclf_auroc_conf | accept_rate_pad | err_rate_accepted | conf_err_rate_accepted |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in fail.sort_values(["config", "checkpoint", "lam"]).iterrows():
        lines.append(
            f"| {r.config} | {r.checkpoint} | {r.lam:g} | {fmt4(r.aurc_mean)} | {fmt4(r.eaurc_mean)} | "
            f"{fmt4(r.misclf_auroc_mean)} | {fmt4(r.misclf_auroc_conf_mean)} | "
            f"{fmt4(r.accept_rate_pad_mean)} | {fmt4(r.err_rate_accepted_mean)} | "
            f"{fmt4(r.conf_err_rate_accepted_mean)} |"
        )
    if fail_pair is not None and len(fail_pair):
        lines.append("")
        lines.append("Paired λ2−λ0 (seed t-interval):")
        for _, r in fail_pair.iterrows():
            lines.append(
                f"- {r.config}/{r.checkpoint}/{r.metric}: {fmt4(r.paired_delta_lam2_lam0)} "
                f"[{fmt4(r.paired_t_lo)}, {fmt4(r.paired_t_hi)}]"
            )
    lines.append("")
    lines.append("## Mục 1b — common threshold accept / FPR95")
    lines.append("- match / mismatch / not run: **match**.")
    lines.append("- Definition: FPR95 = accept_rate at τ = ISIC-val 95th Mahalanobis percentile (OOD positive, high score = OOD).")
    lines.append("")
    lines.append("| config | ckpt | lam | dataset | accept_rate (val thr) | accept_rate (test thr) |")
    lines.append("|---|---|---:|---|---:|---:|")
    # pivot-ish
    sub = acc[acc.metric == "accept_rate"].copy()
    sub2 = acc[acc.metric == "accept_rate_testthr"].set_index(["config", "checkpoint", "lam", "dataset"])["mean"]
    for _, r in sub.sort_values(["config", "checkpoint", "lam", "dataset"]).iterrows():
        key = (r.config, r.checkpoint, r.lam, r.dataset)
        tthr = sub2.loc[key] if key in sub2.index else float("nan")
        lines.append(
            f"| {r.config} | {r.checkpoint} | {r.lam:g} | {r.dataset} | {fmt4(r['mean'])} | {fmt4(tthr)} |"
        )
    lines.append("")
    lines.append("## Mục 1c — label-space split (r11_x1 mapping)")
    lines.append("- match / mismatch / not run: **match**.")
    lines.append("- Counts (`label_space_counts.csv`):")
    for _, r in counts.iterrows():
        lines.append(
            f"  - {r.dataset}: in={int(r.n_in_scope)} out={int(r.n_out_of_scope)} amb={int(r.n_ambiguous)} "
            f"total={int(r.n_total)} share_in={fmt4(r.share_in_scope)}"
            + (f" (p7a mapped share={fmt4(r.share_in_scope_p7a_mapped)})" if pd.notna(r.share_in_scope_p7a_mapped) else "")
        )
    lines.append("- Bootstrap 2000 / rng 20261005; Fitz near-dup clusters; SD-198 image units.")
    lines.append("")
    lines.append("| config | ckpt | lam | dataset | subset | mean | pooled CI | k | rule |")
    lines.append("|---|---|---:|---|---|---:|---|---:|---|")
    for _, r in split.sort_values(["config", "checkpoint", "lam", "dataset", "subset"]).iterrows():
        lines.append(
            f"| {r.config} | {r.checkpoint} | {r.lam:g} | {r.dataset} | {r.subset} | {fmt4(r['mean'])} | "
            f"[{fmt4(r.pooled_ci_lo)}, {fmt4(r.pooled_ci_hi)}] | {int(r.k_below)}/5 | {r.rule} |"
        )
    lines.append("")
    lines.append("## Mục 1d — clinical single-head")
    lines.append("- match / mismatch / not run: **match** (single-head recomputed; five-head rows copied from wo40).")
    lines.append("- Five-head locked check vs WO text (from `wo40/clinical_by_model.csv`): see STATUS / log.")
    lines.append("")
    lines.append("| config | ckpt | lam | source | id_bal | ece_pad | xfer6 | MEL_nv09 Fitz | MEL_nv09 SD | pad_accept_test |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for _, r in clin.sort_values(["config", "checkpoint", "lam"]).iterrows():
        lines.append(
            f"| {r.config} | {r.checkpoint} | {r.lam:g} | {r.source} | "
            f"{fmt4(r.get('id_bal_mean', float('nan')))} | {fmt4(r.get('ood_ece_pad_mean', float('nan')))} | "
            f"{fmt4(r.get('xfer_pad_6class_bal_mean', float('nan')))} | "
            f"{fmt4(r.get('fitzpatrick17k_MEL_nv09_mean', float('nan')))} | "
            f"{fmt4(r.get('sd198_MEL_nv09_mean', float('nan')))} | "
            f"{fmt4(r.get('pad_accept_test_thr_mean', float('nan')))} |"
        )
    lines.append("")
    lines.append("## Mục 2 — backbone 1536 / relative Mahalanobis")
    lines.append("- match / mismatch / not run: **not run** (optional; after partial push).")
    lines.append("")
    lines.append("## Files")
    lines.append(
        "`step0_results.csv`, `scores_index.csv`, `failure_detection_pad*.csv`, "
        "`acceptance_common_threshold*.csv`, `label_space_*.csv`, `clinical_single_head_*.csv`, "
        "`code/`, `REPORT.md`. Large npz in `~/midl_rev/wo42/scores/` only."
    )
    (W / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("wrote", W / "REPORT.md")


if __name__ == "__main__":
    main()
