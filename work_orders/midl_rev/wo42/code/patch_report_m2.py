#!/usr/bin/env python3
"""Append/replace Mục 2 section in REPORT.md and copy text artifacts to work_orders."""
from __future__ import annotations
import json, os, shutil
from pathlib import Path
import pandas as pd

W = Path(os.path.expanduser("~/midl_rev/wo42"))
REPO = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
DEST = REPO / "work_orders/midl_rev/wo42"


def fmt4(x):
    return f"{float(x):.4f}"


def main():
    summ = pd.read_csv(W / "maha_variants_summary.csv")
    done = json.load(open(W / "m2_done.json"))
    fwd = (W / "m2_forward_jobid.txt").read_text().strip() if (W / "m2_forward_jobid.txt").exists() else "?"
    score = (W / "m2_score_jobid.txt").read_text().strip() if (W / "m2_score_jobid.txt").exists() else "?"
    # GPU-h from feat metas
    gpu = 0.0
    for p in (W / "feat1536").glob("*.json"):
        gpu += float(json.load(open(p)).get("gpu_hours", 0))

    lines = []
    lines.append("## Mục 2 — backbone 1536 / relative Mahalanobis")
    lines.append(f"- match / mismatch / not run: **match** (forward job `{fwd}`, score job `{score}`; GPU-h≈{gpu:.2f}; score CPU-h≈{done.get('elapsed_h', float('nan')):.2f}).")
    lines.append("- Feature space: `z16` (saved) and `backbone1536` (forwarded, pooled EffB3 before Linear→16).")
    lines.append("- Scores: class-cond Maha and relative Maha; `reg_eps` ∈ {1e-3, 1e-2, 1e-1}. Rule A bootstrap on eps=1e-3 (pooled CI in t_lo/t_hi columns for those rows).")
    lines.append("- Files: `maha_variants.csv`, `maha_variants_summary.csv`; feats `~/midl_rev/wo42/feat1536/` (not committed).")
    lines.append("")
    lines.append("| config | ckpt | lam | space | score | eps | dataset | mean | CI/t_lo–t_hi | k | rule |")
    lines.append("|---|---|---:|---|---|---:|---|---:|---|---:|---|")
    # primary table: eps=1e-3 only to keep REPORT readable
    sub = summ[summ.reg_eps.apply(lambda e: abs(float(e) - 1e-3) < 1e-12)].copy()
    for _, r in sub.sort_values(["config", "checkpoint", "lam", "feature_space", "score", "dataset"]).iterrows():
        lines.append(
            f"| {r.config} | {r.checkpoint} | {r.lam:g} | {r.feature_space} | {r.score} | {r.reg_eps:g} | "
            f"{r.dataset} | {fmt4(r['mean'])} | [{fmt4(r.t_lo)}, {fmt4(r.t_hi)}] | "
            f"{int(r.k_below)}/5 | {r.rule} |"
        )
    lines.append("")
    lines.append("Paired λ2−λ0 (eps=1e-3, seed t) for pad_heldout:")
    for _, r in sub[(sub.dataset == "pad_heldout") & (sub.lam == 2)].iterrows():
        lines.append(
            f"- {r.config}/{r.checkpoint}/{r.feature_space}/{r.score}: "
            f"{fmt4(r.paired_delta_lam2_lam0)} [{fmt4(r.paired_t_lo)}, {fmt4(r.paired_t_hi)}]"
        )

    report = (W / "REPORT.md").read_text()
    marker = "## Mục 2 — backbone 1536 / relative Mahalanobis"
    if marker in report:
        pre = report.split(marker)[0].rstrip() + "\n\n"
        # keep Files section if after
        rest = report.split(marker, 1)[1]
        if "## Files" in rest:
            post = "\n## Files" + rest.split("## Files", 1)[1]
        else:
            post = ""
        new = pre + "\n".join(lines) + "\n" + post.lstrip("\n")
    else:
        new = report.rstrip() + "\n\n" + "\n".join(lines) + "\n"
    (W / "REPORT.md").write_text(new)

    DEST.mkdir(parents=True, exist_ok=True)
    for f in ("maha_variants.csv", "maha_variants_summary.csv", "m2_done.json", "REPORT.md",
              "m2_forward_jobid.txt", "m2_score_jobid.txt"):
        src = W / f
        if src.exists():
            shutil.copy2(src, DEST / f)
    for py in ("run_m2_forward.py", "run_m2_score.py", "m2_forward.sbatch", "m2_score.sbatch", "patch_report_m2.py"):
        shutil.copy2(W / "code" / py, DEST / "code" / py)

    import subprocess
    from datetime import datetime
    try:
        from zoneinfo import ZoneInfo
        ts = datetime.now(ZoneInfo("Asia/Saigon")).strftime("%Y-%m-%d %H:%M")
    except Exception:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    L = (f"{ts} ICT | WO-42 | Mục 2 done (fwd {fwd}, score {score}; GPU-h≈{gpu:.2f}); "
         f"REPORT updated | work_orders/midl_rev/wo42/REPORT.md")
    for path in (W.parent / "STATUS.md", REPO / "work_orders/midl_rev/STATUS.md"):
        with open(path, "a") as fh:
            fh.write(L + "\n")
    print("patched REPORT + copied", flush=True)


if __name__ == "__main__":
    main()
