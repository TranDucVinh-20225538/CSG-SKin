"""Tables and the dose-response figure for the final revision, read from the saved CSVs of the last
evaluation round (work_orders/midl_rev/wo44 on branch paperb/midl-rev-wo, commit e0acaed).
Numbers are copied and rounded, never recomputed."""
import os, sys
import pandas as pd
W = os.environ.get("WO44_DIR", "/workspace/push_tmp/CSG-SKin/work_orders/midl_rev/wo44")
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: pd.read_csv(os.path.join(W, f))
f3 = lambda x: "--" if pd.isna(x) else "{:.3f}".format(x)
def sg(x):
    return "--" if pd.isna(x) else ("$" + ("+" if x > 0 else "") + "{:.3f}".format(x).replace("-", "-") + "$")
def ci(lo, hi):
    return "--" if pd.isna(lo) else "$[{:.3f}, {:.3f}]$".format(lo, hi)
CFG = {"five_head": "five-head", "single_head": "single-head"}
CK = {"last": "last", "epoch29": "epoch 29", "bestval": "best-val"}
out = {}

# ---------- E: dose response ----------
E = rd("E_dose_response_summary.csv")
sets = [("pad_heldout", "PAD held-out"), ("fitzpatrick17k", "Fitz17k"), ("mednode", "MED-NODE"),
        ("sd198", "SD-198"), ("scin", "SCIN")]
rows = []
for cfg in ("five_head", "single_head"):
    sub = E[E.config == cfg].sort_values("lam")
    for i, r in enumerate(sub.itertuples()):
        lab = CFG[cfg] if i == 0 else ""
        cells = " & ".join(f3(getattr(r, "auroc_%s_mean" % s)) for s, _ in sets)
        rows.append("%s & %g & %d/%d & %s {\\scriptsize %s} & %s \\\\" % (
            lab, r.lam, r.n_gate, r.n, f3(r.id_bal_mean), ci(r.id_bal_t_lo, r.id_bal_t_hi), cells))
    rows.append("\\addlinespace[2pt]")
out["E1"] = r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Adversarial loss weight $\lam$ and the monitor (last checkpoint, five seeds per value of $\lam$, seed means). ID: in-distribution balanced accuracy with the $95\%$ $t$-interval over seeds. The other columns are Mahalanobis AUROC. The rows for $\lam=0$ and $\lam=2$ are the runs of Table~\ref{tab:main}; $\lam\in\{0.1, 0.5, 1\}$ are new runs with the same recipe and seeds. Gate: runs with ID $\ge0.528$. Per-run values are in Table~\ref{tab:doseseed}.}
\label{tab:dose}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrcccccccc}
\toprule
config & $\lam$ & gate & ID & """ + " & ".join(n for _, n in sets) + r""" \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table}"""

P = rd("E_dose_response_per_run.csv").sort_values(["config", "lam", "seed"])
rows = []
for r in P.itertuples():
    rows.append("%s & %g & %d & %s & %s & %s \\\\" % (CFG[r.config], r.lam, r.seed, f3(r.id_bal),
                "yes" if bool(r.gate_meets) else "no",
                " & ".join(f3(getattr(r, "auroc_" + s)) for s, _ in sets)))
out["E2"] = r"""\begin{table}[p]
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{Per-run values behind Table~\ref{tab:dose}: ID balanced accuracy, gate and Mahalanobis AUROC at the last checkpoint.}
\label{tab:doseseed}
\begin{tabular}{lrrcccccccc}
\toprule
config & $\lam$ & seed & ID & gate & """ + " & ".join(n for _, n in sets) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""

# ---------- figure ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
lams = sorted(E.lam.unique()); xs = list(range(len(lams)))
mk = ["o", "s", "^", "D", "v"]
for ax, cfg in zip(axes, ("five_head", "single_head")):
    sub = E[E.config == cfg].sort_values("lam")
    for (s, n), m in zip(sets, mk):
        ax.plot(xs, sub["auroc_%s_mean" % s].values, marker=m, ms=3.5, lw=1.1, label=n)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(["%g" % l for l in lams])
    ax.set_xlabel(r"$\lambda_{adv}$ (categorical axis)"); ax.set_title("(%s) %s" % ("a" if cfg == "five_head" else "b", CFG[cfg]), fontsize=8)
    ax.set_ylim(0.3, 0.86); ax.set_ylabel("Mahalanobis AUROC")
    tw = ax.twinx()
    tw.plot(xs, sub["id_bal_mean"].values, color="k", ls=":", lw=1.2, marker="x", ms=3.5, label="ID bal. acc. (right axis)")
    tw.set_ylim(0.45, 0.70); tw.set_ylabel("ID balanced accuracy", fontsize=7); tw.tick_params(labelsize=7)
h, l = axes[0].get_legend_handles_labels()
h2, l2 = tw.get_legend_handles_labels()
fig.legend(h + h2, l + l2, fontsize=6.5, loc="lower center", ncol=6, frameon=False)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(os.path.join(D, "figures", "fig_dose.pdf"))

# ---------- main clinical table (replaces the old Table tab:clin) ----------
B = rd("B_single_epoch29_by_model.csv"); B = B[B.subset == "all"]
EC = rd("D_ece_isic_test_summary.csv"); EC = EC[EC.subset == "all"]
M = rd("D_melanoma_summary.csv"); M = M[M.subset == "all"]
P6 = rd("B_pad6_acc_summary.csv"); P6 = P6[P6.subset == "all"]
cells = [("five_head", "last"), ("single_head", "last"), ("single_head", "epoch29")]
rows = []
for cfg, ck in cells:
    for j, lam in enumerate((0.0, 2.0)):
        b = B[(B.config == cfg) & (B.checkpoint == ck) & (B.lam.astype(str) == str(lam))].iloc[0]
        e = EC[(EC.config == cfg) & (EC.checkpoint == ck) & (EC.lam.astype(str) == str(lam))].iloc[0]
        mel = []
        for ds in ("fitzpatrick17k", "sd198", "mednode"):
            m = M[(M.config == cfg) & (M.checkpoint == ck) & (M.dataset == ds) & (M.lam.astype(str) == str(lam))].iloc[0]
            mel.append(f3(m.nv09_rate_img_mean5))
        lab = ("%s, %s" % (CFG[cfg], CK[ck])) if j == 0 else ""
        lamlab = ("0$^\\dagger$" if (cfg == "single_head" and ck == "last" and lam == 0) else "%g" % lam)
        rows.append("%s & %s & %d/%d & %s & %s & %s & %s & %s \\\\" % (
            lab, lamlab, int(b.n_gate), int(b.n_total), f3(e.id_ece_isic_test_mean), f3(b.ood_ece_pad_mean),
            f3(b.pad6_acc_mean), f3(b.pad6_bal_acc_mean), " & ".join(mel)))
    # paired change, lambda 2 minus 0 (same seed)
    b = B[(B.config == cfg) & (B.checkpoint == ck) & (B.lam.astype(str) == "delta_2-0")].iloc[0]
    e = EC[(EC.config == cfg) & (EC.checkpoint == ck) & (EC.lam.astype(str) == "delta_2-0")].iloc[0]
    q = P6[(P6.config == cfg) & (P6.checkpoint == ck) & (P6.lam.astype(str) == "delta_2-0")].iloc[0]
    trip = [(e.id_ece_isic_test_mean, e.id_ece_isic_test_t_lo, e.id_ece_isic_test_t_hi),
            (b.ood_ece_pad_mean, b.ood_ece_pad_t_lo, b.ood_ece_pad_t_hi),
            (q.pad6_acc_mean, q.pad6_acc_t_lo, q.pad6_acc_t_hi), (q.pad6_bal_acc_mean, q.pad6_bal_acc_t_lo, q.pad6_bal_acc_t_hi)]
    for ds in ("fitzpatrick17k", "sd198", "mednode"):
        m = M[(M.config == cfg) & (M.checkpoint == ck) & (M.dataset == ds) & (M.lam.astype(str) == "delta_2-0")].iloc[0]
        trip.append((m.nv09_rate_img_mean5, m.nv09_rate_boot_lo, m.nv09_rate_boot_hi))
    rows.append(" & $\\Delta$ & & " + " & ".join(sg(t[0]) for t in trip) + " \\\\")
    rows.append(" & & & " + " & ".join("{\\scriptsize %s}" % ci(t[1], t[2]) for t in trip) + " \\\\")
    rows.append("\\addlinespace[2pt]")
out["C1"] = r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Classifier-side measures, seed means. ECE: expected calibration error on ISIC test (eight classes) and on PAD held-out (six shared classes). Acc.\ and bal.\ acc.: six-class accuracy and balanced accuracy on PAD held-out. MEL$\to$NV: share of melanomas predicted nevus with confidence above $0.9$ ($83$ in Fitzpatrick17k, $113$ in SD-198, $70$ in MED-NODE; the same images in every run). $\Delta$: paired change $\lam=2$ minus $\lam=0$ (same seed); below it, the $95\%$ seed $t$-interval (ECE, accuracy) or a bootstrap interval that resamples melanomas (MEL$\to$NV; Fitzpatrick17k by near-duplicate cluster, the others by image). Gate: runs of the arm that meet the accuracy gate. $^\dagger$Stored last checkpoints (Section~\ref{sec:model}).}
\label{tab:clin}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccccc}
\toprule
 & & & \multicolumn{2}{c}{ECE} & \multicolumn{2}{c}{PAD held-out} & \multicolumn{3}{c}{MEL$\to$NV, conf.\ $>0.9$} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}
config, ckpt & $\lam$ & gate & ISIC test & PAD & acc. & bal.\ acc. & Fitz17k & SD-198 & MED-NODE \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table}"""

# ---------- archive / MILK10k AUROC ----------
A = rd("A_auroc_summary.csv"); A = A[(A.runs == "gate") & (A.checkpoint != "bestval")]
SETA = [("archive_out", "ISIC Archive, other diagnoses ($n=2{,}411$)"), ("archive_2019test", "ISIC 2019 challenge test, scars ($n=314$, descriptive)"),
        ("milk_out", "MILK10k, other diagnoses ($n=102$)"), ("milk_in", "MILK10k, ISIC classes ($n=4{,}211$)")]
rows = []
for s, name in SETA:
    rows.append("\\multicolumn{8}{l}{\\textit{%s}} \\\\" % name)
    for cfg, ck in cells:
        sub = A[(A.set == s) & (A.config == cfg) & (A.checkpoint == ck)]
        r0 = sub[sub.lam == 0].iloc[0]; r2 = sub[sub.lam == 2].iloc[0]
        rows.append("%s, %s & %d/%d & %s {\\scriptsize %s} & %s {\\scriptsize %s} & %d/%d & %s & %s \\\\" % (
            CFG[cfg], CK[ck], int(r0.n_gate), int(r2.n_gate), f3(r0["mean"]), ci(r0.pooled_ci_lo, r0.pooled_ci_hi),
            f3(r2["mean"]), ci(r2.pooled_ci_lo, r2.pooled_ci_hi), int(r2.k_below), 5,
            sg(r2.paired_delta_lam2_lam0), ci(r2.paired_t_lo, r2.paired_t_hi)))
out["A1"] = r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Dermoscopic OOD sets. Mahalanobis AUROC against ISIC test (seed mean and pooled bootstrap interval; ISIC test resampled by lesion, the dermoscopic images by image), $n_{<0.5}$: $\lam=2$ seeds whose own interval lies below $0.5$, and the paired change $\lam=2$ minus $\lam=0$ with its $t$-interval. Gate: runs meeting the accuracy gate at $\lam=0$ / $\lam=2$; all runs in the table meet it. The scar images of the ISIC~2019 challenge test set come from a source of ISIC~2019 and are shown for description only. Within MILK10k, the AUROC of the other diagnoses against the ISIC classes at $\lam=0$ ranges from $0.491$ to $0.593$ over $15$ checkpoints (five-head last, single-head last and epoch 29; five seeds each, from $10$ runs).}
\label{tab:archive}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
config, ckpt & gate & $\lam=0$ & $\lam=2$ & $n_{<0.5}$ & $\Delta$ & $\Delta$ interval \\
\midrule
""" + "\n".join(rows).replace("\\multicolumn{8}", "\\multicolumn{7}") + r"""
\bottomrule
\end{tabular}}
\end{table}"""

A0 = A[A.set == "archive_out"]
rows = []
for cfg, ck in cells:
    sub = A0[(A0.config == cfg) & (A0.checkpoint == ck)]
    r0 = sub[sub.lam == 0].iloc[0]; r2 = sub[sub.lam == 2].iloc[0]
    rows.append("%s, %s & %d/%d & %s {\\scriptsize %s} & %s {\\scriptsize %s} & %s {\\scriptsize %s} \\\\" % (
        CFG[cfg], CK[ck], int(r0.n_gate), int(r2.n_gate), f3(r0["mean"]), ci(r0.pooled_ci_lo, r0.pooled_ci_hi),
        f3(r2["mean"]), ci(r2.pooled_ci_lo, r2.pooled_ci_hi), sg(r2.paired_delta_lam2_lam0), ci(r2.paired_t_lo, r2.paired_t_hi)))
out["A0"] = r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Mahalanobis AUROC on the $2{,}411$ ISIC Archive dermoscopic images of diagnoses outside the ISIC classes (positive) against ISIC test (negative): seed mean with pooled bootstrap interval, and paired change $\lam=2$ minus $\lam=0$ with its seed $t$-interval. Gate: runs meeting the accuracy gate, $\lam=0$ / $\lam=2$. No $\lam=2$ seed interval lies below $0.5$. More sets: Appendix Table~\ref{tab:archive}.}
\label{tab:archmain}
\begin{tabular}{lcccc}
\toprule
config, ckpt & gate & $\lam=0$ & $\lam=2$ & $\Delta$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""

# ---------- mechanism ----------
S = rd("C_spectrum_summary.csv"); S = S[S.subset == "all"]
C = rd("C_mean_maha_summary.csv"); C = C[C.subset == "all"]
rows = []
for cfg, ck in cells:
    cl = []
    for cov in ("total", "within"):
        s0 = S[(S.config == cfg) & (S.checkpoint == ck) & (S.cov_type == cov) & (S.lam == "0.0")].iloc[0]
        s2 = S[(S.config == cfg) & (S.checkpoint == ck) & (S.cov_type == cov) & (S.lam == "2.0")].iloc[0]
        cl.append("%s / %s" % (f3(s0.eff_rank_mean), f3(s2.eff_rank_mean)))
    for st in ("isic_test", "pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"):
        c0 = C[(C.config == cfg) & (C.checkpoint == ck) & (C.set == st) & (C.lam == "0.0")].iloc[0]
        c2 = C[(C.config == cfg) & (C.checkpoint == ck) & (C.set == st) & (C.lam == "2.0")].iloc[0]
        cl.append("%s / %s" % (f3(c0.median_maha_norm_mean), f3(c2.median_maha_norm_mean)))
    rows.append("%s, %s & %s \\\\" % (CFG[cfg], CK[ck], " & ".join(cl)))
out["M1"] = r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Latent $z$ at $\lam=0$ / $\lam=2$ (seed means, all runs meet the gate). Effective rank: exponential of the entropy of the normalised eigenvalues of the covariance of $z$ on ISIC training images (16 dimensions), for the total and the pooled within-class covariance. The other columns give the median Mahalanobis score of each set divided by the median score of ISIC validation images of the same run; values below $1$ mean that the median image of the set lies closer to a class mean than the median ISIC validation image.}
\label{tab:mech}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{2}{c}{effective rank} & \multicolumn{6}{c}{median score relative to ISIC validation} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-9}
config, ckpt & total & within-class & ISIC test & PAD held-out & Fitz17k & MED-NODE & SD-198 & SCIN \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}"""

with open(os.path.join(D, "wo44_tables.tex"), "w") as fh:
    for k, v in out.items():
        fh.write("%" + k + "\n" + v + "\n\n")
print("ok", list(out))
