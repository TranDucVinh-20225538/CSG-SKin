"""Tables and figure changes after the first review round. All values are read from saved files:
the per-run best-val file of the five-head runs (git blob 62d7603:work_orders/midl_rev/wo40/bestval_per_run.csv),
and the summaries of the last evaluation round (work_orders/midl_rev/wo44). Gated-only means are plain means of the
saved per-run values of the runs that meet the gate; no bootstrap is recomputed."""
import csv, io, os, subprocess, statistics as st
import pandas as pd
R = '/workspace/push_tmp/CSG-SKin'
W = os.environ.get("WO44_DIR", R + "/work_orders/midl_rev/wo44")
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def blob(c, p): return list(csv.DictReader(io.StringIO(subprocess.run(['git', '-C', R, 'show', f'{c}:work_orders/midl_rev/{p}'], capture_output=True, text=True, check=True).stdout)))
f3 = lambda x: "--" if x is None or pd.isna(x) else "{:.3f}".format(x)
def sg(x): return "$" + ("+" if x > 0 else "") + "{:.3f}".format(x) + "$"
P = ['pad_heldout', 'fitzpatrick17k', 'mednode', 'sd198', 'scin']
out = {}
bv = blob('62d7603', 'wo40/bestval_per_run.csv')
g = {lam: [r for r in bv if float(r['lam']) == lam and r['gate_meets'] == 'True'] for lam in (0.0, 2.0)}
mean = lambda rs, k: st.mean(float(r[k]) for r in rs)
rows = []
for lam in (0.0, 2.0):
    rs = g[lam]
    rows.append(" & %s & %g & %d/5 & %s & %s & %s \\\\" % ("best-val$^\\ddagger$" if lam == 0 else "", lam, len(rs), f3(mean(rs, 'id_bal')), f3(mean(rs, 'v1')),
                " & ".join(f3(mean(rs, p + '__mahalanobis_classcond')) for p in P)))
out['G1'] = "\n".join(rows)
both = sorted(set(r['seed'] for r in g[0.0]) & set(r['seed'] for r in g[2.0]))
assert both == ['72'], both
r0 = [r for r in g[0.0] if r['seed'] == '72'][0]; r2 = [r for r in g[2.0] if r['seed'] == '72'][0]
d = lambda k: float(r2[k]) - float(r0[k])
out['G2'] = "five-head & best-val$^\\ddagger$ & 3/5, 2/5 & " + " & ".join(sg(d(p + '__mahalanobis_classcond')) for p in P) + " & " + sg(d('id_bal')) + " \\\\"
# ---- five-head best-val classifier measures, gated runs and all runs
B = pd.read_csv(os.path.join(W, "B_single_epoch29_by_model.csv"))
B = B[(B.config == "five_head") & (B.checkpoint == "bestval")]
rows = []
for sub, lab in (("gate_only", "gated runs"), ("all", "all runs")):
    for lam in ("0.0", "2.0"):
        b = B[(B.subset == sub) & (B.lam.astype(str) == lam)].iloc[0]
        runs = "%d of 5" % int(b.n) if sub == "gate_only" else "5 (%d gated)" % int(b.n_gate)
        rows.append("%s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
            lab if lam == "0.0" else "", lam[0], runs, f3(b.ood_ece_pad_mean), f3(b.pad6_bal_acc_mean),
            f3(b.fitzpatrick17k_MEL_nv09_mean), f3(b.sd198_MEL_nv09_mean), f3(b.fitzpatrick17k_MEL_accept_mean),
            f3(b.sd198_MEL_accept_mean), f3(b.accept_rate_pad_testthr_mean)))
    rows.append("\\addlinespace[2pt]")
out['G3'] = r"""\begin{table}[ht]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Five-head configuration, best-val checkpoint: classifier measures on PAD held-out (ECE, zero-shot six-class balanced accuracy), share of melanomas predicted nevus with confidence above $0.9$ (MEL$\to$NV), share of melanomas accepted at the threshold that keeps $95\%$ of ISIC validation images, and share of PAD held-out accepted at the threshold that keeps $95\%$ of ISIC test images. Means of the per-run values; the gated rows use only the runs that meet the accuracy gate and have no interval. Claims in the text use the gated rows.}
\label{tab:clinbv}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & & & \multicolumn{2}{c}{PAD held-out} & \multicolumn{2}{c}{MEL$\to$NV} & \multicolumn{2}{c}{MEL accepted} & PAD accepted \\
runs & $\lam$ & $n$ & ECE & bal.\ acc. & Fitz17k & SD-198 & Fitz17k & SD-198 & (ISIC-test thr.) \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table}"""
# ---- confident melanoma errors accepted, pooled over seeds
M = pd.read_csv(os.path.join(W, "D_melanoma_summary.csv"))
M = M[(M.subset == "all") & (M.checkpoint != "bestval") & (M.lam.astype(str).isin(["0.0", "2.0"]))]
CFG = {"five_head": "five-head", "single_head": "single-head"}; CK = {"last": "last", "epoch29": "epoch 29"}
DS = [("fitzpatrick17k", "Fitz17k"), ("sd198", "SD-198"), ("mednode", "MED-NODE")]
rows = []
for cfg, ck in (("five_head", "last"), ("single_head", "last"), ("single_head", "epoch29")):
    for lam in ("0.0", "2.0"):
        cells = []
        for ds, _ in DS:
            m = M[(M.config == cfg) & (M.checkpoint == ck) & (M.dataset == ds) & (M.lam.astype(str) == lam)].iloc[0]
            cells.append("%d / %d" % (int(m.pooled_conf_err_accepted), int(m.pooled_n_conf_err)))
        lamlab = "0$^\\dagger$" if (cfg, ck, lam) == ("single_head", "last", "0.0") else lam[0]
        rows.append("%s & %s & 5/5 & %s \\\\" % ("%s, %s" % (CFG[cfg], CK[ck]) if lam == "0.0" else "", lamlab, " & ".join(cells)))
out['G4'] = r"""\begin{table}[ht]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Confident melanoma-to-nevus errors (predicted nevus with confidence above $0.9$) accepted by the monitor at the threshold that keeps $95\%$ of ISIC validation images: accepted / all such errors, pooled over the five runs. Gate: runs that meet the accuracy gate. $^\dagger$Stored last checkpoints.}
\label{tab:conferr}
\begin{tabular}{llcccc}
\toprule
config, ckpt & $\lam$ & gate & """ + " & ".join(n for _, n in DS) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""
# ---- failure detection at single-head epoch 29
B2 = pd.read_csv(os.path.join(W, "B_single_epoch29_by_model.csv"))
B2 = B2[(B2.config == "single_head") & (B2.checkpoint == "epoch29") & (B2.subset == "all")]
rows = []
for lam, lab in (("0.0", "0"), ("2.0", "2"), ("delta_2-0", "$\\Delta$")):
    b = B2[B2.lam.astype(str) == lam].iloc[0]
    fm = (lambda m, lo, hi: "%s {\\scriptsize $[%.3f, %.3f]$}" % (sg(m) if lam.startswith("delta") else f3(m), lo, hi))
    rows.append("%s & %d/%d & %s & %s & %s \\\\" % (lab, int(b.n_gate), int(b.n_total), fm(b.aurc_mean, b.aurc_t_lo, b.aurc_t_hi),
                fm(b.eaurc_mean, b.eaurc_t_lo, b.eaurc_t_hi), fm(b.misclf_auroc_mean, b.misclf_auroc_t_lo, b.misclf_auroc_t_hi)))
out['G5'] = r"""\begin{table}[ht]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Failure detection on PAD held-out, single-head configuration at epoch 29 (both arms at the same epoch): AURC, E-AURC and the AUROC of the Mahalanobis score for detecting a wrong prediction; seed means with $95\%$ $t$-intervals over the five seeds ($\Delta$: paired change). These values come from a later evaluation of the saved epoch-29 checkpoints.}
\label{tab:fail29}
\begin{tabular}{lcccc}
\toprule
$\lam$ & gate & AURC & E-AURC & AUROC, wrong vs right \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""
with open(os.path.join(D, "r1fix_tables.tex"), "w") as fh:
    for k, v in out.items(): fh.write("%" + k + "\n" + v + "\n\n")
# ---- per-seed figure: hollow markers for best-val runs below the gate, one font size
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
et = blob('510bc8d', 'wo41/partC_epoch_table.csv'); t7 = blob('510bc8d', 'wo41/partC_table1.csv'); t9 = blob('01d5246', 'wo17/stage2_table1.csv')
S = ['42', '52', '62', '72', '82']; c = {0: '0.55', 2: 'tab:red'}
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titlesize': 8})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={'width_ratios': [1, 1, 1.6]})
for k, (panel, col7, lab) in enumerate([('pad_heldout', 'pad_maha', 'PAD held-out'), ('mednode', 'med_maha', 'MED-NODE')]):
    a = ax[k]
    for lam in (0, 2):
        for s in S:
            y = [float(r[col7]) for e in ('9', '19', '29') for r in et if r['seed'] == s and float(r['lam']) == lam and r['epoch'] == e]
            y.append([float(r[f'{panel}__mahalanobis_classcond']) for r in t7 if r['seed'] == s and float(r['lam']) == lam][0])
            a.plot([0, 1, 2, 3], y, '-o', color=c[lam], ms=2.5, lw=0.9, alpha=0.9, label=(f'$\\lambda_{{adv}}={lam}$' if s == '42' else None))
    a.axhline(0.5, color='k', lw=0.6, ls='--'); a.set_xticks([0, 1, 2, 3]); a.set_xticklabels(['9', '19', '29', 'last'])
    a.set_xlabel('epoch (single-head)'); a.set_ylabel('Mahalanobis AUROC'); a.set_title(f'({"ab"[k]}) single-head, {lab}'); a.set_ylim(0.15, 0.95)
    if k == 0: a.legend(frameon=False, loc='lower left')
a = ax[2]
for cfg, (lastrows, bvrows, key_l, key_b, x0, gk) in {'s09': (t9, bv, 'pad_heldout__mahalanobis_classcond', 'pad_heldout__mahalanobis_classcond', 0, 'gate_meets'),
                                                    's07': (t7, t7, 'pad_heldout__mahalanobis_classcond', 'bestval_pad_heldout__mahalanobis_classcond', 2, None)}.items():
    for lam in (0, 2):
        for s in S:
            yl = [float(r[key_l]) for r in lastrows if r['seed'] == s and float(r['lam']) == lam][0]
            rb = [r for r in bvrows if r['seed'] == s and float(r['lam']) == lam][0]
            gated = True if gk is None else rb[gk] == 'True'
            a.plot([x0, x0 + 1], [float(rb[key_b]), yl], '-', color=c[lam], lw=0.9, alpha=0.9)
            a.plot([x0], [float(rb[key_b])], 'o', ms=3.2, color=c[lam], mfc=(c[lam] if gated else 'white'))
            a.plot([x0 + 1], [yl], 'o', ms=3.2, color=c[lam])
a.axhline(0.5, color='k', lw=0.6, ls='--'); a.set_xticks([0, 1, 2, 3])
a.set_xticklabels(['five-head\nbest-val', 'five-head\nlast', 'single-head\nbest-val', 'single-head\nlast'], fontsize=7)
a.set_ylabel('Mahalanobis AUROC'); a.set_title('(c) PAD held-out, best-val and last'); a.set_ylim(0.15, 0.95)
fig.tight_layout(); fig.savefig(os.path.join(D, 'figures', 'fig_perseed.pdf'))
print('ok', list(out))
