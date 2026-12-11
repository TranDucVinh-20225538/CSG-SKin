"""Tables regenerated after the second review round. Values come from saved files only:
work_orders/midl_rev/wo42 (commit 1bd9b8b: per-run failure detection, acceptance, label-space split),
wo41 (partC_epoch_table.csv), wo44 (A_auroc_summary.csv, A_out_vs_in.csv). For the five-head best-val checkpoint the
rows are plain means over the runs that meet the accuracy gate, computed from the saved per-run values; no interval or
paired change is given for them (three runs at lambda 0, two at lambda 2, one seed in both)."""
import csv, io, os, subprocess, statistics as st
import pandas as pd
from scipy import stats
R = '/workspace/push_tmp/CSG-SKin'
W = os.environ.get("WO44_DIR", R + "/work_orders/midl_rev/wo44")
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def rd(c, p): return list(csv.DictReader(io.StringIO(subprocess.run(['git', '-C', R, 'show', f'{c}:work_orders/midl_rev/{p}'], capture_output=True, text=True, check=True).stdout)))
f3 = lambda x: "{:.3f}".format(float(x))
sg = lambda x: "$" + ("+" if float(x) > 0 else "") + "{:.3f}".format(float(x)) + "$"
ci = lambda lo, hi: "[{:.3f}, {:.3f}]".format(float(lo), float(hi))
C3 = '1bd9b8b'
w42 = lambda f: rd(C3, 'wo42/' + f)
out = {}
CFG = {('five_head', 'last'): 'five-head, last', ('five_head', 'bestval'): 'five-head, best-val$^\\ddagger$', ('single_head', 'last'): 'single-head, last'}
ORD = [('five_head', 'last'), ('single_head', 'last'), ('five_head', 'bestval')]
def gated(rows, cfg, ck, lam): return [r for r in rows if r['config'] == cfg and r['checkpoint'] == ck and float(r['lam']) == lam and r['gate_meets'] == 'True']
def gate_txt(rows, cfg, ck, lam):
    allr = [r for r in rows if r['config'] == cfg and r['checkpoint'] == ck and float(r['lam']) == lam]
    return "%d/%d" % (len(gated(rows, cfg, ck, lam)), len(allr))
mean = lambda rs, k: st.mean(float(r[k]) for r in rs)
FOOT = r"$^\ddagger$Means over the runs that meet the gate (three at $\lam=0$, two at $\lam=2$), computed from the per-run values; no interval and no paired change are given for this checkpoint."
# ---------- failure detection
fdr = w42('failure_detection_pad.csv'); fds = w42('failure_detection_pad_summary.csv'); fdp = w42('failure_detection_pad_paired.csv')
def pd_(cfg, ck, m):
    r = [x for x in fdp if x['config'] == cfg and x['checkpoint'] == ck and x['metric'] == m][0]
    return "%s %s" % (sg(r['paired_delta_lam2_lam0']), ci(r['paired_t_lo'], r['paired_t_hi']))
o = [r'\begin{table}[ht]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\caption{Failure detection on PAD held-out ($716$ images per run; Mahalanobis score, lower is kept first). Wrong: the highest of the six PAD classes differs from the label; wrong all: share of all images that are wrong. AURC and E-AURC (excess over the best possible ranking): lower is better. Mis.\ AUROC: AUROC of the score for detecting a wrong image (chance $0.5$). Accepted: share of images at or below the threshold that keeps $95\%$ of ISIC validation images. Wrong acc.: share of accepted images that are wrong. Conf.\ wrong acc.: share of accepted images that are wrong with a maximum softmax probability over the eight classes above $0.9$. Seed means; rows $\Delta$: paired change $\lam=2$ minus $\lam=0$ with a $t$-interval over the five seed differences. ' + FOOT + r'}', r'\label{tab:fail}',
     r'\resizebox{\textwidth}{!}{\begin{tabular}{llcccccccc}', r'\toprule', r'config & $\lam$ & gate & wrong all & AURC & E-AURC & mis.\ AUROC & accepted & wrong acc. & conf.\ wrong acc. \\', r'\midrule']
for cfg, ck in ORD:
    for lam in (0.0, 2.0):
        if ck == 'bestval':
            g = gated(fdr, cfg, ck, lam)
            vals = [f3(st.mean(int(r['n_errors']) / int(r['n_pad']) for r in g))] + [f3(mean(g, k)) for k in ('aurc', 'eaurc', 'misclf_auroc', 'accept_rate_pad', 'err_rate_accepted', 'conf_err_rate_accepted')]
        else:
            r = [x for x in fds if x['config'] == cfg and x['checkpoint'] == ck and float(x['lam']) == lam][0]
            ra = [x for x in fdr if x['config'] == cfg and x['checkpoint'] == ck and float(x['lam']) == lam]
            vals = [f3(st.mean(int(x['n_errors']) / int(x['n_pad']) for x in ra))] + [f3(r[k + '_mean']) for k in ('aurc', 'eaurc', 'misclf_auroc', 'accept_rate_pad', 'err_rate_accepted', 'conf_err_rate_accepted')]
        o.append("%s & %g & %s & %s \\\\" % (CFG[(cfg, ck)] if lam == 0 else '', lam, gate_txt(fdr, cfg, ck, lam), " & ".join(vals)))
    if ck != 'bestval':
        o.append(" & $\\Delta$ & & & " + " & ".join(pd_(cfg, ck, m) for m in ('aurc', 'eaurc', 'misclf_auroc', 'accept_rate_pad', 'err_rate_accepted', 'conf_err_rate_accepted')) + " \\\\")
    o.append(r'\midrule')
o[-1] = r'\bottomrule'; o += [r'\end{tabular}}', r'\end{table}', '']
out['H1'] = "\n".join(o)
# ---------- acceptance
acr = w42('acceptance_common_threshold.csv'); acs = [r for r in w42('acceptance_common_threshold_summary.csv') if r['metric'] == 'accept_rate']; acp = [r for r in w42('acceptance_common_threshold_paired.csv') if r['metric'] == 'accept_rate']
DS = [('isic_test', 'ISIC test'), ('pad_heldout', 'PAD held-out'), ('fitzpatrick17k', 'Fitz17k'), ('mednode', 'MED-NODE'), ('sd198', 'SD-198'), ('scin', 'SCIN')]
o = [r'\begin{table}[ht]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\caption{Share of images accepted by the Mahalanobis monitor at the threshold that keeps $95\%$ of ISIC validation images (seed means). For an OOD set this share is the false-positive rate at $95\%$ of the source retained. Rows $\Delta$: paired change $\lam=2$ minus $\lam=0$ with a $t$-interval over the five seed differences. ' + FOOT + r'}', r'\label{tab:accept}',
     r'\resizebox{\textwidth}{!}{\begin{tabular}{llccccccc}', r'\toprule', r'config & $\lam$ & gate & ' + ' & '.join(n for _, n in DS) + r' \\', r'\midrule']
for cfg, ck in ORD:
    for lam in (0.0, 2.0):
        if ck == 'bestval':
            g = [r for r in gated(acr, cfg, ck, lam)]
            v = [f3(st.mean(float(r['accept_rate']) for r in g if r['dataset'] == d)) for d, _ in DS]
        else:
            v = [f3(next(r for r in acs if r['config'] == cfg and r['checkpoint'] == ck and float(r['lam']) == lam and r['dataset'] == d)['mean']) for d, _ in DS]
        n = len(set(r['seed'] for r in gated(acr, cfg, ck, lam)))
        o.append("%s & %g & %d/5 & %s \\\\" % (CFG[(cfg, ck)] if lam == 0 else '', lam, n, " & ".join(v)))
    if ck != 'bestval':
        v = [next(r for r in acp if r['config'] == cfg and r['checkpoint'] == ck and r['dataset'] == d) for d, _ in DS]
        o.append(r' & $\Delta$ & & ' + ' & '.join("%s %s" % (sg(x['paired_delta_lam2_lam0']), ci(x['paired_t_lo'], x['paired_t_hi'])) for x in v) + r' \\')
    o.append(r'\midrule')
o[-1] = r'\bottomrule'; o += [r'\end{tabular}}', r'\end{table}', '']
out['H2'] = "\n".join(o)
# ---------- label-space split
lss = w42('label_space_split_summary.csv'); lsr = w42('label_space_split.csv'); lsc = {r['dataset']: r for r in w42('label_space_counts.csv')}
CELLS = [('fitzpatrick17k', 'in_scope', 'Fitz17k in'), ('fitzpatrick17k', 'out_of_scope', 'Fitz17k out'), ('sd198', 'in_scope', 'SD-198 in'), ('sd198', 'out_of_scope', 'SD-198 out')]
cn = lsc
o = [r'\begin{table}[ht]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\caption{Mahalanobis AUROC on the images of Fitzpatrick17k and SD-198 inside (in) and outside (out) the ISIC classes (Table~\ref{tab:map}; negative set: ISIC test). Fitzpatrick17k: ' + f"{cn['fitzpatrick17k']['n_in_scope']} in, {int(cn['fitzpatrick17k']['n_out_of_scope']):,} out, {cn['fitzpatrick17k']['n_ambiguous']} ambiguous; SD-198: {cn['sd198']['n_in_scope']} in, {int(cn['sd198']['n_out_of_scope']):,} out, {cn['sd198']['n_ambiguous']} ambiguous" + r'. Seed means; in brackets the number of the five seeds whose own bootstrap interval lies below $0.5$; bold: pooled interval below $0.5$ and at least three seed intervals below $0.5$. SD-198 is resampled by image, so its intervals are optimistic. Rows $\Delta$: paired change $\lam=2$ minus $\lam=0$ with a $t$-interval over the five seed differences. ' + FOOT + r'}', r'\label{tab:split}',
     r'\resizebox{\textwidth}{!}{\begin{tabular}{llccccc}', r'\toprule', r'config & $\lam$ & gate & ' + ' & '.join(n for _, _, n in CELLS) + r' \\', r'\midrule']
for cfg, ck in ORD:
    for lam in (0.0, 2.0):
        cells = []
        for d, sub, _ in CELLS:
            if ck == 'bestval':
                g = [r for r in lsr if r['config'] == cfg and r['checkpoint'] == ck and float(r['lam']) == lam and r['gate_meets'] == 'True' and r['dataset'] == d and r['subset'] == sub]
                cells.append(f3(st.mean(float(r['auroc']) for r in g)))
            else:
                r = next(x for x in lss if x['config'] == cfg and x['checkpoint'] == ck and float(x['lam']) == lam and x['dataset'] == d and x['subset'] == sub)
                t = "%s (%s)" % (f3(r['mean']), r['k_below']); cells.append(r'\textbf{' + t + '}' if r['rule'] == 'A' else t)
        n = len(set(r['seed'] for r in lsr if r['config'] == cfg and r['checkpoint'] == ck and float(r['lam']) == lam and r['gate_meets'] == 'True'))
        o.append("%s & %g & %d/5 & %s \\\\" % (CFG[(cfg, ck)] if lam == 0 else '', lam, n, " & ".join(cells)))
    if ck != 'bestval':
        cells = []
        for d, sub, _ in CELLS:
            r = next(x for x in lss if x['config'] == cfg and x['checkpoint'] == ck and float(x['lam']) == 2 and x['dataset'] == d and x['subset'] == sub)
            cells.append("%s %s" % (sg(r['paired_delta_lam2_lam0']), ci(r['paired_t_lo'], r['paired_t_hi'])))
        o.append(r' & $\Delta$ & & ' + ' & '.join(cells) + r' \\')
    o.append(r'\midrule')
o[-1] = r'\bottomrule'; o += [r'\end{tabular}}', r'\end{table}', '']
out['H3'] = "\n".join(o)
# ---------- sanity: gated-mean consistency with Table 2 (five-head best-val AUROC on the union)
# ---------- Table 2 rows: single-head epoch 29
et = rd('510bc8d', 'wo41/partC_epoch_table.csv')
cols = ['pad_maha', 'fitz_maha', 'med_maha', 'sd_maha', 'scin_maha']
def tci(d):
    m = st.mean(d); h = stats.t.ppf(.975, len(d) - 1) * st.stdev(d) / len(d) ** .5; return m, m - h, m + h
rows = []
for lam in (0.0, 2.0):
    rs = [r for r in et if r['epoch'] == '29' and float(r['lam']) == lam]
    assert len(rs) == 5 and all(r['gate_meets'] == 'True' for r in rs)
    rows.append(" & epoch 29 & %g & 5/5 & %s & -- & %s \\\\" % (lam, f3(mean(rs, 'id_bal')), " & ".join(f3(mean(rs, c)) for c in cols)) if lam == 0 else " &  & %g & 5/5 & %s & -- & %s \\\\" % (lam, f3(mean(rs, 'id_bal')), " & ".join(f3(mean(rs, c)) for c in cols)))
    if lam == 2.0:
        rows.append(" & & & & & & " + " & ".join("{\\scriptsize $[%.3f, %.3f]$}" % tci([float(r[c]) for r in rs])[1:] for c in cols) + " \\\\")
out['H4'] = "\n".join(rows)
# ---------- Table 3: dermoscopic sets
A = pd.read_csv(os.path.join(W, "A_auroc_summary.csv")); A = A[(A.runs == "gate") & (A.checkpoint != "bestval")]
SETA = [("archive_out", "ISIC Archive, other diagnoses", "2{,}411"), ("archive_2019test", "ISIC 2019 challenge test, scars$^\\dagger$", "314"),
        ("milk_out", "MILK10k, other diagnoses", "102"), ("milk_in", "MILK10k, ISIC classes$^\\ddagger$", "4{,}211")]
CELLS3 = [("five_head", "last"), ("single_head", "last"), ("single_head", "epoch29")]
rows = []
for s, name, n in SETA:
    cl = []
    for cfg, ck in CELLS3:
        sub = A[(A.set == s) & (A.config == cfg) & (A.checkpoint == ck)]
        r0 = sub[sub.lam == 0].iloc[0]; r2 = sub[sub.lam == 2].iloc[0]
        assert int(r0.n_gate) == 5 and int(r2.n_gate) == 5
        cl.append("%s & %s %s" % (f3(r0["mean"]), sg(r2.paired_delta_lam2_lam0), ci(r2.paired_t_lo, r2.paired_t_hi)))
    rows.append("%s & %s & %s \\\\" % (name, n, " & ".join(cl)))
O = pd.read_csv(os.path.join(W, "A_out_vs_in.csv")); O = O[(O.checkpoint != "bestval") & (O.gate_meets) & (O.lam == 0)]
assert len(O) == 15
out['A0'] = r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Mahalanobis AUROC on dermoscopic sets (positive) against ISIC test (negative): seed mean at $\lam=0$ and paired change $\Delta$ ($\lam=2$ minus $\lam=0$, same seed) with its $95\%$ $t$-interval over seeds. All 30 runs in the table meet the accuracy gate. No $\lam=2$ pooled interval lies below $0.5$. $^\dagger$Scar images of the ISIC~2019 challenge test set, which come from one of the sources of ISIC~2019; description only. $^\ddagger$Images of the ISIC classes, so a control for site and acquisition, not semantic OOD. Values at $\lam=2$ and pooled intervals: Appendix Table~\ref{tab:archive}.}
\label{tab:archmain}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{2}{c}{five-head, last} & \multicolumn{2}{c}{single-head, last} & \multicolumn{2}{c}{single-head, epoch 29} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
set & $n$ & $\lam=0$ & $\Delta$ & $\lam=0$ & $\Delta$ & $\lam=0$ & $\Delta$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}"""
out['OVI'] = "%s %s" % (f3(O.auroc_out_vs_in.min()), f3(O.auroc_out_vs_in.max()))
with open(os.path.join(D, "r2fix_tables.tex"), "w") as fh:
    for k, v in out.items(): fh.write("%" + k + "\n" + v + "\n\n")
print("ok", list(out), out['OVI'])
