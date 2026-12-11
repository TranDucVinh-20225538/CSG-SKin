import re
p='src/body.tex'; s=open(p).read()
def rep_re(pat,new):
    global s
    s2,n=re.subn(pat,lambda m:new,s,flags=re.S); assert n==1,(n,pat[:60]); s=s2
# 1 related work: drop unrelated citations
rep_re(r'target~\\cite\{jaeger2023\}; that a headline score can hide how a model fails is also noted for 3D spatial reasoning~\\cite\{bedbench\} and for\nthe reasoning chains of medical vision-language models~\\cite\{schain\}\.', r'target~\cite{jaeger2023}.')
# 2 checkpoints paragraph
rep_re(r'\\paragraph\{Checkpoints\.\} We report the last stored checkpoint as the main analysis.*?The AUROC result does not depend on which of the two is used\.\n',
r"""\paragraph{Checkpoints.} We report the last stored checkpoint as the main analysis and the checkpoint with the highest
plain validation accuracy (best-val), the criterion the training code applied, as a secondary analysis. Best-val falls at
epochs 3--30 in the five-head runs and 18--38 in the single-head runs, so the arms are not compared at matched epochs there,
and plain accuracy can select an early epoch at which balanced accuracy is below the gate. For the single-head runs we also
saved checkpoints at epochs 9, 19 and 29, used only for description. In the single-head $\lam=0$ runs, the stored last
checkpoints of seeds 42, 52, 62 and 72 record epochs 37, 37, 7 and 7 rather than 39, although these runs trained past epoch 29.
The two epoch-7 checkpoints have the highest source accuracy of the $\lam=0$ runs ($0.628$ and $0.631$) and bias the paired
accuracy change, so we mark these checkpoints with $^\dagger$ and add the comparison at epoch 29, where both arms are at the
same epoch (Table~\ref{tab:paired}): the paired change on PAD held-out is $-0.308$ ($[-0.366, -0.249]$), against $-0.330$, and
the change in source balanced accuracy $0.005$ ($[-0.013, 0.023]$) instead of $-0.017$.
""")
# 3 detectors paragraph trimmed
rep_re(r'The drop is not specific to Mahalanobis distance \(Appendix Table~\\ref\{tab:detectors\}\)\..*?Mahalanobis: on PAD held-out they end between \$0\.635\$ and \$0\.781\$\.\n',
r"""The drop is not specific to Mahalanobis distance (Appendix Table~\ref{tab:detectors}). At the last checkpoint the four
other scores are lower at $\lam=2$ on all five sets in both configurations, and every paired interval excludes zero except
cosine similarity on SCIN in the single-head configuration ($[-0.190, 0.005]$).
""")
# 4 discussion: drop unsupported all-PAD number
rep_re(r'Source accuracy and the domain probe showed neither change\. An AUROC drop on the unlabelled target images that the developer holds is\nexpected after alignment and does not by itself indicate harm;.*?What reveals the harm is calibration and errors on labelled in-scope\nimages, together with the AUROC on external sets that contain semantic OOD images\.',
r"""Source accuracy and the domain probe showed neither change. What reveals the harm is calibration and errors on labelled
in-scope images, together with the AUROC on external sets that contain semantic OOD images.""")
# 5 best-val discussion paragraph
rep_re(r'In the five-head configuration the best-val checkpoint is less affected than the last one, but half of its runs fall below the\ngate, so selecting by validation accuracy is not a fix\..*?deployed checkpoint over stopping early\.\n',
r"""Selecting the best-val checkpoint is not a fix: in the five-head configuration half of these runs fall below the gate, and
in the single-head configuration some seeds were already near chance at epoch 9.
""")
# 6 limitation item duplicate
rep_re(r'\\item \\textbf\{Main inversion test\.\}.*?was computed for both\.\n', '')
# 7 recommendations compress
rep_re(r'\\item Report more than one checkpoint and the epoch of each\.\n\\item Do not take source accuracy, validation accuracy or a domain probe at chance as evidence that\nthe monitor still works\.\n\\item Report results per seed, paired with an unadapted model of the same seed, with intervals over\nseeds\.',
r"""\item Report more than one checkpoint, and results per seed paired with an unadapted model of the same seed.
\item Do not take source accuracy, validation accuracy or a domain probe at chance as evidence that
the monitor still works.""")
open(p,'w').write(s); print('ok')
