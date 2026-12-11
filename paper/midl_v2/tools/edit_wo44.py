import re
p='src/body.tex'; s=open(p).read()
def rep(old,new,count=1):
    global s
    n=s.count(old)
    assert n==count, (n, old[:80])
    s=s.replace(old,new)
def rep_re(pat,new):
    global s
    s2,n=re.subn(pat,lambda m:new,s,flags=re.S)
    assert n==1,(n,pat[:60]); s=s2

# ---- abstract
rep_re(r'\\begin\{abstract\}.*?\\end\{abstract\}', r"""\begin{abstract}
Domain-adversarial neural networks (DANN) remove site and device information from medical-image
classifiers, which are often paired with an out-of-distribution (OOD) monitor on the same features.
We align ISIC~2019 dermoscopy to PAD-UFES-20 smartphone photographs with two EfficientNet-B3
configurations and test a Mahalanobis monitor on held-out PAD-UFES-20 patients, four external
datasets and $2{,}411$ dermoscopic images of diagnoses outside the ISIC classes. At the last
checkpoint adaptation lowers the AUROC on all five non-dermoscopic sets in both configurations
(held-out PAD-UFES-20: $-0.39$ and $-0.33$, five seeds per arm). Over five values of the adversarial
loss weight, from $0$ to $2$, the held-out AUROC falls from $0.822$ to $0.431$ and from $0.819$ to
$0.490$, while source balanced accuracy stays between $0.56$ and $0.60$. On the dermoscopic images
of other diagnoses the AUROC also falls ($0.719$ to $0.631$ and $0.767$ to $0.617$) but stays above
chance. Adaptation did not raise zero-shot six-class accuracy on smartphone images ($0.238$ to $0.223$
and $0.303$ to $0.223$). Calibration error there rises from $0.236$ to $0.718$ and from $0.212$ to
$0.556$, and confident melanoma-to-nevus errors on two unseen datasets rise from $8.0\%$ to $47.2\%$
and from $14.2\%$ to $63.7\%$ (five-head). The monitor accepts almost all of these errors. Monitors
that share features with a domain-adapted classifier should be re-tested after adaptation.
\end{abstract}""")

# ---- intro
rep(r"""PAD-UFES-20 patients and on four clinical datasets that play no part in training.""",
    r"""PAD-UFES-20 patients, on four clinical datasets that play no part in training and on dermoscopic
images of diagnoses outside the ISIC classes.""")
rep_re(r'Our\s*\ncontributions are:.*?\\end\{enumerate\}\nWe do not identify why this happens\. The practical point does not depend on the mechanism: after domain adaptation, the OOD\nmonitor has to be re-tested on external datasets and on labelled in-scope images\.',
r"""Our
contributions are:
\begin{enumerate}
\item In two gated single-encoder configurations, domain-adversarial training lowers the
Mahalanobis AUROC at the last checkpoint on all five OOD test sets (held-out target-domain patients
and four external datasets), with paired intervals that exclude zero, while the paired change in
source balanced accuracy has an interval that includes zero. Four other post-hoc scores also drop. On
dermoscopic images of other diagnoses, where the modality does not change, the AUROC falls less and
stays above chance (Section~\ref{sec:collapse}).
\item The drop grows with the weight of the adversarial loss. Over five values from $0$ to $2$, five
seeds each, the AUROC on held-out target patients falls at every step in both configurations while
source balanced accuracy stays between $0.56$ and $0.60$ (Section~\ref{sec:dose}). Whether a cell
meets our inversion rule depends on the configuration and the checkpoint (Section~\ref{sec:depends}).
\item Adaptation gave no gain in zero-shot accuracy on smartphone images in either configuration,
calibration there became much worse, and the classifier made more confident melanoma errors on
unseen datasets. The monitor accepted almost all of these errors (Section~\ref{sec:clinical}).
\end{enumerate}
In the latent space the OOD images move towards the class means while ISIC test images keep their
distance, and the spectrum of the features does not collapse; we do not identify a mechanism beyond
this description. The practical point does not depend on it: after domain adaptation, the OOD
monitor has to be re-tested on external datasets and on labelled in-scope images.""")

# ---- data: dermoscopic OOD set
rep(r"""released, resized to 256 pixels and centre-cropped to 224. Table~\ref{tab:data} gives the role of each set.""",
r"""released, resized to 256 pixels and centre-cropped to 224. Table~\ref{tab:data} gives the role of each set.

\paragraph{Dermoscopic images of other diagnoses.} To test the monitor on semantic OOD images without a
change of modality, we took $2{,}411$ dermoscopic images from the ISIC Archive whose recorded diagnosis
lies outside the eight ISIC classes (for example scars, fibroepithelial polyps, verrucae and
inflammatory or infectious conditions). Diagnoses close to an ISIC class, such as lentigines,
keratoacanthoma or Kaposi sarcoma, were left out. We removed every image of the ISIC~2019 training data,
every image of the ISIC~2019 challenge training and test collections and every MILK10k image; lesion
identifiers and near-duplicates were not checked for this set. The images are resized and centre-cropped
like the external sets. We also scored MILK10k dermoscopic images~\cite{milk10k} (Limitations).""")
rep(r"""SCIN & crowd-sourced photo & 10{,}406 (5{,}033 cases) & $0.6\%$ & semantic OOD, external \\""",
r"""SCIN & crowd-sourced photo & 10{,}406 (5{,}033 cases) & $0.6\%$ & semantic OOD, external \\
ISIC Archive, other diagnoses & dermoscopy & 2{,}411 & none & semantic OOD, external \\""")

# ---- model: dose runs
rep(r"""same seed.

\paragraph{How the configurations were chosen.}""",
r"""same seed. To see how the effect depends on the weight of the adversarial loss, we later trained both
configurations at $\lam\in\{0.1, 0.5, 1\}$ with the same recipe and seeds (30 further runs).

\paragraph{How the configurations were chosen.}""")
rep(r"""\paragraph{Checkpoints.} We report the last checkpoint (epoch 39) as the main analysis""",
    r"""\paragraph{Checkpoints.} We report the last stored checkpoint as the main analysis""")
rep(r"""Expected calibration error (ECE, 15 bins) on
ISIC test and on PAD held-out over the six shared classes, and zero-shot balanced
accuracy on PAD held-out. For melanomas in Fitzpatrick17k (83 per run) and SD-198
(113 per run) we count""", r"""Expected calibration error (ECE, 15 bins) on
ISIC test and on PAD held-out over the six shared classes, and zero-shot six-class accuracy and
balanced accuracy on PAD held-out. For melanomas in Fitzpatrick17k (83 per run), SD-198
(113 per run) and MED-NODE (70) we count""")
rep(r"""images; the two shares use different thresholds. Zero-shot balanced accuracy was computed for the five-head configuration only. Acceptance of every set at the""",
    r"""images; the two shares use different thresholds. Acceptance of every set at the""")

# ---- results: SCIN cleanest paragraph
rep_re(r'Part of this drop is the intended effect of alignment on PAD held-out and MED-NODE, which hold the\nsame lesion classes\..*?\(Appendix Table~\\ref\{tab:detectors\}\)\.\n',
r"""Part of this drop is the intended effect of alignment on PAD held-out and MED-NODE, which hold the
same lesion classes. Fitzpatrick17k and SD-198 are mostly outside the ISIC classes and SCIN almost
entirely (Table~\ref{tab:data}), and on all three the AUROC also falls (SCIN, five-head: $0.760$ to
$0.507$). These sets also differ from ISIC in how the images were taken, and before adaptation the
monitor scored their images inside and outside the ISIC classes about equally (below). On them, a loss of
semantic separation therefore cannot be told apart from the loss of a modality cue.
""")
rep(r"""In the single-head configuration it falls in all four subsets (outside the classes to $0.470$ and $0.503$) without meeting Rule A. All eight paired changes exclude zero.""",
r"""In the single-head configuration it falls in all four subsets (outside the classes to $0.470$ and $0.503$) without meeting Rule A. All eight paired changes exclude zero.

\paragraph{Dermoscopic images of other diagnoses.} On the $2{,}411$ ISIC Archive images the modality is
that of the source. The AUROC is lower after adaptation here too (Appendix Table~\ref{tab:archive}): from
$0.719$ to $0.631$ in the five-head configuration (paired change $-0.089$, $[-0.136, -0.041]$), from
$0.767$ to $0.617$ in the single-head configuration ($-0.150$, $[-0.226, -0.074]$) and from $0.776$ to
$0.659$ at its epoch 29 ($-0.117$, $[-0.230, -0.003]$). The monitor degrades on these images but does
not invert: every pooled interval lies above $0.5$, and no seed interval lies below it.""")
rep(r"""At the best-val checkpoint AUROC is again lower at $\lam=2$ on every set. In the single-head configuration, where all runs
meet the gate at this checkpoint, the paired intervals exclude zero on four sets; on SCIN the change is
$-0.124$ with an interval of $[-0.282, 0.033]$. In the five-head configuration all five intervals exclude zero, but only five
of the ten runs meet the gate at best-val, so we treat this checkpoint as supporting evidence only.""",
r"""At the best-val checkpoint AUROC is again lower at $\lam=2$ on every set. In the single-head configuration (all runs meet the
gate) the paired intervals exclude zero on four sets, but not on SCIN ($-0.124$, $[-0.282, 0.033]$). In the five-head
configuration only five of the ten runs meet the gate at best-val, so we treat this checkpoint as supporting evidence only.""")

# ---- depends: trim validation paragraph, figure moved
rep_re(r'\\paragraph\{Validation accuracy\.\}.*?\(Table~\\ref\{tab:main\}\)\.\n', '')
rep_re(r'Figure~\\ref\{fig:perseed\} shows the per-seed values\..*?\\end\{figure\}\n',
r"""Appendix Figure~\ref{fig:perseed} shows the per-seed values. Seeds differ considerably at $\lam=2$; in the five-head
configuration at the last checkpoint every seed lies below $0.5$ on PAD held-out.
""")

# ---- new dose subsection before clinical
rep(r"""\subsection{Calibration, confident melanoma errors and failure detection}""",
r"""\subsection{The drop grows with the adversarial loss weight}
\label{sec:dose}

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_dose.pdf}
\caption{Mahalanobis AUROC (coloured) and source balanced accuracy (black, dotted) against the weight of
the adversarial loss, last checkpoint, seed means over five seeds per value; all 50 runs meet the accuracy
gate. The single-head $\lam=0$ point uses the stored last checkpoints (Section~\ref{sec:model}). Dashed
line: chance. Values in Appendix Table~\ref{tab:dose}.}
\label{fig:dose}
\end{figure}

Figure~\ref{fig:dose} adds three values of $\lam$ between $0$ and $2$. All 50 runs meet the gate. On
PAD held-out the AUROC falls at each step: $0.822$, $0.648$, $0.487$, $0.456$ and $0.431$ in the five-head
configuration and $0.819$, $0.660$, $0.560$, $0.514$ and $0.490$ in the single-head configuration at
$\lam=0$, $0.1$, $0.5$, $1$ and $2$. Source balanced accuracy stays between $0.558$ and $0.603$ in the ten
cells, and within each configuration the seed intervals of all five values overlap. The other sets mostly
follow the same direction. In the five-head configuration every set falls up to $\lam=1$, and SCIN then
rises from $0.481$ to $0.507$ at $\lam=2$. In the single-head configuration Fitzpatrick17k and SD-198
change little between $\lam=0.1$ and $0.5$ ($0.642$ and $0.639$; $0.640$ and $0.631$), SCIN rises from
$0.695$ to $0.728$ at $\lam=0.5$ and stays above $0.65$, and MED-NODE rises from $0.410$ at $\lam=0.5$ to
$0.453$ at $\lam=1$. For these runs we computed seed means only (per-run values in Appendix
Table~\ref{tab:doseseed}). Large changes in AUROC thus occur at nearly constant source balanced accuracy;
this does not rule out a smaller contribution of accuracy to the change.

\subsection{Calibration, confident melanoma errors and failure detection}""")

open(p,'w').write(s); print('part1 ok')
