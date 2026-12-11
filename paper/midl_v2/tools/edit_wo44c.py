import re
p='src/body.tex'; s=open(p).read()
def rep(old,new):
    global s
    assert s.count(old)==1,(s.count(old),old[:70]); s=s.replace(old,new)
def rep_re(pat,new):
    global s
    s2,n=re.subn(pat,lambda m:new,s,flags=re.S); assert n==1,(n,pat[:60]); s=s2
rep(r"""best-val checkpoint the gated runs show the same direction for ECE on PAD held-out and for melanoma errors, with two
and three runs (Appendix Table~\ref{tab:clinbv}).""", r"""best-val checkpoint the gated runs (three and two) show the same direction: ECE on PAD held-out $0.145$ and $0.549$,
melanoma errors on Fitzpatrick17k $0.032$ and $0.235$ (all runs: Appendix Table~\ref{tab:clinbv}).""")
rep(r"""The classifier is wrong on about three quarters of these images in both arms (Appendix Table~\ref{tab:fail}).""",
    r"""The classifier is wrong on most of these images in both arms (six-class accuracy $0.216$ to $0.303$, Table~\ref{tab:clin}; Appendix Table~\ref{tab:fail}).""")
# discussion first paragraph
rep_re(r'First, the AUROC also fell on external sets that are mostly or entirely outside the ISIC classes, and SCIN, which is almost purely\nsemantic OOD, is the cleanest case\. Second',
r"""First, the AUROC also fell on external sets that are mostly outside the ISIC classes and on dermoscopic images of
other diagnoses, where the modality does not change; on the latter it fell less and stayed above chance. Second""")
rep(r"""(ECE $0.718$ in the five-head and $0.556$ in the single-head configuration; five-head balanced accuracy $0.300$)""",
    r"""(ECE $0.718$ in the five-head and $0.556$ in the single-head configuration) without being more accurate there""")
# score paragraph trimmed
rep_re(r'The choice of score matters\. Before adaptation.*?at or below chance on PAD held-out\.\n',
r"""The choice of score matters. Before adaptation, energy and MSP separate PAD held-out better than
Mahalanobis distance on $z$ (energy $0.967$ against $0.822$, five-head), and in the single-head configuration energy still reaches
$0.781$ after adaptation (Appendix Table~\ref{tab:detectors}).
""")
rep_re(r'\\paragraph\{What remains open\.\}.*?Appendix~\\ref\{app:notrun\}\.\n',
r"""\paragraph{What the latent space shows.} The effective rank of the covariance of $z$ on ISIC training images does not fall
with adaptation; it rises (pooled within-class covariance: $7.564$ to $9.236$ in the five-head and $7.724$ to $9.810$ in the
single-head configuration; Appendix Table~\ref{tab:mech}). The spectral shrinkage reported for adversarial
training~\cite{chen2019bsp} therefore does not account for the drop here. Measured against the median score of ISIC validation
images, the median ISIC test image keeps its distance from the class means ($1.075$ and $1.061$, five-head; paired change $-0.013$,
$[-0.062, 0.035]$), while the median PAD held-out image moves from $3.129$ to $0.770$ times that median ($2.447$ to $1.013$,
single-head), and the external sets move in the same direction. The drop thus comes from OOD images moving towards the class
means, not from source test images moving away. Why they move, we did not establish. The two domains have very different class
proportions, and alignment under such a difference is known to distort the features~\cite{zhao2019invariant,tachet2020domain};
our attempts to vary the class mix did not reach matched conditions (Appendix~\ref{app:earlier}). The five-head configuration,
whose adversary acts from the first step, shows more inversion than the single-head one, but two configurations cannot separate
the adversary design from its schedule. A monitor that also models the target domain may behave differently, but the relative
Mahalanobis score~\cite{ren2021relative} and Mahalanobis distance on the 1536-dimensional backbone features drop like the primary
score (Appendix Table~\ref{tab:variants}).
""")
# limitations
rep_re(r'\\item \\textbf\{Target domain and benefit\.\}.*?is untested\.\n',
r"""\item \textbf{Target domain and benefit.} PAD held-out holds the same classes as the source, so part of
the AUROC drop there is intended. Adaptation did not improve zero-shot accuracy on it in either configuration, and the
weights we tried ($0.1$ to $2$) did not include one that did; whether the monitor degrades when adaptation helps is untested.
\item \textbf{Dermoscopic OOD sets.} For the ISIC Archive images we removed images by identifier and challenge collection
but did not check lesion identifiers or near-duplicates against ISIC~2019, and the contributing sites are not those of the
source. MILK10k could not serve as a test of semantic OOD detection: even before adaptation the monitor did not separate
its $102$ images of other diagnoses from its $4{,}211$ images of the ISIC classes (AUROC $0.49$ to $0.59$ in the 15 gated
$\lam=0$ runs), although both differ from ISIC test (Appendix Table~\ref{tab:archive}).
""")
rep_re(r'\\item \\textbf\{Configuration choice and accuracy\.\} The two configurations were chosen for their low domain-probe values, so\nthe adversary was most successful in them, and the single-head configuration was trained after the\nfive-head results were known\.',
r"""\item \textbf{Configuration choice and accuracy.} The two configurations were chosen for their low domain-probe values, so
the adversary was most successful in them. The single-head configuration and the runs at $\lam\in\{0.1,0.5,1\}$ were trained
after the first results were known, and the latter have seed means only, without bootstrap intervals.""")
rep_re(r'on one labelled target set where the classifier is wrong on about three quarters of the images\. Zero-shot transfer accuracy was not computed for the\nsingle-head configuration\. Further single-head experiments \(Appendix~\\ref\{app:notrun\}\) were planned but not run\.',
r"""on one labelled target set where the classifier is wrong on most images. Further experiments (Appendix~\ref{app:notrun}) were planned but not run.""")
rep(r"""by image, so their pooled intervals may be too narrow, and MED-NODE has 170 images. The single-head melanoma rates have no bootstrap interval.""",
    r"""by image, so their pooled intervals may be too narrow, and MED-NODE has 170 images.""")
# conclusion
rep_re(r'\\section\{Conclusion\}.*?in-scope images\.\n',
r"""\section{Conclusion}

In two single-encoder configurations whose source accuracy stays near standard training,
domain-adversarial alignment of dermoscopy to smartphone images lowered the Mahalanobis AUROC of an
OOD monitor on all five non-dermoscopic test sets at the last checkpoint, and the drop grew with the
weight of the adversarial loss while source accuracy stayed nearly constant. On dermoscopic images of
diagnoses outside the training classes the AUROC fell less and stayed above chance. Adaptation did not
improve accuracy on smartphone images; it made the classifier overconfident there and raised its
confident melanoma errors on unseen datasets, and the monitor accepted almost all of these errors.
Whether the monitor fell below chance depended on the configuration and the checkpoint. An OOD monitor
that shares features with a domain-adapted classifier should be re-tested after adaptation, at the
checkpoint that will be deployed, on external datasets and on labelled in-scope images.
""")
# contributions/inversion wording polish
open(p,'w').write(s)

a='src/appendix.tex'; t=open(a).read()
t=t.replace("held-out domain probe probe","held-out domain probe")
old=t[t.index(r"\section{Experiments not run}"):]
t=t.replace(old, r"""\section{Experiments not run}\label{app:notrun}

Two further experiments were planned but not run: an ISIC to MILK10k pair for the single-head configuration and a
comparison of two class mixes for the adversary with a three-stream design. One earlier exploratory experiment used another backbone (DINOv2-S) and another alignment
method (MK-MMD) in a single-encoder model, five seeds: source balanced accuracy $0.547$ against $0.565$
for its own standard training, Mahalanobis AUROC $0.704\to0.519$ on Fitzpatrick17k and $0.591\to0.540$
on PAD held-out. Its domain probe ($0.604$) did not reach the probe criterion of $0.60$, so we do not use it
for any claim; it points in the same direction.
""")
t=t.replace(r"""\paragraph{Melanoma errors.} The rate in Table~\ref{tab:clin} is the mean of the five per-run rates. Its $95\%$ interval is a percentile
bootstrap that resamples the five per-run rates, so it reflects variation between seeds and not between
melanoma images; the range is the minimum and maximum of the per-run rates.""",
r"""\paragraph{Melanoma errors.} The rate in Table~\ref{tab:clin} is the mean of the five per-run rates, and its $95\%$ interval resamples
melanomas (2{,}000 draws, the same draws for all seeds and both arms). In Tables~\ref{tab:clinacc} and~\ref{tab:clinbv} the interval is a
percentile bootstrap that resamples the five per-run rates, so it reflects variation between seeds and not between
melanoma images; the range is the minimum and maximum of the per-run rates.""")
t=t.replace(r"""The single-head rows of Table~\ref{tab:clin} use the same definitions, and their per-run rates are in Table~\ref{tab:clinseed}.""",
 r"""Per-run rates are in Table~\ref{tab:clinseed}.""")
# new appendix section before Models below gate
t=t.replace(r"""\FloatBarrier
\section{Models below the accuracy gate}""", r"""\FloatBarrier
\section{Adversarial loss weight, dermoscopic OOD sets and the latent space}\label{app:wo44}

Table~\ref{tab:dose} gives the values of Figure~\ref{fig:dose} and Table~\ref{tab:doseseed} the per-run values. The runs at
$\lam\in\{0.1, 0.5, 1\}$ use the recipe, seeds and data of the $\lam=0$ and $\lam=2$ runs, and their configuration files differ
from those runs only in $\lam$. Table~\ref{tab:archive} gives the AUROC on the dermoscopic sets. The ISIC~2019 challenge test set
contains $314$ scar images that are not part of our ISIC splits; they come from one of the sources of ISIC~2019 and are reported
for description only. MILK10k images were removed if their lesion had an image in ISIC~2019 or if a perceptual hash matched an
ISIC~2019 image (Hamming distance at most $6$). Table~\ref{tab:mech} describes the latent space, and Figure~\ref{fig:perseed} the
per-seed AUROC over training.

%%APP_WO44

\FloatBarrier
\section{Models below the accuracy gate}""")
open(a,'w').write(t)
print('ok')
