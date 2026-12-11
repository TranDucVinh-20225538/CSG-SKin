import re
p='src/body.tex'; s=open(p).read()
def R(old,new,cnt=1):
    global s
    assert s.count(old)==cnt, (s.count(old), old[:70])
    s=s.replace(old,new)
def RB(start,end,new):
    """replace from start (inclusive) to end (exclusive)"""
    global s
    i=s.index(start); j=s.index(end,i); s=s[:i]+new+s[j:]
# ---------------- abstract
RB(r"Domain-adversarial neural networks (DANN) remove", r"\end{abstract}", r"""Domain-adversarial neural networks (DANN) are trained to make a classifier's features uninformative about
site or device, and an out-of-distribution (OOD) monitor may read the same features. We align ISIC~2019
dermoscopy to PAD-UFES-20 smartphone photographs with two EfficientNet-B3 configurations, five seeds per
arm, and test a Mahalanobis monitor on held-out PAD-UFES-20 patients, four external datasets and
$2{,}411$ ISIC Archive dermoscopic images of diagnoses outside the ISIC classes. Alignment is meant to make
held-out PAD-UFES-20 images look like the source, so part of the AUROC drop there is expected by
construction. On the ISIC Archive images, which share the source modality, adaptation lowers the AUROC
from $0.719$ to $0.631$ (five-head) and from $0.775$ to $0.659$ (single-head, epoch 29) but it stays above
chance. The AUROC also falls on the four external sets, and over five values of the adversarial loss weight
it falls at every step on held-out PAD-UFES-20 ($0.822$ to $0.431$, five-head) while source balanced
accuracy stays between $0.56$ and $0.57$. Adaptation brought no gain in zero-shot accuracy on smartphone
images ($0.238$ to $0.223$; $0.295$ to $0.216$). At the threshold that keeps $95\%$ of source validation
images, the unadapted monitor already accepts most OOD images. At this operating point the harm is on the
classifier side: calibration error on smartphone images rises ($0.236$ to $0.718$; $0.226$ to $0.506$),
confident melanoma-to-nevus errors on two unseen datasets rise from $8.0\%$ to $47.2\%$ and from $14.2\%$
to $63.7\%$ (five-head; $5.1\%$ to $10.4\%$ and $7.1\%$ to $12.4\%$, single-head), and the monitor accepts
almost all of them. Single-head values are at epoch 29, where both arms are compared at the same epoch.
""")
# ---------------- intro
RB(r"Not every drop in AUROC is a failure.", r"We test this on a dermatology pair", r"""Part of any AUROC drop on the target domain is expected by construction. DANN is trained to make the
target images indistinguishable from source images in the latent space that the monitor reads, so a monitor
that told the two domains apart by acquisition loses that cue; the full-spectrum view of OOD
detection~\cite{yang2023} also holds that covariate-shifted images of known classes should be accepted when
the classifier handles them. Evidence that goes beyond this construction comes from three sources:
dermoscopic images of diagnoses outside the source classes, where the modality does not change; the
dependence of the drop on the weight of the adversarial loss at unchanged source accuracy; and the
classifier's errors on labelled in-scope images, which a monitor should flag. We separate the test sets
by role (Table~\ref{tab:data}) and report all three.

""")
R(r"""PAD-UFES-20 patients, on four clinical datasets that play no part in training and on dermoscopic
images of diagnoses outside the ISIC classes. We restrict the main
analysis to models whose source accuracy is close to standard training (an accuracy gate), and compare each adapted model with an unadapted model trained with the same seed. Our
contributions are:""", r"""PAD-UFES-20 patients, on four external datasets that play no part in training and on dermoscopic
images of diagnoses outside the ISIC classes. We restrict the main analysis to models whose source
balanced accuracy meets a gate set about $0.03$ below an in-house baseline (an accuracy gate), and compare
each adapted model with an unadapted model trained with the same seed. Adaptation did not improve
zero-shot accuracy on the target domain in either configuration, so the question we answer is whether an
adversary that brings no target gain still harms the monitor; whether the same holds when adaptation helps
is untested. Our contributions are:""")
RB(r"\item In two gated single-encoder configurations, domain-adversarial training lowers the", r"\section{Related work}", r"""\item On dermoscopic images of diagnoses outside the ISIC classes, where the modality does not change,
domain-adversarial training lowers the Mahalanobis AUROC in two gated single-encoder configurations, with
paired intervals that exclude zero, and the AUROC stays above chance (Section~\ref{sec:collapse}). On the
five non-dermoscopic test sets (two covariate-shift, three mostly semantic OOD) it falls more, and four
other post-hoc scores fall too. The paired change in source balanced accuracy has an interval that
includes zero, although its lower limit does not exclude a loss larger than $0.03$.
\item On held-out target patients the drop grows with the weight of the adversarial loss: over five values
from $0$ to $2$, five seeds each, the AUROC falls at every step in both configurations while source
balanced accuracy changes little (Section~\ref{sec:dose}). Whether it falls below chance depends on the
configuration and the checkpoint (Section~\ref{sec:depends}).
\item At the threshold that keeps $95\%$ of source validation images the monitor accepts most OOD images
even before adaptation. The harm at this operating point comes from the classifier: it gained no accuracy
on smartphone images, its calibration there became much worse, and it made more confident melanoma errors
on unseen datasets, which the monitor accepted (Section~\ref{sec:clinical}).
\end{enumerate}
We also describe how the latent space changes (Section~\ref{sec:disc}), without identifying a mechanism.

""")
# ---------------- data
R("Four clinical datasets enter no part of training","Four external datasets enter no part of training")
R(r"""ISIC and PAD-UFES-20 images are cropped to a lesion-centred box (from the difference to the
border median, with a $30\%$ margin) and resized to $224\times224$;""", r"""ISIC and PAD-UFES-20 images are cropped to the box around the pixels that differ from the median colour of
the image border, enlarged by $30\%$, and resized to $224\times224$;""")
R(r"""four clinical datasets are genuinely external: none""", r"""four other datasets are external: none""")
# ---------------- model
RB(r"\item \textbf{Five-head configuration }:", r"\end{itemize}", r"""\item \textbf{Five-head configuration}: a bank of five domain heads (two linear, two with one hidden layer, one
with two), with a learning rate $10$ times the base rate and five extra head-only updates per batch on
detached $z$ (inner steps); one head is re-initialised every 500 steps. Reversal weight
$\alpha_t=\max\bigl(0.2,\,2/(1+e^{-20\sqrt{p}})-1\bigr)$ at training progress $p\in[0,1]$, so at least $0.2$ from
the first step, with no warm-up (floored schedule). Classifier learning rate $0.2$ times the base rate,
unweighted cross-entropy (recipe A in the screen of Appendix~\ref{app:screen}).
\item \textbf{Single-head configuration}: one linear domain head with a learning rate $30$ times the base rate;
$\alpha_t=2/(1+e^{-10p})-1$~\cite{ganin2016}, with the head trained on detached $z$ in the first two epochs.
Classifier learning rate equal to the base rate, class-weighted cross-entropy (recipe B).
""")
R(r"""PAD-UFES-20 images. The two configurations differ in the adversary and the classifier recipe:""", r"""PAD-UFES-20 images. The encoder receives the reversed gradient $-\lam\alpha_t\nabla_z\mathcal{L}_{\mathrm{adv}}$,
and the domain heads are trained on $\lam\mathcal{L}_{\mathrm{adv}}$. The two configurations differ in the
adversary and the classifier recipe:""")
RB(r"\paragraph{How the configurations were chosen.}", r"\paragraph{Accuracy gate.}", r"""\paragraph{How the configurations were chosen.} We first used a dual-encoder model whose source accuracy
was below the gate (Appendix~\ref{app:earlier}). We then screened ten single-encoder configurations at
$\lam=2$ with one seed, computing source balanced accuracy and the held-out domain probe (defined below) but
no OOD score. The accuracy gate and a probe criterion (probe at most $0.60$) were applied in this screen;
all nine configurations that could be evaluated met both, so the criteria excluded none. The five-head and
single-head configurations had the lowest probe values ($0.500$ and $0.511$), and the next one ($0.512$) is
within the probe's seed-to-seed spread of the single-head one (Appendix~\ref{app:screen}). The probe was
computed on PAD held-out, which is also an evaluation set. The five-head configuration was trained with
five seeds first. The single-head configuration, the runs at $\lam\in\{0.1,0.5,1\}$ and the dermoscopic OOD
sets were added after the first OOD results were known. We treat the inversion rule, including its
three-of-five-seeds condition, and the use of the last checkpoint as the main analysis as analysis
choices, not as fixed in advance.

""")
R(r"""so the gate admits adapted models up to $0.046$ and $0.075$ below the mean of their own
unadapted arm.""", r"""so the gate admits adapted models up to $0.046$ and $0.075$ below the mean of their own
unadapted arm. These accuracies, at $224$ pixels with a $16$-dimensional latent, are well below those of
tuned dermoscopy classifiers, and the reference is an in-house baseline on the same split.""")
RB(r"\paragraph{Checkpoints.} We report the last stored checkpoint", r"\subsection{Measurements}", r"""\paragraph{Checkpoints.} The main analysis uses the last stored checkpoint. In the single-head $\lam=0$
runs, the stored last checkpoints of seeds 42, 52, 62 and 72 record epochs 37, 37, 7 and 7 instead of
39, although these runs trained past epoch 29. All other single-head runs and all five-head runs record
epoch 39; for the runs at $\lam\in\{0.1,0.5,1\}$ the epoch was not recorded. We did not find the cause. The
two epoch-7 checkpoints have the highest source accuracy of the $\lam=0$ runs ($0.628$ and $0.631$). We
mark these checkpoints with $^\dagger$ and give the single-head configuration also at epoch 29, where
checkpoints were saved for every single-head run and both arms are at the same epoch; the main tables show
both. Best-val, the checkpoint with the highest plain (not balanced) validation accuracy, is a secondary
analysis. It falls at epochs 3--30 (five-head) and 18--38 (single-head). In the five-head configuration
five of the ten runs miss the gate there, so for that cell we report means over the runs that meet it.

""")
# ---------------- measurements
R(r"""Fitzpatrick17k by near-duplicate cluster and SCIN by case; MED-NODE and SD-198 carry no patient
identifiers and are resampled by image, so their intervals may be too narrow. We call a cell
\emph{inverted} when this pooled interval lies entirely below $0.5$ and the bootstrap intervals of at
least three of the five seeds do too (Rule A).""", r"""Fitzpatrick17k by near-duplicate cluster and SCIN by case; MED-NODE and SD-198 carry no patient
identifiers and are resampled by image. This \emph{pooled} interval resamples the scores of all five
seeds jointly. We call a cell \emph{inverted} (inversion rule) when the pooled interval lies entirely below
$0.5$ and the bootstrap intervals of at least three of the five seeds, computed the same way on one seed,
do too.""")
R(r"""For each cell we report the seed mean with a $95\%$
interval from 2{,}000""", r"""For each cell we report the seed mean with a $95\%$
pooled bootstrap interval from 2{,}000""")
R(r"""$p=0.024$). With five seeds an exact sign test cannot go below $p=0.0625$. We read inversion on PAD held-out
at $\lam=2$ and the last checkpoint as the main inversion test; it is
met in the five-head configuration and not in the single-head one (Section~\ref{sec:depends}).""", r"""$p=0.024$). With five seeds an exact sign test cannot go below $p=0.0625$.""")
R(r"""For melanomas in Fitzpatrick17k (83 per run), SD-198
(113 per run) and MED-NODE (70)""", r"""For the melanomas of Fitzpatrick17k (83, the same images in every run), SD-198
(113) and MED-NODE (70)""")
# ---------------- results 4.1
RB(r"All ten runs of each configuration meet the accuracy gate at the last checkpoint", r"\paragraph{Dermoscopic images of other diagnoses.} On the", r"""All ten runs of each configuration meet the accuracy gate at the last checkpoint and at epoch 29
(Table~\ref{tab:main}). The held-out domain probe falls from $0.807$ to $0.502$ in the five-head
configuration and from $0.792$ to $0.510$ in the single-head configuration, close to chance.

%%A0

\paragraph{Dermoscopic images of other diagnoses.} On the $2{,}411$ ISIC Archive images, which share the
modality of the source, the AUROC is lower after adaptation in both configurations and at both
single-head checkpoints, and every paired interval excludes zero (Table~\ref{tab:archmain}). The drop is
smaller than on the other OOD sets ($-0.089$ five-head; $-0.150$ and $-0.117$ single-head, last and epoch
29), and every pooled interval lies above $0.5$: the monitor degrades on these images but does not fall
below chance.

\paragraph{Non-dermoscopic sets.} At the last checkpoint and at single-head epoch 29, Mahalanobis AUROC is
lower at $\lam=2$ than at $\lam=0$ on all five non-dermoscopic sets, and every paired interval excludes
zero except SCIN at epoch 29 (Table~\ref{tab:paired}). On PAD held-out the paired change is $-0.391$
(five-head), $-0.330$ (single-head, last) and $-0.308$ (epoch 29). The paired change in source balanced
accuracy is $-0.013$, $-0.017$ and $+0.005$. All three intervals include zero, but at the last checkpoint
their lower limits ($-0.034$ and $-0.044$) do not exclude a loss larger than the $0.03$ gate margin. % ledger-ok:FD-id_bal
The drop is not specific to Mahalanobis distance on $z$: four other post-hoc scores, the relative
Mahalanobis score~\cite{ren2021relative} and Mahalanobis distance on the 1536-dimensional backbone
features are also lower at $\lam=2$ on all five sets in both configurations at the last checkpoint, and
only one of their 60 paired intervals includes zero (cosine similarity on SCIN, single-head; Appendix
Tables~\ref{tab:detectors} and~\ref{tab:variants}).

Part of this drop is the intended effect of alignment on PAD held-out and MED-NODE, which hold the
same lesion classes. Fitzpatrick17k and SD-198 are mostly outside the ISIC classes and SCIN almost
entirely (Table~\ref{tab:data}), and on all three the AUROC also falls. These sets also differ from ISIC in
how the images were taken, and before adaptation the monitor scored their images inside and outside the
ISIC classes about equally (Fitzpatrick17k $0.764$ and $0.727$, five-head; Appendix Table~\ref{tab:split}).
On them, a loss of semantic separation therefore cannot be told apart from the loss of a modality cue.
After adaptation the AUROC is lower both inside and outside the ISIC classes, in both configurations, and
all eight paired changes exclude zero.

""")
RB(r"\paragraph{Dermoscopic images of other diagnoses.} On the $2{,}411$ ISIC Archive images the modality is", r"At the best-val checkpoint AUROC is again lower", "")
RB(r"At the best-val checkpoint AUROC is again lower", r"%%T2", r"""At the best-val checkpoint AUROC is again lower at $\lam=2$ on every set. In the single-head
configuration (all runs meet the gate) the paired intervals exclude zero on four sets, but not on SCIN. In
the five-head configuration only three $\lam=0$ and two $\lam=2$ runs meet the gate there, and only seed 72
in both arms, so Tables~\ref{tab:main} and~\ref{tab:paired} give means over these runs only, without
intervals, and we use this cell for description only.

""")
# ---------------- 4.2
RB(r"A lower AUROC does not always mean an AUROC below $0.5$. In the five-head configuration", r"\subsection{The drop grows with the adversarial loss weight}", r"""In the five-head configuration at the last checkpoint the monitor is inverted on four of five sets: PAD
held-out $0.431$ (pooled interval $[0.407, 0.454]$, all five seed intervals below $0.5$), Fitzpatrick17k
$0.437$, MED-NODE $0.332$ and SD-198 $0.414$; SCIN is at chance ($0.507$). In the single-head
configuration at the last checkpoint the rule is met only on MED-NODE ($0.372$, $[0.349, 0.397]$, five of
five seeds), and not on PAD held-out ($0.490$, $[0.470, 0.509]$, one seed). At the single-head best-val
checkpoint MED-NODE is again the only inverted set ($0.407$); it is also the smallest set (170 images) and
is resampled by image. At the five-head best-val checkpoint we do not apply the rule. Seeds differ
considerably at $\lam=2$ (Appendix Figure~\ref{fig:perseed}).

\paragraph{Over training.} In the single-head configuration the gap between $\lam=2$ and $\lam=0$ grows
with training, and its onset varies by seed (Appendix Table~\ref{tab:epoch}): at epoch 9 the paired change
on PAD held-out ($-0.183$) has an interval that includes zero, and at epochs 19 and 29 it is $-0.302$ and
$-0.308$.

""")
# ---------------- 4.3
RB(r"Figure~\ref{fig:dose} adds three values of $\lam$ between $0$ and $2$.", r"\subsection{Calibration, confident melanoma errors and failure detection}", r"""Figure~\ref{fig:dose} adds three values of $\lam$ between $0$ and $2$; all 50 runs meet the gate. On PAD
held-out the AUROC falls at each step in both configurations, from $0.822$ to $0.431$ (five-head) and from
$0.819$ to $0.490$ (single-head; the $\lam=0$ value uses the stored last checkpoints). Source balanced
accuracy stays between $0.558$ and $0.590$ in the nine other cells ($0.603$ in that one), and within each
configuration the seed intervals of all five values overlap. The other sets mostly fall too, with
exceptions: in the five-head configuration SCIN rises between $\lam=1$ and $2$; in the single-head
configuration Fitzpatrick17k and SD-198 change little between $\lam=0.1$ and $0.5$, SCIN rises at
$\lam=0.5$ and stays above $0.65$, and MED-NODE rises between $\lam=0.5$ and $1$ (Appendix
Table~\ref{tab:dose}). These runs have seed means only, without bootstrap intervals. Large changes in
AUROC thus occur at nearly constant source balanced accuracy; this does not rule out a smaller
contribution of accuracy to the change.

""")
R(r"""\caption{Mahalanobis AUROC (coloured) and source balanced accuracy (black, dotted) against the weight of
the adversarial loss, last checkpoint, seed means over five seeds per value; all 50 runs meet the accuracy
gate.""", r"""\caption{Mahalanobis AUROC (coloured, left axis) and source balanced accuracy (black, dotted, right axis)
against the weight of the adversarial loss (categorical axis), last checkpoint, seed means over five seeds
per value; all 50 runs meet the accuracy gate.""")
# ---------------- 4.4
RB(r"In the five-head configuration at the last checkpoint, calibration on ISIC test is unchanged", r"\section{Discussion}", r"""Adaptation gave no target-domain benefit (Table~\ref{tab:clin}). Zero-shot six-class accuracy on PAD
held-out does not improve in the five-head configuration ($0.238$ and $0.223$; the paired interval includes
zero) and falls in the single-head configuration, by $0.079$ at the last checkpoint and at epoch 29. ECE on
ISIC test changes little, while ECE on PAD held-out rises from $0.236$ to $0.718$ (five-head), from $0.212$
to $0.556$ (single-head, last) and from $0.226$ to $0.506$ (epoch 29).

The share of melanomas predicted as nevus with confidence above $0.9$ rises in every cell. In the
five-head configuration it rises from $0.080$ to $0.472$ on Fitzpatrick17k, from $0.142$ to $0.637$ on
SD-198 and from $0.117$ to $0.326$ on MED-NODE. In the single-head configuration the rise is smaller at
the last checkpoint ($0.058$ to $0.227$ and $0.080$ to $0.319$) and smaller again at epoch 29 ($0.051$ to
$0.104$ and $0.071$ to $0.124$), where the interval of the change on MED-NODE includes zero. At the
five-head best-val checkpoint the gated runs (three and two) point the same way: ECE on PAD held-out $0.145$
and $0.548$, melanoma errors on Fitzpatrick17k $0.032$ and $0.235$ (Appendix Table~\ref{tab:clinbv}).

\paragraph{The monitor at its operating point.} At the threshold that keeps $95\%$ of ISIC validation
images, the five-head monitor already accepts $0.918$ to $0.991$ of the images of each OOD set before
adaptation, against $0.947$ of ISIC test images, and $97.8\%$ and $96.5\%$ of the melanomas of
Fitzpatrick17k and SD-198 (Appendix Tables~\ref{tab:accept} and~\ref{tab:clinacc}). Adaptation raises the
acceptance of OOD images only slightly ($+0.025$ to $+0.036$ on Fitzpatrick17k, SD-198 and SCIN). The
AUROC drop is therefore a change in ranking; at this operating point the monitor did not filter OOD images
before adaptation either. The increase in accepted confident errors comes from the classifier: in every
cell, $95\%$ to $100\%$ of the confident melanoma-to-nevus errors are accepted (Appendix
Table~\ref{tab:conferr}), and the share of accepted PAD held-out images that are confident errors rises from
$0.034$ to $0.659$ (five-head) and from $0.038$ to $0.271$ (single-head, last). % ledger-ok:R3-fail-five_head-last-0

\paragraph{Failure detection on PAD held-out.} The classifier is wrong on most of these images (six-class
accuracy $0.216$ to $0.303$). The Mahalanobis score separates wrong from correct predictions only weakly
before adaptation (AUROC $0.545$ five-head, $0.571$ single-head) and less well after it ($0.465$ and
$0.409$), and AURC rises in both configurations and at epoch 29 (Appendix Tables~\ref{tab:fail}
and~\ref{tab:fail29}). With so many errors, AURC mostly reflects the error rate itself.

""")
# ---------------- discussion
RB(r"""Domain-adversarial training is meant to make smartphone images look like dermoscopy to the network,
so a lower AUROC""", r"\paragraph{What the latent space shows.}", r"""Domain-adversarial training is meant to make smartphone images look like dermoscopy to the network,
so a lower AUROC on held-out smartphone patients is in part the intended effect. The AUROC also fell on
dermoscopic images of other diagnoses, where the modality does not change, though less than on the other
sets and without falling below chance, and on held-out target patients it fell further as the weight of
the adversarial loss grew while source accuracy changed little. At the operating point, the change that
matters clinically is in the classifier: it became overconfident on smartphone images without becoming
more accurate there and made more confident melanoma errors, and the monitor, which accepted almost all
melanomas before adaptation, accepted these errors as well. Source accuracy and the standard domain probe
did not reveal these changes; calibration and errors on labelled in-scope images, and the AUROC on
external sets, did.

Energy and MSP separate PAD held-out better than Mahalanobis distance on $z$ before adaptation (energy
$0.967$ against $0.822$, five-head), and in the single-head configuration energy still reaches $0.781$
after adaptation (Appendix Table~\ref{tab:detectors}). Early stopping on validation accuracy does not avoid
the drop: in the single-head configuration, where all best-val runs meet the gate, the paired change on
PAD held-out is still $-0.305$ (Table~\ref{tab:paired}).

""")
RB(r"\paragraph{What the latent space shows.}", r"\section{Limitations}", r"""\paragraph{What the latent space shows.} These measurements describe the features and do not explain the
drop. The effective rank of the covariance of $z$ on ISIC training images rises with adaptation
(pooled within-class covariance: $7.564$ to $9.236$, five-head; $7.724$ to $9.810$, single-head; Appendix
Table~\ref{tab:mech}), so the spectral shrinkage reported for adversarial training~\cite{chen2019bsp} is not
what we observe. Relative to the median score of ISIC validation images, the median ISIC test image keeps
its distance from the class means ($1.075$ and $1.061$, five-head), while the median PAD held-out image
moves closer ($3.129$ to $0.770$; single-head $2.447$ to $1.013$), and so do the median images of the
external sets. This is consistent with OOD images moving towards the class means, but it rests on medians,
whereas AUROC depends on the whole distributions. We did not identify why they move. The two domains have
very different class proportions, and alignment under such a difference is known to distort the
features~\cite{zhao2019invariant,tachet2020domain}; our attempts to vary the class mix used dual-encoder
models below the gate and gave inconsistent results (Appendix~\ref{app:earlier}). The five-head
configuration, whose adversary acts from the first step, shows more inversion than the single-head one,
but two configurations cannot separate the adversary design from its schedule.

\paragraph{Recommendations.} When a classifier trained with a domain adversary is paired with an OOD
monitor on its features, the measurements that showed the harm here should be repeated after adaptation,
at the checkpoint that will be deployed: ECE and the rate of confident errors on labelled in-scope target
images, the share of those errors that the monitor accepts at its threshold, and the AUROC on external sets
that contain semantic OOD images, each compared per seed with an unadapted model. We do not claim that the
recent MIDL studies that use adversarial training~\cite{su2026advdino,zhang2026quantifying} are affected.

""")
R(r"\section{Discussion}", r"\section{Discussion}\label{sec:disc}")
# ---------------- limitations
RB(r"\item \textbf{Two configurations, one source dataset, one target domain.}", r"\section{Conclusion}", r"""\item \textbf{Two configurations, one source dataset, one target domain, a weak source classifier.} Both
configurations use EfficientNet-B3 with a 16-dimensional latent at $224$ pixels, ISIC~2019 as the source
and PAD-UFES-20 as the target, and reach eight-class balanced accuracy of only $0.56$ to $0.60$. The
results may not hold for well-tuned classifiers, other backbones, latent sizes, adversaries or domain
pairs, or for a monitor fit on a separate, non-adapted encoder, which we did not test.
\item \textbf{Target domain and benefit.} PAD held-out holds the same classes as the source, so part of
the AUROC drop there is intended. Adaptation did not improve zero-shot accuracy in either configuration, and
the weights we tried ($0.1$ to $2$) did not include one that did; whether the monitor degrades when
adaptation helps is untested.
\item \textbf{Dermoscopic OOD sets.} For the ISIC Archive images we removed images by identifier and
challenge collection but did not check lesion identifiers or near-duplicates against ISIC~2019, and the
contributing sites are not those of the source. MILK10k could not serve as a test of semantic OOD
detection: even before adaptation the monitor did not separate its $102$ images of other diagnoses from
its $4{,}211$ images of the ISIC classes (AUROC $0.49$ to $0.59$ in the 15 gated $\lam=0$ checkpoints of 10
runs), although both differ from ISIC test (Appendix Table~\ref{tab:archive}).
\item \textbf{Configuration choice.} The two configurations had the lowest domain-probe values in a
single-seed screen, and the single-head configuration, the runs at $\lam\in\{0.1,0.5,1\}$ and the dermoscopic
sets were added after the first results (Section~\ref{sec:model}). The runs at $\lam\in\{0.1,0.5,1\}$ have
seed means only.
\item \textbf{Failure detection and calibration.} We evaluated only the Mahalanobis score as a filter for
the classifier's errors, on one labelled target set where the classifier is wrong on most images; MSP,
energy, DOCTOR and temperature-scaled softmax were not evaluated as failure detectors, and we did not try
temperature scaling on ISIC validation, which might reduce the ECE increase. An ISIC to MILK10k pair for
the single-head configuration and a comparison of two class mixes for the adversary were planned but not
run.
\item \textbf{Intervals and scores.} Seed intervals are based on five seeds. MED-NODE and SD-198 are
resampled by image, so their pooled intervals may be too narrow, and MED-NODE, with 170 images, carries
several of the inversion calls. The four other OOD scores on $z$ were read at the last checkpoint only,
without bootstrap intervals.
\item \textbf{Labels.} We use the labels released with each dataset; the melanoma analysis depends on
the label quality of Fitzpatrick17k and SD-198, which we did not verify.
\end{itemize}

""")
RB(r"In two single-encoder configurations whose source accuracy stays near standard training,", r"\midlacknowledgments", r"""In two single-encoder configurations whose source accuracy meets a gate set about $0.03$ below an
in-house baseline, and in which adaptation did not improve target accuracy, domain-adversarial alignment
of dermoscopy to smartphone images lowered the Mahalanobis AUROC of an OOD monitor on dermoscopic images
of other diagnoses, where it stayed above chance, and more on five non-dermoscopic test sets, where part of
the drop is intended. On held-out target patients the drop grew with the weight of the adversarial loss at
nearly constant source accuracy. At its operating threshold the monitor accepted most OOD images before
and after adaptation, and it accepted almost all of the additional confident melanoma errors of the
adapted, overconfident classifier.

""")
open(p,'w').write(s)
print('body ok')
