p='src/body.tex'; s=open(p).read()
def R(old,new,cnt=1):
    global s
    assert s.count(old)==cnt,(s.count(old),old[:80]); s=s.replace(old,new)
def RB(start,end,new):
    global s
    i=s.index(start); j=s.index(end,i); s=s[:i]+new+s[j:]
# ---------- abstract
RB(r"Domain-adversarial neural networks (DANN) are trained", r"\end{abstract}", r"""Domain-adversarial neural networks (DANN) are trained to make a classifier's features uninformative about
site or device, and an out-of-distribution (OOD) monitor may read the same features. We align ISIC~2019
dermoscopy to PAD-UFES-20 smartphone photographs with two EfficientNet-B3 configurations, five seeds per
arm, and evaluate a Mahalanobis monitor on held-out PAD-UFES-20 patients, four external datasets and
$2{,}411$ ISIC Archive dermoscopic images of other diagnoses. Adaptation gave no gain in accuracy on smartphone
images without target labels. It made the classifier overconfident there (calibration error $0.236$ to
$0.718$, five-head) and raised the share of melanomas confidently predicted as nevus on two unseen datasets
($8.0\%$ to $47.2\%$ and $14.2\%$ to $63.7\%$, five-head; smaller increases in the single-head configuration).
At the threshold that keeps $95\%$ of source validation images, the monitor accepted most OOD images before
adaptation and accepted almost all of these errors. The ranking of the monitor also degrades. The AUROC falls
on all five non-dermoscopic sets, partly by construction, because alignment is meant to make target images
look like the source. On the ISIC Archive images, which share the source modality, it falls from $0.719$ to
$0.631$ (five-head) and from $0.775$ to $0.659$ (single-head, epoch 29) but stays above chance, while two
other dermoscopic sets show no clear five-head drop. A monitor that shares features with a domain-adapted
classifier should be re-tested after adaptation.
""")
# ---------- intro
RB(r"Part of any AUROC drop on the target domain is expected by construction.", r"We test this on a dermatology pair", r"""Part of any AUROC drop on the target domain is expected by construction. DANN is trained to make the
target images indistinguishable from source images in the latent space that the monitor reads, so a monitor
that told the two domains apart by acquisition loses that cue; the full-spectrum view of OOD
detection~\cite{yang2023} also holds that covariate-shifted images of known classes should be accepted when
the classifier handles them. The same holds for the dependence of this drop on the weight of the adversarial
loss, which we measure on the alignment target. Evidence that goes beyond the construction has to come from
elsewhere: from dermoscopic images of diagnoses outside the source classes, where the modality does not
change, and from the classifier's errors on labelled in-scope images, which a monitor should flag. We
separate the test sets by role (Table~\ref{tab:data}) and report both.

""")
R(r"""balanced accuracy meets a gate set about $0.03$ below an in-house baseline (an accuracy gate), and compare
each adapted model with an unadapted model trained with the same seed. Adaptation did not improve
zero-shot accuracy on the target domain in either configuration, so the question we answer is whether an
adversary that brings no target gain still harms the monitor; whether the same holds when adaptation helps
is untested. Our contributions are:""", r"""balanced accuracy is at least $0.528$, about $0.03$ below an in-house baseline of $0.558$ (an accuracy gate),
and compare each adapted model with an unadapted model trained with the same seed. Adaptation did not improve
accuracy on the target domain in either configuration, so the question we answer is whether an adversary
that brings no target gain still harms the monitor; whether the same holds when adaptation helps is
untested. Our contributions are:""")
RB(r"\item On dermoscopic images of diagnoses outside the ISIC classes, where the modality does not change,", r"\section{Related work}", r"""\item Adaptation gave no gain in accuracy on smartphone images, made the classifier much worse
calibrated there and increased its confident melanoma errors on unseen datasets. At the threshold that keeps
$95\%$ of source validation images, the monitor accepted most OOD images already before adaptation and
accepted almost all of these errors (Section~\ref{sec:clinical}). Overconfidence of adapted classifiers is
known~\cite{ovadia2019,wang2020}; what we add is that a feature-space monitor on the same features does
not catch it.
\item The monitor's ranking degrades as well. The Mahalanobis AUROC falls on all five non-dermoscopic test
sets (two covariate-shift, three mostly semantic OOD), and on held-out target patients it falls at every
step as the weight of the adversarial loss grows, at nearly constant source accuracy; both are in part the
intended effect of alignment (Sections~\ref{sec:collapse} and~\ref{sec:dose}). Whether the AUROC falls below
chance depends on the configuration and the checkpoint (Section~\ref{sec:depends}).
\item On ISIC Archive dermoscopic images of other diagnoses, which share the source modality, the AUROC
falls and stays above chance. Two other dermoscopic sets show no clear drop in the five-head configuration,
and images of the ISIC classes from another site are also separated from ISIC test before adaptation, so
part of the Archive result may be a site cue (Section~\ref{sec:collapse}).
\end{enumerate}
We also describe how the latent space changes (Section~\ref{sec:disc}), without identifying a mechanism.

""")
# ---------- data
R(r"""We also scored MILK10k dermoscopic images (see Limitations).""", r"""We also scored 314 scar images of the ISIC~2019 challenge test set and MILK10k dermoscopic images (102 of
other diagnoses and 4{,}211 of the ISIC classes, after removing lesions and near-duplicates of ISIC~2019;
Appendix~\ref{app:wo44}).""")
# ---------- model: PAD forward at lambda 0
R(r"""Each configuration is trained at $\lam=0$ (no adversary; the same network and data stream) and""", r"""Each configuration is trained at $\lam=0$ (no adversary; the same network and batches, so PAD-UFES-20
images still pass through the network and enter the batch-normalisation statistics, which makes this arm not
source-only) and""")
# ---------- how chosen
RB(r"\paragraph{How the configurations were chosen.}", r"\paragraph{Accuracy gate.}", r"""\paragraph{How the configurations were chosen.} We first used a dual-encoder model whose source accuracy
was below the gate (Appendix~\ref{app:earlier}). We then screened ten single-encoder configurations at
$\lam=2$ with one seed (42), computing source balanced accuracy and the held-out domain probe (defined below)
but no OOD score. The accuracy gate and a probe criterion (probe at most $0.60$) were applied in this screen;
all nine configurations that could be evaluated met both, so the criteria excluded none. The five-head and
single-head configurations had the lowest probe values ($0.500$ and $0.511$; the next is $0.512$, within
the spread we would expect between seeds, which we did not measure). The probe was computed on PAD
held-out, which is also an evaluation set. For both configurations the $\lam=2$ run of seed 42 in the main
experiments has the configuration and seed of the screen run. In the single-head configuration its probe
and source balanced accuracy equal the screen values ($0.511$, $0.584$); in the five-head configuration they
differ slightly ($0.502$ against $0.500$). The saved files record different run times for the two
single-head jobs, but we cannot tell from them whether the screen run was reused, so seed 42 of the $\lam=2$
arm was in effect selected on a PAD held-out probe. The five-head configuration was trained with five
seeds first. The single-head configuration, the runs at $\lam\in\{0.1,0.5,1\}$ and the dermoscopic OOD
sets were added after the first OOD results were known. We treat the inversion rule, including its
three-of-five-seeds condition, and the use of the last checkpoint as analysis choices, not as fixed in
advance.

""")
# ---------- gate paragraph
R(r"""\paragraph{Accuracy gate.} We use a model in the main analysis only if its balanced accuracy on the ISIC
test set is at least $0.528$,""", r"""\paragraph{Accuracy gate.} We use a model in the main analysis only if its balanced accuracy on the ISIC
test split is at least $0.528$,""")
R(r"""unadapted arm. These accuracies, at $224$ pixels with a $16$-dimensional latent, are well below those of
tuned dermoscopy classifiers, and the reference is an in-house baseline on the same split.""", r"""unadapted arm. These accuracies, at $224$ pixels with a $16$-dimensional latent, are well below those of
tuned dermoscopy classifiers, and the reference is an in-house baseline on the same split. The ISIC test
split is therefore used for the gate and the screen and also as the negative set of every AUROC; a gate on the
validation split would avoid this overlap, and we did not use one.""")
# ---------- intervals paragraph (precise pooled bootstrap)
RB(r"\paragraph{Intervals and the inversion rule.}", r"\paragraph{Domain probe.}", r"""\paragraph{Intervals and the inversion rule.} Bootstrap intervals use 2{,}000 draws. In each draw the ISIC
test images are resampled by lesion and the OOD images by patient (PAD-UFES-20), near-duplicate cluster
(Fitzpatrick17k) or case (SCIN); MED-NODE and SD-198 carry no patient identifiers and are resampled by image,
so their intervals are optimistic. The same draw is applied to the scores of all five seeds, each seed's
AUROC is computed on its own scores, and the \emph{pooled} value of the draw is the mean of the five AUROCs.
The pooled interval is the $2.5$th to $97.5$th percentile of the 2{,}000 pooled values; a seed interval is
the same percentile range of that seed's own AUROCs. We call a cell \emph{inverted} (inversion rule) when the
pooled interval lies entirely below $0.5$ and the intervals of at least three of the five seeds do too. The
bootstrap captures image sampling only, so Table~\ref{tab:main} also gives $t$-intervals over the five seeds,
which include training variation. Paired changes ($\lam=2$ minus $\lam=0$, same seed) are reported with a
$t$-interval over the five seed differences. We do not correct for multiple comparisons in the intervals; the
main summary is the ten last-checkpoint paired changes (two configurations, five sets), and all ten paired
$t$-tests stay below $0.05$ after Holm adjustment (largest adjusted $p=0.024$). With five seeds an exact
sign test cannot go below $p=0.0625$. The covariance of the Mahalanobis score is regularised with $10^{-3}I$.

""")
R(r"""and zero-shot six-class accuracy and
balanced accuracy on PAD held-out.""", r"""and six-class accuracy and
balanced accuracy on PAD held-out (the adapted models saw unlabelled target images, so we do not call this zero-shot).""")
# ---------- 4.1
RB(r"All ten runs of each configuration meet the accuracy gate at the last checkpoint and at epoch 29", r"\paragraph{Non-dermoscopic sets.}", r"""All ten runs of each configuration meet the accuracy gate at the last checkpoint (Table~\ref{tab:main}),
and all single-head runs meet it at epoch 29 (Table~\ref{tab:epoch}); the five-head runs were not evaluated at
epoch 29. The held-out domain probe falls from $0.807$ to $0.502$ in the five-head configuration and from
$0.792$ to $0.510$ in the single-head configuration, close to chance.

\paragraph{Dermoscopic images.} On the $2{,}411$ ISIC Archive images, which share the modality of the source,
the AUROC is lower after adaptation in both configurations and at both single-head checkpoints, with
paired intervals that exclude zero ($-0.089$ five-head; $-0.150$ and $-0.117$ single-head, last and epoch 29;
Table~\ref{tab:archmain}), and every pooled interval at $\lam=2$ lies above $0.5$. The monitor degrades on
these images but does not fall below chance. Two other dermoscopic sets do not show this in the
five-head configuration: the $314$ scar images of the ISIC~2019 challenge test set ($+0.004$,
$[-0.017, 0.026]$, description only) and the $102$ MILK10k images of other diagnoses ($-0.031$,
$[-0.067, 0.004]$). In the single-head configuration they fall (scars $-0.048$ at the last checkpoint and
$-0.021$, $[-0.045, 0.004]$, at epoch 29; MILK10k $-0.096$ and $-0.074$). The 4{,}211 MILK10k images of the
ISIC classes are separated from ISIC test before adaptation at $0.727$ to $0.746$, as well as the Archive
images ($0.719$ to $0.775$), and their AUROC falls too ($-0.013$, $-0.072$ and $-0.025$). A monitor that
separates images of known classes from another site this well is also reading site, so the Archive result may
partly be a lost site cue and is weaker evidence of lost semantic separation than it looks.

%%A0

""")
R(r"""lower at $\lam=2$ than at $\lam=0$ on all five non-dermoscopic sets, and every paired interval excludes
zero except SCIN at epoch 29 (Table~\ref{tab:paired}). On PAD held-out the paired change is $-0.391$
(five-head), $-0.330$ (single-head, last) and $-0.308$ (epoch 29).""", r"""lower at $\lam=2$ than at $\lam=0$ on all five non-dermoscopic sets, and every paired interval excludes
zero except SCIN at epoch 29 (Table~\ref{tab:paired}). On PAD held-out the paired change is $-0.391$
(five-head), $-0.330$ (single-head, last) and $-0.308$ (epoch 29); over the five sets it ranges from $-0.235$
to $-0.391$ (five-head), $-0.159$ to $-0.330$ (single-head, last) and $-0.109$ to $-0.308$ (epoch 29), so
single-head SCIN falls by about as much as the Archive images ($-0.159$ and $-0.109$ against $-0.150$ and
$-0.117$).""")
# ---------- 4.2 (short)
RB(r"%%POOLED", r"\paragraph{Over training.}", r"""In the five-head configuration at the last checkpoint the AUROC is below chance by the inversion rule on four of
five sets (PAD held-out $0.431$, Fitzpatrick17k $0.437$, MED-NODE $0.332$, SD-198 $0.414$; SCIN $0.507$). In
the single-head configuration it is below chance only on MED-NODE ($0.372$), the smallest set ($170$ images,
resampled by image), and not on PAD held-out ($0.490$, one of five seed intervals below $0.5$); the same holds at
the single-head best-val checkpoint. We do not apply the rule at the five-head best-val checkpoint, where
only two $\lam=2$ runs meet the gate. Whether the AUROC falls below chance therefore depends on the
configuration and the checkpoint, and for single-head it rests on MED-NODE. The pooled intervals are in
Appendix Table~\ref{tab:pooled}, and per-seed values in Appendix Figure~\ref{fig:perseed}.

""")
# ---------- 4.3
R(r"""Figure~\ref{fig:dose} adds three values of $\lam$ between $0$ and $2$; all 50 runs meet the gate. On PAD
held-out the AUROC falls""", r"""Figure~\ref{fig:dose} adds three values of $\lam$ between $0$ and $2$; all 50 runs meet the gate. This is the
intended effect of alignment on the alignment target, measured over a range of strengths of the adversary. On PAD
held-out the AUROC falls""")
R(r"""against the weight of the adversarial loss (categorical axis), last checkpoint""", r"""against the weight of the adversarial loss (the horizontal axis is categorical), last checkpoint""")
# ---------- 4.4
R(r"""Adaptation gave no target-domain benefit (Table~\ref{tab:clin}). Zero-shot six-class accuracy on PAD
held-out does not improve""", r"""Adaptation gave no target-domain benefit (Table~\ref{tab:clin}). Six-class accuracy on PAD
held-out does not improve""")
R(r"""five-head best-val checkpoint the gated runs (three and two) point the same way: ECE on PAD held-out $0.145$
and $0.548$, melanoma errors on Fitzpatrick17k $0.032$ and $0.235$ (Appendix Table~\ref{tab:clinbv}).""", r"""five-head best-val checkpoint only three $\lam=0$ and two $\lam=2$ runs meet the gate, with ECE on PAD held-out
$0.145$ and $0.548$ and melanoma errors on Fitzpatrick17k $0.032$ and $0.235$ (Appendix
Table~\ref{tab:clinbv}); the $0.235$ is one run at $0.458$ and one at $0.012$, so we draw no conclusion from it.""")
R(r"""before adaptation (AUROC $0.545$ five-head, $0.571$ single-head) and less well after it ($0.465$ and
$0.409$), and AURC rises in both configurations and at epoch 29""", r"""before adaptation (AUROC $0.545$ five-head, $0.571$ single-head) and less well after it ($0.465$ and
$0.409$; the paired change is $-0.080$, $[-0.167, 0.008]$, in the five-head configuration and $-0.162$,
$[-0.223, -0.100]$, in the single-head one), and AURC rises in both configurations and at epoch 29""")
# ---------- discussion
R(r"""sets and without falling below chance, and on held-out target patients it fell further as the weight of
the adversarial loss grew while source accuracy changed little. At the operating point, the change that
matters clinically is in the classifier:""", r"""sets and without falling below chance. At the operating point, the change that
matters clinically is in the classifier:""")
RB(r"\paragraph{Recommendations.}", r"\section{Limitations}", r"""\paragraph{Recommendations.} When a classifier trained with a domain adversary is paired with an OOD
monitor on its features, ECE and the rate of confident errors on labelled in-scope target images, the share of
those errors that the monitor accepts at its threshold, and the AUROC on external sets should be re-measured
after adaptation, at the deployed checkpoint, per seed against an unadapted model.

""")
# ---------- limitations
R(r"""Adaptation did not improve zero-shot accuracy in either configuration, and""", r"""Adaptation did not improve accuracy on the target domain in either configuration, and""")
R(r"""\item \textbf{Dermoscopic OOD sets.} For the ISIC Archive images we removed images by identifier and
challenge collection but did not check lesion identifiers or near-duplicates against ISIC~2019, and the
contributing sites are not those of the source. MILK10k could not serve as a test of semantic OOD
detection: even before adaptation the monitor did not separate its $102$ images of other diagnoses from
its $4{,}211$ images of the ISIC classes (AUROC $0.49$ to $0.59$ in the 15 gated $\lam=0$ checkpoints of 10
runs), although both differ from ISIC test (Appendix Table~\ref{tab:archive}).""", r"""\item \textbf{Dermoscopic OOD sets.} For the ISIC Archive images we removed images by identifier and
challenge collection but did not check lesion identifiers or near-duplicates against ISIC~2019, and the
contributing sites are not those of the source. MILK10k images of the ISIC classes are separated from ISIC test
about as well as the Archive images ($0.727$ to $0.746$ against $0.719$ to $0.775$ at $\lam=0$), so the monitor
also detects a change of site, and we have no semantic OOD set from the same sites as the ISIC test images.
MILK10k could not serve as a test of semantic OOD detection: even before adaptation the monitor did not
separate its $102$ images of other diagnoses from its $4{,}211$ images of the ISIC classes (AUROC $0.49$ to
$0.59$ over the $15$ checkpoints of the $\lam=0$ arms: five-head last, single-head last and epoch 29, five
seeds each; Appendix Table~\ref{tab:archive}).""")
R(r"""\item \textbf{Configuration choice.} The two configurations had the lowest domain-probe values in a
single-seed screen, and the single-head configuration, the runs at $\lam\in\{0.1,0.5,1\}$ and the dermoscopic
sets were added after the first results (Section~\ref{sec:model}).""", r"""\item \textbf{Configuration choice and checkpoints.} The two configurations had the lowest domain-probe values
in a single-seed screen on PAD held-out, an evaluation set, and the gate and screen use the ISIC test split,
which is also the negative set of every AUROC; seed 42 of the $\lam=2$ arm was in effect selected on the probe
(Section~\ref{sec:model}). The single-head configuration, the runs at $\lam\in\{0.1,0.5,1\}$ and the
dermoscopic sets were added after the first results. Four stored last checkpoints of the single-head $\lam=0$
arm are from epochs 7 and 37, for unknown reasons, and two of them, with high source accuracy and low
calibration error on PAD, make the last-checkpoint changes of ECE and melanoma errors larger than at the
matched epoch 29, which we therefore treat as the headline single-head comparison; the epochs of the
$\lam\in\{0.1,0.5,1\}$ checkpoints were not recorded.""")
R(r"""\item \textbf{Failure detection and calibration.} We evaluated only the Mahalanobis score as a filter for
the classifier's errors, on one labelled target set where the classifier is wrong on most images; MSP,
energy, DOCTOR and temperature-scaled softmax were not evaluated as failure detectors, and we did not try
temperature scaling on ISIC validation, which might reduce the ECE increase. An ISIC to MILK10k pair for
the single-head configuration and a comparison of two class mixes for the adversary were planned but not
run.""", r"""\item \textbf{Not done.} We evaluated only the Mahalanobis score as a filter for the classifier's errors,
on one labelled target set where the classifier is wrong on most images. MSP, energy, DOCTOR and
temperature-scaled softmax were not evaluated as failure detectors, and we did not try temperature scaling on
ISIC validation, which might reduce the ECE increase. We studied one operating point, the threshold that keeps
$95\%$ of source validation images, and not one at which the monitor filters more OOD images. We did not use
a semantic OOD set from the same sites as ISIC test, for example by leaving ISIC classes out of training,
or a source-only baseline. The class mix differs between the domains (nevi $50.8\%$ of ISIC~2019, $10.6\%$ of
PAD-UFES-20), and class-conditional or importance-weighted adversaries~\cite{long2018cdan,tachet2020domain} were not tried.
The only other backbone and alignment method we ran (DINOv2-S with MK-MMD) showed a smaller effect and is not
used for any claim because its probe was $0.604$ against the $0.60$ criterion (Appendix~\ref{app:notrun}).
A second domain pair for the single-head configurations was not run.""")
# ---------- conclusion
RB(r"In two single-encoder configurations whose source accuracy meets a gate set about", r"\midlacknowledgments", r"""In two single-encoder configurations whose source accuracy meets a gate about $0.03$ below an in-house
baseline, adaptation of dermoscopy to smartphone images did not improve accuracy on the smartphone images. It
made the classifier overconfident there and raised its confident melanoma errors, and a Mahalanobis
monitor that already accepted most OOD images at the $95\%$ threshold before adaptation accepted almost all of
these errors. The AUROC of the monitor also fell on non-dermoscopic sets, where part of the drop is
intended, and on dermoscopic images of other diagnoses, where it stayed above chance; part of that fall may
be a lost site cue. Whether the same holds when adaptation helps is untested.

""")
open(p,'w').write(s)
print('body ok')
