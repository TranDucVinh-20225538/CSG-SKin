import re
p='src/body.tex'; s=open(p).read()
s=s.replace(r"MILK10k dermoscopic images~\cite{milk10k} (Limitations)", r"MILK10k dermoscopic images (see Limitations)")
a=s.index('%%T4'); b=s.index(r'\section{Discussion}')
new=r"""%%C1

In the five-head configuration at the last checkpoint, calibration on ISIC test is unchanged by adaptation (ECE
$0.185$ and $0.186$), while ECE on PAD held-out rises from $0.236$ to $0.718$ (Table~\ref{tab:clin}). Zero-shot
accuracy on PAD held-out does not improve: six-class accuracy is $0.238$ and $0.223$ (paired change $-0.015$,
$[-0.060, 0.030]$) and balanced accuracy $0.313$ and $0.300$. In the single-head configuration six-class accuracy
falls from $0.303$ to $0.223$ ($-0.079$, $[-0.117, -0.042]$), and by the same amount at epoch 29 ($0.295$ to
$0.216$; $[-0.132, -0.027]$). Adaptation therefore gave no target-domain benefit in either configuration, and in the
single-head one it lowered target accuracy. We study models in which the adversary reached invariance without
improving transfer. At the five-head best-val checkpoint only three $\lam=0$ and two $\lam=2$ runs meet the gate;
in these runs balanced accuracy on PAD held-out is $0.274$ and $0.317$, and we draw no conclusion from so few runs.

The share of melanomas predicted as nevus with confidence above $0.9$ rises from $0.080$ to $0.472$ on
Fitzpatrick17k, from $0.142$ to $0.637$ on SD-198 and from $0.117$ to $0.326$ on MED-NODE (five-head, last
checkpoint; on Fitzpatrick17k the paired change is $+0.393$, $[0.309, 0.473]$, resampling melanomas). In the
single-head configuration the increase is smaller: $0.058$ to $0.227$ and $0.080$ to $0.319$ with the stored last
checkpoints, and $0.051$ to $0.104$ and $0.071$ to $0.124$ at epoch 29, where both arms are compared at the same
epoch (paired change on Fitzpatrick17k $+0.053$, $[0.015, 0.091]$). On MED-NODE at epoch 29 the interval of the
change includes zero ($+0.029$, $[-0.014, 0.071]$). The monitor does not flag these errors: in every cell of
Table~\ref{tab:clin}, pooled over seeds, between $95\%$ and $100\%$ of the confident melanoma-to-nevus errors fall
within the threshold that keeps $95\%$ of ISIC validation images. It accepted almost all melanomas already before
adaptation ($97.8\%$ on Fitzpatrick17k and $96.5\%$ on SD-198 at $\lam=0$, five-head; Appendix Table~\ref{tab:clinacc}),
more than the $95\%$ of ISIC validation images it keeps; we did not investigate why. What changes is the classifier,
which makes many more confident errors on images that the monitor accepts both before and after adaptation.

ECE on PAD held-out also rises in the single-head configuration, from $0.212$ to $0.556$ with the stored last
checkpoints and from $0.226$ to $0.506$ at epoch 29. On ISIC test the single-head ECE changes from $0.118$ to $0.173$
(last; the interval of the paired change includes zero) and from $0.158$ to $0.137$ at epoch 29. At the five-head
best-val checkpoint the gated runs show the same direction for ECE on PAD held-out and for melanoma errors, with two
and three runs (Appendix Table~\ref{tab:clinbv}).

\paragraph{Failure detection on PAD held-out.} The classifier is wrong on about three quarters of these images in both arms (Appendix Table~\ref{tab:fail}).
Even before adaptation the Mahalanobis score ranks the wrong predictions only slightly better than chance: the AUROC for detecting them is $0.545$ in the
five-head and $0.571$ in the single-head configuration, and after adaptation $0.465$ and $0.409$ (paired change $-0.080$, $[-0.167, 0.008]$, and $-0.162$,
$[-0.223, -0.100]$). The paired change in AURC at the last checkpoint is $+0.120$ ($[0.069, 0.171]$) in the five-head and $+0.197$ ($[0.124, 0.269]$) in
the single-head configuration; at single-head epoch 29 AURC rises from $0.623$ to $0.804$. The score is a weak filter for the classifier's errors that
gets worse. The share of accepted images that are confident errors rises from $0.034$ to $0.659$ in the five-head configuration % ledger-ok:R3-fail-five_head-last-0
(paired change $+0.625$, $[0.598, 0.651]$) and from $0.038$ to $0.271$ in the single-head one ($+0.232$, $[0.150, 0.314]$).

\paragraph{Acceptance at one threshold.} At the threshold that keeps $95\%$ of ISIC validation images, the five-head monitor at the last checkpoint accepts
$0.918$ to $0.991$ of the images of the five OOD sets at $\lam=0$ and $0.954$ to $0.999$ at $\lam=2$, against $0.947$ and $0.946$ of ISIC test images
(Appendix Table~\ref{tab:accept}). It is weak at this operating point even before adaptation, although its AUROC on PAD held-out is $0.822$, and the paired
increases are small ($+0.025$ to $+0.036$ on Fitzpatrick17k, SD-198 and SCIN).

"""
s=s[:a]+new+s[b:]
open(p,'w').write(s); print('ok')
