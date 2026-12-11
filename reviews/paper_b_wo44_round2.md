# MIDL 2027 full-paper review — Paper B (round 2)

**Title:** "Domain-Adversarial Training Can Degrade a Feature-Space Out-of-Distribution Monitor in Skin Lesion Classification"

**Basis of review:** the submitted PDF only (`paper/midl_v2/paper_b.pdf`, 35 pages). Page numbers below are the printed page numbers of the PDF.

---

## 1. Summary of the paper

The paper asks whether domain-adversarial training (DANN, gradient reversal), applied to align ISIC 2019 dermoscopy (labelled source) to PAD-UFES-20 smartphone photographs (unlabelled target), harms a Mahalanobis out-of-distribution (OOD) monitor that reads the same 16-dimensional latent as the classifier. Two single-encoder EfficientNet-B3 configurations ("five-head": a bank of five domain heads with a floored reversal schedule; "single-head": one linear head with the Ganin schedule) are trained with five seeds at λ_adv = 0 and 2 (plus 30 runs at λ_adv ∈ {0.1, 0.5, 1}). Models are kept only if ISIC test balanced accuracy is ≥ 0.528 (an "accuracy gate" 0.03 below an in-house ERM baseline). The monitor is evaluated on held-out PAD-UFES-20 patients, four external non-dermoscopic sets (MED-NODE, Fitzpatrick17k, SD-198, SCIN) and 2,411 ISIC Archive dermoscopic images of diagnoses outside the eight ISIC classes. Adaptation lowers Mahalanobis AUROC on every set (e.g. PAD held-out 0.822 → 0.431 five-head; ISIC Archive 0.719 → 0.631), the drop on PAD held-out grows monotonically with λ_adv at roughly constant source accuracy, and some cells fall below chance. The authors acknowledge that part of the drop is the intended effect of alignment, that adaptation never improved target accuracy, and that at the 95%-TPR operating point the unadapted monitor already accepts 92–99% of OOD images; they locate the clinically relevant harm in the classifier (ECE on PAD held-out 0.236 → 0.718; confident melanoma→nevus errors 8.0% → 47.2% on Fitzpatrick17k and 14.2% → 63.7% on SD-198, five-head), almost all of which the monitor accepts. A large appendix (20 pages, 23 tables) gives per-seed values, scorer variants, label-space splits, below-gate models and a configuration screen.

## 2. Scores

| item | score |
|---|---|
| Overall (MIDL 1–5: 1 strong reject, 2 weak reject, 3 borderline, 4 weak accept, 5 strong accept) | **2 — weak reject** |
| Equivalent /10 | **4 / 10** |
| Confidence (1–5) | **4 — confident; I checked the numbers carefully but did not re-run anything** |
| Recommendation | **Reject in current form: the main text is ~14 pages against an 8-page limit and the paper is not anonymised; scientifically, the evidence that the AUROC drop goes "beyond construction" is weak and the operating-point consequence is mostly a known DANN calibration effect.** |

Sub-scores (1–5): originality 3, technical soundness 3, clarity 2, reproducibility 3, clinical relevance 2, honesty of limitations 4.

Note: if the page limit and anonymity violations are enforced at desk level the paper would not reach review; the score above is for the scientific content assuming they are fixed.

## 3. Strengths

1. **A relevant, under-studied interaction.** Pairing a domain-adapted classifier with a feature-space OOD monitor is a realistic deployment pattern, and the question of whether alignment removes the monitor's signal is worth asking. The framing via full-spectrum OOD detection (p. 2, Section 1) is appropriate.
2. **Careful experimental hygiene.** Lesion-/patient-disjoint splits, paired comparisons with the same seed, five seeds per arm, grouped bootstrap resampling units (lesion, patient, near-duplicate cluster, case), and explicit gate counts in every table.
3. **Unusually candid limitations and analysis-choice disclosure.** The paper says which elements were post hoc (Section 3.2, p. 6: single-head configuration, λ sweep, dermoscopic sets, inversion rule and last-checkpoint choice), reports the unresolved checkpoint anomaly, and admits that adaptation never helped target accuracy.
4. **Robustness across scorers and feature spaces.** The drop holds for k-NN, cosine, MSP, energy, relative Mahalanobis and Mahalanobis on the 1536-d backbone features (Tables 18, 23), which argues against a 16-d-latent artefact.
5. **Dose–response.** The monotone fall of PAD held-out AUROC across five λ_adv values at nearly constant source accuracy (Figure 1, Table 26) is clean, and per-run values are given (Table 29).
6. **Operating-point analysis.** Reporting acceptance at a concrete threshold (Tables 21, 24) and showing that the monitor was already permissive before adaptation is honest and more useful than AUROC alone.
7. **Internal arithmetic is largely sound.** I recomputed the seed means of Tables 2, 8, 26 from the per-run Tables 11–15 and 29, the counts of Table 24 from the rates of Table 6, the paired t-interval for five-head PAD held-out (Table 4), and the in-scope shares of Table 1 from Table 19; all agree to rounding. The exceptions are listed in Section 6-D.

## 4. Weaknesses (most serious first)

**W1. Format: main text far over the page limit, and the submission is not anonymised.**
The main text (Sections 1–7) runs from p. 1 to p. 14; Acknowledgments start on p. 15. Recent MIDL full-paper calls allow 8 pages excluding references, acknowledgments and appendix, so this is roughly 6 pages over. The PDF also shows author names, emails, affiliation, a corresponding-author footnote and a CC-BY copyright line (p. 1), Acknowledgments (p. 15), and first-person self-citation of a paper under review at the same venue ("In earlier work we showed …" and "(Tran and Huynh, 2027)", p. 3; again p. 34; reference list p. 17 "Under review at MIDL 2027"). MIDL full papers are reviewed double-blind. Either issue alone risks desk rejection.
*Fixable by rewriting/reformatting alone* (but the cut is large: roughly 40% of the main text must move to the appendix or be removed).

**W2. The evidence that the AUROC drop goes "beyond construction" is weak.**
The paper's own argument (p. 2) is that a drop on PAD held-out is expected because DANN is trained to make those images look like the source, and the full-spectrum view says covariate-shifted in-class images *should* be accepted. Three lines of evidence are offered to go beyond this; none is convincing:
- (a) *λ_adv dependence on PAD held-out* (Contribution 2, Section 4.3, Figure 1): a stronger adversary aligning the target more strongly is exactly the construction effect, measured on the alignment target itself. Under the full-spectrum view this is the desired outcome, not harm.
- (b) *ISIC Archive "other diagnoses"* (Table 3): the set shares modality but not sites; lesion IDs and near-duplicates were not checked (p. 4). Table 27 (p. 31) shows that MILK10k images *of the ISIC classes* are separated from ISIC test at AUROC 0.727–0.746 at λ_adv = 0, about the same as the ISIC Archive other-diagnoses set (0.719–0.775). So the monitor detects dermoscopic site/acquisition shift as well as it detects the "semantic" ISIC Archive set, and the drop on the latter may be loss of a site cue rather than of semantic separation. The paper rejects MILK10k as a semantic test for exactly this reason (p. 14) but does not apply the same reasoning to the ISIC Archive set.
- (c) The other dermoscopic semantic sets point the other way for the five-head configuration: scars Δ = +0.004 [−0.017, 0.026] and MILK10k other diagnoses Δ = −0.031 [−0.067, 0.004] (Table 27). These are in the appendix only and not mentioned in Section 4.1.
- (d) On Fitzpatrick17k/SD-198/SCIN the authors themselves say semantic loss cannot be separated from loss of a modality cue (p. 9).
A clean test needs semantic OOD drawn from the *same sites and acquisition* as ISIC test, e.g. leave one or two ISIC classes out of training (e.g. DF, VASC) and use them as semantic OOD, or a site-matched covariate control for the ISIC Archive set.
*Needs new experiments* (the reframing part, i.e. not presenting (a) as beyond-construction evidence, can be done by rewriting).

**W3. The headline (monitor degradation) has little operating-point consequence; the practical harm is classifier miscalibration, which is largely known.**
At the 95%-TPR threshold the unadapted five-head monitor already accepts 0.918–0.991 of every OOD set and 97.8%/96.5% of melanomas (p. 12; Tables 10, 21), and adaptation raises acceptance by only +0.025 to +0.036. The authors say so ("the AUROC drop is therefore a change in ranking"). The harm that matters (ECE and confident melanoma→nevus errors) is a classifier effect; overconfidence under adversarial alignment and shift is documented (Wang et al. 2020; Ovadia et al. 2019, both cited). The title and abstract still lead with "degrade a … monitor". Moreover, since adaptation never improved target accuracy (Table 6), nobody would deploy these adapted models, which weakens the clinical relevance of the comparison. No temperature-scaling or recalibration baseline is reported (acknowledged, p. 13), and no operating point at which the monitor actually filters is studied (e.g. FPR at 80% TPR, or a threshold set on a small OOD validation set).
*Partly rewriting* (reframe title/abstract/contributions around the classifier-plus-permissive-monitor finding); *partly new experiments* (temperature scaling; a second operating point).

**W4. Narrow, weak setting; generality unknown.**
One source, one target, one backbone, a 16-d batch-normalised latent at 224 px, and eight-class balanced accuracy of only 0.56–0.60 (p. 6, p. 13). The λ_adv = 0 arms (0.574, 0.603) differ from the "standard ERM" reference (0.558), so the unadapted model is not standard ERM. Adaptation never helped. The only other backbone/alignment method tried (DINOv2-S + MK-MMD, Appendix H, p. 35) shows a far smaller PAD held-out effect (0.591 → 0.540) and was excluded because its probe was 0.604 against a 0.60 criterion. A borderline, post hoc exclusion of the one experiment with a much weaker effect is a concern.
*Needs new experiments* (a stronger classifier and/or a setting where DANN improves target accuracy; a second pair or method).

**W5. Checkpoint integrity issue that feeds the main tables.**
For single-head λ_adv = 0, the stored "last" checkpoints of seeds 42, 52, 62, 72 are from epochs 37, 37, 7 and 7, cause unknown (p. 6; Table 13), and for λ_adv ∈ {0.1, 0.5, 1} the epoch "was not recorded" (p. 6). These checkpoints enter Table 2, Table 4, Table 6, Table 18, Figure 1, Table 26 and the "last" rows used throughout. The two epoch-7 baselines have the highest accuracy (0.628, 0.631), the lowest PAD ECE (0.090, 0.117) and zero confident melanoma errors (Table 16), so they inflate the single-head "last" deltas for ECE and MEL→NV. Epoch 29 is a partial remedy but is not consistently primary (the abstract mixes it in; Tables 2 and 5 do not show it). For the unrecorded intermediate-λ runs a similar problem cannot be excluded, which affects the monotonicity claim. This belongs in Limitations, not only in Methods.
*Needs re-runs/re-evaluation* (cheap: re-train the four seeds or adopt a fixed epoch as primary throughout; log epochs for the λ sweep).

**W6. Analysis flexibility and selection effects.**
Configurations were screened by the lowest domain probe, i.e. the strongest alignment, computed on PAD held-out, which is also an evaluation set (p. 6). Selecting for maximal alignment selects for the largest monitor degradation. The single-head configuration, the λ sweep and the dermoscopic sets were added after the first OOD results (p. 6). The accuracy gate and the screen both use **ISIC test** balanced accuracy, and ISIC test is also the negative set of every AUROC. Appendix A (p. 18) says screen runs are separate trainings, yet C07 (probe 0.511, ID 0.584; Table 7) matches the single-head λ_adv = 2 seed-42 run exactly (Table 13: 0.511, 0.584), and C09's ID 0.557 equals the five-head seed-42 run (Table 11). If screen runs were reused, seed 42 of each arm was selected on an evaluation set. The disclosure is honest, but the inferential weight placed on the inversion rule and on single-configuration claims should be reduced accordingly.
*Mostly rewriting* (clarify, demote); a small pre-specified confirmatory replication would *need new runs*.

**W7. Statistical reporting is complex and in places inconsistent.**
Five seeds only. Two interval families (pooled bootstrap that "resamples the scores of all five seeds jointly", and seed t-intervals) are mixed, and the pooled bootstrap is not precisely defined. MED-NODE (170 images) and SD-198 are resampled per image, so their intervals are too narrow, yet MED-NODE carries several inversion calls. The five-head best-val cells are handled inconsistently: Table 4 reports seed 72 only, without an interval, whereas Tables 20–22 report paired Δ with t-intervals for the same 3/5 vs 2/5 gated cells. Table 22's five-head best-val values cannot be gated-run means (see D2). Table 5 marks a five-head best-val cell as inverted although the text says the rule is not applied there (see D1).
*Rewriting and recomputation of existing outputs*; no new training needed.

**W8. The inversion (below-chance) results get more emphasis than they deserve.**
Section 4.2 and Table 5 are devoted to below-chance AUROC, but whether it occurs depends on configuration and checkpoint, the single-head calls rest on MED-NODE alone, and given W3 a below-chance AUROC at a threshold where nearly everything is accepted has little practical meaning.
*Rewriting* (move to the appendix, keep one sentence).

**W9. No mechanism, and the class-mix (label-shift) confound is unresolved.**
Nevi are 50.8% of ISIC and 10.6% of PAD-UFES-20 (p. 3). Marginal alignment under label shift is known to distort features (Zhao et al. 2019; Tachet des Combes et al. 2020), and the cited remedies (CDAN, IWDAN) were not tried. The class-mix experiments used below-gate dual-encoder models and were inconclusive (Appendix F). Section 5 is descriptive (effective rank, median distances) and explicitly does not explain the drop.
*Needs new experiments* (one class-conditional or importance-weighted adversary would show whether the effect is intrinsic to alignment or to label-shift-induced misalignment).

**W10. Readability.**
The paper is extremely dense: an abstract with about 25 numbers, many invented labels (accuracy gate, probe criterion, floored schedule, inversion rule, best-val, five-head/single-head, recipe A/B), six tables in the main text with tiny-font intervals, and heavy repetition (see E). A reader has to work hard to extract the three findings.
*Rewriting alone.*

## 5. Questions for the authors

1. In the λ_adv = 0 arm, are the 16 PAD-UFES-20 images per batch forwarded through the network? If so, BatchNorm running statistics (backbone and latent BN) are computed on mixed ISIC + PAD batches, so the "unadapted" model is not source-only. Please state this and, if possible, report a pure source-only ERM baseline.
2. Were the screen runs C07 and C09 reused as the seed-42 runs of the five-seed experiments (Table 7 vs Tables 11 and 13)? If not, how do C07 and the single-head λ_adv = 2 seed-42 run have identical probe (0.511) and balanced accuracy (0.584)?
3. What caused the single-head λ_adv = 0 "last" checkpoints at epochs 7 and 37? Can you re-train these four seeds, and can you recover the epochs of the λ_adv ∈ {0.1, 0.5, 1} checkpoints?
4. How were the five-head best-val rows of Table 22 computed? With the gated means of Table 2 (Fitzpatrick17k 0.823 / 0.530, SD-198 0.827 / 0.497), the in/out values of Table 22 are arithmetically impossible (see D2).
5. How are the paired t-intervals for five-head best-val in Tables 20–22 computed when only 3 and 2 runs meet the gate, and only seed 72 meets it in both arms?
6. Can you add a semantic-OOD set from the same sites as ISIC test, e.g. hold out one or two ISIC classes during training, so that semantic and site/acquisition shift are separated?
7. For the ISIC Archive set, what are its contributing sites, and what AUROC does the unadapted monitor give on ISIC Archive images of the *eight ISIC classes* from the same sites (the analogue of the MILK10k in-class control)?
8. Why are the accuracy gate and the configuration screen computed on the ISIC **test** set rather than on validation, given that ISIC test is also the AUROC negative set?
9. Does temperature scaling on ISIC validation remove the ECE and confident-melanoma-error increase? Does a monitor fit on a separate, non-adapted encoder avoid the problem?
10. Does the effect persist in a setting where adaptation improves target accuracy (e.g. a higher-resolution model, CDAN or IWDAN)?
11. Section 3.2/Appendix A: what is the "probe's seed-to-seed spread" used to call 0.511 and 0.512 equivalent?
12. Please define the pooled bootstrap precisely: in each draw, are images resampled once and the AUROC computed on the concatenated scores of the five seeds, or are five per-seed AUROCs averaged?
13. Limitations (p. 14): which are the "15 gated λ_adv = 0 checkpoints of 10 runs" behind the MILK10k in-vs-out AUROC of 0.49–0.59, and where is that comparison tabulated? Table 27 only gives each MILK10k subset against ISIC test.
14. Why use two different acceptance thresholds (95% of ISIC validation vs 95% of ISIC test; Section 3.3, Tables 9, 10)?
15. What data augmentation, input normalisation and pretrained weights were used? These are not stated.

## 6. Concrete, location-specific fixes

### A. Abstract, introduction, claims

- **A1 (p. 1, Abstract).** The single-head ISIC Archive result is quoted at epoch 29 (0.775 → 0.659), while the main analysis is the last checkpoint (0.767 → 0.617, Table 3). The single-head ECE (0.226 → 0.506) and melanoma rates (5.1% → 10.4%, 7.1% → 12.4%) are also epoch-29 values but are not labelled as such. Either make epoch 29 the primary single-head checkpoint everywhere (justifiable given W5) or quote last-checkpoint values, and label every pair with configuration and checkpoint.
- **A2 (p. 1, Abstract).** "source balanced accuracy stays between 0.56 and 0.57" holds for five-head only (0.558–0.574, Table 26). For single-head it is 0.576–0.603. Say "five-head" or give both ranges.
- **A3 (p. 1, Title/Abstract).** Reframe around the operating-point finding: adversarial alignment produced no target gain, made the classifier overconfident with more confident melanoma errors, and a Mahalanobis monitor that was already permissive at 95% TPR accepted those errors, while the ranking-level AUROC fell. Cut the abstract to about six numbers.
- **A4 (p. 2, Section 1, para. 3).** "Evidence that goes beyond this construction comes from three sources: … the dependence of the drop on the weight of the adversarial loss …" The λ-dependence is measured on PAD held-out, the alignment target, so it is not beyond construction (W2a). Remove it from this list or restate it as dose–response of the intended effect.
- **A5 (p. 2, Contribution 1; p. 8–9, Section 4.1; p. 14, Conclusion).** "On the five non-dermoscopic test sets … it falls more" / "The drop is smaller than on the other OOD sets" / "and more on five non-dermoscopic test sets". This is false for single-head SCIN: −0.159 vs −0.150 at the last checkpoint (about equal) and −0.109 vs −0.117 at epoch 29 (smaller than on ISIC Archive) (Tables 3, 4). Qualify.
- **A6 (p. 2, Contribution 1).** "domain-adversarial training lowers the Mahalanobis AUROC in two gated single-encoder configurations" on dermoscopic images of other diagnoses. Add that two further dermoscopic semantic sets (scars, MILK10k other diagnoses) show no significant five-head drop (Table 27), and that the ISIC Archive set differs in site (W2b).
- **A7 (p. 2, Contribution 3).** Cite Wang et al. (2020) and Ovadia et al. (2019) at this point and state what is new beyond known DANN miscalibration, namely that the feature-space monitor does not catch it.
- **A8 (p. 2, Section 1, para. 4).** "a gate set about 0.03 below an in-house baseline": give the numbers (0.528 vs 0.558) and say the gate is computed on ISIC test (or move it to validation, B1).
- **A9 (p. 12, Section 5, para. 1).** "on held-out target patients it fell further as the weight of the adversarial loss grew": this is the intended effect (see A4). Rephrase.
- **A10 (p. 13, Recommendations).** Reasonable but generic. Shorten to one sentence and drop the disclaimer about Su et al. and Zhang, which invites the question of why they were cited in the introduction.

### B. Methods and reproducibility

- **B1 (p. 6, "Accuracy gate"; p. 18, Appendix A).** Gate and screen use ISIC test balanced accuracy, and ISIC test is also the AUROC negative set. Use validation, or state and justify the choice in Limitations.
- **B2 (p. 6, "Checkpoints").** Move the checkpoint anomaly into Limitations (p. 13–14). Re-train or exclude the four single-head λ_adv = 0 seeds, or make epoch 29 the primary single-head checkpoint in all tables and Figure 1. Report the epochs of the λ_adv ∈ {0.1, 0.5, 1} checkpoints.
- **B3 (p. 5, Section 3.2, "λ_adv = 0 (no adversary; the same network and data stream)").** State whether PAD images are forwarded, and therefore affect BatchNorm statistics, in the λ_adv = 0 arm (Q1).
- **B4 (p. 5, five-head bullet).** Specify which head is re-initialised every 500 steps (random, oldest, best?), hidden-layer widths, the learning rate of the five "inner" head-only updates, and whether the reversal multiplier α_t also scales the heads' loss.
- **B5 (p. 5, Section 3.2).** Add data augmentation, input normalisation, pretrained weights (ImageNet?), image-size pipeline for training vs evaluation, and hardware/run time.
- **B6 (p. 7, "Intervals and the inversion rule"; p. 34, Appendix G).** Give the pooled-bootstrap algorithm precisely (Q12).
- **B7 (p. 7, "OOD monitor").** The covariance regularisation (10⁻³ I) is only stated in Appendix D (p. 26) and the Table 23 caption (p. 28). Move it to Section 3.3.
- **B8 (p. 7, "Calibration and melanoma errors").** Two thresholds (95% of ISIC validation vs 95% of ISIC test) serve no clear purpose and confuse Tables 9, 10 vs 21. Use one.
- **B9 (p. 4, "Dermoscopic images of other diagnoses").** List diagnoses with counts and contributing sites (appendix). Run the same lesion-ID plus perceptual-hash de-duplication already used for MILK10k (p. 30).
- **B10 (p. 6, "How the configurations were chosen"; p. 18, Appendix A).** State whether the seed-42 runs are the screen runs (Q2) and quantify the "probe's seed-to-seed spread".
- **B11 (p. 7, "Failure detection").** "Confident" uses the eight-class MSP while "wrong" uses the argmax over six PAD classes. Justify or align.
- **B12 (p. 3, Fitzpatrick17k).** The usable subset is 3,887 of 16,577 images from a single atlas. State how this subset differs in class/skin-type composition from the full dataset.
- **B13 (p. 5, "Code … will be released upon acceptance").** Provide an anonymised code link for review.

### C. Terminology and definitions

- **C1 (p. 5, Section 3.2).** "Five-head" vs "single-head" names hide three other differences (reversal schedule, classifier learning rate, class weighting). Rename (e.g. "Config A: head bank + floored schedule + recipe A") or put the full contrast in a small table, and stop attributing differences to the number of heads (p. 13 already concedes the confound).
- **C2 (p. 1, Abstract; p. 7, Section 3.3; p. 11, Table 6; p. 11–12, Section 4.4).** "Zero-shot accuracy": the adapted model saw the target images without labels, so this is not zero-shot. Use "target accuracy without target labels".
- **C3 (p. 1, Abstract; p. 2, Section 1; p. 4, Table 1).** "four external datasets" while the ISIC Archive set (and MILK10k, scars) are also external. Say "four external non-dermoscopic sets and one external dermoscopic set".
- **C4 (Tables 2, 4, 6, 26; Sections 3–4).** "Source", "ID", "in-distribution" and "ISIC test" are used interchangeably for the same balanced accuracy. Pick one.
- **C5 (p. 4, Table 1 "in-scope"; p. 9 "inside the ISIC classes"; p. 27, Table 22 "in"/"out").** Unify.
- **C6 (Tables 2–5, Section 4).** PAD held-out is treated as an "OOD set" with OOD as the positive class, but the paper's own full-spectrum framing calls it covariate-shifted in-class data that should be accepted. Label it consistently (e.g. "covariate-shifted target") and do not count its acceptance as monitor failure.
- **C7 (p. 7, "inverted"/"inversion rule").** Use the plain "below-chance AUROC (pooled CI < 0.5 and ≥ 3/5 seed CIs < 0.5)".
- **C8 (throughout).** Too many coined labels: accuracy gate, gated, probe criterion, floored schedule, best-val, held-out domain probe vs "standard probe" (p. 35), recipe A/B. Define them once in one table or drop the ones that are not needed.
- **C9 (p. 7).** Define "accepts" once (score at or below the 95%-TPR threshold) and then use "the 95%-TPR threshold" instead of repeating the full phrase.

### D. Results, tables and statistics consistency

- **D1 (p. 10, Table 5; p. 9, Section 4.2; p. 8, Table 2 caption).** Table 5 marks five-head best-val MED-NODE "(4)∗" as inverted, but Section 4.2 says "At the five-head best-val checkpoint we do not apply the rule" and the Table 2 caption says "the inversion rule is not applied". The footnote "§ All five runs, … not used for claims" has no § anchor in the table body. Remove the ∗ and attach § to the five-head best-val row.
- **D2 (p. 27, Table 22, five-head best-val rows).** AUROC with a union positive set is the size-weighted average of the subset AUROCs. With Table 2's gated means (Fitzpatrick17k 0.823 at λ_adv = 0, 0.530 at λ_adv = 2; SD-198 0.827, 0.497) and the subset sizes in the Table 22 caption, the implied AUROC of the 60 ambiguous Fitzpatrick17k images at λ_adv = 0 is ≈ 0.01, and at λ_adv = 2 it is negative for both Fitzpatrick17k and SD-198, which is impossible. The values are instead consistent with all-five-run means (Table 12: Fitzpatrick17k 0.835 / 0.571, SD-198 0.832 / 0.534), which give plausible ambiguous-subset AUROCs. Either the "gate 3/5, 2/5" labels are wrong or the values are. Fix and check Tables 20 and 21 best-val rows the same way.
- **D3 (p. 8, Section 4.1, first sentence).** "All ten runs of each configuration meet the accuracy gate at the last checkpoint and at epoch 29 (Table 2)". Table 2 has no epoch-29 rows, and there is no five-head epoch-29 analysis at all (epoch-29 checkpoints exist only for single-head, p. 6). Correct to "single-head at epoch 29 (Table 8)".
- **D4 (p. 6, "Checkpoints": "the main tables show both").** Table 2 and Table 5 do not show single-head epoch 29. Add epoch-29 rows (AUROC per set with intervals and the inversion check), or change the sentence.
- **D5 (p. 1; p. 2; p. 8–9; p. 14).** "Falls more" on non-dermoscopic sets is contradicted by single-head SCIN (see A5).
- **D6 (p. 1, Abstract vs Table 3, p. 8).** Checkpoint mixing for single-head (see A1).
- **D7 (p. 10, Section 4.3; p. 11, Figure 1).** The single-head λ_adv = 0 point mixes epochs 7, 7, 37, 37, 39 while λ_adv = 2 is epoch 39 and λ_adv ∈ {0.1, 0.5, 1} is unknown. The monotonicity claim ("falls at each step in both configurations") should be shown at a common, recorded epoch.
- **D8 (p. 11, Table 6; p. 23, Table 16).** The single-head "last" ΔECE (+0.344) and ΔMEL→NV (+0.169, +0.239) are inflated by the two epoch-7 baselines (PAD ECE 0.090 and 0.117; MEL→NV 0.000 on both sets). Report without those seeds or at epoch 29 only.
- **D9 (p. 12, Section 4.4, "At the five-head best-val checkpoint the gated runs … point the same way: … melanoma errors on Fitzpatrick17k 0.032 and 0.235").** The λ_adv = 2 gated mean of 0.235 is one seed at 0.458 (seed 72) and one at 0.012 (seed 82) (Table 16). "Point the same way" overstates two runs, one of which shows no effect. Say so or drop it.
- **D10 (p. 12, "Failure detection on PAD held-out": "less well after it (0.465 and 0.409)").** The five-head Δ mis-AUROC is −0.080 [−0.167, 0.008] (Table 20, p. 26), so the interval includes zero. Qualify.
- **D11 (p. 8, Table 4, five-head best-val‡ vs p. 26–27, Tables 20–22).** Table 4 gives only seed 72's single difference without interval, while Tables 20–22 give Δ with t-intervals for the same 3/5, 2/5 cell. Use one convention.
- **D12 (p. 31, Table 27 vs p. 8–9, Section 4.1).** The scars (five-head Δ +0.004) and MILK10k other-diagnoses (five-head Δ −0.031, interval includes 0) results contradict the uniform "lower in both configurations" message for dermoscopic semantic OOD and are not mentioned in the main text. Report them in Section 4.1.
- **D13 (p. 14, Limitations, "AUROC 0.49 to 0.59 in the 15 gated λ_adv = 0 checkpoints of 10 runs … (Appendix Table 27)").** Table 27 does not contain an in-vs-other MILK10k AUROC, and "15 checkpoints of 10 runs" is undefined. Add the table or fix the reference.
- **D14 (p. 19, Table 8, column n<0.5).** Entries like "2/5" read as "2 of 5 seeds" but mean "2 on PAD held-out / 5 on MED-NODE". Split into two columns.
- **D15 (p. 10, Table 4, single-head epoch 29, ID column).** "0.005" vs "+0.005" in the text (p. 9). Use signed values consistently.
- **D16 (p. 18, Appendix A vs Table 7, Table 11, Table 13).** "The screen runs are trainings separate from the five-seed runs" conflicts with the identical C07/seed-42 numbers (see Q2, W6). Reconcile.
- **D17 (p. 20, Table 10 caption; p. 23, Table 16 caption).** "single-head balanced accuracy is in Table 6": Table 6 gives only seed means, and per-run single-head balanced accuracy is missing ("–" in Table 16). Add the per-run values.
- **D18 (p. 3, Section 3.1, vs Table 1).** Minor: Table 1 lists PAD held-out as "covariate shift, internal" while Section 4 treats it as an OOD-positive set. See C6.
- Checked and consistent (no action): Table 2 means vs Tables 11, 13, 12 (gated subsets); Table 8 vs Table 15; Table 26 vs Table 29; Table 24 counts vs Table 6 rates; Table 17 weighted rates vs Table 6; Table 19 totals vs Table 1 shares; abstract ECE/MEL/accuracy numbers vs Table 6; Section 3.2 gate margins (0.046, 0.075); Table 4 five-head PAD Δ and t-interval.

### E. Writing and style

- **E1 (repetition).** Phrases repeated almost verbatim:
  - "where the modality does not change" / "which share the modality of the source": p. 1, p. 2 (twice), p. 8, p. 12.
  - "part of the drop is intended / expected by construction": p. 1, p. 2, p. 9, p. 12, p. 13, p. 14.
  - "no gain / did not improve zero-shot accuracy": p. 1, p. 2 (twice), p. 11, p. 13, p. 14.
  - "at the threshold that keeps 95% of ISIC validation images": more than ten times; define once.
  - "the same images in every run": p. 7, Tables 6, 10, 16, 17.
  - "does not exclude a loss larger than 0.03 / the gate margin": p. 2, p. 9.
  - "We did not find the cause": p. 6, p. 35.
  - "describe the features and do not explain": p. 13, p. 35.
  Say each once, in Methods or Discussion.
- **E2 (p. 1, Abstract).** Reads as a list of number pairs. Restructure: problem, design, three findings with at most two numbers each, implication.
- **E3 (p. 9, Section 4.1, "The drop is not specific to Mahalanobis distance on z: …").** A 60-word sentence listing six scorers with an exception. Split it, or give a single summary (eight scorer/feature-space variants × five sets × two configurations: all 80 paired changes negative, 79 intervals exclude zero; Tables 18, 23).
- **E4 (p. 14, Limitations, "were planned but not run").** Remove, or rephrase as future work.
- **E5 (p. 9, Section 4.2, "Seeds differ considerably at λ_adv = 2").** Quantify (e.g. per-seed PAD range 0.405–0.525, single-head).
- **E6 (p. 11, Figure 1 axis labels "λ_adv (categorical axis)").** Move "categorical" to the caption.
- **E7 (p. 2, Section 1, para. 1).** The citations of Su et al. and Zhang as evidence that DANN "continues to be used" in MIDL, followed by "We do not claim … are affected" (p. 13), reads defensively. One sentence is enough.
- **E8 (p. 5, five-head bullet).** "(inner steps)" is a dangling label. Remove or define.

### F. Figures, layout and page limit

- **F1 (pp. 1–14).** Main text is about 14 pages (Conclusion ends p. 14; Acknowledgments p. 15) against an 8-page limit. Suggested cuts: merge Tables 2 and 3 into one compact AUROC table (last checkpoint, plus single-head epoch 29); move Table 4 (paired Δ) and Table 5 (inversion intervals) to the appendix and summarise them in one sentence each; shorten Section 3.2 "Checkpoints" and "How the configurations were chosen" to two sentences each plus an appendix pointer; condense Related Work (p. 3) to one paragraph; turn Limitations (pp. 13–14) into one paragraph; cut the latent-space paragraph (p. 13) to two sentences.
- **F2 (p. 1, p. 3, p. 15, p. 17, p. 34).** Anonymise: author block, emails, affiliation, corresponding-author footnote, copyright line (p. 1); "In earlier work we showed" (p. 3), which should be third person ("Tran and Huynh (2027) showed" → "Anonymous (2027)"); Acknowledgments (p. 15); the reference marked "Under review at MIDL 2027" (p. 17); Appendix F self-reference (p. 34).
- **F3 (p. 10, Table 5).** Orphan § footnote; spurious ∗ on five-head best-val MED-NODE (see D1).
- **F4 (p. 11, Figure 1).** The dual y-axes (AUROC 0.3–0.85 left, balanced accuracy 0.45–0.70 right) make the visual flatness of the ID line depend on axis choice. The chance line at 0.5 also sits next to the right-axis 0.50 tick. Plot ID accuracy in a separate small panel, add seed-interval error bars to both, and mark the single-head λ_adv = 0 point as "mixed epochs".
- **F5 (p. 8, Table 2).** Add single-head epoch-29 rows (promised on p. 6). The five-head best-val‡ rows with 3/5 and 2/5 runs should be moved out of the main table.
- **F6 (pp. 8, 10, 11, Tables 2, 4, 6).** Interval rows are set in a very small font and are hard to read in print. Fewer columns, or move intervals to the appendix and keep point estimates plus a significance marker.
- **F7 (p. 30, Figure 2).** The hollow markers for below-gate runs in panel (c) are small but present. In panels (a, b) the λ_adv = 0 "last" points of two seeds are epoch-7 checkpoints plotted to the right of epoch 29, which is misleading on an epoch axis. Mark them or drop them.
- **F8 (p. 4, Table 1).** Add rows for MILK10k and the ISIC 2019 challenge scars, since both are reported (Table 27).
- **F9 (pp. 18–35, Appendix).** 23 tables across 18 pages. Consolidate (e.g. merge Tables 11, 13, 29; merge Tables 20 and 25; merge Tables 9, 10, 16) so the supplementary material is navigable.

## 7. Minimum changes that would most raise my score

1. **Meet the format rules:** cut the main text to 8 pages and anonymise the submission (W1, F1, F2). Without this the paper cannot be accepted.
2. **Add one clean semantic-OOD test that shares site and acquisition with ISIC test** (e.g. leave-one-or-two-classes-out training), or a site-matched covariate control for the ISIC Archive set. Present the PAD held-out and λ_adv results as the intended alignment effect, not as evidence beyond construction (W2, A4).
3. **Resolve the checkpoint anomaly:** re-train the four single-head λ_adv = 0 seeds (or adopt a fixed, recorded epoch as primary everywhere) and record the epochs of the λ sweep; update Tables 2, 4, 6 and Figure 1 (W5, D7, D8).
4. **Reframe the title, abstract and contributions around the operating-point finding** (overconfident classifier plus already-permissive monitor). Add a temperature-scaling baseline and one operating point at which the monitor actually filters (W3, A3).
5. **Fix the concrete inconsistencies:** Table 5 inversion marks and orphan footnote (D1), Table 22 best-val values (D2), the epoch-29 statements (D3, D4), "falls more" (A5/D5), and report the null dermoscopic results of Table 27 in the main text (D12).
6. *(Would move me to accept if the above are done)*: one additional setting in which adaptation improves target accuracy, e.g. a stronger or higher-resolution classifier or a class-conditional adversary (CDAN/IWDAN), showing whether the monitor harm persists (W4, W9).
