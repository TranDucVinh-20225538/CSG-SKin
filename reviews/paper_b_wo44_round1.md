# MIDL 2027 Review — Paper B, round 1

**Paper:** "Domain-Adversarial Training Can Degrade a Feature-Space Out-of-Distribution Monitor in Skin Lesion Classification"
**Track:** Clinical Translation & Validation (full paper, 14-page main-text limit, single-blind)
**Source reviewed:** `paper/midl_v2/paper_b.pdf` only (35 pages: main text pp. 1–14, references pp. 15–18, appendices A–H pp. 18–35). Figures were viewed as rendered pages.

---

## Summary

The paper asks whether domain-adversarial training (DANN), used to align ISIC 2019 dermoscopy (labelled source) to PAD-UFES-20 smartphone photographs (unlabelled target), damages a Mahalanobis out-of-distribution (OOD) monitor that reads the same 16-dimensional latent `z` as the classifier. Two single-encoder EfficientNet-B3 configurations ("five-head" and "single-head") are trained with λ_adv = 0 and λ_adv = 2, five seeds each, paired by seed, with a further sweep over λ_adv ∈ {0.1, 0.5, 1}. Models are admitted only if ISIC balanced accuracy is ≥ 0.528 (the "accuracy gate"). The monitor is evaluated on held-out PAD-UFES-20 patients, four external sets (MED-NODE, a Fitzpatrick17k subset, SD-198, SCIN) and 2,411 ISIC Archive dermoscopic images of non-ISIC diagnoses.

Main findings:
- At the last checkpoint the Mahalanobis AUROC drops on all five non-dermoscopic sets in both configurations. The paired change on PAD held-out is −0.391 and −0.330 (Table 3). The drop also appears with four other post-hoc scores, the relative Mahalanobis score and the 1536-d backbone features (Tables 16, 22).
- The AUROC drop is dose-dependent in λ_adv while source balanced accuracy stays roughly flat (Fig. 1, Table 23).
- Falling below chance ("inversion", Rule A) depends on configuration and checkpoint (Section 4.2, Table 17).
- On ISIC Archive dermoscopic images the AUROC drops less (−0.089 and −0.150) and stays above chance (Table 24).
- Adaptation gives no zero-shot accuracy gain on PAD held-out, ECE there rises sharply, and confident melanoma→nevus errors on Fitzpatrick17k and SD-198 rise severalfold (Table 4). The monitor accepts 95–100% of these errors.

The paper recommends re-testing monitors after adaptation on external and labelled in-scope data.

## Strengths

1. **A relevant, under-studied interaction.** Most DANN work in medical imaging reports accuracy and domain-probe values. The question of what alignment does to a monitor that shares the representation is practically important and clearly posed.
2. **Careful paired design.** Seed-matched λ_adv = 0 / 2 pairs, five seeds per arm, t-intervals over seed differences, Holm adjustment over the ten primary contrasts (Section 3.3, Table 3), and an explicit inversion rule that needs both pooled and per-seed bootstrap agreement (Table 17). Resampling units are grouped by lesion, patient, case or near-duplicate cluster where identifiers exist.
3. **Lesion-disjoint splits** (Section 3.1). These avoid the 60.8% lesion overlap of the standard ISIC split.
4. **Robustness across scores and feature spaces.** The drop holds for MSP, energy, k-NN, cosine, relative Mahalanobis, and Mahalanobis on the 1536-d backbone (Tables 16, 22), and for three covariance regularisations (Appendix D). This rules out a narrow "16-d bottleneck artefact" reading.
5. **Dose–response** (Fig. 1, Table 23, 50 runs, all gated). This is stronger evidence than a single λ value.
6. **Honest reporting.** The authors separate covariate-shift from semantic-OOD sets (Table 1). They concede that part of the PAD drop is intended and report the unexplained checkpoint anomaly (Section 3.2, Appendix G). They state that adaptation gave no target benefit (Section 4.4, Limitations), report best-val alongside last, and put below-gate models in an appendix that is explicitly not used for claims (Appendix F).
7. **Classifier-side measures.** Calibration, confident melanoma errors, failure detection (AURC/E-AURC) and acceptance at a fixed threshold (Tables 4, 19, 20) connect the AUROC findings to clinically interpretable quantities.
8. **Complete per-seed tables** (Tables 9–14, 26), which allow readers to check every mean.

## Weaknesses

1. **The headline effect is partly true by construction, and the cleanest non-tautological test is the weakest result** (Abstract; Section 4.1, pp. 7–9; Table 24). DANN is trained to make PAD-UFES-20 features indistinguishable from ISIC features in `z`, and the domain probe confirms this (0.502/0.510, Table 2). A density monitor on `z` therefore *must* lose the ability to separate PAD images from ISIC images. The abstract leads with exactly this set ("held-out PAD-UFES-20: −0.39 and −0.33"), which Section 1, ¶3 and Section 5, ¶1 themselves call an intended effect. The other non-dermoscopic sets are confounded with modality too: before adaptation the monitor scores in-class and out-of-class Fitzpatrick17k/SD-198 images about equally (0.764 vs 0.727; 0.740 vs 0.726, Table 21). It was therefore detecting modality, not semantics, and that is the cue DANN removes. The authors say this themselves (p. 8, last paragraph). The only test without a modality change is the ISIC Archive set, where the drop is −0.089 (five-head) and −0.150 (single-head), the AUROC stays above chance, and the set has no lesion or near-duplicate check (Section 3.1, p. 4; Limitations). This central evidence is relegated to Appendix Table 24.

2. **At the operating point, the monitor was not working before adaptation, so "degrade" is mostly a ranking statement** (Section 4.4, "Acceptance at one threshold", p. 12; Table 20; Table 8). At the threshold that keeps 95% of ISIC validation images, the λ_adv = 0 five-head monitor already accepts 91.8–99.1% of every OOD set and 97.8%/96.5% of melanomas. Adaptation raises acceptance by only +2.5 to +3.6 percentage points on Fitzpatrick17k, SD-198 and SCIN. The misclassification AUROC is 0.545/0.571 before adaptation (Table 19). The large rise in "confident errors accepted" (0.034 → 0.659) comes from the classifier's softmax confidence, not from the monitor (Discussion ¶1: "the harm lies on the classifier side"). The title and abstract frame the result as monitor degradation, while the clinically relevant harm the authors find is classifier overconfidence. For a Clinical Translation track paper, this framing gap matters.

3. **Adaptation failed, so the study answers a narrower question than the title suggests** (Section 4.4, p. 11; Limitations "Target domain and benefit", p. 14). Zero-shot six-class accuracy on PAD held-out is 0.22–0.30 (chance 0.167) and does not improve with adaptation in either configuration; single-head accuracy falls by 0.079. No practitioner would deploy either the adapted or the unadapted model. The finding is therefore "DANN that does not help still harms the monitor". Whether this holds when adaptation is beneficial is untested, and that is the deployment-relevant case.

4. **The source classifier is weak, which limits external validity** (Section 3.2, "Accuracy gate", p. 6; Table 2). Eight-class ISIC balanced accuracy is 0.56–0.60, the ERM reference is 0.558, and the gate is 0.528. ISIC test ECE is 0.118–0.186 (Table 4). The setup (224 px, 40 epochs, 16-d BN bottleneck, classifier LR ×0.2 in recipe A) is far from a well-tuned dermoscopy classifier. "Close to standard training" is defined relative to an equally weak in-house baseline. The gate also admits adapted models up to 0.046/0.075 below their own λ = 0 arm (p. 6). The lower limits of the paired accuracy change (−0.034, −0.044) do not exclude a loss larger than the gate margin (p. 8).

5. **Unresolved checkpoint anomaly in the single-head control arm** (Section 3.2, "Checkpoints", p. 6; Table 11; Appendix G, p. 35). Four of five single-head λ_adv = 0 "last" checkpoints are stored at epochs 37, 37, 7 and 7, "the cause was not established". The two epoch-7 checkpoints have the highest source accuracy and bias the paired accuracy change. They also feed the abstract (0.303 accuracy, 0.212 ECE, −0.33 AUROC), Fig. 1 (single-head λ = 0 point), Table 4, Table 23 and the "0.558–0.603" accuracy range. An unexplained checkpoint-saving fault in a control arm undermines confidence in the pipeline. The epoch-29 comparison is a good patch, but it should be primary, not secondary.

6. **Researcher degrees of freedom in configuration selection** (Section 3.2, "How the configurations were chosen", pp. 5–6; Appendix A, Table 5).
   - All nine screened configurations met the probe criterion (≤ 0.60), so the criterion selected nothing.
   - C07 (0.511) and C01 (0.512) are acknowledged to be within probe noise, so "most successful adversary" is not supported.
   - The screen is unbalanced: only two constant-floor configurations, both with a head bank. As the authors note, this confounds adversary design with schedule.
   - The single-head configuration and the λ sweep were trained "after the first results were known".
   - Rule A's "≥ 3 of 5 seeds", the 0.03 gate margin and the 0.60 probe threshold are not stated to be pre-specified.
   - The probe used for screening was computed on PAD held-out, which is then an evaluation set.

   None of this is hidden, but together it weakens the confirmatory character of the inversion claims in Section 4.2.

7. **Inconsistent gate handling at the five-head best-val checkpoint** (Section 3.2, p. 6; Tables 2, 3, 7, 10; Fig. 2c). Section 3.2 says a model is used "in the main analysis only if" it meets the gate. Yet the five-head best-val rows of Tables 2 and 3 and Fig. 2(c) average all five seeds, including the 5 of 10 runs that miss the gate (Table 10; e.g. λ = 0 ID mean 0.527 < 0.528). Table 7 also reports all-run means, while the text on pp. 11–12 reports gated means (0.274/0.317, 0.145/0.549, 0.032/0.235). Readers will see numbers that disagree.

8. **Mechanistic section is descriptive and somewhat overstated** (Section 5, "What the latent space shows", p. 13; Table 25). "The drop thus comes from OOD images moving towards the class means, not from source test images moving away" rests on medians of a score ratio. AUROC depends on the full distributions. The effective-rank analysis shows only that one proposed mechanism (spectral shrinkage) is not the explanation. The class-mix explanation was explored only on below-gate dual-encoder models with inconclusive, sign-flipping regressions (Appendix F).

9. **Failure detection is evaluated with one score on a set where the classifier is wrong on 70–78% of images** (Section 4.4, p. 12; Table 19; Limitations). With such a high base error rate, AURC is dominated by the error rate itself. The relevant baselines are MSP, energy, DOCTOR and temperature-scaled MSP, and they are not evaluated. Temperature scaling on ISIC validation, the standard remedy for the ECE finding, is also not tried.

10. **Data provenance and licensing** (Section 3.1, pp. 3–4).
    - Only 3,887 of 16,577 Fitzpatrick17k images (all from one atlas) could be downloaded, so the "Fitzpatrick17k" results are on a single-source subset.
    - SD-198 "states no licence".
    - The ISIC Archive set has no lesion or near-duplicate check.
    - MED-NODE and SD-198 are resampled by image, so their intervals are too narrow, and MED-NODE carries several of the inversion calls (Section 4.2).

11. **Presentation: the main text is a dense stream of numbers that depends on the appendix** (Sections 4.1–4.4, pp. 7–12). The main text cites appendix Tables 16, 17, 20, 21, 22, 24 and 25 for core claims, including the inversion decisions (Table 17), the only clean semantic-OOD test (Table 24) and the operating-point acceptance (Table 20). Many paragraphs list five to ten numbers with intervals in running prose. Several captions run 8–11 lines (Tables 2, 3, 19). The appendix (Tables 5–26) is 18 pages. A reviewer reading only the 14 pages cannot verify the inversion rule or the ISIC Archive result.

12. **Claims supported by numbers that appear in no table** (pp. 11–12):
    - "between 95% and 100% of the confident melanoma-to-nevus errors fall within the threshold";
    - "at single-head epoch 29 AURC rises from 0.623 to 0.804";
    - the paired-change interval for single-head ISIC ECE;
    - the paired accuracy changes (−0.015 [−0.060, 0.030], −0.079 [−0.117, −0.042]).

    The first and second appear in no table, and Appendix D says these measurements were computed only for the last checkpoints and five-head best-val.

## Questions for the authors

1. What caused the single-head λ_adv = 0 runs to store last checkpoints at epochs 7 and 37? Have you verified that no other run (including the λ sweep) is affected? Why not make the matched epoch-29 comparison the primary single-head analysis?
2. How does λ_adv interact with the gradient-reversal schedule (Ganin schedule / constant floor 0.2)? Is the reversed gradient scaled by both, and what is the effective reversal strength at λ_adv = 0.1 vs 2?
3. Why does the source classifier reach only 0.56–0.60 eight-class balanced accuracy? What does an ERM model without the 16-d bottleneck, at a standard resolution, reach on your lesion-disjoint split? What exactly is the "standard (ERM) single-encoder" recipe that defines the 0.558 reference?
4. At λ_adv = 0 the monitor already accepts 92–99% of every OOD set at the 95%-TPR threshold. What operating point do you envisage for clinical use, and is AUROC the right endpoint for the clinical claim?
5. Does temperature scaling on ISIC validation remove the PAD ECE increase and the confident melanoma→nevus increase? If so, how much of the clinical harm is a recalibration issue rather than a representation issue?
6. Which analysis choices were fixed before any OOD score was computed: the gate value, Rule A's "three of five seeds", the 0.60 probe criterion, the last-checkpoint-as-primary choice?
7. Why are the five-head best-val means in Tables 2 and 3 averaged over runs that miss the gate?
8. How are Fitzpatrick17k "near-duplicate clusters" defined (method, threshold)?
9. Table 18 maps no Fitzpatrick17k condition to BKL or VASC, and only two images to NV. Is that a property of the Atlas Dermatológico subset, or of the mapping? "Actinic solar damage" → AK in SD-198 is debatable. How sensitive are Table 21 and the melanoma analysis to the mapping?
10. Would a monitor on a separate, non-adapted encoder (or one fit on source plus unlabelled target features) retain its AUROC? That is the obvious mitigation a practitioner would try.
11. MED-NODE starts at AUROC 0.567 at λ = 0, close to chance, yet carries several inversion calls with image-level resampling. How robust is the MED-NODE result?
12. What is the licence or permission status of SD-198 for this use?

## Rating

- **Rating (1–5 MIDL scale): 3, borderline.** Rigorous and honest empirical work on a relevant question. The headline effect is partly by construction, the non-tautological test shows a modest effect, adaptation itself failed, and the monitor was already ineffective at the operating point. This makes the Clinical Translation contribution weaker than the framing suggests.
- **Rough score: 5/10.**
- **Confidence: 4/5.** I am familiar with domain adaptation, post-hoc OOD detection and dermatology datasets. I did not verify code or data.
- **Presentation recommendation: poster** (if accepted). Not oral: the finding is a careful negative result with limited generality (one domain pair, one backbone, two hand-picked configurations, failed adaptation), and the main text is hard to follow without the appendix.

---

## Concrete fixes (text-only, no new experiments)

Locations are given as page and paragraph (¶) of the PDF. "¶1" is the first paragraph that starts on that page.

### A. Overclaims

| # | Location | Problem | Suggested fix |
|---|---|---|---|
| A1 | p. 1, Abstract, sentence 1 | "DANN remove site and device information". Your own class-balanced and within-class probes show the information is not removed (0.564/0.619 at λ = 2, Appendix G). | "DANN are trained to make features uninformative about site or device…" |
| A2 | p. 1, Abstract, sentence 1 | "classifiers, which are often paired with an OOD monitor on the same features": "often" is unsupported. | Cite evidence, or write "and may be paired with…". |
| A3 | p. 1, Abstract, sentences 4–5 | The first quantitative result is on PAD held-out, where the drop is intended (your Section 1 ¶3 and Section 5 ¶1). | Lead with the external sets and the ISIC Archive result. Give PAD second, with "(partly intended)". |
| A4 | p. 1, Abstract, "The monitor accepts almost all of these errors." | Implies adaptation caused the acceptance. It already accepted 97.8%/96.5% of melanomas at λ = 0 (Table 8). | "…as it already accepted almost all melanomas before adaptation; the increase in accepted confident errors comes from the classifier." |
| A5 | p. 2, Contribution 1 | "all five OOD test sets (held-out target-domain patients and four external datasets)". PAD held-out and MED-NODE are covariate-shift sets by your Table 1, and ISIC Archive is a sixth OOD set. | "all five non-dermoscopic test sets (two covariate-shift, three mostly semantic OOD)". |
| A6 | p. 2, Contribution 1 | "the paired change in source balanced accuracy has an interval that includes zero". This omits that the lower limit allows a loss beyond the gate margin (p. 8 ¶1). | Add "…though its lower limit (−0.034/−0.044) does not exclude a loss larger than 0.03." |
| A7 | p. 5–6, "How the configurations were chosen", last two sentences | "so they are the ones in which the adversary was most successful". C07 vs C01 is within probe noise (Appendix A), and all nine configurations passed the criterion. | "…had the lowest probe values in a single-seed screen (differences to the next configuration within probe noise)". Also state that the probe criterion excluded none. |
| A8 | p. 5 ¶1, "Internal and external testing" | "The four clinical datasets are genuinely external." SCIN is crowd-sourced, not clinical, and the Fitzpatrick17k subset is from one atlas. | "The four other datasets are external: …" and drop "genuinely". |
| A9 | p. 12, Discussion ¶1 | "Source accuracy and the domain probe showed neither change." The within-class probe does show residual domain information (Appendix G). | "Source accuracy and the standard domain probe did not reveal these changes." |
| A10 | p. 13 ¶1 | "Selecting the best-val checkpoint is not a fix: … in the single-head configuration some seeds were already near chance at epoch 9." Single-head best-val epochs are 18–38 (p. 6), so epoch 9 is irrelevant here. | Use the direct evidence: "in the single-head configuration, where all best-val runs meet the gate, the paired change on PAD held-out is still −0.305 (Table 3)." |
| A11 | p. 13, "What the latent space shows" | "The drop thus comes from OOD images moving towards the class means, not from source test images moving away." This rests on medians only. | "The median OOD image moves towards the class means while the median ISIC test image does not, which is consistent with…". |
| A12 | p. 14, Conclusion, sentence 1 | "whose source accuracy stays near standard training". | "whose source accuracy meets a gate 0.03 below an in-house ERM baseline". Optionally add "and in which adaptation did not improve target accuracy". |
| A13 | Title | "Degrade a … Monitor". Your Discussion ¶1 says "the harm lies on the classifier side". | Either keep the title and add the operating-point caveat (Weakness 2) to the abstract, or retitle, e.g. "…Can Invert the Ranking of a Feature-Space OOD Monitor…". |
| A14 | p. 35, Appendix H, last sentence | "it points in the same direction" uses evidence you exclude from claims. | Delete the clause, or state it neutrally without the inference. |

### B. Numbers that disagree between abstract, text and tables

| # | Location | Problem | Suggested fix |
|---|---|---|---|
| B1 | p. 11 last ¶ / p. 12 ¶1 vs Table 7 (p. 19) | Five-head best-val PAD balanced accuracy is 0.274/0.317 in the text but 0.256/0.315 in Table 7. ECE is 0.145/0.549 vs 0.104/0.439, and MEL→NV on Fitzpatrick17k is 0.032/0.235 vs 0.019/0.094. The text gives gated means and the table gives all-run means. | Label Table 7 explicitly "means over all five runs", and add a gated-means row, or report gated means in both places. |
| B2 | Table 2 (p. 8) vs Section 4.2 ¶1 (p. 9) | The same cell (five-head, last, PAD) has "95% t-interval" [0.423, 0.439] in Table 2 and "95% CI" [0.407, 0.454] in the text. | Always name the interval type: "seed t-interval" vs "pooled bootstrap interval". |
| B3 | Table 4 (p. 11) vs Table 8 (p. 20) | Different 95% intervals for the same MEL→NV means, e.g. SD-198 five-head λ = 0: [0.097, 0.189] vs [0.124, 0.166]. This is explained only in Appendix G. | State in each caption which variation the interval reflects (melanoma images vs seeds), or drop one of them. |
| B4 | Table 8 "PAD accepted" (0.938/0.963) vs Tables 19/20 "accepted" (0.930/0.961) | Two thresholds (ISIC test vs ISIC validation) under the same label. Using a threshold set on the test set is also non-standard. | Drop the ISIC-test-threshold column, or rename it "PAD accepted (ISIC-test threshold)". |
| B5 | Table 5 C09 probe 0.500 (p. 18) vs Table 9, five-head λ = 2 seed 42 probe 0.502 (p. 20) | Same run, different value. | Reconcile, or explain (e.g. different probe seeds). |
| B6 | Abstract, Contribution 2, Section 4.3 | The single-head numbers in the abstract (accuracy 0.303 → 0.223, ECE 0.212 → 0.556, AUROC −0.33) and the 0.603 upper end of "0.56–0.60" come from the † checkpoints. | Use the matched epoch-29 values in the abstract (0.295 → 0.216; ECE 0.226 → 0.506; −0.308), or flag the † values. |
| B7 | Table 24 caption (p. 31) vs Section 3.3 ¶3 (p. 6) and Appendix G | Table 24 says "pooled bootstrap interval resampling by image". Section 3.3 says ISIC test is resampled by lesion. | State the actual resampling for each side (ISIC test by lesion, ISIC Archive by image). |
| B8 | Appendix D ¶1 (p. 26) vs p. 9 ("…at epoch 29…") and p. 12 ("at single-head epoch 29 AURC rises from 0.623 to 0.804") | Appendix D says these measurements were computed only for the last checkpoints and five-head best-val, but epoch-29 values are reported. | Correct Appendix D, and add the epoch-29 row to Table 19. |
| B9 | p. 14, Limitations, "Dermoscopic OOD sets" | "15 gated λ_adv = 0 runs". There are 10 λ = 0 runs; 15 is run × checkpoint. | "15 λ_adv = 0 checkpoints (10 runs)". |
| B10 | p. 2, Contribution 1 vs Table 1 | "five OOD test sets" vs six non-source evaluation sets in Table 1. | See A5. |

### C. Unclear definitions

| # | Location | Problem | Suggested fix |
|---|---|---|---|
| C1 | p. 5, Section 3.2, configuration bullets | The relation between λ_adv (loss weight) and the "reversal weight" schedule (Ganin / constant floor ≥ 0.2) is not defined. It is unclear whether both scale the reversed gradient, and what the maximum of the "constant floor" is. | Give the formula for the gradient passed to the encoder. |
| C2 | p. 5, Section 3.2 | "head learning rate ×10", "×30", "classifier learning rate ×0.2": relative to what? "five inner head steps per batch": undefined. | "relative to the base rate 10⁻⁴"; define an inner step. |
| C3 | p. 6, "Accuracy gate" | "five standard (ERM) single-encoder runs": the recipe (A or B, bottleneck or not, epochs) is not stated, and it differs from both λ = 0 arms (0.574/0.603). | Specify the recipe and explain why it differs from the λ = 0 arms. |
| C4 | p. 6, "Intervals and the inversion rule" | "Rule A" implies a Rule B that does not exist. "Pooled interval" is defined only in Appendix G. | Rename it "inversion rule" and define "pooled" inline (one bootstrap over all five seeds' scores). |
| C5 | p. 6, same ¶ | "near-duplicate cluster" for Fitzpatrick17k is undefined. | Give the method and threshold. |
| C6 | p. 4, Section 3.1, last ¶ before "Dermoscopic images…" | "a lesion-centred box (from the difference to the border median, with a 30% margin)" is not understandable. | Describe the cropping in one clear sentence. |
| C7 | Table 7 (p. 19) | "MEL acc." and "PAD acc." mean *acceptance*, but "acc." means accuracy everywhere else. | Use "MEL accepted" / "PAD accepted" as in Table 8. |
| C8 | Table 14 (p. 23) | Column "OOD ECE" is ECE on PAD held-out. | Rename it "ECE PAD". |
| C9 | Table 24 (p. 31) | Column "k<0.5" vs "n<0.5" in Table 6. | Use one symbol. |
| C10 | Table 8 caption (p. 20) | "with the measures of the earlier evaluation" is internal process language. | Delete it. |
| C11 | Table 7 caption (p. 19) | "the measures of Table 8 … as in Table 8" refers forward. | Reorder Tables 7 and 8, or make the caption self-contained. |
| C12 | p. 7, "Calibration and melanoma errors" and Table 4 caption | "83 per run" suggests different melanomas per run. | "the 83 Fitzpatrick17k melanomas (the same images in every run)". |
| C13 | p. 6, "Checkpoints" | Best-val uses plain accuracy while the gate uses balanced accuracy. This is mentioned but easy to miss. | State it in the Table 2 caption. |

### D. Missing n or gate information

| # | Location | Problem | Suggested fix |
|---|---|---|---|
| D1 | p. 11 last ¶ | "between 95% and 100% of the confident melanoma-to-nevus errors fall within the threshold": no table, and no count of errors per cell. | Add a column (count and share accepted) to Table 4 or 8. |
| D2 | p. 12, "Failure detection" ¶ | "at single-head epoch 29 AURC rises from 0.623 to 0.804": no table, interval or gate count. | Add the row to Table 19. |
| D3 | p. 12 ¶1 | "the interval of the paired change includes zero" for single-head ISIC ECE: the interval is not shown. | Print it. |
| D4 | p. 11 ¶ "In the five-head configuration…" | The paired accuracy-change intervals appear only in prose. | Add Δ rows to Table 4. |
| D5 | Tables 2, 3 (five-head best-val rows), Fig. 2(c) | The gate column shows 3/5 and 2/5, but the means include ungated runs, contradicting Section 3.2 ("only if"). | State "means over all five runs, including runs below the gate", or restrict to gated runs and say so. |
| D6 | Table 24 (p. 31) | No n per set (2,411; 314; 102; 4,211). | Add an n column. |
| D7 | Appendix F, "Second domain pair" (p. 34) | Number of seeds and gate status are not stated (accuracy 0.4941 is below the gate). | Add them. |
| D8 | Appendix H (p. 35) | DINOv2/MK-MMD gate status is not stated (0.547 ≥ 0.528 passes the gate). Only the probe is cited as the exclusion reason. | State both. |
| D9 | p. 9, "Dermoscopic images of other diagnoses" | No class composition or count of distinct lesions for the 2,411 images. | Give the top diagnoses with counts (e.g. in Appendix C). |

### E. Wording that sounds AI-generated or slogan-like

| # | Location | Phrase | Suggested replacement |
|---|---|---|---|
| E1 | p. 2 ¶2 (Intro ¶3), first sentence | "Not every drop in AUROC is a failure." | "A lower AUROC is not necessarily undesirable: …" (merge into the next sentence). |
| E2 | p. 2, last ¶ of Intro | "The practical point does not depend on it:" | "Independently of the mechanism, …" |
| E3 | p. 7, Section 4.1 ¶1 | "The adversary does what it is trained to do:" | "The held-out domain probe falls from 0.807 to 0.502 …" (state the fact). |
| E4 | p. 9, Section 4.2 ¶1 | "A lower AUROC does not always mean an AUROC below 0.5." | Delete. The section title already says this. |
| E5 | p. 12, "Failure detection" ¶ | "The score is a weak filter for the classifier's errors that gets worse." | "The score separates correct from wrong predictions only weakly, and less well after adaptation." |
| E6 | p. 12 ¶1 | "What changes is the classifier, which makes many more confident errors…" | "The change is in the classifier: …" or merge into the preceding sentence. |
| E7 | p. 12, Discussion ¶1 | "Two findings go beyond that. First, … Second, the harm lies on the classifier side … What reveals the harm is…" | Plain statements without the rhetorical scaffolding. |
| E8 | p. 12, Discussion ¶2 | "The choice of score matters." | "Energy and MSP separate PAD held-out better than Mahalanobis distance before adaptation (…)". |
| E9 | p. 13 ¶1 | "Selecting the best-val checkpoint is not a fix:" | "Early stopping on validation accuracy does not avoid the drop: …" |
| E10 | p. 13, latent-space ¶ | "Why they move, we did not establish." | "We did not identify why they move." |
| E11 | p. 1 Abstract, last sentence, and p. 14 Conclusion, last sentence | Near-identical "should be re-tested after adaptation" slogan. | Keep it in one place and make it specific (which sets, which checkpoint, which measures). |
| E12 | p. 13, Recommendations | "our results support the following": the three generic items read as a checklist. | Merge into one concrete paragraph, tied to the quantities that revealed the harm (ECE, confident-error rate, external AUROC). |

### F. Layout problems

| # | Location | Problem | Suggested fix |
|---|---|---|---|
| F1 | Fig. 1 (p. 10) | Balanced accuracy (black dotted) is plotted on an axis labelled "Mahalanobis AUROC". λ_adv values 0, 0.1, 0.5, 1, 2 are equally spaced although the scale is non-linear. Panel (b) has no y-axis label. | Add a right-hand axis or a separate panel for balanced accuracy, and note that the λ axis is categorical. |
| F2 | Fig. 2 (p. 30) | The panel (c) title is in a different font size from (a) and (b). The tick labels in (c) ("five-head best-val") are unreadable at print size. The y-labels are inconsistent ("Mahalanobis AUROC" vs "AUROC, PAD held-out"). | Unify fonts and enlarge the tick labels. |
| F3 | Tables 16, 19, 20 (pp. 24, 27) | Font is too small to read in print. | Split into two tables, or move the Δ rows into separate tables. |
| F4 | Tables 2, 3 captions (pp. 8–9) | 10–11 line captions containing method text. | Move the method into Section 3.3 and keep the captions to 3–4 lines. |
| F5 | Sections 4.1–4.4 (pp. 7–12) | Core evidence lives in appendix tables: inversion (Table 17), ISIC Archive (Table 24), acceptance (Table 20), label-space split (Table 21). | Promote a compact ISIC Archive + label-space table to the main text and shorten the numeric prose. Move the full intervals to tables. |
| F6 | Appendix B (pp. 18–19) | The intro paragraph is split around the Table 6 float. Table 7 is described via Table 8. | Fix float placement and order. |
| F7 | Appendix H (p. 35) | An appendix titled "Experiments not run" is unusual. | Fold into Limitations (one sentence) or delete. |
| F8 | Appendix F (p. 34) | Four-decimal values (0.3805, 0.4885, 0.4941…) inconsistent with three decimals elsewhere. | Round consistently. |
| F9 | Appendix G (p. 35), "Domain probes" | Repeats the dual-encoder accuracy already given in Appendix F. | Delete the repetition. |
| F10 | Main text | No example images of the six datasets. Readers cannot see the modality differences on which the argument rests. | Add a one-row image strip (no experiment needed). |

---

## Issues that would need new experiments

1. **A setting where adaptation helps.** This needs a stronger backbone or resolution, other DA methods (CDAN, MMD/CORAL, or semi-supervised DA with a few labelled PAD images), and evidence that target accuracy improves. Only then can the paper show that the monitor degrades in the deployment-relevant case.
2. **A well-trained source classifier.** Train without the 16-d bottleneck, at a standard resolution and for longer, then repeat the main contrast to check external validity (Weakness 4).
3. **Rerun the single-head λ_adv = 0 arm** after fixing the checkpoint-saving fault, and confirm that no other run is affected (Weakness 5).
4. **Mitigation baselines for the monitor.** Candidates are a monitor on a separate non-adapted (or frozen ImageNet/foundation) encoder, a Mahalanobis monitor fit on source plus unlabelled target features, and a monitor fit before adaptation.
5. **Temperature scaling and stronger failure-detection scores.** Test temperature scaling on ISIC validation, plus MSP, energy and DOCTOR as failure detectors, to see whether the ECE and confident-error harms survive recalibration (Weakness 9).
6. **A clean semantic-OOD dermoscopic set.** Run a lesion-ID and perceptual-hash check of the ISIC Archive images against ISIC 2019, and use lesion-grouped resampling.
7. **Bootstrap intervals** for the λ sweep (Table 23) and for the four non-Mahalanobis scores (Table 16), so that Rule A can be applied to them.
8. **Unbiased configuration choice.** Use more configurations drawn without probe-based selection (or a pre-registered selection), more seeds, and a balanced design that separates adversary type from schedule.
9. **A second gated domain pair**, e.g. ISIC → MILK10k with the single-encoder configurations (currently only a below-gate dual-encoder in Appendix F).
10. **Clinically framed endpoints.** Report melanoma sensitivity at a fixed referral rate, referral burden at fixed sensitivity, or decision curves, rather than AUROC alone.
11. **Mechanism.** Run class-mix-controlled alignment on gated single-encoder models, since the dual-encoder attempt in Appendix F did not reach matched conditions.
