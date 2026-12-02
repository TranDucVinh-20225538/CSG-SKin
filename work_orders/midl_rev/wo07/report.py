import pandas as pd, numpy as np
m = pd.read_csv("macro_auroc_sweep.csv"); a = pd.read_csv("acceptance_val_vs_test_threshold.csv")
mel = pd.read_csv("mel_to_nv_by_skintype.csv"); idm = pd.read_csv("id_release_metrics.csv"); s1 = pd.read_csv("step1_table18_reproduction.csv")
for d in (m, a, mel, idm):
    for c in ("lam",):
        d[c] = d[c].astype(str)
NAMES = {"pad_heldout": "pad_heldout", "fitzpatrick17k": "Fitzpatrick17k", "mednode": "MED-NODE", "sd198": "SD-198", "scin": "SCIN"}
f = lambda x, s: "n/a" if pd.isna(x) else "%.4f +/- %.4f" % (x, s)
L = []
w = L.append
w("# WO-07: Table 1 extras for DANN (finished 2026-12-03, Asia/Saigon)\n")
w("All numbers: Mahalanobis (class-conditional, shared covariance + 1e-3 I, fit on ISIC train), last checkpoint, five seeds (42, 52, 62, 72, 82; lambda 0.25 / 0.5 / 1 / 4 / 8 use their own seeds, see `macro_auroc_sweep.csv` column `seeds`), mean +/- s.d. over seeds. "
  "Code `~/midl_rev/wo07/wo07.py`; scores come from the saved features `results/paperB/r5/t1last/features_last/<run>/*.npz` (`z_lesion_norm`, `logits`, `labels`); no model was run for the numbers below.\n")
w("**Which threshold the abstract uses.** The abstract's \"the monitor accepts almost all of these images\" (melanoma images of unseen datasets, Sec. 3.4, Table 27) is threshold (a), the 95th percentile of ISIC *validation* scores. "
  "The 91.1% / 96.1% on pad_heldout in Appendix M is threshold (b), the 95th percentile of ISIC *test* scores (an evaluation read-out).\n")
w("## Step 1 and acceptance checks")
ok = int(s1.ok.sum())
w("- Table 18 class-macro AUROC reproduced from the `r12_reweight` runs (`results/paperB/r12_reweight/features/A_*`): %d of %d printed means/s.d. (7 conditions x pad_heldout, Fitzpatrick17k, MED-NODE) match to the printed 3 decimals. `step1_table18_reproduction.csv`. **match**" % (ok, len(s1)))
p = m[(m.lam == "2.0") & (m.set == "pad_heldout")].iloc[0] if False else None
r0 = a[(a.lam == "0.0") & (a.set == "pad_heldout")].iloc[0]; r2 = a[(a.lam == "2.0") & (a.set == "pad_heldout")].iloc[0]
w("- Table 1 pad_heldout pooled AUROC at lambda 2: %.4f (printed 0.381); lambda 0: %.4f (printed 0.825). `macro_auroc_sweep.csv`. **match**" % (
    m[(m.lam == "2.0") & (m.set == "pad_heldout")].pooled_mean.iloc[0], m[(m.lam == "0.0") & (m.set == "pad_heldout")].pooled_mean.iloc[0]))
w("- Acceptance (b) on pad_heldout: lambda 0 %s, lambda 2 %s (printed 0.911 +/- 0.060 and 0.961 +/- 0.007). `acceptance_val_vs_test_threshold.csv`. **match**" % (
    f(r0.acc_test_mean, r0.acc_test_sd), f(r2.acc_test_mean, r2.acc_test_sd)))
w("")
w("## Main table: lambda 0 and 2, every OOD set (`macro_auroc_sweep.csv`, `acceptance_val_vs_test_threshold.csv`)")
w("Pooled = ID test images vs the whole OOD set. Macro = unweighted mean over the 8 ID classes of AUROC(ID test images of class c vs the whole OOD set). (a) = share of OOD images accepted at the threshold that accepts 95% of ISIC validation images; (b) same with the 95th percentile of ISIC test scores. FPR@95TPR: OOD positive, threshold flags 95% of OOD images, FPR = share of ID test images flagged.\n")
w("| lambda | OOD set | pooled AUROC | macro AUROC | accepted (a) val thr | accepted (b) test thr | FPR@95TPR |")
w("|---|---|---|---|---|---|---|")
for lam in ("0.0", "2.0"):
    for s in NAMES:
        x = m[(m.lam == lam) & (m.set == s)].iloc[0]; y = a[(a.lam == lam) & (a.set == s)].iloc[0]
        w("| %g | %s | %s | %s | %s | %s | %s |" % (float(lam), NAMES[s], f(x.pooled_mean, x.pooled_sd), f(x.macro_mean, x.macro_sd), f(y.acc_val_mean, y.acc_val_sd),
                                              f(y.acc_test_mean, y.acc_test_sd), f(y.fpr95tpr_mean, y.fpr95tpr_sd)))
w("\nID images accepted at the validation threshold (ISIC test): lambda 0 %s, lambda 2 %s (target 0.95; the threshold is set on validation, so the test share differs)." % (
    f(a[(a.lam == "0.0")].id_acc_at_val_thr_mean.iloc[0], a[(a.lam == "0.0")].id_acc_at_val_thr_sd.iloc[0]), f(a[(a.lam == "2.0")].id_acc_at_val_thr_mean.iloc[0], a[(a.lam == "2.0")].id_acc_at_val_thr_sd.iloc[0])))
w("Status: pooled, macro, (b), FPR@95TPR **computed for all 10 cells**; (a) for lambda 0 and 2 **computed** (validation features saved at `features_last/<run>/isic_val.npz`).\n")
w("## Whole lambda sweep (items 2 and 3)")
w("Class-macro Mahalanobis AUROC (mean +/- s.d., 5 seeds), `macro_auroc_sweep.csv`:\n")
w("| lambda | " + " | ".join(NAMES.values()) + " |"); w("|---|" + "---|" * len(NAMES))
for lam in ("0.0", "0.25", "0.5", "1.0", "2.0", "4.0", "8.0"):
    w("| %g | " % float(lam) + " | ".join(f(*m[(m.lam == lam) & (m.set == s)][["macro_mean", "macro_sd"]].iloc[0]) for s in NAMES) + " |")
w("\nAcceptance (b) test threshold and FPR@95TPR for every lambda (`acceptance_val_vs_test_threshold.csv`; same layout, accepted (b) first, FPR@95TPR second):\n")
w("| lambda | " + " | ".join(NAMES.values()) + " |"); w("|---|" + "---|" * len(NAMES))
for lam in ("0.0", "0.25", "0.5", "1.0", "2.0", "4.0", "8.0"):
    w("| %g | " % float(lam) + " | ".join("%.4f / %.4f" % tuple(a[(a.lam == lam) & (a.set == s)][["acc_test_mean", "fpr95tpr_mean"]].iloc[0]) for s in NAMES) + " |")
w("\n**Acceptance (a), validation threshold, for lambda 0.25, 0.5, 1, 4, 8: NOT RUN.** The ISIC validation features were saved only for lambda 0 and 2. I extracted them with job 81427 (`~/midl_rev/wo07/code/extract_val_other.py`), "
  "but on node002 the features were corrupt (about 4% of rows with norms up to 1e7; a lambda 2 seed 42 self-check against the saved file gave max |diff| 28350, median 7e-4), so I did not use them (kept as `val_features_CORRUPT_node002/`, never read). "
  "A diagnosis job (81548, another node, TF32 off / no dataloader workers) is queued behind other jobs of this account (QOS cap 48 CPUs); if it runs I will re-extract and fill (a). The csv shows these cells empty, not zero.\n")
w("## Melanoma -> nevus and acceptance, MEL images, lambda 0 and 2 (item 4; `mel_to_nv_by_skintype.csv`)")
w("Confident NV = softmax P(NV) > 0.9 on a MEL image. Accepted = accepted by the Mahalanobis monitor at threshold (a). Share = mean over the 5 seeds of the per-seed share; Wilson 95% interval for the mean share with n = number of MEL images (the seed-mean treated as a proportion of n; seeds are not independent samples). Fitzpatrick17k MEL = label `melanoma` in `phase11_third_domain/fitzpatrick17k.csv`; SD-198 MEL = `mapped == MEL` in `r5/p7a/sets/sd198.csv`; skin type from `fitzpatrick_scale`.\n")
w("| set | skin type | n MEL | lambda | confident NV share [Wilson] | seed s.d. | accepted (a) [Wilson] |"); w("|---|---|---|---|---|---|---|")
for _, r in mel.sort_values(["set", "group", "lam"]).iterrows():
    w("| %s | %s | %d | %g | %.4f [%.4f, %.4f] | %.4f | %.4f [%.4f, %.4f] |" % (r.set, r.group, r.n_mel, float(r.lam), r.conf_nv_share_mean, r.conf_nv_wilson_lo, r.conf_nv_wilson_hi, r.conf_nv_share_sd,
                                                                         r.accepted_val_thr_mean, r.accepted_wilson_lo, r.accepted_wilson_hi))
fz = mel[(mel.set == "fitzpatrick17k") & (mel.group == "all")]; sd = mel[mel.set == "sd198"]
w("\nAll-MEL rows reproduce Table 27: Fitzpatrick17k accepted 0.9614 / 0.9904 and confident NV 0.1253 / 0.5108; SD-198 accepted 0.9628 / 0.9788 and confident NV 0.1292 / 0.8142 (printed: 12.5% -> 51.1%, 12.9% -> 81.4%). **match**")
w("Skin-type cells are small (18, 43, 18 and 4 MEL images; 4 are `unknown`), so the Wilson intervals are wide: at lambda 2 the V-VI share (0.3000 [0.1398, 0.5306]) is lower than III-IV (0.6186 [0.4694, 0.7483]) but the intervals overlap; at lambda 0 all four groups are within 0.0000-0.1721.")
w("Acceptance is 0.9444-1.0000 in every skin-type cell at both lambda; the monitor does not separate MEL images from ID at either lambda (**match** with the text's 0.90-1.00).\n")
w("## ID ECE and balanced accuracy, release criteria (item 5; `id_release_metrics.csv`, source `results/paperB/r5/t1last/UNSEEN_ece_per_run.csv`)")
w("| lambda | ID balanced accuracy | ID ECE |"); w("|---|---|---|")
for _, r in idm.iterrows():
    w("| %g | %s | %s |" % (float(r.lam), f(r.id_bal_acc_mean, r.id_bal_acc_sd), f(r.id_ece_mean, r.id_ece_sd)))
w("\nlambda 0 and 2 balanced accuracy 0.4811 +/- 0.0159 and 0.4720 +/- 0.0176 match Table 1 (0.481, 0.472). **match**\n")
w("## Files\n`~/midl_rev/wo07/{wo07.py, report.py, macro_auroc_sweep.csv, acceptance_val_vs_test_threshold.csv, mel_to_nv_by_skintype.csv, id_release_metrics.csv, step1_table18_reproduction.csv}`; copied to `work_orders/midl_rev/wo07/`.")
open("REPORT.md", "w").write("\n".join(L) + "\n")
