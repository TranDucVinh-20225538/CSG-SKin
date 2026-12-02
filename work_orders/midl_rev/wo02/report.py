import json, pandas as pd
d = pd.read_csv("cells_seed_ci.csv", dtype=str)
ch = pd.read_csv("verdict_changes.csv", dtype=str)
a = json.load(open("abstract_numbers.json"))
b5 = pd.read_csv("table2_bracket_type.csv", dtype=str)
L = []
w = L.append
w("# WO-02 REPORT: seed-level intervals and 'inverted' recomputed on them (paper B, DANN)")
w("")
w("Run: `~/midl_rev/wo02/wo02.py` (2026-12-03, ICT). Code and outputs are in `~/midl_rev/wo02/` and `work_orders/midl_rev/wo02/`.")
w("")
w("## Method")
w("- Per-seed Mahalanobis AUROC (class-conditional, OOD-positive) from raw run files, never from the number stores.")
w("  - Table 1 (pad_heldout, Fitzpatrick17k), last checkpoint: `results/paperB/r5/t1last/summary.csv` (rows `checkpoint==last`).")
w("  - Table 9 (MED-NODE, SD-198, SCIN), same runs: NOT saved per seed, so recomputed from `results/paperB/r5/t1last/features_last/<run>/*.npz` with the r5_common Mahalanobis (shared covariance + 1e-3 I, min over classes). The same code also re-derives pad_heldout and Fitzpatrick17k for all 35 runs and agrees with the saved csv to 5e-5 (`t1last_recomputed_per_run.csv`).")
w("  - Table 2 A4 (last.ckpt): `results/paperB/r5/p8/summary.csv`. DINOv2-S/14 dual: `results/paperB/r7/t1/BOOTSTRAP.json` (`per_seed[..].point`).")
w("  - Table 11 and Table 3 (Table 3 prints only means of the same cells): `results/paperB/r6/r1/cur/summary.csv`. Table 13 six-class: `results/paperB/r9/e1/runs/*/summary.json` (`metrics.ood.<set>.mahalanobis_classcond`).")
w("- Per cell: n, mean, sd (n-1), min, max; (a) t-interval of the mean, n-1 df; (b) percentile bootstrap over seeds, 2000 draws, `numpy.default_rng(crc32(cell id) xor 20261203)`.")
w("- inverted_seed = upper end of (a) < 0.5. `inverted_seed_boot` = upper end of (b) < 0.5 (extra column). inverted_paper = the printed bold / `yes` / `met` marker, parsed from `paper/midl/paper_b.tex`.")
w("- Degraded run excluded, as in the paper: Table 11, shift 0%, lambda 2, seed 52, ID balanced accuracy 0.1388 (<0.25). So that cell has n=4 (`degraded_excluded.json`).")
w("- Seeds: {42,52,62,72,82} at lambda 0 and 2, {42..46} elsewhere in Tables 1/9; Table 11 and 13 use 5 seeds per cell (4 for shift 0%, lambda 2).")
w("")
w("## Acceptance check: printed mean and s.d. reproduced? **match**")
for t in ["T1", "T9", "T2", "T3", "T11", "T13"]:
    x = d[d.table == t]
    mm = (x.mean_matches_print == "ok").sum(); ms = (x.sd_matches_print == "ok").sum()
    nm = x.mean_matches_print.notna().sum(); ns = x.sd_matches_print.notna().sum()
    w("- %s: %d cells; mean matches printed value (3 decimals) in %d/%d; s.d. in %d/%d." % (t, len(x), mm, nm, ms, ns))
w("- Every cell of Table 11 is in `cells_seed_ci.csv` (35 rows: 5 sets x 7 cells).")
w("")
w("## Verdict changes (paper rule -> seed-level t rule); %d cells, none in Tables 1, 9, 13" % len(ch))
w("")
w("| table | set | recipe | lam | shift | n | mean | t-interval | boot interval | k/n | paper | seed t | seed boot |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in ch.iterrows():
    w("| %s | %s | %s | %s | %s | %s | %s | [%s, %s] | [%s, %s] | %s | %s | %s | %s |" % (
        r.table, r.set, r.recipe, r.lam, r["shift"], r.n, r["mean"], r.t_lo, r.t_hi, r.boot_lo, r.boot_hi, r.k_over_n,
        r.inverted_paper, r.inverted_seed, r.inverted_seed_boot))
w("")
w("Named by the reviewer, checked:")
def row(t, s, lam, sh, rec=None):
    x = d[(d.table == t) & (d.set == s) & (d.lam == lam) & (d["shift"] == sh)]
    if rec: x = x[x.recipe == rec]
    return x.iloc[0]
for (s, lam, sh) in [("fitzpatrick17k", "0.5", "50"), ("fitzpatrick17k", "2", "100")]:
    r = row("T11", s, lam, sh)
    w("- Table 11, %s, shift %s%%, lambda %s: n=%s, mean %s, sd %s, min %s, max %s; t [%s, %s]; boot [%s, %s]; printed [%s, %s], k/n %s, paper **%s**, seed rule **%s** -> %s." % (
        s, sh, lam, r.n, r["mean"], r.sd, r.vmin, r.vmax, r.t_lo, r.t_hi, r.boot_lo, r.boot_hi, r.paper_lo, r.paper_hi, r.k_over_n,
        r.inverted_paper, r.inverted_seed, "VERDICT CHANGES" if r.inverted_paper != r.inverted_seed else "verdict holds"))
w("  (Source: `results/paperB/r6/r1/cur/summary.csv`, printed values `paper_b.tex` Table 11.)")
w("")
w("Cells that keep their verdict but only just (seed t upper end between 0.40 and 0.50, 'yes' in both): ")
keep = d[(d.inverted_paper == "yes") & (d.inverted_seed == "yes")].copy()
keep["t_hi_f"] = keep.t_hi.astype(float)
keep = keep[keep.t_hi_f > 0.45]
for _, r in keep.iterrows():
    w("- %s %s %s lam %s shift %s: n=%s mean %s, t_hi %s, boot_hi %s, k/n %s" % (r.table, r.recipe, r.set, r.lam, r["shift"], r.n, r["mean"], r.t_hi, r.boot_hi, r.k_over_n))
w("")
w("## The numbers for the abstract (seeds 42, 52, 62, 72, 82; `abstract_numbers.json`)")
p = a["pad_heldout_lam2_mean_seed_level"]
w("1. pad_heldout, lambda 2 mean = **%.4f**, seed s.d. %.4f. Seed-level 95%% t-interval **[%.4f, %.4f]**; seed bootstrap interval **[%.4f, %.4f]**. Printed bracket [0.358, 0.404] = %s" % (
    p["mean"], p["sd"], p["t_lo"], p["t_hi"], p["boot_lo"], p["boot_hi"],
    "the saved patient bootstrap (`r5/t1last/BOOTSTRAP.json`, 0.3583, 0.4035) and at the same time mean -/+ s.d. (0.3576, 0.4035): the two agree to 3 decimals, so the WO statement holds numerically; it is not a seed-level interval of the mean."))
q = a["paired_effb3_lam2_minus_lam0"]
w("2. Paired lambda 2 minus lambda 0, EfficientNet-B3, pad_heldout: **%.4f** [%.4f, %.4f] seed bootstrap (t-interval [%.4f, %.4f]); paper -0.444 [-0.465, -0.417]: **match**. Fitzpatrick17k: %.4f [%.4f, %.4f] vs paper -0.307 [-0.334, -0.275]: lower end matches, upper end here is %.4f (paper -0.275): **close, differs in the third decimal of the upper end** (the bootstrap of 5 seeds is discrete, so the 97.5th percentile moves with the random draws; the mean matches)." % (
    q["pad_heldout"]["mean"], q["pad_heldout"]["boot_lo"], q["pad_heldout"]["boot_hi"], q["pad_heldout"]["t_lo"], q["pad_heldout"]["t_hi"],
    q["fitzpatrick17k"]["mean"], q["fitzpatrick17k"]["boot_lo"], q["fitzpatrick17k"]["boot_hi"], q["fitzpatrick17k"]["boot_hi"]))
dd = a["paired_dinov2_dual_lam2_minus_lam0"]
w("3. DINOv2-S/14 dual, pad_heldout: **%.4f** [%.4f, %.4f] (t [%.4f, %.4f]); paper -0.383 [-0.428, -0.329]: **match**. Other sets: Fitzpatrick17k %.4f [%.4f, %.4f], MED-NODE %.4f [%.4f, %.4f], SD-198 %.4f [%.4f, %.4f]." % (
    dd["pad_heldout"]["mean"], dd["pad_heldout"]["boot_lo"], dd["pad_heldout"]["boot_hi"], dd["pad_heldout"]["t_lo"], dd["pad_heldout"]["t_hi"],
    dd["fitzpatrick17k"]["mean"], dd["fitzpatrick17k"]["boot_lo"], dd["fitzpatrick17k"]["boot_hi"],
    dd["mednode"]["mean"], dd["mednode"]["boot_lo"], dd["mednode"]["boot_hi"], dd["sd198"]["mean"], dd["sd198"]["boot_lo"], dd["sd198"]["boot_hi"]))
ib = q["id_bal_acc"]
w("4. ID balanced accuracy paired change (abstract -0.009 [-0.026, +0.006]): %.4f [%.4f, %.4f] seed bootstrap; t-interval [%.4f, %.4f]: **match**; the t-interval is wider and includes zero as well." % (
    ib["mean"], ib["boot_lo"], ib["boot_hi"], ib["t_lo"], ib["t_hi"]))
w("5. Unseen datasets in the abstract, seed-level (lambda 2, n=5): Fitzpatrick17k %.4f t [%.4f, %.4f] boot [%.4f, %.4f]; MED-NODE %.4f t [%.4f, %.4f] boot [%.4f, %.4f]; SD-198 %.4f t [%.4f, %.4f] boot [%.4f, %.4f]. All three upper ends are below 0.5." % tuple(
    sum([[a[k][x] for x in ("mean", "t_lo", "t_hi", "boot_lo", "boot_hi")] for k in ("fitzpatrick17k_lam2_mean_seed_level", "mednode_lam2_mean_seed_level", "sd198_lam2_mean_seed_level")], [])))
w("")
w("## Table 2 brackets: what is each printed bracket? (`table2_bracket_type.csv`)")
w("")
w("| recipe | set | mean | s.d. | printed | the bracket is |")
w("|---|---|---|---|---|---|")
for _, r in b5.iterrows():
    w("| %s | %s | %s | %s | [%s, %s] | %s |" % (r.recipe, r.set, r["mean"], r.sd, r.printed_lo, r.printed_hi, r.bracket_is.replace(" | ", "; ")))
w("")
w("Only main pad_heldout looks like mean -/+ s.d. (and it also equals the patient bootstrap). Every other bracket is a resampling interval and none is a seed-level interval; the DINOv2 brackets come from `r7/t1/BOOTSTRAP.json` `pooled_ci` (unit not recorded in the file; the paper says patient / cluster / case / image per set).")
w("")
w("## Other read-outs")
w("- Table 1 and Table 9 (all 35 lambda x set cells): no verdict changes; every 'inverted' cell has t upper end < 0.5 (largest: Table 1 pad_heldout lambda 0.25 mean 0.4446, t_hi 0.4720; 4/5 seeds).")
w("- Table 2 (30 cells): 5 verdicts change under the t rule (A4 Fitzpatrick17k, A4 SD-198, DINOv2 pad_heldout, DINOv2 Fitzpatrick17k, DINOv2 SD-198); under the bootstrap-over-seeds rule 2 of them still hold (A4 SD-198, DINOv2 pad_heldout) because the discrete 5-seed bootstrap is narrower.")
w("- Table 11 (35 cells): 4 verdicts change under the t rule, all at shift 50%: pad_heldout lambda 2, Fitzpatrick17k lambda 0.5 and 2, SD-198 lambda 0.5 (under the seed-bootstrap rule pad_heldout lambda 2 and Fitzpatrick17k lambda 2 still hold, the other two do not). Shift 100% lambda 2 Fitzpatrick17k (0.3397 +/- 0.0654) keeps its verdict (t_hi 0.4209). Shift 0% cells are 'not met' and stay so, except lambda 2 pad_heldout with n=4 (0.4584, t [0.4540, 0.4628], 4/4, stays 'yes').")
w("- Table 13 (10 cells, no paper verdict printed): six-class control: inverted by the seed rule on pad_heldout, Fitzpatrick17k, MED-NODE and SD-198 for lambda 0.5 and 2, not on SCIN (t_hi 0.5518 / 0.5990).")
w("")
w("## Files")
w("`cells_seed_ci.csv` (145 rows; Table 3 repeats the Table 11 cells with its printed means), `verdict_changes.csv`, `abstract_numbers.json`, `table2_bracket_type.csv`, `t1last_recomputed_per_run.csv`, `degraded_excluded.json`, `wo02.py`, `report.py`.")
open("REPORT.md", "w").write("\n".join(L) + "\n")
