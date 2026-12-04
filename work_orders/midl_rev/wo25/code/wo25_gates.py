#!/usr/bin/env python
"""WO-25 step 2+4: gates.csv (per cell) + scores.csv (step-4 Rule A from saved
CELLS.json bootstrap). Read-only on saved numbers; GATE.md fixed beforehand."""
import csv, json
from pathlib import Path
OUT = Path(".")
cells = json.load(open("/tmp/r14_cells.json"))["cells"]
# R14 gate: ERM = ladv0_prior100 mean
ERM14 = cells["ladv0_prior100"]["id_bal"]["mean"]; TH14 = ERM14 - 0.03
def chk(cell):
    idm = cell["id_bal"]["mean"]; v1 = cell["V1"]["mean"]
    return idm, v1, idm >= TH14, v1 <= 0.60
gates = []
for key in ("ladv0_prior100", "ladv2_prior100", "ladv2_prior50", "ladv2_prior0"):
    c = cells[key]; idm, v1, cpass, ipass = chk(c)
    design = "shift clear (NV 0.5083->0.0771, TV 0.557) | priors prior100/50/0 present | last.ckpt | target split lesion-level (no patient id: partial)"
    gates.append(dict(pair="ISIC2019->MILK10k-dermoscopic (R14)", arm=key.split("_",1)[1], lam=key.split("_")[0].replace("ladv",""),
        n_seeds=c["id_bal"]["n"], id_mean=idm, comp_threshold=TH14, competence_pass=cpass, v1_mean=v1,
        invariance_pass=ipass, design_checks=design, both_gates_pass=bool(cpass and ipass)))
# R13 gates
ERM13 = (0.6643+0.6912+0.2561+0.5846)/4; TH13 = ERM13 - 0.03
gates += [
 dict(pair="DERM12345->MILK10k-clinical (R13)", arm="prior100", lam=2.0, n_seeds=4, id_mean=0.6363, comp_threshold=TH13,
      competence_pass=True, v1_mean=0.7826, invariance_pass=False,
      design_checks="FAIL: modality changed (not a dermoscopy pair); prior0 not run (STOPPED); target not patient-disjoint",
      both_gates_pass=False),
 dict(pair="DERM12345->MILK10k-clinical (R13)", arm="prior50", lam=2.0, n_seeds=1, id_mean=0.6188, comp_threshold=TH13,
      competence_pass=True, v1_mean=0.9002, invariance_pass=False,
      design_checks="FAIL: incomplete grid (1/5 seeds); prior0 not run; modality changed",
      both_gates_pass=False)]
# BCN->HAM: excluded by WO even though shift100 passes numerically
r = json.load(open("/data2/cmdir/home/toandq/CSG-Skin-paperB/results/paperB/r11/x4/RESULTS.json"))["cells"]["lam2|shift100"]
gates.append(dict(pair="BCN->HAM", arm="shift100", lam=2.0, n_seeds=5, id_mean=r["id_bal"]["mean"],
    comp_threshold=0.3617-0.03, competence_pass=True, v1_mean=r["v1"]["mean"], invariance_pass=True,
    design_checks="EXCLUDED BY WO-25 TEXT: BCN->HAM does not count (paper limitation pair)", both_gates_pass="excluded"))
with open(OUT / "gates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(gates[0].keys())); w.writeheader(); w.writerows(gates)
# ---- step 4 scores from saved bootstrap (CELLS.json) ----
PANELS = ["pad_ufes20", "fitzpatrick17k", "mednode", "sd198", "scin"]
srows = []
for key in ("ladv2_prior50", "ladv2_prior100", "ladv2_prior0"):
    for p in PANELS:
        b = cells[key]["ood"][p]["bootstrap"]["mahalanobis_classcond"]
        rule = "A" if (b["k_below"] >= 3 and b["ci_hi"] < 0.5) else ("B" if b["ci_hi"] < 0.5 else ("C" if b["ci_lo"] < 0.5 else "above"))
        srows.append(dict(cell=key, panel=p, mean=b["mean"], sd=b["sd"], ci_lo=b["ci_lo"], ci_hi=b["ci_hi"],
            k_below=b["k_below"], n_seeds=b["n_seeds"], rule=rule,
            verdict=("inverts (Rule A)" if rule == "A" else "does not invert (Rule %s)" % rule)))
with open(OUT / "scores.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(srows[0].keys())); w.writeheader(); w.writerows(srows)
print("gates:", len(gates), "| scores:", len(srows))
for g in gates: print(g["pair"][:28], g["arm"], "ID=%.4f (thr %.4f %s) V1=%.4f (%s) both=%s" % (g["id_mean"], g["comp_threshold"], g["competence_pass"], g["v1_mean"], g["invariance_pass"], g["both_gates_pass"]))
for s in srows: print(s["cell"], s["panel"], "%.4f [%.4f,%.4f] k=%d rule=%s %s" % (s["mean"], s["ci_lo"], s["ci_hi"], s["k_below"], s["rule"], s["verdict"]))
