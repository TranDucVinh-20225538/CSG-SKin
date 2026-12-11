#!/usr/bin/env python3
"""WO-44 Mục E: aggregate dose-response from new runs + λ0/2 baselines."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, "/data2/hpcshared/Vinh/CSG-Skin")
import r5_common as C5
W17=Path.home()/"midl_rev/wo17"; W41=Path.home()/"midl_rev/wo41"; OUT=Path.home()/"midl_rev/wo44"
WO=ROOT/"work_orders/midl_rev/wo44"
SEEDS=[42,52,62,72,82]; GATE=0.528; OODS=["pad_heldout","fitzpatrick17k","mednode","sd198","scin"]
DET="mahalanobis_classcond"

def t_interval(vals):
    vals=np.asarray(vals,float); n=len(vals); m=float(vals.mean()); sd=float(vals.std(ddof=1)) if n>1 else 0.0
    if n<2: return m,sd,m,m
    tc=float(stats.t.ppf(0.975,n-1)); se=sd/math.sqrt(n); return m,sd,m-tc*se,m+tc*se

def lam_str(lam):
    x = float(lam)
    if abs(x - int(x)) < 1e-12:
        return str(int(x))
    s = ("%g" % x)
    return s

def five_tag(lam, seed):
    return f"single_effb3_k16_T3_strong_cursched_ladv{lam_str(lam)}_s{seed}"

def single_tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{lam_str(lam)}_s{seed}_recp8"

def auroc_scores(run_dir, ood):
    sc=dict(np.load(run_dir/"scores.npz"))
    sid,so=sc[f"id__{DET}"],sc[f"{ood}__{DET}"]
    return float(roc_auc_score(np.r_[np.zeros(len(sid)),np.ones(len(so))], np.r_[sid,so]))

def main():
    rows=[]
    # baselines λ0,2 from old
    for lam in (0,2):
        for seed in SEEDS:
            tag=five_tag(int(lam),seed)
            rd=W17/"runs/stage2"/tag
            s=json.load(open(rd/"summary.json"))
            id_bal=float(s["id_balanced_acc"])
            row=dict(config="five_head",lam=float(lam),seed=seed,tag=tag,source="wo17",
                     id_bal=id_bal,gate_meets=id_bal>=GATE,job_id="",node="",gpu_h=float(s.get("gpu_hours",s.get("gpu_h",float("nan")))),
                     epochs=int(s.get("epochs",s.get("max_epochs",40))),ckpt_epoch=-1)
            for o in OODS:
                row[f"auroc_{o}"]=auroc_scores(rd,o)
            rows.append(row)
            tag2=single_tag(int(lam),seed)
            rd2=W41/"runs/partC"/tag2
            s2=json.load(open(rd2/"summary.json"))
            id_bal=float(s2["id_balanced_acc"])
            row=dict(config="single_head",lam=float(lam),seed=seed,tag=tag2,source="wo41",
                     id_bal=id_bal,gate_meets=id_bal>=GATE,job_id="",node="",gpu_h=float(s2.get("gpu_hours",float("nan"))),
                     epochs=int(s2.get("epochs",40)),ckpt_epoch=-1)
            for o in OODS:
                row[f"auroc_{o}"]=auroc_scores(rd2,o)
            rows.append(row)
    # new λ
    for lam in (0.1,0.5,1.0):
        for seed in SEEDS:
            for config, stage, tag in (
                ("five_head","E5h", five_tag(lam,seed)),
                ("single_head","E1h", single_tag(lam,seed)),
            ):
                rd=OUT/"runs"/stage/tag
                if not (rd/"summary.json").exists():
                    rows.append(dict(config=config,lam=float(lam),seed=seed,tag=tag,source="wo44_missing"))
                    continue
                s=json.load(open(rd/"summary.json"))
                id_bal=float(s["id_balanced_acc"])
                row=dict(config=config,lam=float(lam),seed=seed,tag=tag,source="wo44",
                         id_bal=id_bal,gate_meets=id_bal>=GATE,
                         gpu_h=float(s.get("gpu_hours",float("nan"))),
                         epochs=int(s.get("epochs",40)),ckpt_epoch=-1,
                         job_id="",node=s.get("node",""))
                for o in OODS:
                    try: row[f"auroc_{o}"]=auroc_scores(rd,o)
                    except Exception as e: row[f"auroc_{o}"]=float("nan")
                rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"E_dose_response_per_run.csv",index=False,float_format="%.6f")
    # summary
    sum_rows=[]
    for (config,lam),g in df.dropna(subset=["id_bal"]).groupby(["config","lam"]):
        vals=g.id_bal.tolist(); mean,sd,lo,hi=t_interval(vals)
        sum_rows.append(dict(config=config,lam=float(lam),n=len(g),n_gate=int(g.gate_meets.sum()),
                             id_bal_mean=mean,id_bal_t_lo=lo,id_bal_t_hi=hi,
                             **{f"{c}_mean": float(g[c].mean()) for c in g.columns if c.startswith("auroc_")}))
    pd.DataFrame(sum_rows).to_csv(OUT/"E_dose_response_summary.csv",index=False,float_format="%.6f")
    for f in ("E_dose_response_per_run.csv","E_dose_response_summary.csv"):
        (WO/f).write_bytes((OUT/f).read_bytes())
    print("E eval rows",len(df),"complete",df.source.value_counts().to_dict())

if __name__=="__main__":
    main()
