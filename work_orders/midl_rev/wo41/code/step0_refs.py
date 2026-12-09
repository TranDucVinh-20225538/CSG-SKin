#!/usr/bin/env python3
import json
from pathlib import Path
ROOT=Path('/data2/cmdir/home/toandq/CSG-Skin-paperB')
# ERM single encoder from WO-17 PRECOMMIT / known 0.5585 ± 0.0219
# R14 λ0 prior100 id bal from summaries on disk if present
rows=[]
r14=ROOT/'results/paperB/r14_pair3/runs'
for s in (42,52,62,72,82):
    p=r14/f'r14_ladv0_prior100_s{s}/summary.json'
    if p.exists():
        j=json.load(open(p))
        idb=j.get('id_balanced_acc') or j.get('metrics',{}).get('id',{}).get('bal_acc')
        rows.append({'tag':p.parent.name,'id_bal':idb})
out={'erm_single_printed':{'mean':0.5585,'sd':0.0219,'n':5},
     'r14_lam0_prior100':rows,
     'gate':0.528,
     'milk_splits':{
       'milk_adv':str(ROOT/'data/r14_pair3/processed/milk_adv.csv'),
       'milk_heldout':str(ROOT/'data/r14_pair3/processed/milk_heldout.csv'),
       'exists_adv':(ROOT/'data/r14_pair3/processed/milk_adv.csv').exists(),
       'exists_heldout':(ROOT/'data/r14_pair3/processed/milk_heldout.csv').exists(),
     }}
Path('/data2/cmdir/home/toandq/midl_rev/wo41/step0_refs.json').write_text(json.dumps(out,indent=1))
print(json.dumps(out,indent=1))
