import os, sys
import numpy as np, torch
from pathlib import Path
from torch.utils.data import DataLoader
sys.path.insert(0, "/data2/cmdir/home/toandq/CSG-Skin-paperB/scripts")
import r6_common as R, eval_final_gpu as fin, extract_phase13_features as x13, r5_ckpt_audit as A
from src.datasets.skin_dataset import SkinDataset, build_val_transform_robust
tag = "runB_orth1_ladv2_s42"
dev = torch.device("cuda")
print(torch.cuda.get_device_name(0), flush=True)
data = R.load_data()
ds = SkinDataset(data["val"], transform=build_val_transform_robust())
net = fin.load_csg(A.ITEM4_CKPT / tag / "last.ckpt", dev)
ref = np.load(str(R.RES) + "/r5/t1last/features_last/%s/isic_val.npz" % tag)
for variant in ("default", "no_tf32", "workers0"):
    if variant == "no_tf32":
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    nw = 0 if variant == "workers0" else 2
    pack = x13.collect_depths(net, DataLoader(ds, batch_size=64, shuffle=False, num_workers=nw), dev)
    d = np.abs(pack["z_lesion_norm"].astype(float) - ref["z_lesion_norm"].astype(float)).max(1)
    print(variant, "rows differing >0.05:", int((d > 0.05).sum()), "max", float(d.max()), "median", float(np.median(d)), flush=True)
