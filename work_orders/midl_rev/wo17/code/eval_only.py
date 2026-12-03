"""WO-17: re-evaluate saved last.ckpt files (d1: features + V1 + ID metrics) on a different node, to check the node002 corruption.
usage: eval_only.py <tag> [<tag> ...]  (tags of runs/screen/*); writes runs_reeval/screen/<tag>/summary_reeval.json"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/data2/cmdir/home/toandq/CSG-Skin-paperB/scripts"); sys.path.insert(0, "/data2/cmdir/home/toandq/midl_rev/wo17/code")
import numpy as np, torch
import r5_common as R
import r5_p9v2 as V
from wo17_models import BottleneckLit
W = Path("/data2/cmdir/home/toandq/midl_rev/wo17")
D = R.isic_lesion_data(); dev = torch.device("cuda")
for tag in sys.argv[1:]:
    cfg = json.load(open(W / "runs/screen" / tag / "config.json")); kw = dict(cfg["model_kwargs"]); k = cfg["bottleneck"]
    kw["pretrained"] = False
    ev = BottleneckLit(bottleneck=k, **kw)
    ev.load_state_dict(torch.load(str(W / "ckpt/screen/screen" / tag / "last.ckpt"), map_location="cpu")["state_dict"])
    net = ev.net.to(dev).eval()
    out = W / "runs_reeval/screen" / tag; out.mkdir(parents=True, exist_ok=True)
    summ = R.eval_isic(lambda x: net(x), D, dev, out, workers=4, mode="d1")
    mx = {n: float(np.abs(np.load(out / "features" / (n + ".npz"))["z"]).max()) for n in ("isic_train", "isic_val", "isic_test", "pad_heldout")}
    probe = V.heldout_probe(out)
    old = json.load(open(W / "runs/screen" / tag / "summary.json"))
    rec = dict(tag=tag, node=__import__("socket").gethostname(), v1=probe["V1"]["bal_acc_mean"], v1_sd=probe["V1"]["bal_acc_sd"], id_bal=summ["id_balanced_acc"],
               val_bal=summ["val_balanced_acc"], id_ece=summ["id_ece"], max_abs_z=mx, orig_v1=old["v1"], orig_id_bal=old["id_balanced_acc"], orig_val_bal=old["val_balanced_acc"])
    json.dump(rec, open(out / "summary_reeval.json", "w"), indent=1); print(json.dumps(rec, indent=1), flush=True)
