#!/usr/bin/env python3
"""WO-40 mục 1: forward best-XX.ckpt (and last.ckpt sanity for 2 tags) into ~/midl_rev/wo40/runs_bestval/<tag>/."""
from __future__ import annotations
import json, os, socket, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(W17 / "code"))
import r5_common as R
import r5_p9v2 as V
from wo17_models import BottleneckLit
from sklearn.metrics import roc_auc_score

TAGS = [f"single_effb3_k16_T3_strong_cursched_ladv{lam}_s{s}"
        for lam in (0, 2) for s in (42, 52, 62, 72, 82)]
SANITY_TAGS = {
    "single_effb3_k16_T3_strong_cursched_ladv0_s42",
    "single_effb3_k16_T3_strong_cursched_ladv2_s42",
}
CKPT_ROOT = W17 / "ckpt/stage2/stage2"
RUN_ROOT = W17 / "runs/stage2"
OUT_ROOT = W40 / "runs_bestval"


def find_best(tag: str) -> Path:
    d = CKPT_ROOT / tag
    bests = sorted(d.glob("best-*.ckpt"))
    if len(bests) != 1:
        raise SystemExit(f"expected exactly one best-*.ckpt in {d}, found {bests}")
    return bests[0]


def load_net(tag: str, ckpt: Path, device):
    cfg = json.load(open(RUN_ROOT / tag / "config.json"))
    kw = dict(cfg["model_kwargs"]); kw["pretrained"] = False
    k = int(cfg["bottleneck"])
    ev = BottleneckLit(bottleneck=k, **kw)
    sd = torch.load(str(ckpt), map_location="cpu")["state_dict"]
    ev.load_state_dict(sd)
    return ev.net.to(device).eval(), cfg


def maha_auroc_pad(feat_dir: Path) -> float:
    """Class-cond Maha AUROC pad_heldout vs isic_test, key z (WO-17)."""
    sys.path.insert(0, os.path.expanduser("~/midl_rev/wo07"))
    import wo07 as W7
    M = W7.Maha(str(feat_dir), key="z")
    sid, _, _ = M.score("isic_test")
    so, _, _ = M.score("pad_heldout")
    return float(W7.auroc(sid, so))


def hygiene(feat_dir: Path) -> dict:
    out = {}
    for n in ("isic_train", "isic_val", "isic_test", "pad_heldout"):
        z = np.load(feat_dir / f"{n}.npz")["z"]
        out[n] = dict(max_abs_z=float(np.abs(z).max()), has_nan=bool(np.isnan(z).any()))
    return out


def main():
    tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    tag = TAGS[tid]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = R.isic_lesion_data()
    node = socket.gethostname()
    best = find_best(tag)
    print(f"=== WO-40 bestval task={tid} tag={tag} ckpt={best.name} node={node} ===", flush=True)

    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists() and (out / "features" / "pad_heldout.npz").exists():
        print("skip: already done", out, flush=True)
    else:
        net, cfg = load_net(tag, best, device)
        summ = R.eval_isic(lambda x: net(x), D, device, out, workers=4, mode="full")
        mx = hygiene(out / "features")
        if any(v["has_nan"] or v["max_abs_z"] > 1000 for v in mx.values()):
            (out / "CORRUPT_FEATURES.json").write_text(json.dumps({"max_abs_z": mx, "node": node}, indent=1))
            print("CORRUPT FEATURES", mx, flush=True)
            raise SystemExit(3)
        probe = V.heldout_probe(out)
        summ.update(dict(
            tag=tag, node=node, checkpoint=str(best), best_ckpt_name=best.name,
            v1=probe["V1"]["bal_acc_mean"], v1_sd=probe["V1"]["bal_acc_sd"],
            heldout_probe="heldout_probe.json", max_abs_z={k: v["max_abs_z"] for k, v in mx.items()},
            degraded=bool(summ["id_balanced_acc"] < 0.25),
            gate_meets_0_528=bool(summ["id_balanced_acc"] >= 0.528),
        ))
        (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
        # copy config for provenance
        (out / "config.json").write_text((RUN_ROOT / tag / "config.json").read_text())
        print("saved", out / "summary.json", "id_bal", summ["id_balanced_acc"],
              "maha pad", summ["ood"]["pad_heldout"]["mahalanobis_classcond"], "v1", summ["v1"], flush=True)

    # last.ckpt sanity on same node for 2 tags
    if tag in SANITY_TAGS:
        san = out / "sanity_last"
        san.mkdir(parents=True, exist_ok=True)
        last = CKPT_ROOT / tag / "last.ckpt"
        net, _ = load_net(tag, last, device)
        R.eval_isic(lambda x: net(x), D, device, san, workers=4, mode="full")
        a_new = maha_auroc_pad(san / "features")
        a_old = maha_auroc_pad(RUN_ROOT / tag / "features")
        diff = abs(a_new - a_old)
        rec = dict(tag=tag, node=node, auroc_new=a_new, auroc_saved=a_old, absdiff=diff,
                   ok=bool(diff <= 1e-3))
        (out / "sanity_last.json").write_text(json.dumps(rec, indent=1) + "\n")
        print("SANITY last", json.dumps(rec), flush=True)
        if not rec["ok"]:
            print("SANITY FAIL: AUROC diff > 1e-3 — STOP", flush=True)
            raise SystemExit(4)
    print("=== done", tag, "===", flush=True)


if __name__ == "__main__":
    main()
