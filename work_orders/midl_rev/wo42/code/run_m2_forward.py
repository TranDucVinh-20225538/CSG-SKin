#!/usr/bin/env python3
"""WO-42 Mục 2: forward BottleneckNet, save backbone pooled 1536-d features per set."""
from __future__ import annotations
import json, os, socket, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
OUT = Path(os.path.expanduser("~/midl_rev/wo42"))
FEAT = OUT / "feat1536"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(W17 / "code"))
sys.path.insert(0, "/data2/hpcshared/Vinh/CSG-Skin")
import r5_common as R
from wo17_models import BottleneckLit
from src.datasets.skin_dataset import SkinDataset, build_val_transform_robust
from eval_fitz_domain_axis import FolderJpegDataset

SETS = ["isic_train", "isic_val", "isic_test", "pad_heldout", "fitzpatrick17k", "mednode", "sd198", "scin"]
SEEDS = [42, 52, 62, 72, 82]


def jobs():
    rows = []
    for lam in (0, 2):
        for seed in SEEDS:
            tag = f"single_effb3_k16_T3_strong_cursched_ladv{lam}_s{seed}"
            rows.append(("five_head", "last", lam, seed, tag,
                         W17 / "runs/stage2" / tag / "config.json",
                         W17 / "ckpt/stage2/stage2" / tag / "last.ckpt"))
            bests = sorted((W17 / "ckpt/stage2/stage2" / tag).glob("best-*.ckpt"))
            rows.append(("five_head", "bestval", lam, seed, tag,
                         W17 / "runs/stage2" / tag / "config.json",
                         bests[0] if bests else None))
            tag2 = f"wo41C_single_k16_s07_ladv{lam}_s{seed}_recp8"
            rows.append(("single_head", "last", lam, seed, tag2,
                         W41 / "runs/partC" / tag2 / "config.json",
                         W17 / "ckpt/partC/partC" / tag2 / "last.ckpt"))
    return rows


def load_net(cfg_path, ckpt, device):
    cfg = json.load(open(cfg_path))
    kw = dict(cfg["model_kwargs"]); kw["pretrained"] = False
    k = int(cfg["bottleneck"])
    lit = BottleneckLit(bottleneck=k, **kw)
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)["state_dict"]
    lit.load_state_dict(sd)
    return lit.net.to(device).eval(), cfg


@torch.no_grad()
def collect_backbone(net, loader, device):
    zs, ys = [], []
    for batch in loader:
        x, y = batch[0], batch[1]
        x = x.to(device, non_blocking=True)
        feat = net.backbone(x)  # (B, 1536) pooled
        zs.append(feat.float().cpu().numpy())
        ys.append(y.numpy() if torch.is_tensor(y) else np.asarray(y))
    return {"feat1536": np.concatenate(zs), "labels": np.concatenate(ys)}


def make_loaders(D, workers=4, batch=64):
    tf = build_val_transform_robust()
    def L(ds):
        return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    sets = {
        "isic_train": SkinDataset(D["train"], tf),
        "isic_val": SkinDataset(D["val"], tf),
        "isic_test": SkinDataset(D["test"], tf),
        "pad_heldout": SkinDataset(D["pad_hold"], tf),
        "fitzpatrick17k": FolderJpegDataset(D["fitz"], tf),
    }
    for name, fr in D["extra"].items():
        sets[name] = FolderJpegDataset(fr.path.tolist(), tf)
    return {k: L(v) for k, v in sets.items()}


def main():
    tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    rows = jobs()
    assert 0 <= tid < len(rows), (tid, len(rows))
    config, ckpt_kind, lam, seed, tag, cfg_path, ckpt = rows[tid]
    out = FEAT / f"{config}_{ckpt_kind}_{tag}.npz"
    meta_path = FEAT / f"{config}_{ckpt_kind}_{tag}.json"
    FEAT.mkdir(parents=True, exist_ok=True)
    if out.exists() and meta_path.exists():
        print("skip_done", out, flush=True)
        return
    if ckpt is None or not Path(ckpt).exists():
        raise SystemExit(f"missing ckpt for {config} {ckpt_kind} {tag}: {ckpt}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    node = socket.gethostname()
    print(f"=== m2 forward tid={tid} {config}/{ckpt_kind} lam={lam} s={seed} ckpt={ckpt} node={node} ===", flush=True)
    t0 = time.time()
    net, cfg = load_net(cfg_path, ckpt, device)
    D = R.isic_lesion_data()
    loaders = make_loaders(D, workers=int(os.environ.get("WO42_WORKERS", "4")))
    payload = {}
    for name, loader in loaders.items():
        pack = collect_backbone(net, loader, device)
        payload[f"{name}__feat1536"] = pack["feat1536"].astype(np.float32)
        payload[f"{name}__labels"] = pack["labels"].astype(np.int32)
        print(name, pack["feat1536"].shape, flush=True)
        assert pack["feat1536"].shape[1] == 1536, pack["feat1536"].shape
    np.savez_compressed(out, **payload)
    meta = dict(
        config=config, checkpoint=ckpt_kind, lam=float(lam), seed=int(seed), tag=tag,
        ckpt=str(ckpt), out=str(out), node=node, gpu_hours=(time.time() - t0) / 3600.0,
        size_bytes=out.stat().st_size, feat_dim=1536,
    )
    meta_path.write_text(json.dumps(meta, indent=1))
    print("saved", out, "gpu_h", meta["gpu_hours"], flush=True)


if __name__ == "__main__":
    main()
