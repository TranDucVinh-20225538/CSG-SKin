#!/usr/bin/env python3
"""Add archive_out / archive_2019test to existing scores_A packs (milk already done)."""
from __future__ import annotations
import json, os, socket, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path.home() / "midl_rev/wo17"
W40 = Path.home() / "midl_rev/wo40"
W41 = Path.home() / "midl_rev/wo41"
OUT = Path.home() / "midl_rev/wo44"
SCORES = OUT / "scores_A"
sys.path[:0] = [str(ROOT / "scripts"), str(W17 / "code"), str(W41 / "code"), "/data2/hpcshared/Vinh/CSG-Skin"]
import r5_common as R
from wo17_models import BottleneckLit
from src.datasets.skin_dataset import build_val_transform_robust
from eval_fitz_domain_axis import FolderJpegDataset
from run_A_forward import jobs, load_net, collect_z_logits

DET = "mahalanobis_classcond"


def loaders_archive(workers=4, batch=64):
    tf = build_val_transform_robust()
    out = {}
    meta = {}
    for name in ("archive_out", "archive_2019test"):
        mpath = OUT / "data" / name / "manifest.csv"
        if not mpath.exists():
            continue
        df = pd.read_csv(mpath)
        paths = df.path.astype(str).tolist()
        if not paths:
            continue
        out[name] = DataLoader(FolderJpegDataset(paths, tf), batch_size=batch, shuffle=False,
                               num_workers=workers, pin_memory=True)
        meta[name] = df
    return out, meta


def main():
    tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    rows = jobs()
    config, ckpt_kind, lam, seed, tag, cfg_path, ckpt, feat_dir = rows[tid]
    out = SCORES / f"{config}_{ckpt_kind}_{tag}.npz"
    if not out.exists():
        raise SystemExit(f"missing base pack {out}")
    payload = dict(np.load(out, allow_pickle=True))
    if "archive_out__maha" in payload and "archive_2019test__maha" in payload:
        print("skip_done archive", out, flush=True)
        return
    loaders, man = loaders_archive(workers=int(os.environ.get("WO44_WORKERS", "4")))
    if not loaders:
        raise SystemExit("no archive manifests")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== A archive fwd tid={tid} {config}/{ckpt_kind} s={seed} node={socket.gethostname()} ===", flush=True)
    t0 = time.time()
    net, _ = load_net(cfg_path, ckpt, device)
    tr = dict(np.load(feat_dir / "isic_train.npz"))
    det = R.Detectors(tr["z"], tr["labels"], 8)
    for name, loader in loaders.items():
        pack = collect_z_logits(net, loader, device)
        sc, _ = det.scores(pack["z"], pack["logits"])
        payload[f"{name}__z"] = pack["z"]
        payload[f"{name}__logits"] = pack["logits"]
        payload[f"{name}__maha"] = np.asarray(sc[DET], np.float64)
        payload[f"{name}__labels"] = pack["labels"]
        df = man[name]
        # store as unicode fixed, not object
        ids = df.isic_id.astype(str).to_numpy() if "isic_id" in df.columns else np.array([Path(p).stem for p in df.path], dtype="U32")
        payload[f"{name}__image_id"] = np.asarray(ids, dtype="U32")
        if "diagnosis_3" in df.columns:
            payload[f"{name}__diagnosis"] = df.diagnosis_3.astype(str).to_numpy(dtype="U64")
        elif "diagnosis" in df.columns:
            payload[f"{name}__diagnosis"] = df.diagnosis.astype(str).to_numpy(dtype="U64")
        print(name, pack["z"].shape, flush=True)
    # also rewrite milk diagnosis/image_id as U if object
    for name in ("milk_out", "milk_in"):
        for key in (f"{name}__image_id", f"{name}__diagnosis"):
            if key in payload and payload[key].dtype == object:
                payload[key] = np.asarray(payload[key].astype(str), dtype="U64")
    np.savez_compressed(out, **payload)
    meta_path = SCORES / f"{config}_{ckpt_kind}_{tag}.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["archive_gpu_hours"] = (time.time() - t0) / 3600.0
    meta["sets"] = sorted({k.split("__")[0] for k in payload if "__" in k})
    meta_path.write_text(json.dumps(meta, indent=1))
    print("updated", out, "gpu_h", meta["archive_gpu_hours"], flush=True)


if __name__ == "__main__":
    main()
