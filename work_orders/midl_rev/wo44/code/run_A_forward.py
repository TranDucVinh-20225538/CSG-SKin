#!/usr/bin/env python3
"""WO-44 Mục A.3: forward 30 (+optional epoch29) ckpts on milk/archive sets; save z+logits+maha."""
from __future__ import annotations
import json, os, socket, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W40 = Path(os.path.expanduser("~/midl_rev/wo40"))
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
W42 = Path(os.path.expanduser("~/midl_rev/wo42"))
OUT = Path(os.path.expanduser("~/midl_rev/wo44"))
SCORES = OUT / "scores_A"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(W17 / "code"))
sys.path.insert(0, str(W41 / "code"))
sys.path.insert(0, "/data2/hpcshared/Vinh/CSG-Skin")
import r5_common as R
from wo17_models import BottleneckLit
from src.datasets.skin_dataset import build_val_transform_robust
from eval_fitz_domain_axis import FolderJpegDataset

SEEDS = [42, 52, 62, 72, 82]
DET = "mahalanobis_classcond"


def five_tag(lam, seed):
    return f"single_effb3_k16_T3_strong_cursched_ladv{int(lam)}_s{seed}"


def single_tag(lam, seed):
    return f"wo41C_single_k16_s07_ladv{int(lam)}_s{seed}_recp8"


def jobs():
    rows = []
    for lam in (0, 2):
        for seed in SEEDS:
            tag = five_tag(lam, seed)
            rows.append(("five_head", "last", lam, seed, tag,
                         W17 / "runs/stage2" / tag / "config.json",
                         W17 / "ckpt/stage2/stage2" / tag / "last.ckpt",
                         W17 / "runs/stage2" / tag / "features"))
            bests = sorted((W17 / "ckpt/stage2/stage2" / tag).glob("best-*.ckpt"))
            rows.append(("five_head", "bestval", lam, seed, tag,
                         W17 / "runs/stage2" / tag / "config.json",
                         bests[0] if bests else None,
                         W40 / "runs_bestval" / tag / "features"))
            tag2 = single_tag(lam, seed)
            rows.append(("single_head", "last", lam, seed, tag2,
                         W41 / "runs/partC" / tag2 / "config.json",
                         W17 / "ckpt/partC/partC" / tag2 / "last.ckpt",
                         W41 / "runs/partC" / tag2 / "features"))
    # epoch 29
    for lam in (0, 2):
        for seed in SEEDS:
            tag2 = single_tag(lam, seed)
            rows.append(("single_head", "epoch29", lam, seed, tag2,
                         W41 / "runs/partC" / tag2 / "config.json",
                         W17 / "ckpt/partC/partC" / tag2 / "epoch-29.ckpt",
                         W41 / "runs/partC" / tag2 / "epoch_29" / "features"))
    return rows


def load_net(cfg_path, ckpt, device):
    cfg = json.load(open(cfg_path))
    kw = dict(cfg["model_kwargs"]); kw["pretrained"] = False
    lit = BottleneckLit(bottleneck=int(cfg["bottleneck"]), **kw)
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)["state_dict"]
    lit.load_state_dict(sd)
    return lit.net.to(device).eval(), cfg


@torch.no_grad()
def collect_z_logits(net, loader, device):
    zs, lgs, ys = [], [], []
    for batch in loader:
        x, y = batch[0], batch[1]
        x = x.to(device, non_blocking=True)
        logits, z = net(x)  # BottleneckNet: classifier(z), z
        zs.append(z.float().cpu().numpy())
        lgs.append(logits.float().cpu().numpy())
        ys.append(y.numpy() if torch.is_tensor(y) else np.asarray(y))
    return {
        "z": np.concatenate(zs).astype(np.float32),
        "logits": np.concatenate(lgs).astype(np.float32),
        "labels": np.concatenate(ys).astype(np.int32),
    }


def new_set_loaders(workers=4, batch=64):
    tf = build_val_transform_robust()
    def L(paths):
        ds = FolderJpegDataset(paths, tf)
        return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)

    sets = {}
    meta = {}
    def man(name):
        fro = OUT / "data/frozen" / name / "manifest.csv"
        cur = OUT / "data" / name / "manifest.csv"
        return fro if fro.exists() else cur
    for name, mpath in (
        ("milk_out", man("milk_out")),
        ("milk_in", man("milk_in")),
        ("archive_out", OUT / "data/archive_out/manifest.csv"),
        ("archive_2019test", OUT / "data/archive_2019test/manifest.csv"),
    ):
        if not mpath.exists():
            print("skip missing manifest", mpath, flush=True)
            continue
        df = pd.read_csv(mpath)
        paths = df.path.astype(str).tolist()
        if not paths:
            continue
        sets[name] = L(paths)
        meta[name] = df
    return sets, meta


def wo42_tau_and_id(config, ckpt_kind, tag):
    # epoch29 not in wo42 — use last pack for same tag for tau reference? WO says take from wo42.
    # For epoch29, compute tau from own isic_val maha in features/scores.
    if ckpt_kind == "epoch29":
        return None, None
    p = W42 / "scores" / f"{config}_{ckpt_kind}_{tag}.npz"
    d = np.load(p)
    return float(d["tau_isic_val95"][0]), d["isic_test__maha"]


def main():
    tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    rows = jobs()
    assert 0 <= tid < len(rows), (tid, len(rows))
    config, ckpt_kind, lam, seed, tag, cfg_path, ckpt, feat_dir = rows[tid]
    out = SCORES / f"{config}_{ckpt_kind}_{tag}.npz"
    meta_path = SCORES / f"{config}_{ckpt_kind}_{tag}.json"
    SCORES.mkdir(parents=True, exist_ok=True)
    if out.exists() and meta_path.exists():
        print("skip_done", out, flush=True)
        return
    if ckpt is None or not Path(ckpt).exists():
        raise SystemExit(f"missing ckpt {ckpt}")
    loaders, man = new_set_loaders(workers=int(os.environ.get("WO44_WORKERS", "4")))
    if not loaders:
        raise SystemExit("no A manifests ready")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    node = socket.gethostname()
    print(f"=== A forward tid={tid} {config}/{ckpt_kind} lam={lam} s={seed} node={node} ===", flush=True)
    t0 = time.time()
    net, cfg = load_net(cfg_path, ckpt, device)
    # fit Maha on saved isic_train z
    tr = dict(np.load(feat_dir / "isic_train.npz"))
    det = R.Detectors(tr["z"], tr["labels"], 8)
    te = dict(np.load(feat_dir / "isic_test.npz"))
    # id maha: prefer wo42 pack; else from scores.npz / recompute
    tau_v, id_maha = wo42_tau_and_id(config, ckpt_kind, tag)
    if id_maha is None:
        scp = feat_dir.parent / "scores.npz"
        if scp.exists() and f"id__{DET}" in np.load(scp):
            id_maha = np.load(scp)[f"id__{DET}"]
        else:
            id_maha, _ = det.scores(te["z"], te["logits"])
            id_maha = id_maha[DET]
        # tau from val
        va = dict(np.load(feat_dir / "isic_val.npz"))
        mv, _ = det.scores(va["z"], va["logits"])
        tau_v = float(np.quantile(mv[DET], 0.95))
    payload = {
        "isic_test__maha": np.asarray(id_maha, np.float64),
        "tau_isic_val95": np.array([tau_v]),
    }
    for name, loader in loaders.items():
        pack = collect_z_logits(net, loader, device)
        sc, _ = det.scores(pack["z"], pack["logits"])
        payload[f"{name}__z"] = pack["z"]
        payload[f"{name}__logits"] = pack["logits"]
        payload[f"{name}__maha"] = np.asarray(sc[DET], np.float64)
        payload[f"{name}__labels"] = pack["labels"]
        df = man[name]
        payload[f"{name}__image_id"] = df.isic_id.astype(str).to_numpy() if "isic_id" in df.columns else df.path.astype(str).map(lambda p: Path(p).stem).to_numpy()
        if "diagnosis" in df.columns:
            payload[f"{name}__diagnosis"] = df.diagnosis.astype(str).to_numpy()
        print(name, pack["z"].shape, "maha", float(np.mean(sc[DET])), flush=True)
    np.savez_compressed(out, **payload)
    meta = dict(
        config=config, checkpoint=ckpt_kind, lam=float(lam), seed=int(seed), tag=tag,
        ckpt=str(ckpt), out=str(out), node=node, gpu_hours=(time.time() - t0) / 3600.0,
        sets=list(loaders.keys()), size_bytes=out.stat().st_size,
    )
    meta_path.write_text(json.dumps(meta, indent=1))
    print("saved", out, "gpu_h", meta["gpu_hours"], flush=True)


if __name__ == "__main__":
    main()
