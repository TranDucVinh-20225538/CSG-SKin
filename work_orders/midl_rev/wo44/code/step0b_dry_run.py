#!/usr/bin/env python3
"""WO-44 Step 0b: dry_run one new λ and diff config.json vs λ=2 reference."""
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path
from copy import deepcopy

REPO = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W41CODE = Path(os.path.expanduser("~/midl_rev/wo41/code"))
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
OUT = Path(os.path.expanduser("~/midl_rev/wo44"))
WO = REPO / "work_orders/midl_rev/wo44"
PY = str(REPO / ".venv/bin/python")
ENV = os.environ.copy()
ENV["LD_LIBRARY_PATH"] = "/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:" + ENV.get("LD_LIBRARY_PATH", "")
ENV["PYTHONPATH"] = f"/data2/hpcshared/Vinh/CSG-Skin:{REPO}/scripts:{W41CODE}:{W17/'code'}"
ENV["PYTHONUNBUFFERED"] = "1"

# keys allowed to differ
ALLOW = {
    "tag",
    "item",
    "stage",
    "weights",  # path
    # nested handled below
}


def strip_for_cmp(cfg: dict, *, drop_lam: bool) -> dict:
    c = deepcopy(cfg)
    for k in ("tag", "item", "stage", "weights", "erm_note"):
        c.pop(k, None)
    # model_kwargs has paths? lambda_adv; total_steps may depend on data
    mk = c.get("model_kwargs")
    if isinstance(mk, dict):
        mk = dict(mk)
        if drop_lam:
            mk.pop("lambda_adv", None)
        # cls_weight is array — keep
        c["model_kwargs"] = mk
    return c


def deep_diff(a, b, path=""):
    diffs = []
    if type(a) != type(b):
        return [f"{path}: type {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        keys = set(a) | set(b)
        for k in sorted(keys):
            p = f"{path}.{k}" if path else k
            if k not in a:
                diffs.append(f"{p}: missing in dry_run")
            elif k not in b:
                diffs.append(f"{p}: missing in ref")
            else:
                diffs.extend(deep_diff(a[k], b[k], p))
        return diffs
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: list len {len(a)} vs {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(deep_diff(x, y, f"{path}[{i}]"))
        return diffs
    # floats
    if isinstance(a, float) or isinstance(b, float):
        try:
            if abs(float(a) - float(b)) > 1e-9:
                diffs.append(f"{path}: {a!r} vs {b!r}")
        except Exception:
            if a != b:
                diffs.append(f"{path}: {a!r} vs {b!r}")
        return diffs
    if a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")
    return diffs


def run_dry(args, run_dir_hint: Path):
    cmd = [PY, str(W41CODE / "train_wo41.py"), *args, "--dry_run"]
    print("CMD", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(REPO), env=ENV, capture_output=True, text=True)
    print(r.stdout[-2000:] if r.stdout else "")
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"dry_run failed rc={r.returncode}")
    # config written under results_dir/stage/tag
    # parse tag from stdout
    tag = None
    for line in r.stdout.splitlines():
        if line.startswith("dry_run "):
            tag = line.split()[1]
            break
    assert tag, r.stdout
    cfg_path = run_dir_hint / tag / "config.json"
    # train_wo41: base/stage/tag
    return tag, cfg_path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # five-head: compare new λ=0.5 dry vs existing λ=2
    five_ref = W17 / "runs/stage2/single_effb3_k16_T3_strong_cursched_ladv2_s42/config.json"
    five_args = [
        "--item", "wo44", "--stage", "E5h", "--backbone", "effb3",
        "--config", "T3_strong_cursched", "--bottleneck", "16", "--recipe", "current",
        "--lambda_adv", "0.5", "--seed", "42", "--eval_mode", "full",
        "--skip_bestval", "--num_workers", "6", "--target_domain", "pad",
        "--run_tag", "single_effb3_k16_T3_strong_cursched_ladv0.5_s42",
        "--results_dir", str(OUT / "runs"), "--ckpt_subdir", "wo44",
    ]
    tag, cfgp = run_dry(five_args, OUT / "runs/E5h")
    # actual path
    cfgp = OUT / "runs/E5h" / tag / "config.json"
    assert cfgp.exists(), cfgp
    dry = json.loads(cfgp.read_text())
    ref = json.loads(five_ref.read_text())
    d1 = deep_diff(strip_for_cmp(dry, drop_lam=True), strip_for_cmp(ref, drop_lam=True))
    # filter path-like diffs in model_kwargs if any
    rows.append({
        "config": "five_head", "dry_tag": tag, "ref": str(five_ref),
        "n_diffs": len(d1), "ok": len(d1) == 0, "diffs": d1[:50],
        "dry_lambda": dry.get("model_kwargs", {}).get("lambda_adv"),
        "ref_lambda": ref.get("model_kwargs", {}).get("lambda_adv"),
    })
    print("five_head diffs", len(d1))
    for x in d1[:20]:
        print(" ", x)

    # single-head
    single_ref = W41 / "runs/partC/wo41C_single_k16_s07_ladv2_s42_recp8/config.json"
    single_args = [
        "--item", "wo44", "--stage", "E1h", "--backbone", "effb3",
        "--config", "gw_lr30_d1", "--bottleneck", "16", "--recipe", "p8",
        "--lambda_adv", "0.5", "--seed", "42", "--eval_mode", "full",
        "--save_epoch_ckpts", "--num_workers", "6", "--target_domain", "pad",
        "--run_tag", "wo41C_single_k16_s07_ladv0.5_s42_recp8",
        "--results_dir", str(OUT / "runs"), "--ckpt_subdir", "wo44",
    ]
    tag2, _ = run_dry(single_args, OUT / "runs/E1h")
    cfgp2 = OUT / "runs/E1h" / tag2 / "config.json"
    dry2 = json.loads(cfgp2.read_text())
    ref2 = json.loads(single_ref.read_text())
    d2 = deep_diff(strip_for_cmp(dry2, drop_lam=True), strip_for_cmp(ref2, drop_lam=True))
    rows.append({
        "config": "single_head", "dry_tag": tag2, "ref": str(single_ref),
        "n_diffs": len(d2), "ok": len(d2) == 0, "diffs": d2[:50],
        "dry_lambda": dry2.get("model_kwargs", {}).get("lambda_adv"),
        "ref_lambda": ref2.get("model_kwargs", {}).get("lambda_adv"),
    })
    print("single_head diffs", len(d2))
    for x in d2[:20]:
        print(" ", x)

    out = {"ok": all(r["ok"] for r in rows), "rows": rows}
    (OUT / "step0b_results.json").write_text(json.dumps(out, indent=2))
    WO.mkdir(parents=True, exist_ok=True)
    (WO / "step0b_results.json").write_text(json.dumps(out, indent=2))
    print("STEP0b", "OK" if out["ok"] else "MISMATCH")
    return 0 if out["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
