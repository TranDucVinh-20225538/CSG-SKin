#!/usr/bin/env python3
"""WO-41 step0(b): 2-epoch loss compare train_wo41 (pad two-stream) vs train_wo17, same seed/node."""
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W17 = Path(os.path.expanduser("~/midl_rev/wo17"))
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
OUT = W41 / "step0"
OUT.mkdir(parents=True, exist_ok=True)

def run(cmd, log):
    print("CMD", " ".join(cmd), flush=True)
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, text=True)
    print(open(log).read()[-2000:], flush=True)
    if p.returncode != 0:
        raise SystemExit(p.returncode)

def parse_losses(adv_log):
    rows = [json.loads(l) for l in open(adv_log) if l.strip()]
    # keep step losses if present
    return rows

def main():
    py = str(ROOT / ".venv/bin/python")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/data2/hpcshared/Vinh/CSG-Skin:{ROOT}/scripts:{W17}/code"
    # train wo17 2 epochs
    cmd17 = [py, str(W17/"code/train_wo17.py"), "--item", "wo41step0", "--stage", "step0",
             "--backbone", "effb3", "--config", "T3_strong_cursched", "--bottleneck", "16",
             "--recipe", "current", "--lambda_adv", "2", "--seed", "42",
             "--max_epochs", "2", "--results_dir", str(OUT/"wo17"), "--ckpt_subdir", "wo41step0_wo17",
             "--eval_mode", "d1", "--skip_bestval", "--num_workers", "4", "--tag_prefix", "step0_"]
    # train wo41 2 epochs (pad default)
    cmd41 = [py, str(W41/"code/train_wo41.py"), "--item", "wo41step0", "--stage", "step0",
             "--backbone", "effb3", "--config", "T3_strong_cursched", "--bottleneck", "16",
             "--recipe", "current", "--lambda_adv", "2", "--seed", "42",
             "--max_epochs", "2", "--results_dir", str(OUT/"wo41"), "--ckpt_subdir", "wo41step0_wo41",
             "--eval_mode", "d1", "--skip_bestval", "--num_workers", "4", "--tag_prefix", "step0_",
             "--target_domain", "pad"]
    # run sequentially on same node
    import subprocess as sp
    for name, cmd, codepath in (("wo17", cmd17, W17/"code"), ("wo41", cmd41, W41/"code")):
        e = env.copy()
        e["PYTHONPATH"] = f"/data2/hpcshared/Vinh/CSG-Skin:{ROOT}/scripts:{codepath}"
        log = OUT / f"{name}_train.log"
        print("===", name, "===", flush=True)
        with open(log, "w") as f:
            p = sp.run(cmd, cwd=str(ROOT), env=e, stdout=f, stderr=subprocess.STDOUT, text=True)
        print(open(log).read()[-1500:], flush=True)
        if p.returncode != 0:
            raise SystemExit(f"{name} failed {p.returncode}")

    # compare adversary_log / metrics first steps
    def find_adv(root):
        cands = list(Path(root).rglob("adversary_log.jsonl"))
        return sorted(cands)[-1] if cands else None
    a17 = find_adv(OUT/"wo17"); a41 = find_adv(OUT/"wo41")
    print("adv logs", a17, a41, flush=True)
    r17 = [json.loads(l) for l in open(a17) if l.strip()] if a17 else []
    r41 = [json.loads(l) for l in open(a41) if l.strip()] if a41 else []
    # compare first-step loss_cls / loss_adv if present
    def first_loss(rows):
        for r in rows:
            for k in ("loss_cls", "train/loss_cls", "cls", "loss"):
                if k in r:
                    return float(r[k]), r
        return None, rows[0] if rows else {}
    # also metrics.csv
    def first_metric(root):
        ms = list(Path(root).rglob("metrics.csv"))
        if not ms: return None
        import pandas as pd
        df = pd.read_csv(sorted(ms)[-1])
        for col in ("train/loss_cls", "train/loss_adv"):
            if col in df.columns:
                s = df[col].dropna()
                if len(s):
                    return float(s.iloc[0])
        return None
    m17 = first_metric(OUT/"wo17"); m41 = first_metric(OUT/"wo41")
    # Compare first logged train/loss_cls from metrics
    diffs = {}
    # parse metrics fully
    import pandas as pd
    def losses(root):
        ms = list(Path(root).rglob("metrics.csv"))
        df = pd.read_csv(sorted(ms)[-1])
        out = {}
        for col in ("train/loss_cls", "train/loss_adv"):
            if col in df.columns:
                out[col] = [float(x) for x in df[col].dropna().tolist()]
        return out
    L17, L41 = losses(OUT/"wo17"), losses(OUT/"wo41")
    report = {"node": __import__("socket").gethostname(), "wo17": L17, "wo41": L41, "checks": []}
    ok = True
    for col in ("train/loss_cls", "train/loss_adv"):
        if not L17.get(col) or not L41.get(col):
            report["checks"].append({"item": col, "status": "missing"})
            ok = False
            continue
        d0 = abs(L17[col][0] - L41[col][0])
        st = "match" if d0 <= 1e-4 else "mismatch"
        if st == "mismatch": ok = False
        report["checks"].append({"item": f"{col}_step0", "status": st, "wo17": L17[col][0], "wo41": L41[col][0], "absdiff": d0})
        print(f"{st.upper()} {col} first: wo17={L17[col][0]:.6g} wo41={L41[col][0]:.6g} |d|={d0:.3e}", flush=True)
    json.dump(report, open(OUT/"loss_compare.json", "w"), indent=1)
    (OUT/"STEP0_LOSS.flag").write_text(f"ok={ok}\n")
    if not ok:
        raise SystemExit(2)
    print("=== step0 loss MATCH ===", flush=True)

if __name__ == "__main__":
    main()
