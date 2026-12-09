#!/usr/bin/env python3
"""WO-41 part C array task: s07 two-stream, save epoch ckpts, full eval."""
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
W41 = Path(os.path.expanduser("~/midl_rev/wo41"))
LAMS = [0, 2]
SEEDS = [42, 52, 62, 72, 82]

def main():
    tid = int(os.environ["SLURM_ARRAY_TASK_ID"])
    lam = LAMS[tid // 5]
    seed = SEEDS[tid % 5]
    tag = f"wo41C_single_k16_s07_ladv{lam}_s{seed}"
    # dualproc decision
    use2 = False
    dec = W41 / "dualproc_decision.json"
    if dec.exists():
        use2 = bool(json.load(open(dec)).get("use_two_proc"))
    workers = 4
    py = str(ROOT / ".venv/bin/python")
    cmd = [
        py, str(W41 / "code/train_wo41.py"),
        "--item", "wo41", "--stage", "partC",
        "--backbone", "effb3", "--config", "gw_lr30_d1", "--bottleneck", "16",
        "--recipe", "p8", "--lambda_adv", str(lam), "--seed", str(seed),
        "--results_dir", str(W41 / "runs"), "--ckpt_subdir", "partC",
        "--eval_mode", "full", "--num_workers", str(workers),
        "--run_tag", tag, "--save_epoch_ckpts", "--skip_done",
        "--target_domain", "pad",
    ]
    print(json.dumps({"tid": tid, "tag": tag, "use_two_proc_mode": use2, "cmd": cmd}), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/data2/hpcshared/Vinh/CSG-Skin:{ROOT}/scripts:{W41}/code"
    env["PYTHONUNBUFFERED"] = "1"
    # If 2proc mode: pair tasks (0 with 1, 2 with 3, ...) — handled by sbatch packing, not here.
    # Each array task is still one process; packing is via --ntasks or wrapper.
    p = subprocess.run(cmd, cwd=str(ROOT), env=env)
    meta = {"tid": tid, "lam": lam, "seed": seed, "tag": tag, "rc": p.returncode,
            "node": __import__("socket").gethostname()}
    outd = W41 / "runs" / "partC_task_meta"; outd.mkdir(parents=True, exist_ok=True)
    (outd / f"{tid}.json").write_text(json.dumps(meta, indent=1))
    # write interim epoch table snippet if run dir exists
    rund = W41 / "runs" / "partC" / tag
    if (rund / "epoch_checkpoints.json").exists() or (rund / "summary.json").exists():
        pass
    raise SystemExit(p.returncode)

if __name__ == "__main__":
    main()
