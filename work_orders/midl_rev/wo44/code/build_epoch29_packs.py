#!/usr/bin/env python3
"""Build wo42-style score packs for single-head epoch 29 (10 runs) -> ~/midl_rev/wo44/scores_epoch29/.
Metadata (group/label_name/subset/image_id) copied from the wo42 single_head last pack of the same tag
(same split / same file order); logits, maha from the epoch_29 features/scores.npz."""
from __future__ import annotations
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from wo44_common import *  # noqa
from src.utils import ood_metrics  # noqa: E402


def fit_maha(ztr, ytr):
    means, prec = ood_metrics.compute_mahalanobis_params_from_arrays(
        ztr, np.asarray(ytr, int), num_classes=8, reg_eps=1e-3)
    return means.astype(np.float64), prec.astype(np.float64)


def maha_min(z, means, prec):
    z = np.asarray(z, np.float64)
    zp = z @ prec
    d2 = np.maximum(np.einsum("nd,nd->n", zp, z)[:, None] + np.einsum("cd,dk,ck->c", means, prec, means)[None, :]
                    - 2.0 * zp @ means.T, 0.0)
    return d2.min(1)


def main():
    SC29.mkdir(parents=True, exist_ok=True)
    log = []
    for r in list_runs():
        if r["checkpoint"] != "epoch29":
            continue
        tag, fd = r["tag"], r["feat_dir"]
        base = load_pack(SC42 / f"single_head_last_{tag}.npz")
        sc = dict(np.load(fd.parent / "scores.npz"))
        tr = dict(np.load(fd / "isic_train.npz"))
        means, prec = fit_maha(tr["z"], tr["labels"])
        payload = {}
        rec = dict(tag=tag, lam=r["lam"], seed=r["seed"], id_bal_table=r["id_bal"])
        for name in SETS:
            f = dict(np.load(fd / f"{name}.npz"))
            key = "id" if name == "isic_test" else name
            m_saved = sc.get(f"{key}__{DET}")
            m_re = maha_min(f["z"], means, prec)
            if m_saved is not None:
                rec[f"maxdiff_maha_{name}"] = float(np.abs(m_saved - m_re).max())
                maha = np.asarray(m_saved, np.float64)
            else:
                maha = m_re  # isic_val: not in scores.npz -> refit from isic_train (same detector)
                rec[f"maxdiff_maha_{name}"] = float("nan")
            n = len(maha)
            assert len(base[f"{name}__group"]) == n, (tag, name, len(base[f"{name}__group"]), n)
            if name in ("isic_val", "isic_test", "pad_heldout"):
                assert (base[f"{name}__label_isic"] == f["labels"].astype(int)).all(), (tag, name, "labels differ")
            payload[f"{name}__logits"] = f["logits"].astype(np.float32)
            payload[f"{name}__softmax"] = softmax(f["logits"]).astype(np.float32)
            payload[f"{name}__maha"] = maha
            for k in ("label_isic", "label_name", "subset", "group", "image_id"):
                payload[f"{name}__{k}"] = base[f"{name}__{k}"]
        payload["tau_isic_val95"] = np.array([float(np.quantile(payload["isic_val__maha"], 0.95))])
        payload["tau_isic_test95"] = np.array([float(np.quantile(payload["isic_test__maha"], 0.95))])
        # bal acc check
        from sklearn.metrics import balanced_accuracy_score
        yt = payload["isic_test__label_isic"]
        rec["id_bal_recomputed_test"] = float(balanced_accuracy_score(yt, payload["isic_test__logits"].argmax(1)))
        np.savez_compressed(r["pack"], **payload)
        rec["pack"] = str(r["pack"])
        rec["size_bytes"] = r["pack"].stat().st_size
        rec["tau_val95"] = float(payload["tau_isic_val95"][0])
        log.append(rec)
        print(tag, {k: v for k, v in rec.items() if k.startswith("maxdiff") or k.startswith("id_bal")}, flush=True)
    df = pd.DataFrame(log)
    df.to_csv(OUT / "scores_epoch29_index.csv", index=False)
    REPO_OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPO_OUT / "scores_epoch29_index.csv", index=False)
    print("built", len(df), "epoch29 packs", flush=True)


if __name__ == "__main__":
    main()
