#!/usr/bin/env python3
"""WO-44 Muc A.0-A.1: build A-milk-out / A-milk-in image lists (MILK10k dermoscopic).

Dedup order (cumulative, logged to A_dedup_log.csv):
  1. isic_id in ISIC_2019_Training_Groundtruth.csv
  2. isic_id in ISIC Archive collection 65 (Challenge 2019 Training) or 72 (Test)  [public API]
  3. lesion_id shared with any ISIC 2019 image (R14 lesion API cache; ISIC 2019 = GT csv U coll 65/72)
  4. pHash (64-bit, 8x8) Hamming <= 6 vs all 25,331 ISIC 2019 training images

No image binaries are copied; manifests list absolute paths to jpgs in r14_pair3/dermoscopic.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
R14 = REPO / "data/r14_pair3"
R14_RES = REPO / "results/paperB/r14_pair3"
ISIC19_GT = Path("/data2/hpcshared/Vinh/CSG-Skin/data/ISIC_2019_Training_Groundtruth.csv")
ISIC19_IMG = Path("/data2/hpcshared/Vinh/CSG-Skin/data/lesion_only_images/ISIC_2019_Training_Input")
OUT = Path.home() / "midl_rev/wo44"
CACHE = OUT / "cache_A"
HAMMING_MAX = 6
# Step 3 reference set: "gt" (default; matches R14: lesions linked to ISIC_2019_Training_Groundtruth images)
# or "gt+coll" (stricter: also lesions linked to any image in collections 65/72, incl. 2019 Test).
STEP3_IDS = os.environ.get("STEP3_IDS", "gt")
SUF = "" if STEP3_IDS == "gt" else "_strict"
OUT_CLASSES = ["INF", "BEN_OTH", "MAL_OTH"]
IN_CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "SCCKA", "VASC"]
UA = "ISIC-research-dedup/1.0"
NOTES = []


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------- collections
def fetch_collection_ids(cid):
    cache = CACHE / f"collection_{cid}_ids.txt"
    if cache.exists():
        return set(cache.read_text().split())
    ids, url = [], f"https://api.isic-archive.com/api/v2/images/search/?limit=100&collections={cid}&fields=isic_id"
    n = 0
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    d = json.load(r)
                break
            except Exception as e:  # noqa: BLE001
                log("retry", cid, attempt, e)
                time.sleep(2 + 3 * attempt)
        else:
            raise RuntimeError(f"collection {cid} fetch failed at page {n}")
        ids += [x["isic_id"] for x in d["results"]]
        url = d.get("next")
        n += 1
        if n % 20 == 0:
            log("coll", cid, n, "pages", len(ids), "ids")
        time.sleep(0.5)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(ids) + "\n")
    return set(ids)


# ----------------------------------------------------------------------- pHash
def phash_path(p):
    import imagehash
    from PIL import Image
    with Image.open(p) as im:
        return str(imagehash.phash(im.convert("RGB"), hash_size=8))


def hash_paths(paths, name):
    cache = CACHE / f"phash_{name}.json"
    if cache.exists():
        return {r["path"]: r["hash"] for r in json.loads(cache.read_text())}
    out, fail = {}, 0
    for i, p in enumerate(paths):
        try:
            out[p] = phash_path(p)
        except Exception:  # noqa: BLE001
            fail += 1
        if (i + 1) % 1000 == 0:
            log(name, "hashed", i + 1, "/", len(paths), "fail", fail)
    if fail:
        NOTES.append(f"phash {name}: {fail} images failed to hash")
    cache.write_text(json.dumps([{"path": p, "hash": h} for p, h in out.items()]))
    return out


def popcount_u64(x):
    m1, m2, m4, h01 = (np.uint64(v) for v in (0x5555555555555555, 0x3333333333333333,
                                              0x0F0F0F0F0F0F0F0F, 0x0101010101010101))
    x = x - ((x >> np.uint64(1)) & m1)
    x = (x & m2) + ((x >> np.uint64(2)) & m2)
    x = (x + (x >> np.uint64(4))) & m4
    return ((x * h01) >> np.uint64(56)).astype(np.int16)


def phash_matches(q_hash, g_hash, max_d=HAMMING_MAX):
    qp, gp = list(q_hash), list(g_hash)
    q = np.array([int(q_hash[p], 16) for p in qp], dtype=np.uint64)
    g = np.array([int(g_hash[p], 16) for p in gp], dtype=np.uint64)
    hits = []
    for i0 in range(0, len(q), 512):
        d = popcount_u64(np.bitwise_xor(q[i0:i0 + 512, None], g[None, :]))
        ys, xs = np.where(d <= max_d)
        for y, x in zip(ys.tolist(), xs.tolist()):
            hits.append((qp[i0 + y], gp[x], int(d[y, x])))
    return hits


# ------------------------------------------------------------------------ main
def main():
    for sub in ("", "data/milk_out", "data/milk_in", "cache_A"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # ---- A.0 base tables
    milk = pd.read_csv(R14 / "raw/milk10k.csv")
    milk = milk[milk.image_type == "dermoscopic"].copy()
    gt = pd.read_csv(R14 / "raw/training_gt.csv")
    classes = [c for c in gt.columns if c != "lesion_id"]
    assert (gt[classes].sum(1) == 1).all()
    gt["diagnosis"] = gt[classes].idxmax(axis=1)
    df = milk[["isic_id", "lesion_id"]].merge(gt[["lesion_id", "diagnosis"]], on="lesion_id", how="left")
    df["path"] = df.isic_id.map(lambda i: str(R14 / "dermoscopic" / f"{i}.jpg"))
    missing = [p for p in df.path if not Path(p).exists()]
    if missing:
        NOTES.append(f"{len(missing)} manifest jpgs missing")
    assert df.diagnosis.notna().all(), "unlabelled lesions"
    df["set"] = np.where(df.diagnosis.isin(OUT_CLASSES), "milk_out",
                         np.where(df.diagnosis.isin(IN_CLASSES), "milk_in", "other"))
    assert (df.set != "other").all()
    log("base", df.set.value_counts().to_dict())

    # ---- ISIC 2019 id sets
    g19 = pd.read_csv(ISIC19_GT)
    ids19_gt = set(g19.image)
    log("ISIC2019 GT ids", len(ids19_gt))
    assert len(ids19_gt) == 25331

    try:
        c65, c72 = fetch_collection_ids(65), fetch_collection_ids(72)
        log("collection 65:", len(c65), "collection 72:", len(c72))
        step2_ok = True
    except Exception as e:  # noqa: BLE001
        c65 = c72 = set()
        step2_ok = False
        NOTES.append(f"step2 SKIPPED: collection API unreachable ({e})")

    # ---- step 3 lesion overlap (R14 API cache)
    lesion_isic19 = {}
    ids19_all = ids19_gt if STEP3_IDS == "gt" else (ids19_gt | c65 | c72)
    ids19_gt_only = ids19_gt
    n_cache_missing = 0
    for lid in df.lesion_id:
        f = R14_RES / "cache/isic_api" / f"{lid}.json"
        if not f.exists():
            n_cache_missing += 1
            continue
        imgs = [x["isic_id"] for x in json.loads(f.read_text()).get("images", [])]
        hit = sorted(set(imgs) & ids19_all)
        if hit:
            lesion_isic19[lid] = hit
    if n_cache_missing:
        NOTES.append(f"step3: {n_cache_missing} lesion API cache files missing (not dropped by step 3)")
    # how many dropped only because of coll65/72 and not GT (sanity)
    only_coll = sum(1 for h in lesion_isic19.values() if not (set(h) & ids19_gt))
    log("lesions w/ ISIC2019 overlap:", len(lesion_isic19), "(only via coll 65/72:", only_coll, ")")

    # ---- step 4 pHash
    g_paths = sorted(str(p) for p in ISIC19_IMG.glob("*.jpg"))
    assert len(g_paths) == 25331, len(g_paths)
    # reuse R14 gallery hash cache if complete, else recompute
    r14_g = R14_RES / "cache/phash/isic2019.json"
    gcache = CACHE / "phash_isic2019.json"
    if not gcache.exists() and r14_g.exists():
        rows = json.loads(r14_g.read_text())
        if len(rows) == 25331:
            gcache.write_text(json.dumps(rows))
            log("reused R14 isic2019 phash cache")
    g_hash = hash_paths(g_paths, "isic2019")
    m_hash = hash_paths(df.path.tolist(), "milk_all5240")
    hits = phash_matches(m_hash, g_hash)
    log("phash hits:", len(hits))
    ph_hit = defaultdict(list)
    for q, g, d in hits:
        ph_hit[q].append((Path(g).stem, d))

    # ---- apply steps cumulatively per set
    reason = {}  # isic_id -> (step, detail)
    step_defs = [
        (1, "isic_id in ISIC_2019_Training_Groundtruth.csv", lambda r: r.isic_id in ids19_gt),
        (2, "isic_id in collection 65 (Challenge 2019 Train) or 72 (Test)"
         + ("" if step2_ok else " [SKIPPED: API unreachable]"),
         lambda r: step2_ok and (r.isic_id in c65 or r.isic_id in c72)),
        (3, "lesion_id shares an image with ISIC 2019 (" + STEP3_IDS + ")", lambda r: r.lesion_id in lesion_isic19),
        (4, f"pHash Hamming<={HAMMING_MAX} vs ISIC 2019 (25331)", lambda r: r.path in ph_hit),
    ]
    dedup_rows, count_rows, removed_rows = [], [], []
    final = {}
    for sname, classes_s in (("milk_out", OUT_CLASSES), ("milk_in", IN_CLASSES)):
        cur = df[df.set == sname].copy()
        for c in classes_s:
            count_rows.append(dict(set=sname, stage="0_start", diagnosis=c, n=int((cur.diagnosis == c).sum())))
        count_rows.append(dict(set=sname, stage="0_start", diagnosis="TOTAL", n=len(cur)))
        for step, desc, fn in step_defs:
            mask = cur.apply(fn, axis=1)
            dropped = cur[mask]
            for _, r in dropped.iterrows():
                if step == 3:
                    det = ";".join(lesion_isic19[r.lesion_id])
                elif step == 4:
                    det = ";".join(f"{i}:{d}" for i, d in ph_hit[r.path])
                else:
                    det = ""
                removed_rows.append(dict(set=sname, step=step, isic_id=r.isic_id, lesion_id=r.lesion_id,
                                         diagnosis=r.diagnosis, detail=det))
            dedup_rows.append(dict(set=sname, step=step, rule=desc, n_before=len(cur),
                                   n_removed=len(dropped), n_after=len(cur) - len(dropped)))
            cur = cur[~mask]
            for c in classes_s:
                count_rows.append(dict(set=sname, stage=f"{step}_after", diagnosis=c,
                                       n=int((cur.diagnosis == c).sum())))
            count_rows.append(dict(set=sname, stage=f"{step}_after", diagnosis="TOTAL", n=len(cur)))
            log(sname, "step", step, "removed", len(dropped), "-> remaining", len(cur))
        final[sname] = cur
        mdir = OUT / "data" / sname
        cur[["path", "isic_id", "lesion_id", "diagnosis"]].sort_values("isic_id").to_csv(
            mdir / f"manifest{SUF}.csv", index=False)

    # milk_in also: count after step 3 only is the R14 "4278" figure; included in A_counts via 3_after.
    pd.DataFrame(dedup_rows).to_csv(OUT / f"A_dedup_log{SUF}.csv", index=False)
    pd.DataFrame(count_rows).to_csv(OUT / f"A_counts{SUF}.csv", index=False)
    pd.DataFrame(removed_rows).to_csv(OUT / f"A_removed_images{SUF}.csv", index=False)
    summary = dict(
        step3_ids=STEP3_IDS,
        n_milk_out=len(final["milk_out"]), n_milk_in=len(final["milk_in"]),
        notes=NOTES, step2_ok=step2_ok, n_coll65=len(c65), n_coll72=len(c72),
        n_lesion_overlap=len(lesion_isic19), n_lesion_overlap_only_collection=only_coll,
        n_phash_hits=len(hits), hamming_max=HAMMING_MAX)
    (OUT / f"A_milk_summary{SUF}.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
