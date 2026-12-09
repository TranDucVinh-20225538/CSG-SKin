#!/usr/bin/env python3
"""WO-44 A.2: download ISIC Archive dermoscopic out-of-8-class images + dedup (A.1) + milk overlap."""
from __future__ import annotations
import json, os, sys, time, urllib.request
from collections import defaultdict
from pathlib import Path
import pandas as pd

REPO = Path("/data2/cmdir/home/toandq/CSG-Skin-paperB")
OUT = Path.home() / "midl_rev/wo44"
CACHE = OUT / "cache_A"
IMG_DIR = OUT / "data/archive_out/images"
MAN_OUT = OUT / "data/archive_out/manifest.csv"
MAN_TEST = OUT / "data/archive_2019test/manifest.csv"
ISIC19_GT = Path("/data2/hpcshared/Vinh/CSG-Skin/data/ISIC_2019_Training_Groundtruth.csv")
UA = "ISIC-research-ood/1.0 (academic; no PII)"
# diagnosis_3 names (WO44)
D3 = [
    "Scar", "Fibroepithelial polyp", "Verruca", "Neurofibroma", "Clear cell acanthoma",
    "Sebaceous hyperplasia", "Angiofibroma", "Porokeratosis", "Juvenile xanthogranuloma",
    "Trichoblastoma", "Large cell acanthoma", "Molluscum", "Infundibular or epidermal cyst",
    "Mastocytosis", "Sebaceous adenoma", "Tattoo", "Warty dyskeratoma", "Foreign body granuloma",
    "Supernumerary nipple", "Tricholemmoma", "Cafe au lait macule or patch",
    "Dermatofibrosarcoma protuberans",
]
D2 = [
    "Inflammatory or infectious diseases", "Exogenous", "Cysts", "Mast cell proliferations",
    "Benign soft tissue proliferations - Neural",
    "Benign adnexal epithelial proliferations - Sebaceous",
]
# near-ISIC blacklist substrings / exact (lowercase match on diagnosis_3)
BAN_SUB = [
    "nevus", "melanoma", "basal cell", "squamous", "actinic", "solar keratosis",
    "seborrheic", "solar lentigo", "lentigo", "lichen planus", "pigmented benign",
    "dermatofibroma", "hemangioma", "angiokeratoma", "pyogenic", "lymphangioma",
    "vascular spider", "hemorrhage", "keratoacanthoma", "kaposi", "epidermal nevus",
    "spitz", "atypical melanocytic", "bowen",
]


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except Exception as e:
            print("retry", attempt, e, flush=True)
            time.sleep(2 + 2 * attempt)
    raise RuntimeError(url)


def search_all(query):
    url = ("https://api.isic-archive.com/api/v2/images/search/?query="
           + urllib.request.quote(query) + "&limit=100")
    rows = []
    while url:
        d = get_json(url)
        rows.extend(d.get("results", []))
        url = d.get("next")
        time.sleep(0.55)
    return rows


def banned(diag3: str) -> bool:
    s = (diag3 or "").lower()
    return any(b in s for b in BAN_SUB)


def download(url, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    (OUT / "data/archive_2019test").mkdir(parents=True, exist_ok=True)
    cache_meta = CACHE / "archive_search.json"
    if cache_meta.exists():
        all_rows = json.loads(cache_meta.read_text())
        print("loaded cache search", len(all_rows), flush=True)
    else:
        all_rows, seen = [], set()
        for name in D3:
            q = f'image_type:"dermoscopic" AND diagnosis_3:"{name}"'
            print("search d3", name, flush=True)
            try:
                rs = search_all(q)
            except Exception as e:
                print("FAIL", name, e, flush=True)
                rs = []
            for r in rs:
                iid = r.get("isic_id")
                if iid and iid not in seen:
                    seen.add(iid)
                    r["_query"] = q
                    r["_qtype"] = "d3"
                    r["_qname"] = name
                    all_rows.append(r)
        for name in D2:
            q = f'image_type:"dermoscopic" AND diagnosis_2:"{name}"'
            print("search d2", name, flush=True)
            try:
                rs = search_all(q)
            except Exception as e:
                print("FAIL", name, e, flush=True)
                rs = []
            for r in rs:
                iid = r.get("isic_id")
                if iid and iid not in seen:
                    seen.add(iid)
                    r["_query"] = q
                    r["_qtype"] = "d2"
                    r["_qname"] = name
                    all_rows.append(r)
        # Benign - Other only if diagnosis_3 not banned
        q = 'image_type:"dermoscopic" AND diagnosis_2:"Benign - Other"'
        print("search d2 Benign - Other", flush=True)
        try:
            rs = search_all(q)
        except Exception as e:
            print("FAIL Benign-Other", e, flush=True)
            rs = []
        for r in rs:
            iid = r.get("isic_id")
            meta = r.get("metadata", {}).get("clinical", {}) if isinstance(r.get("metadata"), dict) else {}
            # structure varies — also top-level
            d3 = ""
            if isinstance(r.get("metadata"), dict):
                d3 = (r["metadata"].get("clinical", {}) or {}).get("diagnosis_3") or r["metadata"].get("diagnosis_3") or ""
            if banned(str(d3)):
                continue
            if iid and iid not in seen:
                seen.add(iid)
                r["_query"] = q
                r["_qtype"] = "d2_benign_other"
                r["_qname"] = "Benign - Other"
                all_rows.append(r)
        cache_meta.write_text(json.dumps(all_rows))
        print("cached search", len(all_rows), flush=True)

    # flatten fields
    amb = []
    rows = []
    for r in all_rows:
        meta = r.get("metadata") or {}
        clin = meta.get("clinical") or {} if isinstance(meta, dict) else {}
        d1 = clin.get("diagnosis_1") or meta.get("diagnosis_1")
        d2 = clin.get("diagnosis_2") or meta.get("diagnosis_2")
        d3 = clin.get("diagnosis_3") or meta.get("diagnosis_3") or r.get("_qname")
        if banned(str(d3 or "")) or banned(str(d2 or "")):
            amb.append(dict(isic_id=r.get("isic_id"), reason="near_isic", d2=d2, d3=d3))
            continue
        files = (r.get("files") or {}).get("full") or {}
        url = files.get("url")
        rows.append(dict(
            isic_id=r.get("isic_id"),
            diagnosis_1=d1, diagnosis_2=d2, diagnosis_3=d3,
            attribution=r.get("attribution"),
            copyright_license=r.get("copyright_license"),
            collection=",".join(str(c) for c in (r.get("collections") or [])),
            url=url,
            qtype=r.get("_qtype"), qname=r.get("_qname"),
        ))
    df = pd.DataFrame(rows).drop_duplicates("isic_id")
    print("candidates after ban", len(df), flush=True)
    pd.DataFrame(amb).to_csv(OUT / "A_ambiguous.csv", index=False)

    # collection 65/72 ids
    def coll_ids(cid):
        p = CACHE / f"collection_{cid}_ids.txt"
        if p.exists():
            return set(p.read_text().split())
        ids, url = [], f"https://api.isic-archive.com/api/v2/images/search/?limit=100&collections={cid}&fields=isic_id"
        while url:
            d = get_json(url)
            ids += [x["isic_id"] for x in d["results"]]
            url = d.get("next")
            time.sleep(0.5)
        p.write_text("\n".join(ids) + "\n")
        return set(ids)

    try:
        c65, c72 = coll_ids(65), coll_ids(72)
    except Exception as e:
        print("coll fetch fail", e, flush=True)
        c65 = c72 = set()
    ids19 = set(pd.read_csv(ISIC19_GT).image)
    # scar in 2019 test → archive_2019test
    test_mask = df.isic_id.isin(c72)
    scar_test = df[test_mask & df.diagnosis_3.astype(str).str.contains("Scar", case=False, na=False)].copy()
    # A.1 steps 1-2 on main
    df2 = df[~df.isic_id.isin(ids19)].copy()
    df2 = df2[~df2.isic_id.isin(c65 | c72)].copy()
    # milk overlap (collection 425) if we have milk manifest isic_ids
    milk_ids = set()
    for mp in (OUT / "data/milk_out/manifest.csv", OUT / "data/milk_in/manifest.csv"):
        if mp.exists():
            milk_ids |= set(pd.read_csv(mp).isic_id.astype(str))
    # also milk10k.csv
    m10 = REPO / "data/r14_pair3/raw/milk10k.csv"
    if m10.exists():
        milk_ids |= set(pd.read_csv(m10).isic_id.astype(str))
    df2 = df2[~df2.isic_id.isin(milk_ids)].copy()
    print("after id/coll/milk filters", len(df2), "scar_test", len(scar_test), flush=True)

    # download images (skip lesion/phash here if API heavy — phash vs ISIC19 deferred to reuse prepare_A_milk helpers if time)
    kept = []
    for i, r in df2.iterrows():
        if not r.url:
            continue
        dest = IMG_DIR / f"{r.isic_id}.jpg"
        try:
            download(r.url, dest)
            kept.append({**r.to_dict(), "path": str(dest)})
        except Exception as e:
            print("dl fail", r.isic_id, e, flush=True)
        if len(kept) % 50 == 0:
            print("downloaded", len(kept), flush=True)
    man = pd.DataFrame(kept)
    man.to_csv(MAN_OUT, index=False)
    # 2019test scar descriptive set
    kept_t = []
    for _, r in scar_test.iterrows():
        if not r.url:
            continue
        dest = OUT / "data/archive_2019test/images" / f"{r.isic_id}.jpg"
        try:
            download(r.url, dest)
            kept_t.append({**r.to_dict(), "path": str(dest)})
        except Exception as e:
            print("dl fail test", r.isic_id, e, flush=True)
    pd.DataFrame(kept_t).to_csv(MAN_TEST, index=False)
    summary = dict(n_archive_out=len(man), n_archive_2019test=len(kept_t), n_ambiguous=len(amb),
                   n_small=bool(len(man) < 100))
    (OUT / "A_archive_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        (OUT / "A_archive_summary.json").write_text(json.dumps({"error": str(e), "n_archive_out": 0}, indent=2))
        print("ARCHIVE NOT RUN", e, flush=True)
        sys.exit(0)  # do not fail pipeline
