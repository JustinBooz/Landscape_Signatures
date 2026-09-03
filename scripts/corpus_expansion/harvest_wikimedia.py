#!/usr/bin/env python3
"""Wikimedia Commons harvester for the non-road visual-corpus expansion (Stage 1).

Pulls geolocated Commons files in/around Switzerland via the geosearch + imageinfo APIs:
metadata + coords + license + categories only (no image bytes yet). Output = a unified
candidate manifest parquet (the §3 schema in dataset_expansion_spec.md). Gap-scoring
(rerun geodata/STL enrichment on candidates) + scene-vs-indoor triage are later stages.

Network/CPU only. Polite: descriptive UA + contact, maxlag, serial requests w/ sleep.

  --test           bounded alpine seeds, capped at --max-files (default 300)
  --full           grid-tile all of Switzerland (LONG; gated)
  --max-files N     cap total candidates
"""
import os, re, sys, time, json, argparse, urllib.parse, urllib.request

API = "https://commons.wikimedia.org/w/api.php"
UA = "landscape-signatures-research/0.1 (justinbooz@gmail.com)"
CH_BBOX_WGS = dict(lat0=45.80, lat1=47.81, lon0=5.95, lon1=10.50)
# alpine/subalpine seeds (the gap strata): Jungfrau, Zermatt, Engadin, Aletsch, Gotthard
ALPINE_SEEDS = [
    (46.5377, 7.9626, "Lauterbrunnen-Jungfrau"),
    (45.9766, 7.6586, "Zermatt-Matterhorn"),
    (46.4980, 9.8400, "Engadin-StMoritz"),
    (46.4400, 8.0200, "Aletsch"),
    (46.5550, 8.5614, "Gotthard"),
]
PERMISSIVE = ("cc0", "cc-by", "cc by", "public domain", "pd", "cc-zero")


def api_get(params, retries=4):
    params = {**params, "format": "json", "formatversion": "2", "maxlag": "5"}
    url = API + "?" + urllib.parse.urlencode(params)
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read().decode())
            if "error" in d and d["error"].get("code") == "maxlag":
                time.sleep(5 * (a + 1)); continue
            return d
        except Exception as e:
            if a == retries - 1:
                print(f"  [warn] api fail: {e}", file=sys.stderr); return {}
            time.sleep(2 * (a + 1))
    return {}


def geosearch(lat, lon, radius=10000, limit=500):
    d = api_get({"action": "query", "list": "geosearch", "gscoord": f"{lat}|{lon}",
                 "gsradius": radius, "gsnamespace": 6, "gslimit": limit})
    return d.get("query", {}).get("geosearch", [])


def _strip(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s or "")).strip()


def imageinfo(pageids):
    """Batch (<=50) → list of dicts with url/license/categories/coords meta."""
    d = api_get({"action": "query", "pageids": "|".join(map(str, pageids)),
                 "prop": "imageinfo|categories", "iiprop": "url|mime|size|extmetadata",
                 "cllimit": "500", "clshow": "!hidden"})
    out = []
    for p in d.get("query", {}).get("pages", []):
        ii = (p.get("imageinfo") or [{}])[0]
        em = ii.get("extmetadata", {})
        def g(k): return _strip(em.get(k, {}).get("value", ""))
        cats = [c["title"].replace("Category:", "") for c in p.get("categories", [])]
        out.append(dict(
            source="wikimedia_commons", source_id=p.get("pageid"), title=p.get("title", ""),
            url=ii.get("url", ""), mime=ii.get("mime", ""),
            width=ii.get("width"), height=ii.get("height"),
            license_short=g("LicenseShortName"), license_url=g("LicenseUrl"),
            artist=g("Artist"), credit=g("Credit"),
            description=g("ImageDescription")[:500], date_original=g("DateTimeOriginal"),
            categories="|".join(cats)))
    return out


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def ch_grid_seeds(spacing_m=14000):
    from pyproj import Transformer
    to_lv = Transformer.from_crs(4326, 2056, always_xy=True)
    to_wgs = Transformer.from_crs(2056, 4326, always_xy=True)
    e0, n0 = to_lv.transform(CH_BBOX_WGS["lon0"], CH_BBOX_WGS["lat0"])
    e1, n1 = to_lv.transform(CH_BBOX_WGS["lon1"], CH_BBOX_WGS["lat1"])
    seeds = []
    e = min(e0, e1)
    while e <= max(e0, e1):
        n = min(n0, n1)
        while n <= max(n0, n1):
            lon, lat = to_wgs.transform(e, n)
            seeds.append((lat, lon, f"grid_{int(e)}_{int(n)}")); n += spacing_m
        e += spacing_m
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--max-files", type=int, default=300)
    ap.add_argument("--radius", type=int, default=10000)
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--out", default="/home/jubooz/landscape_signatures/graph_pipeline/outputs/corpus_expansion")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import pandas as pd
    from pyproj import Transformer
    to_lv = Transformer.from_crs(4326, 2056, always_xy=True)

    seeds = ALPINE_SEEDS if args.test or not args.full else ch_grid_seeds(int(args.radius * 1.4))
    tag = "test_alpine" if (args.test or not args.full) else "full_ch"
    print(f"[harvest] mode={tag}  seeds={len(seeds)}  radius={args.radius}m  cap={args.max_files}")

    from collections import Counter
    seen, geo, prefix_ct = set(), {}, Counter()
    quota = max(1, args.max_files // len(seeds))   # spread the cap across seeds
    for i, (lat, lon, name) in enumerate(seeds):
        hits = geosearch(lat, lon, args.radius)
        new = 0
        for h in hits:
            pid = h["pageid"]
            if pid in seen:
                continue
            pref = re.sub(r"\d+", "", h.get("title", "")).lower()[:40]
            if prefix_ct[pref] >= 3:    # collapse numbered bursts ("...5142, 5143, ...")
                continue
            prefix_ct[pref] += 1
            seen.add(pid); geo[pid] = (h["lat"], h["lon"]); new += 1
            if new >= quota:
                break
        print(f"  [{i+1}/{len(seeds)}] {name}: {len(hits)} hits (+{new} kept, total {len(seen)})")
        time.sleep(args.sleep)

    pageids = list(seen)[:args.max_files]
    print(f"[imageinfo] fetching {len(pageids)} files ...")
    rows = []
    for batch in chunks(pageids, 50):
        for r in imageinfo(batch):
            la, lo = geo.get(r["source_id"], (None, None))
            r["lat"], r["lon"] = la, lo
            if la is not None:
                e, n = to_lv.transform(lo, la); r["lv95_easting"], r["lv95_northing"] = e, n
            rows.append(r)
        time.sleep(args.sleep)

    df = pd.DataFrame(rows)
    df["is_image"] = df["mime"].str.startswith("image/").fillna(False)
    df["license_permissive"] = df["license_short"].str.lower().fillna("").apply(
        lambda s: any(k in s for k in PERMISSIVE))
    in_bbox = (df["lat"].between(CH_BBOX_WGS["lat0"], CH_BBOX_WGS["lat1"]) &
               df["lon"].between(CH_BBOX_WGS["lon0"], CH_BBOX_WGS["lon1"]))
    df = df[in_bbox].reset_index(drop=True)
    outp = os.path.join(args.out, f"wikimedia_candidates_{tag}.parquet")
    df.to_parquet(outp, index=False)
    print(f"[done] {len(df)} candidates → {outp}")

    # summary
    print(f"\n  images: {df['is_image'].sum()}/{len(df)}  permissive-license: {df['license_permissive'].sum()}")
    print("  --- top licenses ---")
    print(df["license_short"].value_counts().head(8).to_string())
    print("  --- mime ---")
    print(df["mime"].value_counts().head(6).to_string())
    print("  --- sample titles (random) ---")
    for t in df[df["is_image"]]["title"].sample(min(15, len(df)), random_state=0):
        print("   ", t)
    print("  --- sample categories ---")
    for c in df["categories"].dropna().head(6):
        print("   ", c[:160])


if __name__ == "__main__":
    main()
