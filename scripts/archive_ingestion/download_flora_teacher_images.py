#!/usr/bin/env python3
"""Download the GBIF plant-photo TEACHER images for L3 flora grounding (Stage T1).

These plant photos become the flora-APPEARANCE teacher (DINOv3 → metric head → per-species
prototypes); street-frame vegetation patches later project INTO that space. NOT manifold rows.

Scope (from multimedia.txt profile 2026-06-19):
  KEEP citizen-science photo hosts (iNaturalist / Pl@ntNet / Observation.org / Flickr);
  EXCLUDE herbarium scans (digitalis/unibe/vallesiana/symbiota/jacq/depo — specimen sheets).
  Medium-resolution only (DINOv3 input is a 518 crop); per-species CAP to bound disk + balance.

`--plan` does ALL parse/filter/cap + reports counts & disk estimate WITHOUT downloading.
Polite: descriptive UA, retries, modest concurrency, resumable (skips existing). Network/CPU only.
"""
import os, re, sys, csv, time, argparse, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

ARCHIVE = "/home/jubooz/Downloads/0061789-260519110011954"
OCC, MM = f"{ARCHIVE}/occurrence.txt", f"{ARCHIVE}/multimedia.txt"
OUT = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/flora/teacher"
UA = "landscape-signatures-research/0.1 (justinbooz@gmail.com)"
# occurrence.txt content-verified indices (re-verified 2026-06-19)
IDX = dict(gbifID=0, year=9, basisOfRecord=105, species=140)
KEEP_HOSTS = {"inaturalist-open-data.s3.amazonaws.com", "bs.plantnet.org",
              "observation.org", "live.staticflickr.com"}


def parse_occ():
    names = [k for k, _ in sorted(IDX.items(), key=lambda kv: kv[1])]
    df = pd.read_csv(OCC, sep="\t", header=None, skiprows=1, usecols=[IDX[n] for n in names],
                     names=names, dtype=str, quoting=csv.QUOTE_NONE, on_bad_lines="skip")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df


def inat_resize(url):
    if "inaturalist-open-data" in url:
        return re.sub(r"/(original|large|medium|small|square)\.(jpe?g|png)", r"/large.\2", url)
    return url


def build_list(cap, min_year):
    occ = parse_occ()
    mm = pd.read_csv(MM, sep="\t", dtype=str, quoting=csv.QUOTE_NONE, on_bad_lines="skip",
                     usecols=["gbifID", "format", "identifier", "license"])
    mm = mm[mm["format"].fillna("").str.startswith("image/")]
    mm["host"] = mm["identifier"].fillna("").map(lambda u: urllib.parse.urlparse(u).netloc)
    mm = mm[mm["host"].isin(KEEP_HOSTS)]
    d = mm.merge(occ, on="gbifID", how="left")
    d = d[d["species"].notna() & d["species"].str.len().gt(0) & d["year"].ge(min_year)
          & d["basisOfRecord"].eq("HUMAN_OBSERVATION")]
    # per-species cap (shuffle for diversity, deterministic)
    d = d.sample(frac=1.0, random_state=0)
    d["rank"] = d.groupby("species").cumcount()
    d = d[d["rank"] < cap].reset_index(drop=True)
    d["url"] = d["identifier"].map(inat_resize)
    d["idx"] = d.groupby("gbifID").cumcount()
    return d


def plan_report(d):
    n = len(d)
    print(f"\n=== PLAN ===\n planned images: {n:,}  ·  species: {d.species.nunique():,}  ·  "
          f"records: {d.gbifID.nunique():,}")
    print(" per-host:\n" + d.host.value_counts().to_string())
    sps = d.groupby("species").size()
    print(f" images/species: median {int(sps.median())} · mean {sps.mean():.1f} · "
          f"max {sps.max()} · species with 1 img {int((sps==1).sum())}")
    print(f" est. disk @250KB/img: ~{n*250/1e6:.1f} GB  @500KB: ~{n*500/1e6:.1f} GB")


def shard_path(gid, idx):
    return os.path.join(OUT, "images", gid[-2:] if len(gid) >= 2 else "0", f"{gid}_{idx}.jpg")


def fetch(row):
    p = shard_path(row.gbifID, int(row.idx))
    if os.path.exists(p) and os.path.getsize(p) > 1024:
        return (row.gbifID, p, "skip")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for a in range(3):
        try:
            req = urllib.request.Request(row.url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if len(data) < 1024:
                return (row.gbifID, p, "tiny")
            with open(p, "wb") as f:
                f.write(data)
            return (row.gbifID, p, "ok")
        except Exception:
            time.sleep(1.5 * (a + 1))
    return (row.gbifID, p, "fail")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="report scope, do NOT download")
    ap.add_argument("--cap", type=int, default=40, help="max images per species")
    ap.add_argument("--min-year", type=int, default=2010)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-images", type=int, default=0, help="0 = no limit (after cap)")
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print(f"[build] parsing occurrence + multimedia, cap={args.cap}/species, year>={args.min_year} ...")
    d = build_list(args.cap, args.min_year)
    if args.max_images:
        d = d.iloc[:args.max_images]
    plan_report(d)
    d[["gbifID", "species", "host", "url", "license", "idx"]].to_parquet(
        f"{OUT}/teacher_plan.parquet", index=False)
    print(f" plan -> {OUT}/teacher_plan.parquet")
    if args.plan:
        print("[plan] no download (drop --plan to fetch)."); return

    print(f"[download] {len(d):,} images, {args.workers} workers ...")
    rows, t0, done = [], time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, r): r for r in d.itertuples(index=False)}
        for fu in as_completed(futs):
            gid, p, st = fu.result(); rows.append((gid, p, st)); done += 1
            if done % 2000 == 0:
                ok = sum(1 for _, _, s in rows if s in ("ok", "skip"))
                print(f"  {done:,}/{len(d):,}  ok/skip={ok:,}  ({time.time()-t0:.0f}s)", flush=True)
            if args.sleep:
                time.sleep(args.sleep)
    # join status by PATH (unique), not gbifID (non-unique for multi-image records ->
    # a many-to-many merge would bloat the manifest k-fold).
    d["path"] = [shard_path(g, int(i)) for g, i in zip(d.gbifID, d.idx)]
    res = pd.DataFrame(rows, columns=["gbifID", "path", "status"])[["path", "status"]].drop_duplicates("path")
    man = d.merge(res, on="path", how="left")
    man.to_parquet(f"{OUT}/teacher_manifest.parquet", index=False)
    vc = pd.Series([s for _, _, s in rows]).value_counts().to_dict()
    print(f"[done] status={vc} -> {OUT}/teacher_manifest.parquet")


if __name__ == "__main__":
    main()
