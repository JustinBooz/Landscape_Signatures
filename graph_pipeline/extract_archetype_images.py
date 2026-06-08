"""
Archetype-image resolver + extractor (vlm_characterization_spec.md; CORRECTED
2026-06-08). Locate + cache the source JPEGs for the archetype sets (axis poles,
gap mode-roots, persistence-atlas communities) from the EXISTING WebDataset
`.tar` shards on local drives — no scraping. CPU/IO only.

  --coverage-only : resolve the archetype gid union to (tar, sample_key) and
                    report which tars are needed / reachable. No tar opened.
  (default)       : open the reachable tars, pull each archetype's sample by KEY,
                    verify lat/lon vs the manifest, cache to
                    outputs/archetype_images/<gid>.jpg (+ <gid>_pair.jpg for the
                    paired view). Skip-existing.

RESOLUTION (corrected — the prior row-index scheme produced 100% WRONG images):
the manifest's `image_id` (`{src}_{file}_{row}`) is NOT a usable tar key — the
`.pt` shard rows are corruption-shifted vs the `.tar` samples and the per-source
shard numbers collide. The authoritative fields are:
  * `embedding_file` (e.g. `dataset-unified-000004.pt`) -> tar is the same name
    with `.tar` (the .pt and .tar correspond 1:1 by full name);
  * `sample_key` (e.g. `unified_<pano_id>_<suffix>`) == the WebDataset `__key__`
    (the tar member stem) — the corruption-robust identity;
  * `image_type` (`img1`/`img2`) — which view is THIS gid (the other is the pair).
Rows with NULL `sample_key` (the ~F8-unrecoverable meta) are unresolvable and
reported separately (n_nokey).
"""
from __future__ import annotations

import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

OUT7 = os.path.join(BASE, "outputs")
CACHE = os.path.join(OUT7, "archetype_images")
DRIVES = [
    "/media/jubooz/External_2/finished_shards",
    "/media/jubooz/New Volume/shards",
    "/media/jubooz/New Volume/landscape_signatures/baukultur_vpr/data/finished_shards",
    "/media/jubooz/External_1/Shards",
    "/media/jubooz/EXTERNAL_3",
]
FRAMES = {"7b": os.path.join(OUT7, "manifest.parquet"),
          "vith16plus": os.path.join(BASE, "outputs_vith16plus", "manifest.parquet"),
          "vjepa2": os.path.join(BASE, "outputs_vjepa2", "manifest.parquet")}
COORD_TOL_DEG = 1e-4   # ~11 m; lat/lon meta vs manifest


def log(m):
    print(f"[archetype-img] {m}", flush=True)


def gather_archetypes():
    """{frame: set(global_index)} from outputs/archetype_samples.parquet."""
    want = {k: set() for k in FRAMES}
    sp = os.path.join(OUT7, "archetype_samples.parquet")
    if not os.path.exists(sp):
        log("archetype_samples.parquet missing — run build_archetype_samples.py first")
        return want
    s = pd.read_parquet(sp, columns=["frame", "global_index", "kind"])
    for fr, g in s.groupby("frame"):
        want[fr] = set(int(x) for x in g.global_index)
    for kind, g in s.groupby("kind"):
        log(f"{kind}: {g.global_index.nunique()} distinct images "
            f"({g.archetype_id.nunique() if 'archetype_id' in g else '?'})")
    log(f"total distinct images to fetch: {sum(len(v) for v in want.values()):,}")
    return want


def resolve(want):
    """{frame:set(gid)} -> DataFrame[gid, frame, tar, sample_key, image_type,
    lat, lon, image_id] using the AUTHORITATIVE manifest fields."""
    rows = []
    cols = ["image_id", "embedding_file", "sample_key", "image_type", "lat", "lon"]
    for fr, gids in want.items():
        if not gids:
            continue
        mp = FRAMES[fr]
        if not os.path.exists(mp):
            log(f"frame {fr}: manifest absent, skipped"); continue
        man = pd.read_parquet(mp, columns=cols)
        g = sorted(gids)
        sub = man.iloc[g]
        for gid, iid, ef, sk, it, la, lo in zip(
                g, sub.image_id, sub.embedding_file, sub.sample_key,
                sub.image_type, sub.lat, sub.lon):
            tar = (ef[:-3] + ".tar") if isinstance(ef, str) and ef.endswith(".pt") else None
            rows.append({"gid": int(gid), "frame": fr, "image_id": iid,
                         "tar": tar,
                         "sample_key": sk if isinstance(sk, str) else None,
                         "image_type": it if isinstance(it, str) else "img1",
                         "lat": float(la) if pd.notna(la) else np.nan,
                         "lon": float(lo) if pd.notna(lo) else np.nan})
    return pd.DataFrame(rows)


def index_drives():
    """{tar_basename: path} over all mounted drives (FULL name — no number-only
    collisions across sources)."""
    idx = {}
    for d in DRIVES:
        if not os.path.isdir(d):
            continue
        tars = glob.glob(os.path.join(d, "*.tar"))
        log(f"mounted: {d} ({len(tars)} tars)")
        for t in tars:
            idx[os.path.basename(t)] = t       # last wins (identical names dup across drives)
    return idx


def coverage(df, drive_idx):
    resolvable = df[df.tar.notna() & df.sample_key.notna()]
    n_nokey = int((df.sample_key.isna() | df.tar.isna()).sum())
    need = sorted(resolvable.tar.unique())
    have = [t for t in need if t in drive_idx]
    miss = [t for t in need if t not in drive_idx]
    n_reach = int(resolvable[resolvable.tar.isin(have)].shape[0])
    log("=" * 60)
    log(f"archetype images: {len(df):,} ({len(resolvable):,} resolvable, "
        f"{n_nokey:,} NULL sample_key/embedding_file)")
    log(f"tars needed: {len(need)}; reachable now: {len(have)} "
        f"({n_reach:,}/{len(resolvable):,} resolvable images)")
    if miss:
        log(f"tars MISSING (mount the drive holding these {len(miss)}): "
            + ", ".join(miss[:30]) + (" …" if len(miss) > 30 else ""))
    rep = {"n_images": int(len(df)), "n_resolvable": int(len(resolvable)),
           "n_nokey": n_nokey, "n_tars": len(need),
           "tars_reachable": have, "tars_missing": miss,
           "images_reachable": n_reach}
    os.makedirs(CACHE, exist_ok=True)
    json.dump(rep, open(os.path.join(CACHE, "coverage.json"), "w"), indent=2)
    log(f"wrote {os.path.join(CACHE, 'coverage.json')}")
    return rep


def extract(df, drive_idx):
    import tarfile
    os.makedirs(CACHE, exist_ok=True)
    n_ok = n_skip = n_miss = n_nokey = n_badcoord = 0
    for tar, grp in df.groupby("tar", dropna=False):
        rows = list(grp.itertuples())
        if not isinstance(tar, str):
            n_nokey += len(rows); continue
        if tar not in drive_idx:
            n_miss += len(rows); continue
        pend = [r for r in rows if isinstance(r.sample_key, str)
                and not os.path.exists(os.path.join(CACHE, f"{int(r.gid)}.jpg"))]
        n_nokey += sum(1 for r in rows if not isinstance(r.sample_key, str))
        n_skip += sum(1 for r in rows if isinstance(r.sample_key, str)
                      and os.path.exists(os.path.join(CACHE, f"{int(r.gid)}.jpg")))
        if not pend:
            continue
        try:
            with tarfile.open(drive_idx[tar], "r") as tf:
                members = {}
                for m in tf.getmembers():
                    bn = os.path.basename(m.name)
                    if "." in bn:
                        st, su = bn.split(".", 1)
                        members.setdefault(st, {})[su] = m
                for r in pend:
                    mem = members.get(r.sample_key)
                    if not mem:
                        n_miss += 1; continue          # sample_key not in its tar
                    mj = mem.get("meta.json")
                    if mj is not None and pd.notna(r.lat):
                        try:
                            meta = json.loads(tf.extractfile(mj).read())
                            mla, mlo = meta.get("lat"), meta.get("lon")
                            if mla is not None and (abs(mla - r.lat) > COORD_TOL_DEG
                                                    or abs(mlo - r.lon) > COORD_TOL_DEG):
                                n_badcoord += 1
                        except Exception:
                            pass
                    own = f"{r.image_type}.jpg"
                    other = f"{'img2' if r.image_type == 'img1' else 'img1'}.jpg"
                    wrote = False
                    if own in mem:
                        with open(os.path.join(CACHE, f"{int(r.gid)}.jpg"), "wb") as f:
                            f.write(tf.extractfile(mem[own]).read())
                        wrote = True
                    elif "img1.jpg" in mem:                # fallback: single-image sample
                        with open(os.path.join(CACHE, f"{int(r.gid)}.jpg"), "wb") as f:
                            f.write(tf.extractfile(mem["img1.jpg"]).read())
                        wrote = True
                    if other in mem:
                        with open(os.path.join(CACHE, f"{int(r.gid)}_pair.jpg"), "wb") as f:
                            f.write(tf.extractfile(mem[other]).read())
                    n_ok += wrote
                    n_miss += (not wrote)
        except Exception as e:
            log(f"tar {tar} read error: {e}"); n_miss += len(pend)
        log(f"  {tar}: running ok={n_ok} skip={n_skip} miss={n_miss} "
            f"nokey={n_nokey} coord_mismatch={n_badcoord}")
    log(f"DONE: cached={n_ok}, skipped={n_skip}, unreachable/missing={n_miss}, "
        f"null_key={n_nokey}, coord_mismatch={n_badcoord}")
    return {"cached": n_ok, "skipped": n_skip, "miss": n_miss,
            "nokey": n_nokey, "coord_mismatch": n_badcoord}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage-only", action="store_true")
    a = ap.parse_args()
    want = gather_archetypes()
    df = resolve(want)
    if df.empty:
        log("no archetypes resolved (atlases present?)"); return
    df.to_parquet(os.path.join(OUT7, "archetype_resolution.parquet"), index=False)
    drive_idx = index_drives()
    rep = coverage(df, drive_idx)
    if a.coverage_only:
        return
    if rep["tars_missing"]:
        log(f"NOTE: {len(rep['tars_missing'])} tars not reachable — extracting the "
            f"{rep['images_reachable']} available now; re-run after mounting the rest.")
    extract(df, drive_idx)


if __name__ == "__main__":
    main()
