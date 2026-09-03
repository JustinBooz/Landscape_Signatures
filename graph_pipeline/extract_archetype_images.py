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
import interp_common  # noqa: E402

# Generation-scoped cache (WSF B22): v1 and v2 gids collide NUMERICALLY with
# DIFFERENT images (the 2026-06-08 wrong-images bug class, cross-generation) —
# the jpg cache is keyed by bare gid + skip-existing, so the v2 cache MUST be a
# fresh dir (outputs_v2_7b/archetype_images), never the v1 one.
interp_common.require_anchor_variant("extract_archetype_images")
OUT7 = interp_common.anchor_dir()
CACHE = os.path.join(OUT7, "archetype_images")
if interp_common.is_v2():
    interp_common.assert_v2_write_dir(CACHE, "archetype_images cache")
DRIVES = [
    "/media/jubooz/External_2/finished_shards",
    "/media/jubooz/DISK_1/shards",
    "/media/jubooz/DISK_1/landscape_signatures/baukultur_vpr/data/finished_shards",
    "/media/jubooz/External_1/Shards",
    "/media/jubooz/EXTERNAL_3",
    "/media/jubooz/Data_1",
    "/media/jubooz/Data_2/Shards",
]
# v2 corrected/reshard/expansion tars live under the D12 crop root (never under
# graph_pipeline/outputs/); probed IN ADDITION to the mounted drives.
V2_TAR_ROOTS = [
    "/home/jubooz/landscape_signatures/v2_data/corrected_crops",
    "/home/jubooz/landscape_signatures/v2_data",
]
# frame -> manifest of that backbone, for THIS generation ("7b" = the anchor
# frame label in archetype_samples.parquet across both generations)
FRAMES = {("7b" if v == interp_common.anchor_variant() else v):
          os.path.join(d, "manifest.parquet")
          for v, d, _tag, _dim, _one in interp_common.variant_trio()}
COORD_TOL_DEG = 1e-4   # ~11 m; lat/lon meta vs manifest
ALLOWED_CROP_VERSIONS = {0, 2}   # D16: seq -> 0, reprojected -> 2; NEVER 1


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
    import pyarrow.parquet as pq
    rows = []
    base_cols = ["image_id", "embedding_file", "sample_key", "image_type",
                 "lat", "lon"]
    for fr, gids in want.items():
        if not gids:
            continue
        mp = FRAMES[fr]
        if not os.path.exists(mp):
            log(f"frame {fr}: manifest absent, skipped"); continue
        names = set(pq.ParquetFile(mp).schema_arrow.names)
        cols = list(base_cols)
        has_uid = "image_uid" in names
        if interp_common.is_v2() and not has_uid:
            raise SystemExit(f"frame {fr}: v2 manifest {mp} lacks image_uid — "
                             f"identity verification impossible; wrong/stale "
                             f"manifest")
        if has_uid:
            cols.append("image_uid")
        has_cv = "crop_version" in names
        if has_cv:
            cols.append("crop_version")
        man = pd.read_parquet(mp, columns=cols)
        if has_cv:
            bad = set(int(x) for x in
                      man.crop_version.dropna().unique()) - ALLOWED_CROP_VERSIONS
            if bad:
                raise SystemExit(f"frame {fr}: crop_version values {sorted(bad)} "
                                 f"outside the D16 contract {{0,2}} — a v1 "
                                 f"(distorted) crop must never enter this cache")
        g = sorted(gids)
        sub = man.iloc[g]
        for i, gid in enumerate(g):
            r = sub.iloc[i]
            ef, sk, it = r.embedding_file, r.sample_key, r.image_type
            tar = (ef[:-3] + ".tar") if isinstance(ef, str) and ef.endswith(".pt") else None
            rows.append({"gid": int(gid), "frame": fr, "image_id": r.image_id,
                         "tar": tar,
                         "sample_key": sk if isinstance(sk, str) else None,
                         "image_type": it if isinstance(it, str) else "img1",
                         "image_uid": (str(r.image_uid) if has_uid
                                       and pd.notna(r.image_uid) else None),
                         "lat": float(r.lat) if pd.notna(r.lat) else np.nan,
                         "lon": float(r.lon) if pd.notna(r.lon) else np.nan})
    return pd.DataFrame(rows)


def index_drives():
    """{tar_basename: path} over all mounted drives (FULL name — no number-only
    collisions across sources). Beyond the known DRIVES list, every mount
    under /media/jubooz is probed (drives get relabeled across swaps — the
    2026-07 set is Data_1/Data_2, unknown to the original list), including
    the usual Shards/shards/finished_shards subdirs."""
    roots = list(DRIVES)
    for base in sorted(glob.glob("/media/jubooz/*")):
        if not os.path.isdir(base):
            continue
        roots.append(base)
        for sub in ("Shards", "shards", "finished_shards"):
            roots.append(os.path.join(base, sub))
    # v2 tar roots (D12 crop root) — one level of subdirs probed too
    for vr in V2_TAR_ROOTS:
        if os.path.isdir(vr):
            roots.append(vr)
            roots.extend(sorted(p for p in glob.glob(os.path.join(vr, "*"))
                                if os.path.isdir(p)))
    idx = {}
    seen_roots = set()
    for d in roots:
        rd = os.path.realpath(d)
        if rd in seen_roots or not os.path.isdir(d):
            continue
        seen_roots.add(rd)
        tars = glob.glob(os.path.join(d, "*.tar"))
        if tars:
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
    n_ok = n_skip = n_miss = n_nokey = n_badcoord = n_uid_mismatch = 0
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
                    want_uid = getattr(r, "image_uid", None)
                    if mj is not None:
                        try:
                            meta = json.loads(tf.extractfile(mj).read())
                            # B22 identity contract: under v2, the tar member's
                            # image_uid MUST equal the manifest's — a mismatch
                            # is the wrong image; never cache it. Coord tol is
                            # the fallback when meta carries no uid.
                            m_uid = meta.get("image_uid")
                            if isinstance(want_uid, str) and m_uid is not None:
                                if str(m_uid) != want_uid:
                                    n_uid_mismatch += 1
                                    continue
                            elif interp_common.is_v2() and isinstance(want_uid, str):
                                # v2 member lacks image_uid in meta -> coord check
                                mla, mlo = meta.get("lat"), meta.get("lon")
                                if (mla is None or pd.isna(r.lat)
                                        or abs(mla - r.lat) > COORD_TOL_DEG
                                        or abs(mlo - r.lon) > COORD_TOL_DEG):
                                    n_uid_mismatch += 1
                                    continue
                            if pd.notna(r.lat):
                                mla, mlo = meta.get("lat"), meta.get("lon")
                                if mla is not None and (abs(mla - r.lat) > COORD_TOL_DEG
                                                        or abs(mlo - r.lon) > COORD_TOL_DEG):
                                    n_badcoord += 1
                        except Exception:
                            if interp_common.is_v2():
                                n_uid_mismatch += 1    # unverifiable under v2 = skip
                                continue
                    elif interp_common.is_v2():
                        n_uid_mismatch += 1            # no meta.json = unverifiable
                        continue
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
            f"nokey={n_nokey} coord_mismatch={n_badcoord} "
            f"uid_mismatch={n_uid_mismatch}")
    log(f"DONE: cached={n_ok}, skipped={n_skip}, unreachable/missing={n_miss}, "
        f"null_key={n_nokey}, coord_mismatch={n_badcoord}, "
        f"uid_mismatch/unverifiable={n_uid_mismatch}")
    return {"cached": n_ok, "skipped": n_skip, "miss": n_miss,
            "nokey": n_nokey, "coord_mismatch": n_badcoord,
            "uid_mismatch": n_uid_mismatch}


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
