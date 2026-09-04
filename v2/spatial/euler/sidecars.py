"""Per-tile provenance / density sidecars — Euler CPU job (plan §1, revised 2026-09-04).

For each 1-km tile in out/tiles.parquet: every swissSURFACE3D STAC item (all survey years), the
per-tile LATEST survey (the rule adopted 2026-09-03 15:40), asset URL + size (HEAD), generation
(gen-2 := COPC .laz asset; gen-1 := .las.zip), header point count / point format / density where the
asset is range-readable (COPC: LAS header via one HTTP range request; gen-1 zip: NOT readable without
the full download -> density_source = 'nominal' from sources_registry.json, upgraded to 'measured' by
the local streaming pass when it reads the tile), and the registry candidates by canton (best-density
rule) when a canton is known. Output: out/sidecars/<chunk>.parquet, one row per tile; idempotent per chunk.

Usage: python sidecars.py --chunk 0 --nchunks 200 [--root out]
"""
import argparse
import io
import json
import os
import sys
import time

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
_argv = sys.argv; sys.argv = sys.argv[:1]   # fetch_pilot_data parses argv at import
from fetch_pilot_data import stac_items, wgs_bbox_km, tile_of, head_size  # noqa: E402
sys.argv = _argv


REG = json.load(open(os.path.join(HERE, "..", "sources_registry.json")))["sources"]


def registry_candidates(canton):
    if not canton:
        return []
    c = [e for e in REG if canton in e.get("cantons", []) or "*" in e.get("cantons", [])]
    c.sort(key=lambda e: -(e.get("density") or 0))
    return [dict(id=e["id"], density=e.get("density"), access=e.get("access"), fetch=e.get("fetch")) for e in c]


def copc_header(url):
    """Point count / format / scale from the first 4 KiB of a COPC/LAZ asset (HTTP range)."""
    try:
        import laspy
        r = requests.get(url, headers={"Range": "bytes=0-4095"}, timeout=60)
        if r.status_code not in (200, 206):
            return None
        h = laspy.LasHeader.read_from(io.BytesIO(r.content))
        return dict(n_points=int(h.point_count), point_format=int(h.point_format.id),
                    version=f"{h.version.major}.{h.version.minor}", scale=[float(s) for s in h.scales])
    except Exception:
        return None


def build(chunk, nchunks, root):
    tiles = pd.read_parquet(os.path.join(HERE, "out", "tiles.parquet"))
    tiles = tiles.iloc[chunk::nchunks]
    out = os.path.join(root, "sidecars"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"sidecars_{chunk:04d}of{nchunks}.parquet")
    if os.path.exists(fn):
        print(f"[sidecars] chunk {chunk}: exists — skip"); return
    rows = []
    t0 = time.time()
    # one STAC query per tile keeps memory flat; the API pages by bbox anyway
    for t in tiles.itertuples():
        items = stac_items("ch.swisstopo.swisssurface3d", wgs_bbox_km(t.tx, t.tx, t.ty, t.ty))
        surveys = []
        for it in items:
            try:
                y, tx, ty = tile_of(it["id"])
            except Exception:
                continue
            if (tx, ty) != (t.tx, t.ty):
                continue
            for k, a in it["assets"].items():
                if k.endswith((".laz", ".las.zip")):
                    surveys.append(dict(year=y, item=it["id"], href=a["href"], gen=("gen2" if k.endswith(".laz") else "gen1")))
        surveys.sort(key=lambda s: -s["year"])
        latest = surveys[0] if surveys else None
        rec = dict(tx=int(t.tx), ty=int(t.ty), n_frames=int(t.n_frames), is_scene_tile=bool(t.is_scene_tile),
                   region_id=t.region_id, n_surveys=len(surveys), years=json.dumps([s["year"] for s in surveys]),
                   latest_year=(latest["year"] if latest else None), latest_item=(latest["item"] if latest else None),
                   latest_href=(latest["href"] if latest else None), generation=(latest["gen"] if latest else None),
                   asset_bytes=(head_size(latest["href"]) if latest else None),
                   canton=getattr(t, "canton", None), registry_candidates=json.dumps(registry_candidates(getattr(t, "canton", None))))
        hdr = copc_header(latest["href"]) if (latest and latest["gen"] == "gen2") else None
        if hdr:
            rec.update(n_points=hdr["n_points"], point_format=hdr["point_format"], las_version=hdr["version"],
                       density_pts_m2=hdr["n_points"] / 1e6, density_source="header")
        else:
            nominal = next((e.get("density") for e in REG if e["id"] == ("swisssurface3d_gen2" if (latest and latest["gen"] == "gen2") else "swisssurface3d_gen1")), None)
            rec.update(n_points=None, point_format=None, las_version=None, density_pts_m2=nominal, density_source="nominal")
        rows.append(rec)
    df = pd.DataFrame(rows); df["built"] = time.strftime("%FT%T")
    df.to_parquet(fn, index=False)
    print(f"[sidecars] chunk {chunk}/{nchunks}: {len(df)} tiles, {int(df.latest_year.notna().sum())} with a survey, "
          f"{int((df.generation == 'gen2').sum())} gen-2, {round(time.time() - t0)} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, required=True); ap.add_argument("--nchunks", type=int, default=200)
    ap.add_argument("--root", default=os.path.join(HERE, "out"))
    a = ap.parse_args(); build(a.chunk, a.nchunks, a.root)
