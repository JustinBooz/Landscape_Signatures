#!/usr/bin/env python
"""export_site_data.py — write the static data files the interactive atlas (site/) reads:
  data/cells.json          cell facts: id, cx, cy, size_m, level, n_frames, n_squares (index order = layer row order)
  data/squares.i32         Int32Array [cell_index, level, ix, iy] per member square (draw geometry)
  data/axis_<frame>.f32    Float32Array cells × K of cell-mean axis scores (NaN where n < 50)
  data/axis_<frame>.json   per-axis names (channel-A pole terms verbatim), badges, extent, range, K
  data/cells/<cell_id>.json  per-cell page data: samples (thumb, source, x, y), n, size
  data/manifest.json       what is present + provenance
Everything is a plain file; serve `site/` with any static HTTP server (e.g. `python -m http.server` inside it)."""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
from partition import Partition, ROOT, MASK  # noqa: E402
SITE = os.path.join(HERE, "site", "data"); LAY = os.path.join(HERE, "layers")


def main():
    t0 = time.time(); os.makedirs(os.path.join(SITE, "cells"), exist_ok=True)
    P = Partition.load(); c = P.cells
    cells = [dict(id=int(i), cx=round(float(x)), cy=round(float(y)), s=float(s), L=int(l), n=int(n), q=int(q)) for i, x, y, s, l, n, q in
             zip(c.cell_id, c.cx, c.cy, c.size_m, c.level, c.n_frames, c.n_squares)]
    json.dump(cells, open(os.path.join(SITE, "cells.json"), "w"), separators=(",", ":"))
    sq = []
    for k, mem in enumerate(c.members):
        for m in mem:
            m = int(m); sq.append((k, m >> 56, (m >> 28) & MASK, m & MASK))
    np.asarray(sq, np.int32).tofile(os.path.join(SITE, "squares.i32"))
    manifest = dict(n_cells=len(cells), n_squares=len(sq), root=[2_480_000, 1_070_000, ROOT], layers=[], built=time.strftime("%FT%T"), partition=P.meta["coords_sha1"])
    for f in ("F3", "FD"):
        p = os.path.join(LAY, f"axis_cells_{f}.parquet")
        if not os.path.exists(p):
            continue
        lay = pd.read_parquet(p); meta = json.load(open(p.replace(".parquet", ".json"))); K = meta["K"]
        M = np.stack([lay[f"mean_{k}"].to_numpy(np.float32) for k in range(K)], 1); M[lay.n.to_numpy() < 50] = np.nan
        M.astype(np.float32).tofile(os.path.join(SITE, f"axis_{f}.f32"))
        tab = pd.read_parquet(os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "env_axes", f, "env_axes_table.parquet"))
        axes = [dict(k=int(r.axis), pos=str(r.pos_terms), neg=str(r.neg_terms), extent=str(r.extent_badge), range_km=round(float(r.range_km), 1),
                     capture_suspect=bool(r.capture_suspect), seasonal=bool(r.seasonal), source_bound=bool(r.source_bound), capture_content=bool(r.capture_content), family=str(r.family_tag)) for r in tab.itertuples() if int(r.axis) < K]
        json.dump(dict(frame=f, K=K, axes=axes, n_frames=meta["n_frames"]), open(os.path.join(SITE, f"axis_{f}.json"), "w"), separators=(",", ":"))
        manifest["layers"].append(f"axis_{f}")
    pc = os.path.join(LAY, "capture_cells.parquet")
    if os.path.exists(pc):
        cap = pd.read_parquet(pc).set_index("cell_id").reindex(c.cell_id); srcs = sorted(cap.dominant_source.astype(str).unique().tolist())
        json.dump(dict(sources=srcs, dominant=[srcs.index(str(v)) for v in cap.dominant_source], share=[round(float(v), 3) for v in cap.dominant_share], entropy=[round(float(v), 3) for v in cap.source_entropy],
                       n_sources=[int(v) for v in cap.n_sources]), open(os.path.join(SITE, "capture.json"), "w"), separators=(",", ":"))
        manifest["layers"].append("capture")
    psp = os.path.join(LAY, "spatial_cells_W4.parquet")
    if os.path.exists(psp):
        sp = pd.read_parquet(psp).set_index("cell_id").reindex(c.cell_id); Z = sp[["pc1", "pc2", "pc3"]].to_numpy(np.float32); good = np.isfinite(Z).all(1)
        lo, hi = np.nanpercentile(Z[good], 2, axis=0), np.nanpercentile(Z[good], 98, axis=0); rgbz = np.where(good[:, None], np.clip((Z - lo) / (hi - lo), 0, 1), np.nan)
        json.dump(dict(rgb=[[round(float(v), 3) for v in r] if np.isfinite(r).all() else None for r in rgbz], n=[int(v) for v in sp.n.fillna(0)], meta=json.load(open(psp.replace(".parquet", ".json")))),
                  open(os.path.join(SITE, "spatial_W4.json"), "w"), separators=(",", ":"))
        manifest["layers"].append("spatial_W4")
    for frame in ("F3", "FD"):
        d = os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "content_regions_P", frame)
        if not os.path.exists(os.path.join(d, "regions.parquet")):
            continue
        cl = pd.read_parquet(os.path.join(d, "cells.parquet")).set_index("cell"); regs = pd.read_parquet(os.path.join(d, "regions.parquet")); lad = pd.read_parquet(os.path.join(d, "ladder.parquet"))
        out = {"frame": frame, "rungs": {}, "ladder": lad[["K", "n_regions", "n_valid", "cells_valid_frac"]].round(3).to_dict("records")}
        pos = cl.reindex(c.cell_id)
        for K in (6, 8, 12, 16, 24, 32):
            col = f"region_k{K}"
            if col not in cl.columns:
                continue
            R = regs[regs.K == K].set_index("region")
            out["rungs"][str(K)] = dict(label=[int(v) if pd.notna(v) else -1 for v in pos[col]],
                                        regions=[dict(r=int(r), valid=bool(R.loc[r, "valid"]) if r in R.index else False, n_cells=int(R.loc[r, "n_cells"]) if r in R.index else 0,
                                                      terms=str(R.loc[r, "extreme_axes_terms"])[:160] if r in R.index else "") for r in range(K)])
        json.dump(out, open(os.path.join(SITE, f"regions_{frame}.json"), "w"), separators=(",", ":")); manifest["layers"].append(f"regions_{frame}")
    ps = os.path.join(LAY, "cell_samples.parquet")
    if os.path.exists(ps):
        s = pd.read_parquet(ps); s = s[s.has_thumb]
        for cid, g in s.groupby("cell_id"):
            json.dump(dict(samples=[dict(t=t, src=src, x=round(float(x)), y=round(float(y))) for t, src, x, y in zip(g.thumb, g.source, g.x, g.y)]),
                      open(os.path.join(SITE, "cells", f"{int(cid)}.json"), "w"), separators=(",", ":"))
        manifest["cell_samples"] = int(s.cell_id.nunique()); manifest["layers"].append("samples")
    json.dump(manifest, open(os.path.join(SITE, "manifest.json"), "w"), indent=1)
    print("exported", manifest, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
