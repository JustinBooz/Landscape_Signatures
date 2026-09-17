#!/usr/bin/env python
"""atlas_regions.py — figure A2: the content-region map of a frame at a rung K, drawn on the place units it was
tested on: `--root content_regions_P` (the adaptive partition; ruling 2026-09-16) or `--root content_regions` (the
1-km comparison layer kept on disk). Colour = region id; regions that fail the validity tests (sharper-than-smooth,
split-half, cross-backbone, capture) are drawn desaturated with the failed test named; the legend lists n cells /
frames and the region's extreme-axis terms verbatim (s44). A second panel shows the validity ladder over K."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "v2", "partition")); OUT = os.path.join(HERE, "figures"); LAY = os.path.join(HERE, "layers")
CH = (2_480_000, 2_840_000, 1_070_000, 1_300_000)


def raster_lattice(cells_keys, extent, res_m):
    """pixel → row index for 1-km lattice cells keyed (gx<<20)+gy."""
    x0, x1, y0, y1 = extent; nx = int((x1 - x0) / res_m); ny = int((y1 - y0) / res_m)
    xs = x0 + (np.arange(nx) + 0.5) * res_m; ys = y1 - (np.arange(ny) + 0.5) * res_m
    gx, gy = np.meshgrid(np.floor(xs / 1000).astype(np.int64), np.floor(ys / 1000).astype(np.int64))
    key = (gx << 20) + gy; pos = pd.Series(np.arange(len(cells_keys)), index=cells_keys)
    return pos.reindex(key.ravel()).fillna(-1).to_numpy(np.int64).reshape(ny, nx)


def raster_partition(cells_keys, extent, res_m):
    from partition import Partition
    from units import PartitionUnits
    P = Partition.load(); U = PartitionUnits(P.cells)
    p = os.path.join(LAY, f"raster_index_ch_{int(res_m)}m.npy")
    if os.path.exists(p):
        idx = np.load(p)
    else:
        x0, x1, y0, y1 = extent; nx = int((x1 - x0) / res_m); ny = int((y1 - y0) / res_m)
        xs = x0 + (np.arange(nx) + 0.5) * res_m; ys = y1 - (np.arange(ny) + 0.5) * res_m
        gx, gy = np.meshgrid(xs, ys); idx = U.owner_of_points(np.c_[gx.ravel(), gy.ravel()]).reshape(ny, nx); np.save(p, idx)
    cid = np.where(idx >= 0, P.cells.cell_id.to_numpy()[np.maximum(idx, 0)], -1)
    pos = pd.Series(np.arange(len(cells_keys)), index=cells_keys)
    return pos.reindex(cid.ravel()).fillna(-1).to_numpy(np.int64).reshape(idx.shape)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="content_regions_P"); ap.add_argument("--frame", default="F3"); ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--res", type=float, default=400.0); a = ap.parse_args(); t0 = time.time()
    d = os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", a.root, a.frame)
    cells = pd.read_parquet(os.path.join(d, "cells.parquet")); regs = pd.read_parquet(os.path.join(d, "regions.parquet")); lad = pd.read_parquet(os.path.join(d, "ladder.parquet"))
    meta = json.load(open(os.path.join(d, "meta.json"))); K = a.K; lab = cells[f"region_k{K}"].to_numpy(); R = regs[regs.K == K].set_index("region")
    idx = raster_partition(cells.cell.to_numpy(), CH, a.res) if a.root.endswith("_P") else raster_lattice(cells.cell.to_numpy(), CH, a.res)
    cmap = plt.get_cmap("tab20", 20); cols = np.array([cmap(i % 20)[:3] for i in range(K)])
    valid = np.array([bool(R.loc[r, "valid"]) if r in R.index else False for r in range(K)])
    rgb = np.zeros(idx.shape + (3,), np.float32) + 0.07
    m = idx >= 0; L = lab[np.maximum(idx, 0)]
    col = cols[np.clip(L, 0, K - 1)]; grey = col.mean(-1, keepdims=True); col = np.where(valid[np.clip(L, 0, K - 1)][..., None], col, 0.35 * col + 0.65 * grey * 0.6)
    rgb[m] = col[m]
    fig = plt.figure(figsize=(18, 11), dpi=130); fig.patch.set_facecolor("#111"); gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1], wspace=0.02)
    ax = fig.add_subplot(gs[0]); ax.imshow(rgb, extent=(CH[0], CH[1], CH[2], CH[3]), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#111")
    unit = "adaptive partition" if a.root.endswith("_P") else "1-km lattice (comparison layer)"
    ax.set_title(f"{a.frame} content regions at K = {K} on the {unit} — {int(valid.sum())}/{K} valid; {len(cells):,} cells; desaturated = fails a validity test", color="w", fontsize=11, loc="left")
    axL = fig.add_subplot(gs[1]); axL.axis("off"); axL.set_facecolor("#111")
    y = 1.0
    for r in range(K):
        if r not in R.index:
            continue
        row = R.loc[r]; fails = [n for n, ok in (("sharper", row.sharper_than_smooth), ("split-half", row.split_half_ok), ("cross-backbone", row.cross_backbone_ok), ("capture", not row.capture_sensitive)) if not ok]
        ext = getattr(row, "extreme_axes_terms", ""); terms = str(ext)[:110] if str(ext) not in ("", "nan", "None") else "(no extreme axis / unnamed PCA axes)"
        axL.add_patch(plt.Rectangle((0.0, y - 0.05), 0.04, 0.045, color=cols[r] if valid[r] else 0.5 * cols[r], transform=axL.transAxes))
        axL.text(0.06, y - 0.028, f"region {r}: {int(row.n_cells):,} cells · {int(row.n_frames):,} frames" + ("" if valid[r] else f" · FAILS {', '.join(fails)}"), color="w" if valid[r] else "#bbb", fontsize=8.5, transform=axL.transAxes, va="center", fontweight="bold" if valid[r] else "normal")
        axL.text(0.06, y - 0.056, terms, color="#ccc", fontsize=6.8, transform=axL.transAxes, va="center")
        y -= 0.075
    lad_txt = "validity ladder: " + "  ".join(f"K{int(r.K)}: {int(r.n_valid)}/{int(r.n_regions)}" for r in lad.itertuples())
    axL.text(0.0, max(y - 0.02, 0.02), lad_txt, color="#9f9", fontsize=7.5, transform=axL.transAxes, va="top", wrap=True)
    fn = os.path.join(OUT, f"A2_{a.frame}_K{K}_{'partition' if a.root.endswith('_P') else 'lattice1km'}.png")
    fig.savefig(fn, facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)
    json.dump(dict(figure=os.path.basename(fn), made=time.strftime("%FT%T"), root=a.root, frame=a.frame, K=K, n_valid=int(valid.sum()), n_cells=int(len(cells)), meta_code_sha=meta.get("code_sha"),
                   rule="region ids are indices; terms = s44 extreme-axis pole terms verbatim; desaturated = failed validity", seconds=round(time.time() - t0, 1)), open(fn.replace(".png", ".json"), "w"), indent=1)
    print("wrote", fn, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
