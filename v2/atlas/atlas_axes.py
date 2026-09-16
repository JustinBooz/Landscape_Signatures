#!/usr/bin/env python
"""atlas_axes.py — figure A1: every environment axis of a frame (F3 35 / FD 76) as a map on the adaptive partition —
one panel per axis, colour = the cell's mean axis score (robust symmetric limits), title = the axis's channel-A pole
terms verbatim (top 3 each side), badge strip = capture_suspect · seasonal · source_bound · capture_content · extent
badge + variogram range (all from s38's `env_axes_table.parquet`). Cells are rasterised once (pixel → cell lookup via
the partition, cached under layers/), so a panel is one image. Also writes A1_<frame>_axis<k>.png single-axis maps with
a Zürich / Genève inset for the axes the reader asks for (--single k,k,…) and a provenance sidecar."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "v2", "partition")); sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
from partition import Partition   # noqa: E402
from units import PartitionUnits  # noqa: E402
OUT = os.path.join(HERE, "figures"); LAY = os.path.join(HERE, "layers")
CH = (2_480_000, 2_840_000, 1_070_000, 1_300_000)
INSETS = {"Zürich": (2_679_000, 2_687_000, 1_244_000, 1_251_000), "Genève": (2_496_000, 2_504_000, 1_114_000, 1_121_000)}


def raster_index(U, extent, res_m, tag):
    """pixel → cell index (-1 outside), cached."""
    p = os.path.join(LAY, f"raster_index_{tag}_{int(res_m)}m.npy")
    if os.path.exists(p):
        return np.load(p)
    x0, x1, y0, y1 = extent; nx = int((x1 - x0) / res_m); ny = int((y1 - y0) / res_m)
    xs = x0 + (np.arange(nx) + 0.5) * res_m; ys = y1 - (np.arange(ny) + 0.5) * res_m
    gx, gy = np.meshgrid(xs, ys); idx = U.owner_of_points(np.c_[gx.ravel(), gy.ravel()]).reshape(ny, nx)
    np.save(p, idx); return idx


def panel(ax, img, extent, vmax, cmap="RdBu_r"):
    im = np.where(img == -9e9, np.nan, img)
    ax.imshow(im, extent=(extent[0], extent[1], extent[2], extent[3]), cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#111")
    for s in ax.spines.values():
        s.set_edgecolor("#444")


def badge_text(r):
    b = []
    if r.capture_suspect: b.append("capture-suspect")
    if r.seasonal: b.append("seasonal")
    if r.source_bound: b.append("source-bound")
    if r.capture_content: b.append("capture-content")
    return f"{r.extent_badge} · range {r.range_km:.0f} km" + (" · " + " · ".join(b) if b else "")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frame", default="F3"); ap.add_argument("--res", type=float, default=400.0)
    ap.add_argument("--single", default="", help="comma-separated axis indices for single-axis maps with insets"); a = ap.parse_args()
    t0 = time.time(); P = Partition.load(); U = PartitionUnits(P.cells)
    lay = pd.read_parquet(os.path.join(LAY, f"axis_cells_{a.frame}.parquet")); meta = json.load(open(os.path.join(LAY, f"axis_cells_{a.frame}.json")))
    assert (lay.cell_id.to_numpy() == P.cells.cell_id.to_numpy()).all()
    tab = pd.read_parquet(os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "env_axes", a.frame, "env_axes_table.parquet")).set_index("axis")
    K = meta["K"]; idx = raster_index(U, CH, a.res, "ch")
    n = lay.n.to_numpy(); low = n < 50
    ncol = 7 if K > 30 else 5; nrow = int(np.ceil(K / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.1 * nrow), dpi=120); fig.patch.set_facecolor("#111")
    for k in range(nrow * ncol):
        ax = axes.flat[k]
        if k >= K:
            ax.axis("off"); continue
        v = lay[f"mean_{k}"].to_numpy().astype(np.float32).copy(); v[low] = np.nan
        vmax = float(np.nanpercentile(np.abs(v), 98)) or 1.0
        img = np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)
        panel(ax, np.nan_to_num(img, nan=-9e9), CH, vmax)
        r = tab.loc[k]; pos = " · ".join(str(r.pos_terms).split(" · ")[:3]); neg = " · ".join(str(r.neg_terms).split(" · ")[:3])
        ax.set_title(f"axis {k}   +{pos}   −{neg}", color="w", fontsize=7.5, loc="left", pad=8)
        ax.text(0.01, 0.02, badge_text(r), transform=ax.transAxes, color="#ff6" if (r.capture_suspect or r.source_bound) else "#8f8", fontsize=6.2, va="bottom")
        ax.text(0.99, 0.02, f"±{vmax:.1f} sd", transform=ax.transAxes, color="#aaa", fontsize=6, ha="right", va="bottom")
    fig.suptitle(f"{a.frame} environment axes on the adaptive partition — cell mean score (7B anchor, {meta['n_frames']:,} frames, {meta['n_cells']:,} cells; cells with < 50 frames blank; red = +pole, blue = −pole; terms verbatim, channel A)", color="w", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(os.path.join(OUT, f"A1_{a.frame}_axes.png"), facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)
    singles = [int(x) for x in a.single.split(",") if x.strip()]
    for k in singles:
        v = lay[f"mean_{k}"].to_numpy().astype(np.float32).copy(); v[low] = np.nan; vmax = float(np.nanpercentile(np.abs(v), 98)) or 1.0
        fig = plt.figure(figsize=(16, 11), dpi=140); fig.patch.set_facecolor("#111"); gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1], hspace=0.08, wspace=0.05)
        axM = fig.add_subplot(gs[0, :]); img = np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan); panel(axM, np.nan_to_num(img, nan=-9e9), CH, vmax)
        r = tab.loc[k]; axM.set_title(f"{a.frame} axis {k}   +{r.pos_terms}   −{r.neg_terms}\n{badge_text(r)}", color="w", fontsize=10, loc="left")
        for j, (nm, ext) in enumerate(INSETS.items()):
            ax = fig.add_subplot(gs[1, j]); ii = raster_index(U, ext, 10.0, nm.lower().replace("è", "e")); im2 = np.where(ii >= 0, v[np.maximum(ii, 0)], np.nan)
            panel(ax, np.nan_to_num(im2, nan=-9e9), ext, vmax); ax.set_title(f"{nm} — 8 × 7 km at 10 m", color="w", fontsize=9, loc="left")
        fig.savefig(os.path.join(OUT, f"A1_{a.frame}_axis{k}.png"), facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)
    json.dump(dict(figure=f"A1_{a.frame}", made=time.strftime("%FT%T"), inputs=[f"layers/axis_cells_{a.frame}.parquet", "env_axes/<frame>/env_axes_table.parquet", "v2/partition"], layer_meta=meta, K=K,
                   raster_res_m=a.res, singles=singles, rule="titles are channel-A pole terms verbatim; badges from s38 attribution/extent; no names invented", seconds=round(time.time() - t0, 1)),
              open(os.path.join(OUT, f"A1_{a.frame}.json"), "w"), indent=1)
    print("wrote", os.path.join(OUT, f"A1_{a.frame}_axes.png"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
