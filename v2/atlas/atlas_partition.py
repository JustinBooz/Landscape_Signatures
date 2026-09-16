#!/usr/bin/env python
"""atlas_partition.py — figure P1: the adaptive place partition (RESULTS §5b) over Switzerland, cells coloured by size,
with three insets (Zürich, Geneva, an alpine valley) at the resolution the data actually reach. Every figure writes a
provenance sidecar (.json: inputs, marker, shas, counts). Plain LV95 axes; no basemap (the partition IS the map)."""
import json, os, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "partition"))
from partition import Partition, ROOT, X0, Y0, MASK
OUT = os.path.join(HERE, "figures")

def squares(cells):
    """one rectangle per member square (unions drawn as their squares)."""
    rects, lev = [], []
    for mem in cells.members:
        for m in mem:
            L = int(m) >> 56; s = ROOT / 2 ** L; ix = (int(m) >> 28) & MASK; iy = int(m) & MASK
            rects.append(Rectangle((X0 + ix * s, Y0 + iy * s), s, s)); lev.append(L)
    return rects, np.array(lev)

def draw(ax, cells, extent, cmap, norm, lw):
    sub = cells[(cells.xmax > extent[0]) & (cells.xmin < extent[1]) & (cells.ymax > extent[2]) & (cells.ymin < extent[3])]
    rects, lev = squares(sub)
    pc = PatchCollection(rects, cmap=cmap, norm=norm, edgecolor="white", linewidth=lw); pc.set_array(ROOT / 2 ** lev)
    ax.add_collection(pc); ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    return pc, len(sub)

def main():
    P = Partition.load(); c = P.cells; t0 = time.time()
    sizes = sorted(c.size_m.unique()); cmap = plt.get_cmap("viridis_r", len(sizes)); norm = matplotlib.colors.LogNorm(vmin=min(sizes), vmax=max(sizes))
    fig = plt.figure(figsize=(16, 12), dpi=150); fig.patch.set_facecolor("#111"); 
    gs = fig.add_gridspec(2, 3, height_ratios=[2.6, 1], hspace=0.06, wspace=0.05)
    axM = fig.add_subplot(gs[0, :]); axM.set_facecolor("#111")
    pc, n = draw(axM, c, (2_480_000, 2_840_000, 1_070_000, 1_300_000), cmap, norm, 0.05)
    axM.set_title(f"v2 adaptive place partition — {len(c):,} cells over 16,576,564 frames (min 200 frames, split at 400, floor 12.5 m); colour = cell size", color="w", fontsize=12, loc="left")
    insets = [("Zürich", (2_679_000, 2_687_000, 1_244_000, 1_251_000)), ("Genève", (2_496_000, 2_504_000, 1_114_000, 1_121_000)), ("Lauterbrunnen valley", (2_630_000, 2_638_000, 1_154_000, 1_161_000))]
    for k, (name, ext) in enumerate(insets):
        ax = fig.add_subplot(gs[1, k]); ax.set_facecolor("#111"); _, m = draw(ax, c, ext, cmap, norm, 0.15)
        ax.set_title(f"{name} — {m:,} cells in 8 × 7 km", color="w", fontsize=10, loc="left")
        axM.add_patch(Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fill=False, edgecolor="#ff6", linewidth=0.8))
    cb = fig.colorbar(pc, ax=axM, fraction=0.02, pad=0.01, ticks=sizes); cb.ax.set_yticklabels([f"{int(s)} m" if s < 1000 else f"{s/1000:g} km" for s in sizes], color="w", fontsize=8); cb.outline.set_edgecolor("w")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"P1_partition.{ext}"), facecolor=fig.get_facecolor(), bbox_inches="tight")
    side = dict(figure="P1_partition", made=time.strftime("%FT%T"), inputs=["v2/partition/cells.parquet", "v2/partition/PARTITION_REGISTERED.marker"],
                partition_meta={k: P.meta[k] for k in ("rule", "coords_sha1", "n_cells", "n_finite", "code_sha1", "built")},
                insets={n: e for n, e in insets}, seconds=round(time.time() - t0, 1), rule="labels are counts and sizes only; no names")
    json.dump(side, open(os.path.join(OUT, "P1_partition.json"), "w"), indent=1)
    print("wrote", os.path.join(OUT, "P1_partition.png"), f"({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
