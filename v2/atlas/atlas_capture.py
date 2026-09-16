#!/usr/bin/env python
"""atlas_capture.py — figure C1: the capture layer on the partition — dominant source per cell (categorical), the
dominant source's share, and source entropy. The confound companion to every content map (a content pattern that
follows one of these is suspect). Internal: sources are named; the public build drops this figure."""
import json, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
from partition import Partition   # noqa: E402
from units import PartitionUnits  # noqa: E402
OUT = os.path.join(HERE, "figures"); LAY = os.path.join(HERE, "layers"); CH = (2_480_000, 2_840_000, 1_070_000, 1_300_000)

def main():
    t0 = time.time(); P = Partition.load(); U = PartitionUnits(P.cells)
    p = os.path.join(LAY, "raster_index_ch_400m.npy"); idx = np.load(p) if os.path.exists(p) else None
    if idx is None:
        x0, x1, y0, y1 = CH; xs = x0 + (np.arange(int((x1 - x0) / 400)) + 0.5) * 400; ys = y1 - (np.arange(int((y1 - y0) / 400)) + 0.5) * 400
        gx, gy = np.meshgrid(xs, ys); idx = U.owner_of_points(np.c_[gx.ravel(), gy.ravel()]).reshape(len(ys), len(xs)); np.save(p, idx)
    cap = pd.read_parquet(os.path.join(LAY, "capture_cells.parquet")).set_index("cell_id").reindex(P.cells.cell_id)
    srcs = sorted(cap.dominant_source.astype(str).unique()); code = np.array([srcs.index(str(v)) for v in cap.dominant_source]); cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(24, 6.5), dpi=130); fig.patch.set_facecolor("#111")
    m = idx >= 0
    rgb = np.zeros(idx.shape + (3,), np.float32) + 0.07; rgb[m] = np.array([cmap(k)[:3] for k in range(len(srcs))])[code[np.maximum(idx, 0)]][m]
    axes[0].imshow(rgb, extent=(CH[0], CH[1], CH[2], CH[3]), interpolation="nearest"); axes[0].set_title("dominant source per cell", color="w", loc="left", fontsize=10)
    axes[0].legend(handles=[Patch(color=cmap(k), label=s) for k, s in enumerate(srcs)], loc="lower left", fontsize=7, facecolor="#222", labelcolor="w", edgecolor="#444")
    for ax, col, ttl, cm in ((axes[1], "dominant_share", "dominant-source share (1 = one source only)", "magma"), (axes[2], "source_entropy", "source entropy (nats; 0 = one source)", "viridis")):
        v = cap[col].to_numpy(np.float32); img = np.where(m, v[np.maximum(idx, 0)], np.nan)
        im = ax.imshow(img, extent=(CH[0], CH[1], CH[2], CH[3]), cmap=cm, interpolation="nearest"); ax.set_title(ttl, color="w", loc="left", fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.ax.yaxis.set_tick_params(color="w"); plt.setp(cb.ax.get_yticklabels(), color="w", fontsize=7)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#111")
    fig.suptitle("C1 — capture composition on the adaptive partition (the confound companion of every content map; internal, sources named)", color="w", fontsize=11, x=0.01, ha="left")
    fn = os.path.join(OUT, "C1_capture.png"); fig.savefig(fn, facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)
    json.dump(dict(figure="C1_capture", made=time.strftime("%FT%T"), inputs=["layers/capture_cells.parquet"], sources=srcs, public=False, seconds=round(time.time() - t0, 1)), open(fn.replace(".png", ".json"), "w"), indent=1)
    print("wrote", fn)

if __name__ == "__main__":
    main()
