#!/usr/bin/env python
"""atlas_lineages.py — figure A3: the persistent lineages of a frame on the adaptive partition (s49: a lineage = a region
that persists across rungs of the K ladder; the fine map of v2). Colour = lineage; legend = rungs spanned, finest rung,
cells, mean elevation, majority canton / biogeoregion (external layers, informational). Also exports the lineage layer
for the site (data/lineages_<frame>.json)."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
from partition import Partition   # noqa: E402
OUT = os.path.join(HERE, "figures"); LAY = os.path.join(HERE, "layers"); SITE = os.path.join(HERE, "site", "data"); CH = (2_480_000, 2_840_000, 1_070_000, 1_300_000)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frame", default="FD"); a = ap.parse_args(); t0 = time.time()
    P = Partition.load(); d = os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "content_regions_P", "persistence", a.frame)
    cp = pd.read_parquet(os.path.join(d, "cells_persistent.parquet")).set_index("cell").reindex(P.cells.cell_id); lin = pd.read_parquet(os.path.join(d, "lineages.parquet")).set_index("lineage")
    lab = cp.lineage.fillna(-1).to_numpy(np.int64); n_lin = int(lin.index.max()) + 1
    idx = np.load(os.path.join(LAY, "raster_index_ch_400m.npy"))
    cmap = plt.get_cmap("tab20", 20); cols = np.array([cmap(i % 20)[:3] for i in range(n_lin)])
    rgb = np.zeros(idx.shape + (3,), np.float32) + 0.07; m = (idx >= 0) & (lab[np.maximum(idx, 0)] >= 0); rgb[m] = cols[lab[np.maximum(idx, 0)][m]]
    fig = plt.figure(figsize=(18, 11), dpi=130); fig.patch.set_facecolor("#111"); gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1], wspace=0.02)
    ax = fig.add_subplot(gs[0]); ax.imshow(rgb, extent=(CH[0], CH[1], CH[2], CH[3]), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#111")
    cov = float((lab >= 0).mean()); ax.set_title(f"{a.frame} persistent lineages on the adaptive partition — {n_lin} lineages, {cov:.0%} of cells assigned (s49; a lineage = a region persisting across rungs)", color="w", fontsize=11, loc="left")
    axL = fig.add_subplot(gs[1]); axL.axis("off"); y = 1.0
    for r in lin.sort_values("n_cells", ascending=False).itertuples():
        axL.add_patch(plt.Rectangle((0.0, y - 0.024), 0.035, 0.02, color=cols[r.Index], transform=axL.transAxes))
        axL.text(0.05, y - 0.014, f"lineage {r.Index}: {int(r.n_cells):,} cells · rungs {r.rungs} (finest K {int(r.K_finest)}) · {r.elev:,.0f} m · {r.canton} · {r.biogeoregion}", color="w", fontsize=7.4, transform=axL.transAxes, va="center")
        y -= 0.03
        if y < 0.02: break
    fn = os.path.join(OUT, f"A3_{a.frame}_lineages_partition.png"); fig.savefig(fn, facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)
    json.dump(dict(frame=a.frame, label=[int(v) for v in lab], lineages=[dict(l=int(r.Index), n_cells=int(r.n_cells), rungs=str(r.rungs), K_finest=int(r.K_finest), elev=round(float(r.elev)), canton=str(r.canton), biogeo=str(r.biogeoregion)) for r in lin.itertuples()]),
              open(os.path.join(SITE, f"lineages_{a.frame}.json"), "w"), separators=(",", ":"))
    json.dump(dict(figure=os.path.basename(fn), made=time.strftime("%FT%T"), frame=a.frame, n_lineages=n_lin, coverage=cov, seconds=round(time.time() - t0, 1)), open(fn.replace(".png", ".json"), "w"), indent=1)
    print("wrote", fn)

if __name__ == "__main__":
    main()
