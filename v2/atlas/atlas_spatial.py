#!/usr/bin/env python
"""atlas_spatial.py — figure S1: the stage-1 spatial record (W4, Utonia, 1,224-d viewpoint reads) on the adaptive
partition: (a) the cell means coloured by their first three principal components as RGB (a colour = a neighbourhood of
3-D form at 800 m; same colour = similar form), (b) viewpoints per cell, (c) the agreement between the spatial cell
means and the image axes: per F3 axis, the Spearman correlation across cells between the axis mean and the spatial
PC scores (a table, characterization only). No names are attached to spatial components."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
from partition import Partition   # noqa: E402
from units import PartitionUnits  # noqa: E402
OUT = os.path.join(HERE, "figures"); LAY = os.path.join(HERE, "layers"); CH = (2_480_000, 2_840_000, 1_070_000, 1_300_000)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--level", default="W4"); a = ap.parse_args(); t0 = time.time()
    P = Partition.load(); U = PartitionUnits(P.cells)
    p = os.path.join(LAY, "raster_index_ch_400m.npy"); idx = np.load(p) if os.path.exists(p) else None
    if idx is None:
        x0, x1, y0, y1 = CH; xs = x0 + (np.arange(int((x1 - x0) / 400)) + 0.5) * 400; ys = y1 - (np.arange(int((y1 - y0) / 400)) + 0.5) * 400
        gx, gy = np.meshgrid(xs, ys); idx = U.owner_of_points(np.c_[gx.ravel(), gy.ravel()]).reshape(len(ys), len(xs)); np.save(p, idx)
    sp = pd.read_parquet(os.path.join(LAY, f"spatial_cells_{a.level}.parquet")).set_index("cell_id").reindex(P.cells.cell_id); meta = json.load(open(os.path.join(LAY, f"spatial_cells_{a.level}.json")))
    Z = sp[["pc1", "pc2", "pc3"]].to_numpy(np.float32); good = np.isfinite(Z).all(1)
    lo, hi = np.nanpercentile(Z[good], 2, axis=0), np.nanpercentile(Z[good], 98, axis=0); rgbc = np.clip((Z - lo) / (hi - lo), 0, 1)
    m = idx >= 0; img = np.zeros(idx.shape + (3,), np.float32) + 0.07; sel = m & good[np.maximum(idx, 0)]; img[sel] = rgbc[np.maximum(idx, 0)][sel]
    fig, axes = plt.subplots(1, 3, figsize=(24, 6.8), dpi=130); fig.patch.set_facecolor("#111")
    axes[0].imshow(img, extent=(CH[0], CH[1], CH[2], CH[3]), interpolation="nearest")
    axes[0].set_title(f"{a.level} spatial record: cell-mean read, PC1–3 as RGB ({meta['n_viewpoints']:,} viewpoints, {meta['n_cells_with_reads']:,} cells; explained {np.round(meta['pca_explained'], 3).tolist()})", color="w", fontsize=9, loc="left")
    n = sp.n.to_numpy(np.float32); nimg = np.where(m, np.log10(np.maximum(n[np.maximum(idx, 0)], 1)), np.nan)
    im = axes[1].imshow(nimg, extent=(CH[0], CH[1], CH[2], CH[3]), cmap="magma", interpolation="nearest"); axes[1].set_title("viewpoints per cell (log10)", color="w", fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=axes[1], fraction=0.03, pad=0.01); plt.setp(cb.ax.get_yticklabels(), color="w", fontsize=7)
    # agreement with the image axes (F3 cell means), characterization only
    ax3 = axes[2]; ax3.axis("off")
    pf = os.path.join(LAY, "axis_cells_F3.parquet"); rows = []
    if os.path.exists(pf):
        lay = pd.read_parquet(pf).set_index("cell_id").reindex(P.cells.cell_id); tab = pd.read_parquet(os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "env_axes", "F3", "env_axes_table.parquet")).set_index("axis")
        okc = good & (lay.n.to_numpy() >= 50)
        for k in range(len(tab)):
            v = lay[f"mean_{k}"].to_numpy(np.float32); r = [spearmanr(v[okc], Z[okc, j]).correlation for j in range(3)]
            rows.append((k, max(r, key=abs), r, str(tab.loc[k, "pos_terms"]).split(" · ")[:2], str(tab.loc[k, "neg_terms"]).split(" · ")[:2]))
        rows.sort(key=lambda t: -abs(t[1])); y = 0.98
        ax3.text(0, y, f"image axis vs spatial PCs across {int(okc.sum()):,} cells (Spearman; strongest first)", color="w", fontsize=9, transform=ax3.transAxes, va="top"); y -= 0.06
        for k, best, r, pos, neg in rows[:22]:
            ax3.text(0, y, f"F3 axis {k:2d}  ρ(PC1..3) = {r[0]:+.2f} {r[1]:+.2f} {r[2]:+.2f}   +{' · '.join(pos)}  −{' · '.join(neg)}", color="w" if abs(best) >= 0.3 else "#aaa", fontsize=7.2, transform=ax3.transAxes, va="top", family="monospace"); y -= 0.042
    for ax in axes[:2]:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#111")
    fig.suptitle("S1 — the spatial leg on the adaptive partition (Utonia W4 pass 0; colours are unnamed principal directions of 3-D form)", color="w", fontsize=11, x=0.01, ha="left")
    fn = os.path.join(OUT, f"S1_{a.level}_spatial.png"); fig.savefig(fn, facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)
    json.dump(dict(figure=os.path.basename(fn), made=time.strftime("%FT%T"), inputs=[f"layers/spatial_cells_{a.level}.parquet", "layers/axis_cells_F3.parquet"], layer_meta=meta,
                   agreement=[dict(axis=k, rho_pc=[round(float(x), 3) for x in r]) for k, _, r, _, _ in rows], seconds=round(time.time() - t0, 1)), open(fn.replace(".png", ".json"), "w"), indent=1)
    print("wrote", fn)


if __name__ == "__main__":
    main()
