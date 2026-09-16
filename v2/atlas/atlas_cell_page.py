#!/usr/bin/env python
"""atlas_cell_page.py — figure F1: one partition cell as a page — its sample frames (canonical images, source noted
internally), the strongest F3 axis means (channel-A pole terms verbatim), the capture mix, the content-region
membership where the partition regions exist, and the cell's place on the map. Usage: --at E,N (LV95) or --cell id."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
from partition import Partition   # noqa: E402
OUT = os.path.join(HERE, "figures"); LAY = os.path.join(HERE, "layers"); SITE = os.path.join(HERE, "site", "data")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--at", default=None); ap.add_argument("--cell", type=int, default=None); ap.add_argument("--tag", default=""); a = ap.parse_args(); t0 = time.time()
    P = Partition.load(); c = P.cells
    if a.at:
        x, y = map(float, a.at.split(",")); cid = int(P.cell_of(np.array([[x, y]]))[0])
    else:
        cid = a.cell
    row = c[c.cell_id == cid].iloc[0]
    lay = pd.read_parquet(os.path.join(LAY, "axis_cells_F3.parquet")).set_index("cell_id"); tab = pd.read_parquet(os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "env_axes", "F3", "env_axes_table.parquet")).set_index("axis")
    cap = pd.read_parquet(os.path.join(LAY, "capture_cells.parquet")).set_index("cell_id").loc[cid]
    samp = json.load(open(os.path.join(SITE, "cells", f"{cid}.json")))["samples"]
    reg = None; p = os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "content_regions_P", "F3")
    if os.path.exists(os.path.join(p, "cells.parquet")):
        cl = pd.read_parquet(os.path.join(p, "cells.parquet")).set_index("cell"); regs = pd.read_parquet(os.path.join(p, "regions.parquet"))
        if cid in cl.index:
            K = json.load(open(os.path.join(p, "meta.json")))["working_rung"]; r = int(cl.loc[cid, f"region_k{K}"]); rr = regs[(regs.K == K) & (regs.region == r)].iloc[0]
            reg = dict(K=K, r=r, valid=bool(rr.valid), n_cells=int(rr.n_cells), terms=str(rr.extreme_axes_terms)[:140])
    fig = plt.figure(figsize=(16, 10), dpi=130); fig.patch.set_facecolor("#111"); gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], hspace=0.25, wspace=0.08)
    for k in range(4):
        ax = fig.add_subplot(gs[0, k]); ax.axis("off")
        if k < len(samp):
            im = Image.open(os.path.join(SITE, samp[k]["t"])); ax.imshow(im); ax.set_title(f"{samp[k]['src']} · E {samp[k]['x']} N {samp[k]['y']}", color="#ccc", fontsize=8, loc="left")
    axA = fig.add_subplot(gs[1, :2]); axA.set_facecolor("#111")
    v = lay.loc[cid]; vals = [(k, float(v[f"mean_{k}"])) for k in range(len(tab))]; vals.sort(key=lambda t: -abs(t[1])); top = vals[:12][::-1]
    cols = ["#c33" if t[1] > 0 else "#36c" for t in top]; axA.barh(range(len(top)), [t[1] for t in top], color=cols)
    axA.set_yticks(range(len(top))); axA.set_yticklabels([f"axis {k}  " + ("+" + " · ".join(str(tab.loc[k, 'pos_terms']).split(' · ')[:3]) if s > 0 else "−" + " · ".join(str(tab.loc[k, 'neg_terms']).split(' · ')[:3])) for k, s in top], color="w", fontsize=8)
    axA.tick_params(colors="w", labelsize=7); axA.axvline(0, color="#666", lw=0.8); axA.set_xlabel("cell mean F3 axis score (sd units; terms = channel A, verbatim)", color="#ccc", fontsize=8)
    for sp in axA.spines.values(): sp.set_edgecolor("#444")
    axC = fig.add_subplot(gs[1, 2]); axC.set_facecolor("#111"); srcs = [(cname[4:], int(cap[cname])) for cname in cap.index if cname.startswith("src_") and cap[cname] > 0]; srcs.sort(key=lambda t: -t[1])
    axC.barh(range(len(srcs)), [n for _, n in srcs], color="#888"); axC.set_yticks(range(len(srcs))); axC.set_yticklabels([s for s, _ in srcs], color="w", fontsize=8); axC.tick_params(colors="w", labelsize=7)
    axC.set_xlabel(f"frames per source (entropy {float(cap.source_entropy):.2f} nats)", color="#ccc", fontsize=8)
    for sp in axC.spines.values(): sp.set_edgecolor("#444")
    axT = fig.add_subplot(gs[1, 3]); axT.axis("off")
    txt = [f"cell {cid}", f"anchor square {row.size_m:g} m · {row.n_squares} square(s)", f"{int(row.n_frames):,} frames", f"centroid E {row.cx:,.0f}  N {row.cy:,.0f}", f"area {row.area_m2 / 1e4:,.1f} ha"]
    if reg: txt += ["", f"F3 content region {reg['r']} at K {reg['K']} ({'valid' if reg['valid'] else 'fails a validity test'})", f"{reg['n_cells']:,} cells in the region", reg["terms"] or "(no extreme axis)"]
    axT.text(0, 1, "\n".join(txt), color="w", fontsize=9, va="top", transform=axT.transAxes, wrap=True)
    fig.suptitle(f"F1 — cell page: {cid} (sample frames are the canonical data; sources shown internally only)", color="w", fontsize=11, x=0.01, ha="left")
    fn = os.path.join(OUT, f"F1_cell_{cid}{a.tag}.png"); fig.savefig(fn, facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)
    json.dump(dict(figure=os.path.basename(fn), made=time.strftime("%FT%T"), cell_id=cid, region=reg, public=False, seconds=round(time.time() - t0, 1)), open(fn.replace(".png", ".json"), "w"), indent=1)
    print("wrote", fn)

if __name__ == "__main__":
    main()
