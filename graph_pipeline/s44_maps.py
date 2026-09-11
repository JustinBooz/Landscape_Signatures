#!/usr/bin/env python
"""s44_maps — region maps (PNG) for the content-regions lane: s44 frame regions at chosen rungs (valid regions filled,
failing ones hatched/faded), s45 place types, s46 probe regions, s45 boundaries. Cells drawn as 1-km squares in LV95 km."""
import os, sys, json, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v2_7b", "content_regions")
OUT = os.path.join(ROOT, "maps"); os.makedirs(OUT, exist_ok=True)


def palette(K, seed=3):
    rng = np.random.default_rng(seed)
    base = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors + plt.get_cmap("tab20c").colors
    cols = list(base) * (K // len(base) + 1)
    return [cols[i] for i in rng.permutation(len(cols))[:K]] if K > 20 else cols[:K]


def draw(ax, gx, gy, lab, valid=None, title="", cell_km=1.0, K=None):
    K = int(lab.max()) + 1 if K is None else K
    cols = palette(K)
    x0, y0 = gx.min(), gy.min()
    W, H = gx.max() - x0 + 1, gy.max() - y0 + 1
    img = np.ones((H, W, 4)); img[..., 3] = 0
    for r in range(K):
        m = lab == r
        c = list(cols[r]) + [1.0]
        if valid is not None and not valid[r]:
            c = [0.55 + 0.45 * v for v in cols[r]] + [1.0]
        img[gy[m] - y0, gx[m] - x0] = c
    ax.imshow(img, origin="lower", extent=[x0 * cell_km, (x0 + W) * cell_km, y0 * cell_km, (y0 + H) * cell_km], interpolation="nearest")
    if valid is not None:
        for r in range(K):
            m = lab == r
            if m.sum() < 30:
                continue
            cx, cy = np.median(gx[m]) * cell_km, np.median(gy[m]) * cell_km
            ax.text(cx, cy, str(r), fontsize=6, ha="center", va="center",
                    color="black" if valid[r] else "dimgray", fontweight="bold" if valid[r] else "normal")
    ax.set_title(title, fontsize=9); ax.set_aspect("equal"); ax.set_xlabel("LV95 E (km)"); ax.set_ylabel("N (km)")


def s44_frame(frame, Ks, tag=None):
    d = os.path.join(ROOT, frame)
    c = pd.read_parquet(os.path.join(d, "cells.parquet")); r = pd.read_parquet(os.path.join(d, "regions.parquet"))
    for K in Ks:
        if f"region_k{K}" not in c:
            continue
        R = r[r.K == K].set_index("region")
        valid = R.valid.reindex(range(K)).fillna(False).to_numpy()
        fig, ax = plt.subplots(figsize=(11, 7.5))
        draw(ax, c.gx.to_numpy(), c.gy.to_numpy(), c[f"region_k{K}"].to_numpy(), valid,
             f"{tag or frame} content regions, K = {K}: {int(valid.sum())}/{K} valid (full colour); failing regions faded", K=K)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"{tag or frame}_regions_k{K}.png"), dpi=150); plt.close(fig)


def types(frame, Ks):
    d = os.path.join(ROOT, f"{frame}_types")
    if not os.path.exists(os.path.join(d, "cells.parquet")):
        return
    c = pd.read_parquet(os.path.join(d, "cells.parquet")); t = pd.read_parquet(os.path.join(d, "types.parquet"))
    for K in Ks:
        T = t[t.K == K].set_index("type"); rep = T.reproducible.reindex(range(K)).fillna(False).to_numpy()
        fig, ax = plt.subplots(figsize=(11, 7.5))
        draw(ax, c.gx.to_numpy(), c.gy.to_numpy(), c[f"type_k{K}"].to_numpy(), rep, f"{frame} place types (no contiguity), K = {K}: {int(rep.sum())}/{K} reproducible", K=K)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"{frame}_types_k{K}.png"), dpi=150); plt.close(fig)


def probe(Ks):
    d = os.path.join(ROOT, "probe")
    if not os.path.exists(os.path.join(d, "blocks.parquet")):
        return
    b = pd.read_parquet(os.path.join(d, "blocks.parquet")); r = pd.read_parquet(os.path.join(d, "regions.parquet"))
    ident = pd.read_parquet(os.path.join(d, "identifiability.parquet"))
    for K in Ks:
        if f"region_k{K}" not in b:
            continue
        R = r[r.K == K].set_index("region"); valid = R.valid.reindex(range(K)).fillna(False).to_numpy()
        lab = b[f"region_k{K}"].to_numpy(); m = lab >= 0
        fig, ax = plt.subplots(figsize=(11, 7.5))
        draw(ax, b.bx.to_numpy()[m], b.by.to_numpy()[m], lab[m], valid, f"location-probe (discriminability) regions on 10-km blocks, K = {K}: {int(valid.sum())}/{K} valid", cell_km=10.0, K=K)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"probe_regions_k{K}.png"), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    col = "recall_7b_v2_full"
    sc = ax.scatter(ident.bx * 10 + 5, ident.by * 10 + 5, c=ident[col], s=28, marker="s", cmap="viridis", vmin=0, vmax=np.quantile(ident[col], 0.98))
    plt.colorbar(sc, ax=ax, label="per-block recall of the 7B location probe (held-out cells and drives)")
    ax.set_aspect("equal"); ax.set_title("identifiability: how often a frame from this 10-km block is placed in it"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "probe_identifiability.png"), dpi=150); plt.close(fig)


def boundaries(frame):
    d = os.path.join(ROOT, f"{frame}_boundaries")
    if not os.path.exists(os.path.join(d, "cells.parquet")):
        return
    c = pd.read_parquet(os.path.join(d, "cells.parquet"))
    fig, ax = plt.subplots(figsize=(11, 7.5))
    sc = ax.scatter(c.gx, c.gy, c=c.boundary_strength, s=1.5, marker="s", cmap="magma_r", vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax, label="share of a cell's edges above the smooth-field 99th percentile")
    ax.set_aspect("equal"); ax.set_title(f"{frame} boundary strength (wombling; characterisation)"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{frame}_boundary_strength.png"), dpi=150); plt.close(fig)
    if "enclosed" in c:
        lab = c.enclosed.to_numpy(); m = lab >= 0
        fig, ax = plt.subplots(figsize=(11, 7.5))
        draw(ax, c.gx.to_numpy()[m], c.gy.to_numpy()[m], lab[m], None, f"{frame} areas enclosed by display boundaries (grey = boundary-fragmented)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"{frame}_enclosed.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", default="F3"); a = ap.parse_args()
    for fr in a.frames.split(","):
        if os.path.exists(os.path.join(ROOT, fr, "cells.parquet")):
            s44_frame(fr, [6, 12, 24, 48])
        for sub in ("long", "short"):
            if os.path.exists(os.path.join(ROOT, f"{fr}_{sub}", "cells.parquet")):
                s44_frame(f"{fr}_{sub}", [12, 24], tag=f"{fr}_{sub}")
        types(fr, [12, 24]); boundaries(fr)
    if os.path.exists(os.path.join(ROOT, "composition", "cells.parquet")):
        s44_frame("composition", [12, 24], tag="composition")
    probe([8, 16])
    print("maps written to", OUT, sorted(os.listdir(OUT)))
