"""Display-only geographic and scale diagnostics for v2 localizability pilot."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v2_localizability_pilot_20260929 import OUT, ROOT


def main():
    z = np.load(OUT / "scores.npz")
    xy = z["coords"]
    adv = z["advantage"][:, :, 0]
    k = z["k"]
    df = pd.DataFrame({"gx": np.floor(xy[:, 0] / 5000).astype(int),
                       "gy": np.floor(xy[:, 1] / 5000).astype(int),
                       "a256": adv[:, 3], "a1024": adv[:, 5]})
    grid = df.groupby(["gx", "gy"], sort=False).median(numeric_only=True).reset_index()
    city_file = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive/major_city_catalog.json"
    cities = json.loads(city_file.read_text())["cities"]
    city_names = {"Zürich", "Bern", "Basel", "Genève", "Lausanne", "Luzern", "St. Gallen", "Lugano"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": "#eaf0f7", "axes.labelcolor": "#c9d3df",
                         "xtick.color": "#9eacbc", "ytick.color": "#9eacbc"})
    fig = plt.figure(figsize=(16, 9), facecolor="#0b1017", layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1])
    for col, (name, key) in enumerate((("256 visual analogues", "a256"), ("1,024 visual analogues", "a1024"))):
        ax = fig.add_subplot(gs[0, col], facecolor="#101824")
        s = ax.scatter(grid.gx * 5 + 2.5, grid.gy * 5 + 2.5, c=grid[key],
                       cmap="RdYlBu_r", vmin=-.1, vmax=.48, marker="s", s=12, linewidth=0, rasterized=True)
        for city in cities:
            if city["name"] in city_names:
                cx, cy = city["center_e_km"], city["center_n_km"]
                ax.plot(cx, cy, "o", color="#e7f4ff", ms=2)
                ax.text(cx + 3, cy + 2, city["name"], fontsize=7, color="#e7f4ff")
        ax.set_title(name, fontsize=14, fontweight="bold", pad=10)
        ax.set_xlim(2470, 2850); ax.set_ylim(1060, 1310)
        ax.set_xlabel("Swiss LV95 easting · km"); ax.set_ylabel("Swiss LV95 northing · km")
        ax.set_aspect("equal")
        for spine in ax.spines.values(): spine.set_color("#35465a")
        ax.grid(alpha=.09)
        if col == 1:
            cb = fig.colorbar(s, ax=ax, pad=.012, shrink=.8)
            cb.set_label("Geographic proximity advantage", color="#dce6f1")
            cb.ax.tick_params(colors="#c7d2df")
    ax = fig.add_subplot(gs[1, :], facecolor="#101824")
    mid = np.median(adv, axis=0)
    lo = np.quantile(adv, .25, axis=0)
    hi = np.quantile(adv, .75, axis=0)
    ax.plot(k, mid, color="#8ed2ff", marker="o", lw=2, label="Median place cell")
    ax.fill_between(k, lo, hi, color="#8ed2ff", alpha=.16, label="Middle half of cells")
    ax.axhline(0, color="#fbad8f", ls="--", lw=1, label="Geographic null")
    ax.set_xscale("log", base=2); ax.set_xticks(k, [str(int(v)) for v in k]); ax.set_xlim(28, 1200)
    ax.set_xlabel("Number of nearest visual analogues")
    ax.set_ylabel("Proximity advantage")
    ax.legend(frameon=False, labelcolor="#dce6f1", ncol=3, loc="upper right")
    for spine in ax.spines.values(): spine.set_color("#35465a")
    ax.grid(alpha=.1)
    fig.suptitle("Where do visually similar exterior places recur?", fontsize=20, fontweight="bold")
    fig.text(.5, .935, "Map squares only summarize the display; the score is computed from individual place profiles.",
             ha="center", fontsize=9, color="#aab9c9")
    out = OUT / "overview.png"
    fig.savefig(out, dpi=170, facecolor=fig.get_facecolor())
    print(out)


if __name__ == "__main__":
    main()
