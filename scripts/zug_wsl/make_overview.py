#!/usr/bin/env python3
"""Render the internal WSL Zug reference and observed-corpus coverage overview.

Metadata and exact polygon inputs only. No imagery, model fitting, or publication.
Raster panels summarize at 50/100 m; exact polygon inventory supplies area figures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import textwrap

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(out):
    ref = json.loads((out / "reference_inventory.json").read_text())
    frame = pd.read_parquet(out / "corpus_inventory.parquet")
    domain = gpd.read_file(out / "study_area.gpkg").to_crs(2056)
    spec = ref["layers"]["POLY"]
    primary = gpd.read_file(spec["path"]).to_crs(2056).dissolve("lt")
    categories = spec["class_order"]
    xmin, ymin, xmax, ymax = domain.total_bounds
    bounds = [np.floor(xmin / 100) * 100, np.ceil(xmax / 100) * 100,
              np.floor(ymin / 100) * 100, np.ceil(ymax / 100) * 100]
    left, right, bottom, top = bounds
    width, height = int((right-left)/50), int((top-bottom)/50)
    transform = from_origin(left, top, 50, 50)
    mask = rasterize([(g, 1) for g in domain.geometry], out_shape=(height, width),
                     transform=transform, fill=0).astype(bool)
    multiplicity = np.zeros((height, width), dtype=np.uint8)
    for code in categories:
        multiplicity += rasterize([(primary.loc[code].geometry, 1)],
                                  out_shape=(height, width), transform=transform,
                                  fill=0).astype(np.uint8)

    # Count IDs once within each 100 m cell, retaining reported row positions.
    ix = np.floor((frame.lv95_easting-left)/100).astype(int)
    iy = np.floor((frame.lv95_northing-bottom)/100).astype(int)
    cells = frame.assign(_ix=ix, _iy=iy).groupby(["_iy", "_ix"]).capture_key.nunique()
    density = np.zeros((height//2, width//2), dtype=np.float64)
    for (cy, cx), value in cells.items():
        if 0 <= cy < density.shape[0] and 0 <= cx < density.shape[1]:
            density[cy, cx] = value

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 14, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(19, 15), facecolor="#fafaf7")
    grid = fig.add_gridspec(2, 2, left=.055, right=.97, top=.88, bottom=.13,
                           wspace=.38, hspace=.28)
    axes = [fig.add_subplot(grid[r, c]) for r in range(2) for c in range(2)]
    colors = plt.get_cmap("tab20")(np.linspace(0, .95, len(categories)))

    def base(ax):
        ax.set_facecolor("#ffffff")
        domain.boundary.plot(ax=ax, color="#26383c", linewidth=.65, zorder=4)
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:,.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:,.0f}"))
        ax.set_xlabel("LV95 easting (km)")
        ax.set_ylabel("LV95 northing (km)")
        ax.grid(color="#d8d8d1", linewidth=.4, alpha=.55)

    ax = axes[0]
    domain.plot(ax=ax, color="#deded7")
    for i, code in enumerate(categories):
        gpd.GeoSeries([primary.loc[code].geometry], crs=2056).plot(
            ax=ax, facecolor=colors[i], edgecolor=colors[i], alpha=.40, linewidth=.55)
        geom = primary.loc[code].geometry
        pieces = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        point = max(pieces, key=lambda g: g.area).representative_point()
        ax.annotate(code, (point.x, point.y), fontsize=8, weight="bold",
                    ha="center", color="#18292e",
                    bbox={"boxstyle": "round,pad=.16", "facecolor": "white",
                          "edgecolor": "none", "alpha": .8})
    base(ax)
    ax.set_title("A  Supplied landscape types", loc="left", pad=24)
    ax.text(0, 1.015, "POLY fills overlap; type codes match panel D.",
            transform=ax.transAxes, color="#536163", fontsize=9)

    ax = axes[1]
    domain.plot(ax=ax, color="#eeeee8")
    img = ax.imshow(np.ma.masked_where(density == 0, density), origin="lower",
                    extent=bounds, cmap="magma", norm=LogNorm(vmin=1, vmax=max(2, density.max())),
                    interpolation="nearest", zorder=2)
    base(ax)
    ax.set_title("B  Existing photographic coverage", loc="left", pad=24)
    ax.text(0, 1.015, "Distinct provider capture IDs per occupied 100 m cell.",
            transform=ax.transAxes, color="#536163", fontsize=9)
    cb = fig.colorbar(img, ax=ax, fraction=.035, pad=.025)
    cb.set_label("Capture IDs (log scale)")

    ax = axes[2]
    cmap = ListedColormap(["#dbd9d1", "#d6e9e2", "#9bcfba", "#50ad8b", "#1c765f", "#093e38"])
    img = ax.imshow(np.ma.masked_where(~mask, multiplicity), origin="upper",
                    extent=bounds, cmap=cmap, norm=BoundaryNorm(np.arange(-.5, 6.5), 6),
                    interpolation="nearest")
    base(ax)
    ax.set_title("C  Overlap and unlabelled ground", loc="left", pad=24)
    ax.text(0, 1.015, "50 m display raster; exact polygon statistics in the inventory.",
            transform=ax.transAxes, color="#536163", fontsize=9)
    cb = fig.colorbar(img, ax=ax, fraction=.035, pad=.025, ticks=np.arange(6))
    cb.set_label("POLY memberships; 0 = unlabelled gap")

    ax = axes[3]
    position = ax.get_position()
    ax.set_position([position.x0+.025, position.y0, position.width-.025, position.height])
    counts = []
    for i, code in enumerate(categories):
        selected = frame[(frame.wsl_poly_bits.astype(np.uint32) & (1 << i)) != 0]
        counts.append(selected.capture_key.nunique())
    yy = np.arange(len(categories))
    bars = ax.barh(yy, counts, color=colors, height=.7)
    names = [f"{code}  " + textwrap.fill(str(spec["class_names"][code]).strip(), width=40)
             for code in categories]
    ax.set_yticks(yy, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(max(.8, min(counts)/2), max(counts)*3.2)
    ax.grid(axis="x", color="#deded6", linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Distinct provider capture IDs (log scale)")
    ax.set_title("D  Photographic support by type", loc="left", pad=24)
    for bar, count in zip(bars, counts):
        ax.text(max(count, 1)*1.08, bar.get_y()+bar.get_height()/2, f"{count:,}",
                va="center", fontsize=9, color="#21373a")
    ax.text(0, 1.015, "Overlapping types reuse captures; rows are not additive.",
            transform=ax.transAxes, color="#536163", fontsize=9)

    captures = frame.capture_key.nunique()
    gaps = frame.loc[frame.wsl_poly_bits == 0].capture_key.nunique()
    fig.text(.055, .955, "Zug | WSL reference and image coverage", fontsize=27,
             weight="bold", color="#153b3c")
    fig.text(.055, .922,
             f"{len(frame):,} existing corpus views  ·  {captures:,} provider capture IDs  ·  "
             f"{ref['study_domain_area_km2']:.1f} km² supplied footprint", fontsize=13, color="#446467")
    fig.text(.055, .084,
             f"PRIMARY REFERENCE  {ref['layers']['POLY']['features']} POLY polygons, 15 types; "
             f"{100*ref['poly_multilabel_area_fraction']:.1f}% of labelled ground overlaps. "
             f"MAP adds {ref['map_not_in_poly_km2']:.2f} km² of unlabelled gaps containing {gaps:,} capture IDs.",
             fontsize=11, color="#153b3c")
    fig.text(.055, .058,
             "Metadata coverage only: pixels have not been rechecked. Captures are not independent visits. "
             "Camera position does not establish visible landscape content.\n"
             "Positions use the inventory coordinate provenance; duplicated exports can occupy adjacent cells. "
             "No model alignment or recovery result is shown.", fontsize=10, color="#526365", linespacing=1.5)
    fig.text(.055, .026, "INTERNAL · PRELIMINARY NON-PUBLIC WSL PROTOTYPE · EPSG:2056 · 2 NOVEMBER 2026",
             fontsize=10, weight="bold", color="#81583c")
    target = out / "coverage_overview.png"
    fig.savefig(target, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)
    receipt = {"restricted": True, "status": "rendered_metadata_overview",
               "script_sha256": sha256(__file__), "input_sha256": {
                   p: sha256(out/p) for p in ("reference_inventory.json", "corpus_inventory.parquet", "study_area.gpkg")},
               "output": str(target.resolve()), "output_sha256": sha256(target),
               "density_cell_m": 100, "membership_display_cell_m": 50,
               "counts": {"views": len(frame), "capture_ids": captures, "gap_capture_ids": gaps}}
    (out / "coverage_overview.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "v2_data/zug_wsl_20261102")
    run(parser.parse_args().out)
