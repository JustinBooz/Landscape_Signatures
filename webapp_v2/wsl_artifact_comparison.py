"""Derived, descriptive comparison of existing Zug regions, axes and WSL types.

The unpublished polygons are read locally and never copied into the public stage.
Each WSL membership is handled independently, including overlaps. These figures
compare existing artifacts; they do not fit a model or claim held-out validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
CITY = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_city_core_v2_20260928"
WSL = ROOT / "geodata/WSL_Zug/9_LT_POLY.gpkg"
ALIGN = ROOT / "v2_data/zug_wsl_20261102/alignment"
ORDER = ["a1", "a2", "a3", "a4", "a5", "a6", "ag1", "as3", "i1", "i3", "s2", "s3", "s4", "w1", "wa1"]
NAMES = {
    "a1": "Orchards", "a2": "Alpine landscapes", "a3": "Diverse farmland",
    "a4": "Large-field farmland", "a5": "Extensive grassland", "a6": "Intensive grassland",
    "ag1": "Moor-influenced", "as3": "Scattered settlement", "i1": "Quarry and landfill",
    "i3": "Tourism infrastructure", "s2": "Urban settlement", "s3": "Industry and commerce",
    "s4": "Periurban settlement", "w1": "Woodland", "wa1": "Woodland–openland mosaic",
}


def _coverage_map(out: Path) -> dict:
    """Two readable maps of WSL overlap and the tested photo population."""
    g = gpd.read_file(WSL)
    xmin, ymin, xmax, ymax = g.total_bounds
    edges_x = np.arange(np.floor(xmin / 100) * 100, np.ceil(xmax / 100) * 100 + 100, 100)
    edges_y = np.arange(np.floor(ymin / 100) * 100, np.ceil(ymax / 100) * 100 + 100, 100)
    centres_x, centres_y = np.meshgrid(edges_x[:-1] + 50, edges_y[:-1] + 50)
    membership = np.zeros(centres_x.shape, dtype=np.uint8)
    for code in ORDER:
        geom = shapely.union_all(g.loc[g["lt"] == code, "geometry"].values)
        membership += shapely.contains_xy(geom, centres_x.ravel(), centres_y.ravel()).reshape(membership.shape)
    captures = pd.read_parquet(ALIGN / "captures.parquet", columns=["e", "n", "wsl_poly_known"])
    counts, _, _ = np.histogram2d(captures.n, captures.e, bins=[edges_y, edges_x])
    extent = [edges_x[0], edges_x[-1], edges_y[0], edges_y[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7), facecolor="#000")
    cmap_types = LinearSegmentedColormap.from_list("wsl_overlap", ["#172d2a", "#3d907d", "#c0edc9"])
    cmap_photos = LinearSegmentedColormap.from_list("photo_coverage", ["#302339", "#ad5d82", "#f6d2aa"])
    images = [np.ma.masked_where(membership == 0, membership),
              np.ma.masked_where(counts == 0, counts)]
    titles = ["WSL types can overlap", "Photographs concentrate along roads"]
    maps = []
    for i, (ax, field, title, cmap) in enumerate(zip(axes, images, titles, [cmap_types, cmap_photos])):
        ax.set_facecolor("#0d1314")
        scale = dict(vmin=1, vmax=float(field.max())) if i == 0 else dict(norm=LogNorm(vmin=1, vmax=float(field.max())))
        im = ax.imshow(field, origin="lower", extent=extent, interpolation="nearest", cmap=cmap, **scale)
        ax.contour(membership > 0, levels=[.5], colors=["#7a9a92"], linewidths=.6,
                   origin="lower", extent=extent)
        ax.set_title(title, loc="left", color="#fff", fontsize=14, pad=11)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        maps.append(im)
    for i, (ax, im, label) in enumerate(zip(axes, maps, ["WSL types at a place", "Photographs per 100 m square"])):
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=.03, fraction=.045)
        ticks = (list(range(1, int(membership.max()) + 1)) if i == 0 else
                 [v for v in (1, 10, 100, 1000) if v <= counts.max()])
        cb.set_ticks(ticks)
        cb.set_ticklabels([str(v) for v in ticks])
        cb.set_label(label, color="#cbd6d2", fontsize=11)
        cb.ax.tick_params(colors="#cbd6d2", labelsize=9)
    fig.subplots_adjust(left=.015, right=.985, top=.87, bottom=.08, wspace=.045)
    fig.savefig(out / "coverage-overview.png", dpi=150, facecolor="#000", bbox_inches="tight")
    plt.close(fig)
    return dict(display_cell_m=100, photograph_locations=int(len(captures)),
                photograph_locations_in_wsl_types=int(captures.wsl_poly_known.sum()),
                wsl_types=len(ORDER))


def _map_comparison(out: Path) -> dict:
    b = CITY / "production/50m/zug/window_00"
    lattice = np.load(b / "lattice.npz")
    cuts = np.load(b / "n00020_labels.npz")
    palette = json.loads((CITY / "atlas_public_50m/cities/city-zug/cuts/n00020.json").read_text())
    assert int(lattice["W"]) == 580 and int(lattice["H"]) == 580
    cells = cuts["cells"]
    assert cells.size == 90000 and int(cells.min() // 580) == 140
    x = float(lattice["x0"]) + (cells % 580 + .5) * 50
    y = float(lattice["y0"]) + (cells // 580 + .5) * 50
    extent = [float(x.min() - 25), float(x.max() + 25), float(y.min() - 25), float(y.max() + 25)]
    visible = {k: {} for k in [20, 500]}
    for k in visible:
        ix = int(np.flatnonzero(cuts["K"] == k)[0])
        rgb = np.asarray(palette["palette"][ix], dtype=np.uint8).reshape(k, 3) / 255
        labels = cuts["labels"][ix]
        assert labels.min() >= 0 and labels.max() < k
        visible[k] = dict(labels=labels, rgb=rgb[labels].reshape(300, 300, 3))
    g = gpd.read_file(WSL)
    assert str(g.crs) == "EPSG:2056" and set(g["lt"]) == set(ORDER)
    masks = {}
    for code in ORDER:
        geom = shapely.union_all(g.loc[g["lt"] == code, "geometry"].values)
        mask = shapely.contains_xy(geom, x, y).reshape(300, 300)
        if mask.any():
            masks[code] = mask
    membership_count = np.stack(list(masks.values())).sum(axis=0)
    present = {}
    for code, mask in masks.items():
        inside = visible[20]["labels"][mask.ravel()]
        fractions = np.bincount(inside, minlength=20) / len(inside)
        ranked = np.sort(fractions)[::-1]
        largest_region = int(np.argmax(fractions))
        region_cells = visible[20]["labels"] == largest_region
        present[code] = dict(name=NAMES[code], cells=int(mask.sum()),
                             area_km2=float(mask.sum() * 50 * 50 / 1e6),
                             broad_regions_for_80pct=int(np.searchsorted(np.cumsum(ranked), .8) + 1),
                             largest_broad_region_share=float(ranked[0]),
                             largest_broad_region_covered_by_type=float(np.count_nonzero(mask.ravel() & region_cells) / region_cells.sum()),
                             directly_photographed_cell_share=float(np.mean(cuts["observed"][mask.ravel()])),
                             overlapping_wsl_type_share=float(np.mean(membership_count[mask] > 1)))
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), facecolor="#000")
        base = np.zeros((300, 300, 3), dtype=float) + np.array([.06, .08, .09])
        base[mask] = [.72, .90, .81]
        for ax, image, title in zip(axes, [base, visible[20]["rgb"], visible[500]["rgb"]],
                                     ["WSL mapped extent", "Our regions · 20", "Our regions · 500"]):
            ax.imshow(image, origin="lower", extent=extent, interpolation="nearest")
            if title != "WSL mapped extent":
                ax.contour(mask.astype(float), levels=[.5], colors=["#fff8d3"], linewidths=1.4,
                           origin="lower", extent=extent)
            ax.set_title(title, loc="left", color="white", fontsize=12, pad=10)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
        fig.suptitle(f"{NAMES[code]} · central Zug", x=.05, y=1.02, ha="left", color="white", fontsize=16)
        fig.subplots_adjust(left=.015, right=.985, top=.87, bottom=.045, wspace=.045)
        fig.savefig(out / f"wsl-regions-{code}.png", facecolor="#000", dpi=150, bbox_inches="tight")
        plt.close(fig)
    return dict(frame_m=extent, cell_m=50, direct_photo_cell_share=float(cuts["observed"].mean()),
                mapped_types=present, absent_types=[code for code in ORDER if code not in present])


def _axis_comparison(out: Path) -> dict:
    captures = pd.read_parquet(ALIGN / "captures.parquet")
    scores = np.load(ALIGN / "capture_scores.npy", mmap_mode="r")
    assert len(captures) == scores.shape[0] and scores.shape[1] == 2112
    known = captures.wsl_poly_known.to_numpy(dtype=bool)
    captures = captures.loc[known].copy()
    x = np.asarray(scores[known, :8], dtype=np.float64)
    assert len(captures) == 132975 and np.isfinite(x).all()
    # Give each photographed 250 m square equal total weight, so one crowded
    # street does not determine the character of a mapped type.
    block = (np.floor(captures.e.to_numpy() / 250).astype(np.int64) * 100000
             + np.floor(captures.n.to_numpy() / 250).astype(np.int64))
    _, inv, counts = np.unique(block, return_inverse=True, return_counts=True)
    weight = 1 / counts[inv]
    mu = np.average(x, axis=0, weights=weight)
    sd = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=weight))
    bits = captures.wsl_poly_bits.to_numpy(dtype=np.uint32)
    sources = captures.source.to_numpy()
    contrasts = {}
    for j, code in enumerate(ORDER):
        member = ((bits >> j) & 1).astype(bool)
        if not member.any(): continue
        values = (np.average(x[member], axis=0, weights=weight[member])
                  - np.average(x[~member], axis=0, weights=weight[~member])) / sd
        source_agreement = {}
        for axis in (4, 6):
            signs = []
            for source in np.unique(sources):
                in_source = sources == source
                if int((in_source & member).sum()) < 100 or int((in_source & ~member).sum()) < 100:
                    continue
                delta = x[in_source & member, axis - 1].mean() - x[in_source & ~member, axis - 1].mean()
                signs.append(int(np.sign(delta) == np.sign(values[axis - 1])))
            source_agreement[str(axis)] = dict(agree=sum(signs), compared=len(signs))
        contrasts[code] = dict(name=NAMES[code], captures=int(member.sum()),
                               photographed_squares=int(np.unique(block[member]).size),
                               axes=[float(z) for z in values], source_sign_agreement=source_agreement)
    selected = [c for c in ORDER if contrasts[c]["captures"] >= 1000]
    matrix = np.asarray([contrasts[c]["axes"] for c in selected])
    cmap = LinearSegmentedColormap.from_list("wsl_axes", ["#d87970", "#171f22", "#8ad1ad"])
    fig, ax = plt.subplots(figsize=(10.8, 7.3), facecolor="#000")
    ax.set_facecolor("#000")
    ax.imshow(matrix, cmap=cmap, norm=TwoSlopeNorm(vmin=-1.6, vcenter=0, vmax=1.6), aspect="auto")
    ax.set_xticks(range(8), [f"{j}" for j in range(1, 9)], color="#eee", fontsize=12)
    ax.set_yticks(range(len(selected)), [NAMES[c] for c in selected], color="#eee", fontsize=11)
    ax.set_xlabel("National visual contrast (number)", color="#ddd", fontsize=12, labelpad=14)
    for i in range(len(selected)):
        for j in range(8):
            val = matrix[i, j]
            ax.text(j, i, f"{val:+.1f}", ha="center", va="center",
                    color="#071010" if abs(val) > .58 else "#f1f1ee", fontsize=9)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Visual contrasts by WSL type in Zug", loc="left",
                 color="white", fontsize=16, pad=18)
    fig.subplots_adjust(left=.28, right=.98, top=.91, bottom=.12)
    fig.savefig(out / "wsl-axis-contrasts.png", dpi=160, facecolor="#000", bbox_inches="tight")
    plt.close(fig)
    return dict(method="in-type minus other WSL-covered capture mean, in weighted standard-deviation units across WSL-covered Zug captures; equal total weight per photographed 250m square",
                axes=list(range(1, 9)), types=contrasts)


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    result = dict(regions=_map_comparison(out), axes=_axis_comparison(out),
                  coverage=_coverage_map(out))
    # Derived aggregate numbers only; no unpublished vector or capture-level data.
    (out / "artifact-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    out = ROOT / "v2_data/cloudflare_main_v2_20261008/WSL_Experiment"
    result = build(out)
    print(json.dumps(dict(types_on_city_map=len(result["regions"]["mapped_types"]),
                          photographed_captures=sum(x["captures"] for x in result["axes"]["types"].values()))), flush=True)
