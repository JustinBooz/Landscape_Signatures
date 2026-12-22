#!/usr/bin/env python
"""Static review maps for the completed, independent native ViT-L discovery.

Reads only the fingerprinted 2026-09-22 generation and the registered adaptive
partition. These figures are review artifacts, not an adopted map or site export.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "v2" / "partition"))
from partition import Partition  # noqa: E402
from units import PartitionUnits  # noqa: E402

ROOT = REPO / "graph_pipeline/outputs_v2_vitl/content_regions_native_P_20260922"
OUT = REPO / "v2/figures"
NATIONAL = (2_480_000, 2_840_000, 1_070_000, 1_300_000)
DETAIL = (2_670_000, 2_690_000, 1_240_000, 1_260_000)
BG = np.array([0.975, 0.982, 0.978], np.float32)
UNASSIGNED = np.array([0.78, 0.80, 0.78], np.float32)


def verified_inputs():
    for stage in ("battery", "fields", "regions", "persist", "compare"):
        assert (ROOT / f"{stage}.done.json").exists(), f"Missing {stage} receipt"
    p = Partition.load()
    ids = p.cells.cell_id.to_numpy(np.int64)
    cells = pd.read_parquet(ROOT / "VITL_NATIVE1024/cells.parquet").set_index("cell").reindex(ids)
    assigned = pd.read_parquet(ROOT / "persistence/VITL_NATIVE1024/cells_persistent.parquet").set_index("cell").reindex(ids)
    lineages = pd.read_parquet(ROOT / "persistence/VITL_NATIVE1024/lineages.parquet")
    regions = pd.read_parquet(ROOT / "VITL_NATIVE1024/regions.parquet")
    agreement = pd.read_parquet(ROOT / "agreement_regions.parquet")
    assert len(ids) == 40594 and cells.region_k16.notna().all()
    assert assigned.lineage.notna().all() and len(lineages) == 31
    assert np.isclose((assigned.lineage >= 0).mean(), 0.7846479775336257)
    return p, cells, assigned, lineages, regions, agreement


def national_index(p):
    idx = np.load(REPO / "v2/atlas/layers/raster_index_ch_400m.npy")
    assert idx.shape == (575, 900) and idx.max() == len(p.cells) - 1
    # The atlas raster predates this output generation; verify its owner indices.
    where = np.flatnonzero(idx.ravel() >= 0)
    sample = where[np.linspace(0, len(where) - 1, 200, dtype=int)]
    row, col = np.unravel_index(sample, idx.shape)
    x = NATIONAL[0] + (col + 0.5) * 400
    y = NATIONAL[3] - (row + 0.5) * 400
    got = PartitionUnits(p.cells).owner_of_points(np.c_[x, y])
    assert np.array_equal(got, idx.ravel()[sample]), "Stale national raster index"
    return idx


def detail_index(p):
    x0, x1, y0, y1 = DETAIL
    step = 25
    x = x0 + (np.arange((x1 - x0) // step) + 0.5) * step
    y = y1 - (np.arange((y1 - y0) // step) + 0.5) * step
    units = PartitionUnits(p.cells)
    rows = []
    for yy in y:
        rows.append(units.owner_of_points(np.c_[x, np.full(len(x), yy)]))
    return np.asarray(rows, np.int32)


def category_image(idx, labels, colors, *, invalid=None, unassigned=None):
    rgb = np.broadcast_to(BG, idx.shape + (3,)).copy()
    inside = idx >= 0
    lab = labels[np.maximum(idx, 0)]
    good = inside & (lab >= 0)
    rgb[inside] = UNASSIGNED if unassigned is None else unassigned
    rgb[good] = colors[lab[good]]
    if invalid is not None:
        rgb[good & invalid[lab.clip(0)]] = UNASSIGNED
    return rgb


def show_map(ax, rgb, extent, title, subtitle, *, detail_box=False):
    ax.imshow(rgb, extent=extent, origin="upper", interpolation="nearest", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_facecolor(BG)
    ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=35)
    ax.text(0, 1.008, subtitle, transform=ax.transAxes, fontsize=9.2, color="#4a5650", va="bottom")
    if detail_box:
        ax.add_patch(Rectangle((DETAIL[0], DETAIL[2]), DETAIL[1] - DETAIL[0], DETAIL[3] - DETAIL[2],
                               fill=False, edgecolor="#171b19", linewidth=1.7))
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(labelsize=8, colors="#5a625c", length=3)
    for spine in ax.spines.values():
        spine.set_color("#b8c2bc")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    png = OUT / f"{name}.png"
    pdf = OUT / f"{name}.pdf"
    fig.savefig(png, dpi=180, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(png)


def main():
    p, cells, assigned, lineages, regions, agreement = verified_inputs()
    national = national_index(p)
    zoom = detail_index(p)
    labels16 = cells.region_k16.to_numpy(np.int16)
    persist = assigned.lineage.to_numpy(np.int16)
    area_coverage = float(p.cells.area_m2.to_numpy()[persist >= 0].sum() / p.cells.area_m2.sum())
    assert np.isclose(area_coverage, 0.5300829090307655)
    r16 = regions[regions.K == 16].set_index("region").reindex(np.arange(16))
    assert len(r16) == 16 and int(r16.valid.sum()) == 8
    invalid = ~r16.valid.to_numpy(bool)
    colors16 = np.asarray(plt.get_cmap("tab20").colors[:16], np.float32)
    # Preserve lineage ids in this color lookup; the ids carry no semantic order.
    colors31 = np.concatenate([np.asarray(plt.get_cmap("tab20").colors),
                               np.asarray(plt.get_cmap("tab20b").colors[:11])]).astype(np.float32)
    assert len(colors31) == 31

    fig, axs = plt.subplots(1, 2, figsize=(17, 7.3), layout="constrained")
    show_map(axs[0], category_image(national, labels16, colors16, invalid=invalid), NATIONAL,
             "ViT-L partition at K=16", "8/16 regions pass within-ViT-L validity; grey regions fail", detail_box=True)
    show_map(axs[1], category_image(national, persist, colors31), NATIONAL,
             "Persistent ViT-L regions", "31 lineages; 78.5% of cells, 53.0% of mapped area assigned", detail_box=True)
    for ax in axs:
        ax.set_xlabel("LV95 east (m)")
    axs[0].set_ylabel("LV95 north (m)")
    fig.suptitle("Independent native ViT-L discovery · Swiss adaptive cells", fontsize=19, weight="bold")
    fig.text(0.5, -0.025,
             "Grey = mapped but no admitted region; white = no adaptive cell at the display pixel centre. "
             "400 m display pixels; analysis uses 16 m–16 km cells. Black boxes mark the Zürich detail. Review map only.",
             ha="center", fontsize=9, color="#4a5650")
    save(fig, "vitl_native_regions_overview_2026-09-23")

    fig, axs = plt.subplots(1, 2, figsize=(14, 8), layout="constrained")
    show_map(axs[0], category_image(zoom, labels16, colors16, invalid=invalid), DETAIL,
             "ViT-L K=16 around Zürich", "25 m display pixels; grey fails within-ViT-L validity")
    show_map(axs[1], category_image(zoom, persist, colors31), DETAIL,
             "Persistent lineages around Zürich", "Same 25 m display grid; grey has no admitted lineage")
    for ax in axs:
        ax.set_xlabel("LV95 east (m)")
    axs[0].set_ylabel("LV95 north (m)")
    fig.suptitle("A closer view of the adaptive region boundaries", fontsize=18, weight="bold")
    fig.text(0.5, -0.018, "20 × 20 km window; 25 m raster approximates the finest 16 m cells. "
             "White = no adaptive cell at the display pixel centre. Colors identify regions within each panel, not landscape types.",
             ha="center", fontsize=9, color="#4a5650")
    save(fig, "vitl_native_regions_zurich_detail_2026-09-23")

    peers = [("7b_v2", "7B in shared FD"), ("aim_v2", "AIM in shared F3"),
             ("vjepa2_v2", "V-JEPA2 in shared F3")]
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.7), layout="constrained")
    cmap = plt.get_cmap("viridis"); norm = Normalize(0, 1)
    for ax, (peer, title) in zip(axs, peers):
        a = agreement[(agreement.K == 16) & (agreement.peer == peer)].set_index("region").reindex(np.arange(16))
        assert len(a) == 16 and a.jaccard.notna().all() and (a.support_fraction == 1).all()
        values = a.jaccard.to_numpy()[labels16]
        rgb = np.broadcast_to(BG, national.shape + (3,)).copy()
        m = national >= 0
        rgb[m] = cmap(norm(values[np.maximum(national, 0)][m]))[:, :3]
        show_map(ax, rgb, NATIONAL, title, "Best Jaccard across peer rungs; ViT-L K=16 regions")
        ax.set_xlabel("LV95 east (m)")
    axs[0].set_ylabel("LV95 north (m)")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, orientation="horizontal",
                 shrink=0.57, pad=0.05, label="Best-match region Jaccard (0–1)")
    fig.suptitle("How the ViT-L K=16 boundaries compare after discovery", fontsize=18, weight="bold")
    fig.text(0.5, -0.037,
             "Each ViT-L region has one agreement score painted across its cells; colors do not show local cell-level matches. "
             "The peers use shared-axis comparison frames, not independent native discovery.",
             ha="center", fontsize=9, color="#4a5650")
    save(fig, "vitl_native_regions_peer_agreement_2026-09-23")

    sources = [ROOT / f"{stage}.done.json" for stage in ("battery", "fields", "regions", "persist", "compare")]
    receipt_shas = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    sidecar = {"generation": str(ROOT), "receipts_sha256": receipt_shas,
               "partition": str(REPO / "v2/partition/cells.parquet"),
               "cell_count": 40594, "working_K": 16, "within_vitl_valid_at_K16": 8,
               "persistent_lineages": len(lineages), "cell_coverage": float((persist >= 0).mean()),
               "mapped_partition_area_coverage": area_coverage,
               "national_extent_lv95": NATIONAL, "national_display_m": 400,
               "detail_extent_lv95": DETAIL, "detail_display_m": 25,
               "peer_agreement": "Best matching peer rung per ViT-L K16 region, uniform paint within each region; not local agreement",
               "standing": "review figures; no release map adoption"}
    (OUT / "vitl_native_regions_maps_2026-09-23.json").write_text(json.dumps(sidecar, indent=2) + "\n")


if __name__ == "__main__":
    main()
