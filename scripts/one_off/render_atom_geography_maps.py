#!/usr/bin/env python3
"""Eight fixed atom maps from completed, capture-balanced seasonal fields.

This is a descriptive renderer, not a fitting, significance or semantic-label
instrument. It renders observed common support only, never imputes missing cells,
and uses the same unclipped linear activation scale across seasons for each atom.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/geographic_replication"
OUT = ROOT / "maps"
SPEC = REPO / "v2/atom_geographic_replication_prereg.md"
ATOMS = (1314, 2615, 2985, 3077, 2148, 3496, 13760, 31096)
SEASONS = ("DJF", "MAM", "JJA", "SON")
TITLES = {"DJF": "December–February", "MAM": "March–May",
          "JJA": "June–August", "SON": "September–November"}
POLICY = {
    "atoms": list(ATOMS),
    "dictionary": "Converged ViT-L region atoms, 32,768 entries; identities inherited from the pinned pooled-response and field receipts",
    "scope": "Native Mapillary; valid decoded regional responses; known actual acquisitions and creators",
    "support": "Cells with an observed field in both globally creator-disjoint halves within that season; no additional creator threshold",
    "value": "(field_A + field_B) / 2; the fields average images within acquisition×cell, then acquisitions equally within creator half",
    "scale": "Per atom: one linear scale from zero to the maximum of ALL plotted values across ALL four seasons; no percentile clipping or hidden rescaling",
    "zero": "Exact observed zeros are retained and drawn gray, outside the positive-value color map",
    "missing": "Unshared or missing seasonal cells are unsupported and not drawn; they are never set to zero",
    "geometry": "Adaptive cell centers in EPSG:2056; points are observations, not filled-area coverage",
    "interpretation": "Descriptive atom geography only; no landscape labels, probabilities, thresholds or exclusions",
}


def identity(path: Path) -> dict:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_receipt(path: Path) -> dict:
    receipt = json.loads(path.read_text())
    for old in receipt["outputs"]:
        now = identity(Path(old["path"]))
        assert now["bytes"] == old["bytes"] and now["sha256"] == old["sha256"], f"Input drift: {old['path']}"
    return receipt


def common_values(groups: pd.DataFrame, fields, cells: pd.DataFrame,
                  season_index: int, atoms=ATOMS) -> dict:
    """Exact identity join, with absence distinct from an observed all-zero row."""
    assert fields.ndim == 2 and fields.shape[0] == len(groups)
    assert groups.field_group.is_unique and groups.field_group.is_monotonic_increasing
    assert np.array_equal(cells.cell_index, np.arange(len(cells)))
    assert cells.cell_id.is_unique and (groups.season == season_index).all()
    assert groups.half.isin([0, 1]).all() and (groups.n_sequences > 0).all()
    assert (groups.n_creators > 0).all()
    ci = groups.cell_index.to_numpy(np.int64)
    assert np.all((ci >= 0) & (ci < len(cells)))
    assert np.array_equal(cells.cell_id.to_numpy(np.int64)[ci], groups.cell_id.to_numpy(np.int64))
    expected_ids = (season_index * 2 + groups.half.to_numpy(np.int64)) * len(cells) + ci
    assert np.array_equal(expected_ids, groups.field_group.to_numpy(np.int64))
    row = np.arange(len(groups), dtype=np.int64)
    a = groups.half.to_numpy() == 0
    b = ~a
    common, ia, ib = np.intersect1d(ci[a], ci[b], assume_unique=True, return_indices=True)
    ra, rb = row[a][ia], row[b][ib]
    atoms = np.asarray(atoms, dtype=np.int64)
    assert np.all((atoms >= 0) & (atoms < fields.shape[1]))
    av = np.asarray(fields[np.ix_(ra, atoms)], dtype=np.float64)
    bv = np.asarray(fields[np.ix_(rb, atoms)], dtype=np.float64)
    assert np.isfinite(av).all() and np.isfinite(bv).all() and np.all(av >= 0) and np.all(bv >= 0)
    xy = cells.iloc[common][["cx", "cy"]].to_numpy(np.float64)
    assert np.isfinite(xy).all()
    return {"cell_index": common, "cell_id": cells.cell_id.to_numpy(np.int64)[common],
            "xy": xy, "values": (av + bv) / 2,
            "half_A_observed_cells": int(a.sum()), "half_B_observed_cells": int(b.sum())}


def self_test() -> dict:
    cells = pd.DataFrame({"cell_index": [0, 1, 2], "cell_id": [2**60+1, 2**60+2, 2**60+3],
                          "cx": [2600000., 2600100., 2600200.], "cy": [1200000.] * 3})
    groups = pd.DataFrame({"field_group": [0, 1, 3, 5], "season": [0]*4,
                           "half": [0, 0, 1, 1], "cell_index": [0, 1, 0, 2],
                           "cell_id": [2**60+1, 2**60+2, 2**60+1, 2**60+3],
                           "n_sequences": [1]*4, "n_creators": [1]*4})
    values = np.array([[0., 2.], [99., 99.], [0., 6.], [88., 88.]])
    result = common_values(groups, values, cells, 0, atoms=[0, 1])
    assert result["cell_index"].tolist() == [0]
    assert np.array_equal(result["values"], [[0., 4.]])
    corrupted = groups.copy(); corrupted.loc[0, "cell_id"] += 1
    rejected = False
    try:
        common_values(corrupted, values, cells, 0, atoms=[0, 1])
    except AssertionError:
        rejected = True
    assert rejected
    return {"status": "PASS", "checks": 3,
            "tests": ["only shared observed cells", "equal-half mean and exact zero preserved",
                      "exact int64 cell identity mismatch refused"]}


def render() -> None:
    # Refuse a partial four-season atlas before reading outcome arrays.
    required = [ROOT / "metadata/complete.json"] + [ROOT / "fields" / f"{s}.complete.json" for s in SEASONS]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise RuntimeError("All four completed seasonal receipts are required: " + ", ".join(missing))
    OUT.mkdir(exist_ok=True)
    inputs = [identity(p) for p in required] + [identity(SPEC), identity(Path(__file__))]
    versions = {"matplotlib": matplotlib.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    key = hashlib.sha256(json.dumps([inputs, POLICY, versions], sort_keys=True).encode()).hexdigest()
    done = OUT / "complete.json"
    if done.exists():
        existing = verify_receipt(done)
        assert existing["key"] == key, "Renderer/input generation drift: use a new output generation"
        print(json.dumps({"complete": True, "resumed": True, "index": str(OUT / "index.html")}))
        return
    metadata_receipt = ROOT / "metadata/complete.json"
    verify_receipt(metadata_receipt)
    metadata_id, registration = identity(metadata_receipt), identity(SPEC)
    cells = pd.read_parquet(ROOT / "metadata/cells.parquet").sort_values("cell_index").reset_index(drop=True)
    observations = {}
    for si, season in enumerate(SEASONS):
        path = ROOT / "fields" / f"{season}.complete.json"
        record = verify_receipt(path)
        assert record["metadata_receipt"] == metadata_id and record["registration"] == registration
        groups = pd.read_parquet(ROOT / "fields" / f"{season}.groups.parquet")
        fields = np.load(ROOT / "fields" / f"{season}.npy", mmap_mode="r")
        observations[season] = common_values(groups, fields, cells, si)
        del fields
    all_xy = np.concatenate([o["xy"] for o in observations.values() if len(o["xy"])])
    assert len(all_xy), "No common support in any season"
    xmin, ymin = all_xy.min(axis=0); xmax, ymax = all_xy.max(axis=0)
    pad_x, pad_y = max((xmax-xmin)*.035, 1000), max((ymax-ymin)*.04, 1000)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 9, "figure.dpi": 150, "savefig.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False})
    products, records = [], []
    for j, atom in enumerate(ATOMS):
        maximum = max(float(o["values"][:, j].max()) if len(o["values"]) else 0. for o in observations.values())
        norm = Normalize(vmin=0, vmax=maximum) if maximum > 0 else None
        fig, axes = plt.subplots(2, 2, figsize=(12, 9.4), sharex=True, sharey=True)
        fig.subplots_adjust(left=.085, right=.86, top=.87, bottom=.19, hspace=.27, wspace=.17)
        fig.suptitle(f"ViT-L region atom {atom} · seasonal geography", x=.085, y=.97, ha="left", fontsize=17, fontweight="bold")
        fig.text(.085, .932, "Native Mapillary · common cells in two creator-disjoint halves · EPSG:2056", fontsize=10)
        counts = {}
        for ax, season in zip(axes.ravel(), SEASONS):
            o = observations[season]; xy = o["xy"]; values = o["values"][:, j]
            zero = values == 0; positive = ~zero
            counts[season] = {"common_cells": len(values), "observed_zero_cells": int(zero.sum()),
                              "positive_cells": int(positive.sum()),
                              "maximum": float(values.max()) if len(values) else None,
                              "half_A_observed_cells": o["half_A_observed_cells"],
                              "half_B_observed_cells": o["half_B_observed_cells"]}
            ax.scatter(xy[zero, 0], xy[zero, 1], s=3, c="#a0a0a0", edgecolors="none", rasterized=True)
            if positive.any():
                ax.scatter(xy[positive, 0], xy[positive, 1], s=3, c=values[positive], cmap="viridis",
                           norm=norm, edgecolors="none", rasterized=True)
            if not len(values):
                ax.text(.5, .5, "No shared seasonal support", transform=ax.transAxes, ha="center")
            ax.set_title(f"{TITLES[season]}\n{len(values):,} common cells · {int(zero.sum()):,} observed zeros", loc="left")
            ax.set_xlim(xmin-pad_x, xmax+pad_x); ax.set_ylim(ymin-pad_y, ymax+pad_y); ax.set_aspect("equal")
            ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x/1000:,.0f}"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x/1000:,.0f}"))
            ax.tick_params(labelsize=8); ax.grid(color="#e5e5e5", linewidth=.4)
        for ax in axes[1]: ax.set_xlabel("Easting (km; Swiss LV95)")
        for ax in axes[:, 0]: ax.set_ylabel("Northing (km; Swiss LV95)")
        if maximum > 0:
            color_ax = fig.add_axes([.9, .28, .018, .48])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=color_ax)
            cb.set_label("Mean regional activation", labelpad=9)
            cb.ax.tick_params(labelsize=8)
            cb.formatter.set_powerlimits((-3, 3)); cb.update_ticks()
        else:
            fig.text(.9, .5, "All observed\nvalues are zero", fontsize=9, ha="center")
        fig.legend([Line2D([0], [0], marker="o", color="none", markerfacecolor="#a0a0a0", markeredgecolor="none", markersize=5)],
                   ["Observed zero activation"], loc="lower left", bbox_to_anchor=(.08, .113), frameon=False, fontsize=9)
        fig.text(.085, .092,
                 "Images are averaged within acquisition × cell, then acquisitions equally within each half.\n"
                 "Displayed value is the mean of halves A and B. The linear scale is identical across seasons; no values are clipped.\n"
                 "Blank locations lack shared seasonal support. Points represent cell centers, not area coverage or landscape labels.",
                 fontsize=9, va="top", linespacing=1.5)
        target = OUT / f"atom-{atom}.png"
        temporary = OUT / f"atom-{atom}.tmp.png"
        fig.savefig(temporary, metadata={"Software": "Swiss Landscape Signatures deterministic geography renderer"})
        plt.close(fig); temporary.replace(target)
        products.append(identity(target))
        records.append({"atom": atom, "minimum_scale": 0., "maximum_scale": maximum,
                        "season_counts": counts, "image": target.name})
    description = OUT / "summary.json"
    atomic_json(description, {"key": key, "policy": POLICY, "versions": versions,
                              "validation": self_test(), "atoms": records})
    products.append(identity(description))
    cards = "\n".join(f'<article><h2>Atom {r["atom"]}</h2><a href="{r["image"]}"><img src="{r["image"]}" alt="Four seasonal geographic response panels for atom {r["atom"]}"></a></article>' for r in records)
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Seasonal atom geography</title><style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#222;background:#fff}}h1{{line-height:1.2}}article{{margin:38px 0 54px}}img{{display:block;width:100%;height:auto}}.scope{{padding:16px;background:#f1f3f4}}a{{color:#185580}}</style>
<h1>Seasonal geography of eight ViT-L region atoms</h1><p class="scope">Native Mapillary observations, with acquisitions balanced within adaptive cells and creator halves. Each panel shows only cells observed in both halves in that season. Gray means an observed zero; blank locations are unsupported. Geographic structure does not establish landscape meaning.</p>
<p>Each atom has one linear color scale across all four seasons, from zero to its largest displayed value, without clipping. Values are the mean of the two half-fields. These maps do not require the seasons to look alike. Coordinates use Swiss LV95 / EPSG:2056.</p>
<p><a href="summary.json">Exact scale policy and support counts</a> · <a href="complete.json">Input and output receipt</a></p>{cards}</html>'''
    page_path = OUT / "index.html"; temporary = OUT / "index.tmp.html"
    temporary.write_text(page); temporary.replace(page_path); products.append(identity(page_path))
    # Ensure inputs did not change while maps were rendered.
    assert inputs == [identity(p) for p in required] + [identity(SPEC), identity(Path(__file__))]
    atomic_json(done, {"key": key, "inputs": inputs, "outputs": products,
                       "versions": versions, "policy": POLICY, "complete": True})
    print(json.dumps({"complete": True, "atoms": list(ATOMS), "index": str(page_path)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["self-test", "render"])
    args = parser.parse_args()
    if args.stage == "self-test":
        print(json.dumps(self_test()))
    else:
        render()
