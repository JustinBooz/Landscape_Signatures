#!/usr/bin/env python3
"""Sample real eligible photograph positions for denser manifold rendering.

These points inherit their measured adaptive-cell profile; they are display
locations, never additional independent profiles or observations in the fit.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925"
OUT = BASE / "campaign_findings_20260927/manifold"
ATLAS = BASE / "direction_atlas_r1024/cell_means.npz"
GEO = ROOT / "graph_pipeline/outputs_v2_vitl_exterior_v1_geometry"
PART = ROOT / "v2/partition"
CAP_PER_CELL = 16  # Browser display budget, not a scientific boundary.
BIN_M = 16  # Deduplicate repeated photo coordinates for display only.


def part1by1(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64) & 0xffff
    v = (v | (v << 8)) & 0x00ff00ff
    v = (v | (v << 4)) & 0x0f0f0f0f
    v = (v | (v << 2)) & 0x33333333
    return (v | (v << 1)) & 0x55555555


def main() -> None:
    ids = np.load(ATLAS)["cell_id"]
    assert np.all(ids[1:] > ids[:-1])
    original = np.load(GEO / "original_row.npy", mmap_mode="r")
    frame_cell = np.load(PART / "frame_cell.npy", mmap_mode="r")
    table = pq.read_table(GEO / "manifest.parquet", columns=["lv95_easting", "lv95_northing"])
    east = table["lv95_easting"].to_numpy().astype(np.float32)
    north = table["lv95_northing"].to_numpy().astype(np.float32)
    assert len(original) == len(east)
    cid = np.asarray(frame_cell[original])
    profile = np.searchsorted(ids, cid).astype(np.uint32)
    eligible = (profile < len(ids)) & np.isfinite(east) & np.isfinite(north)
    eligible &= ids[np.minimum(profile, len(ids) - 1)] == cid
    idx = np.flatnonzero(eligible)
    # A Morton ordering spreads displayed locations across each cell's real
    # photographed footprint. One coordinate per 16 m tile suppresses stacks
    # of repeated viewpoints; no displayed position is synthesized.
    xx = np.floor((east[idx] - 2480000) / BIN_M).astype(np.uint64)
    yy = np.floor((north[idx] - 1070000) / BIN_M).astype(np.uint64)
    code = part1by1(xx) | (part1by1(yy) << 1)
    key = (profile[idx].astype(np.uint64) << 32) | code
    _, first = np.unique(key, return_index=True)
    unique_key = key[first]
    unique_idx = idx[first]
    offsets = np.searchsorted(unique_key >> 32, np.arange(len(ids) + 1), side="left")
    picks = []
    for c in range(len(ids)):
        lo, hi = int(offsets[c]), int(offsets[c + 1])
        if hi > lo:
            picks.extend(unique_idx[lo + np.linspace(0, hi - lo - 1, min(CAP_PER_CELL, hi - lo)).astype(int)])
    pick = np.asarray(picks, dtype=np.int64)
    assert len(pick) > len(ids) and np.all(np.isfinite(east[pick]))
    assert np.all(profile[pick][1:] >= profile[pick][:-1])
    path = OUT / "viewpoints.bin"
    with path.open("wb") as f:
        f.write(b"VP2B")
        f.write(struct.pack("<II", len(pick), CAP_PER_CELL))
        f.write(east[pick].astype("<f4").tobytes())
        f.write(north[pick].astype("<f4").tobytes())
        f.write(profile[pick].astype("<u4").tobytes())
    assert path.stat().st_size < 25 * 1024 * 1024
    receipt = {
        "complete": True,
        "source": str((GEO / "manifest.parquet").relative_to(ROOT)),
        "cell_assignment": str((PART / "frame_cell.npy").relative_to(ROOT)),
        "eligibility": "Rows in the compact exterior corpus whose assigned cell has a published measured place profile",
        "role": "Actual photographed positions for display; colours and heights inherit the measured cell profile. No extra profile observations are inferred.",
        "eligible_image_rows": int(len(idx)),
        "display_positions": int(len(pick)),
        "cells_with_positions": int(np.count_nonzero(np.diff(offsets))),
        "max_positions_per_cell": CAP_PER_CELL,
        "coordinate_deduplication_metres": BIN_M,
        "file": path.name,
    }
    (OUT / "viewpoints.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
