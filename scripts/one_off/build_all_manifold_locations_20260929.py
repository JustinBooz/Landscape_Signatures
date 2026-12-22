"""Pack every eligible photograph location for the 2D/3D display.

Identical 0.1-m display coordinates in the same measured cell share a dot.
Every input image contributes to its dot's multiplicity. No cell cap or
spatially selected subset is used; this is display data, not a geometry fit.
"""

import json
import math
import struct
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925"
OUT = BASE / "campaign_findings_20260927/manifold"
GEO = ROOT / "graph_pipeline/outputs_v2_vitl_exterior_v1_geometry"
E0, N0, SCALE = 2450000, 1000000, 10
SHARD_ROWS = 2_400_000


def main() -> None:
    ids = np.load(BASE / "direction_atlas_r1024/cell_means.npz")["cell_id"]
    original = np.load(GEO / "original_row.npy", mmap_mode="r")
    frame_cell = np.load(ROOT / "v2/partition/frame_cell.npy", mmap_mode="r")
    table = pq.read_table(GEO / "manifest.parquet", columns=["lv95_easting", "lv95_northing"])
    east = table["lv95_easting"].to_numpy(zero_copy_only=False)
    north = table["lv95_northing"].to_numpy(zero_copy_only=False)
    assert len(east) == len(north) == len(original) == 15_902_406
    cid = np.asarray(frame_cell[original])
    profile = np.searchsorted(ids, cid)
    assert np.all(profile < len(ids)) and np.array_equal(ids[profile], cid)
    e = np.rint((east - E0) * SCALE).astype(np.int64)
    n = np.rint((north - N0) * SCALE).astype(np.int64)
    assert np.isfinite(east).all() and np.isfinite(north).all()
    assert e.min() >= 0 and n.min() >= 0 and e.max() < 2**22 and n.max() < 2**22
    assert profile.max() < 2**16
    packed = (profile.astype(np.uint64) << np.uint64(44)) | (n.astype(np.uint64) << np.uint64(22)) | e.astype(np.uint64)
    unique, counts = np.unique(packed, return_counts=True)
    assert counts.sum() == len(east)
    assert counts.max() < 2**16
    assert np.all((unique >> np.uint64(44)) < len(ids))
    n_shards = math.ceil(len(unique) / SHARD_ROWS)
    files = []
    OUT.mkdir(parents=True, exist_ok=True)
    for s in range(n_shards):
        block = unique[s * SHARD_ROWS : (s + 1) * SHARD_ROWS]
        block_counts = counts[s * SHARD_ROWS : (s + 1) * SHARD_ROWS]
        path = OUT / f"viewpoints_all_{s:02d}.bin"
        with path.open("wb") as f:
            f.write(struct.pack("<4sIII", b"VP3A", len(block), s, n_shards))
            f.write(block.astype("<u8", copy=False).tobytes())
            f.write(block_counts.astype("<u2", copy=False).tobytes())
        assert path.stat().st_size < 25 * 1024 * 1024
        files.append(path.name)
    receipt = {
        "complete": True,
        "input_images": int(len(east)),
        "distinct_display_locations": int(len(unique)),
        "coordinate_precision_m": 0.1,
        "images_collapsed_to_shared_location": int(len(east) - len(unique)),
        "cell_cap": None,
        "shards": files,
        "byte_format": "VP3A header (16 bytes), then little-endian uint64 sorted by profile and same-length uint16 multiplicities. Packed bits 0–21: 0.1-m easting offset from 2450000; bits 22–43: northing offset from 1000000; bits 44–59: measured place-cell index.",
        "display_rule": "All eligible image locations contribute; only coordinates indistinguishable at 0.1 m in one measured cell share a dot. Screen-pixel overlap is inevitable at small map scales and is aggregated, not sampled.",
    }
    (OUT / "viewpoints_all.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__": main()
