#!/usr/bin/env python
"""
build_m1_blocks.py — prepare the two M1 (cross-capture-process replication) block datasets.

M1 (v2/GEOMETRY_TEST_PROGRAMME.md §2) is the strongest available falsifier of the continuum
finding: run the certified geometry chain (s04 kNN -> s07i H0 -> s09 EOM -> s07g / local
dimension) INDEPENDENTLY on photographer-framed imagery and on coverage-matched street-level
imagery, and compare the GEOMETRY — never the partitions. If the same geometry appears in
both capture processes, the continuum survives; if not, the finding is about driving.

This script only PREPARES the two block dataset dirs (the battery-certified synthetic-variant
injection format, same contract as graph_pipeline/v2_dedup/export_subsets.py). It runs NO
pipeline steps — the chain is launched separately.

Blocks (parent = graph_pipeline/outputs_v2_7b, 16,576,564 rows x 4096-D):
  BLOCK 1  m1_flickr_block  — all flickr+commons rows (photographer-chosen framing),
                              minus rows badged in qc/aim_outlier_flag.parquet.
  BLOCK 2  m1_street_block  — for each 2.5 km LV95 cell containing Block-1 frames, street-level
                              frames (every source EXCEPT flickr/commons) sampled from the SAME
                              cells, count-matched per cell where possible (seed 20260807),
                              badged rows excluded. Cells with no street coverage are recorded:
                              the mismatch fraction is itself a finding — Block-1 frames from
                              zero-coverage cells have no counterpart, and the matched-subset
                              fraction is reported prominently in m1_report.json.

Written artifacts (per block dir, under graph_pipeline/outputs_synthetic/):
  embeddings_normed.mmap        float16 [n, D], rows gathered chunk-wise from the parent mmap
  embeddings_normed_shape.json  {"shape": [n, D], "dtype": "float16", "complete": true}
  manifest.parquet              parent manifest rows for the block (full column set, streamed
                                by row-group — the 16.5M-row parent is never fully in RAM);
                                global_index REWRITTEN to arange(n) (the s02 positional
                                contract inside the dataset); parent row preserved as
                                `source_global_index`
  subset_global_index.npy       provenance: parent global_index per block row
  subset_meta.json              parent fingerprints + the injection env line
  m1_report.json                the SHARED M1 report (identical copy in both dirs): counts,
                                matched-subset fraction, per-cell stats

Launch the chain afterwards (per block), e.g.:
  export LANDSCAPE_VARIANT=synthetic SYNTH_OUT=outputs_synthetic/m1_flickr_block \
         SYNTH_DIM=4096 REDUCTION_TAG=native4096
  python s04_faiss_knn.py && python s07i_persistent_homology.py && ...

Constraints honored: OMP/BLAS threads capped at 4; peak RAM well under 10 GB (column-projected
selection read + chunked mmap gather + row-group-streamed manifest subset); no shell-outs.

CLI:
  python scripts/one_off/build_m1_blocks.py --selftest      # synthetic mini-manifest checks
  python scripts/one_off/build_m1_blocks.py --dry-run       # selection + report only, no writes
  python scripts/one_off/build_m1_blocks.py                 # the real build (~2.5 GB x 2)
"""

import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(4)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAPH_DIR = os.path.join(REPO, "graph_pipeline")
DEFAULT_PARENT = os.path.join(GRAPH_DIR, "outputs_v2_7b")
DEFAULT_OUT_ROOT = os.path.join(GRAPH_DIR, "outputs_synthetic")
MARKER_NAME = "V2_ALIGNMENT_ATTESTED.marker"
# canonical dirs a block dataset must never be written into (v1 registered + v2 live)
PROTECTED_DIRS = ("outputs", "outputs_vith16plus", "outputs_vjepa2",
                  "outputs_v2_7b", "outputs_v2_aim", "outputs_v2_vjepa2")

PHOTOGRAPHER_SOURCES = ("flickr", "commons")
DEFAULT_CELL_M = 2500.0
DEFAULT_SEED = 20260807
GATHER_CHUNK = 65_536          # rows per mmap gather chunk (65,536 x 4096 x 2B = 512 MB)
MANIFEST_BATCH = 262_144       # rows per manifest streaming batch
KEY_SHIFT = 1 << 20            # cell-key packing offset (robust to negative floors)


def _fail(msg):
    raise RuntimeError(f"[build_m1_blocks] {msg}")


def _log(msg):
    print(f"[build_m1_blocks] {msg}", flush=True)


def _stat_fp(path):
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def check_dataset_dir(dset):
    """Refuse to write inside any canonical outputs dir (isolation contract)."""
    rp = os.path.realpath(dset)
    for sub in PROTECTED_DIRS:
        p = os.path.realpath(os.path.join(GRAPH_DIR, sub))
        if rp == p or rp.startswith(p + os.sep):
            _fail(f"REFUSED dataset dir {dset!r}: inside the canonical dir {p!r} — "
                  f"block datasets must be ISOLATED (default root {DEFAULT_OUT_ROOT}).")
    return rp


def cell_keys(east, north, cell_m):
    """Pack 2-D LV95 cell coordinates into one int64 key (safe for negative floors)."""
    ce = np.floor(np.asarray(east, dtype=np.float64) / cell_m).astype(np.int64)
    cn = np.floor(np.asarray(north, dtype=np.float64) / cell_m).astype(np.int64)
    if (np.abs(ce) >= KEY_SHIFT).any() or (np.abs(cn) >= KEY_SHIFT).any():
        _fail("cell indices exceed the key-packing range — coordinates are not LV95-like")
    return (ce + KEY_SHIFT) * (1 << 24) + (cn + KEY_SHIFT), ce, cn


# ---------------------------------------------------------------------------
# Selection (pure numpy, deterministic; unit-tested by --selftest)
# ---------------------------------------------------------------------------
def select_blocks(source, east, north, badged, cell_m=DEFAULT_CELL_M, seed=DEFAULT_SEED):
    """Return (block1_idx, block2_idx, per_cell_records, summary) — all row indices sorted.

    source/east/north/badged: per-row arrays over the FULL parent manifest (positional).
    badged: bool mask of rows to exclude from BOTH blocks (QC badge — badge, never delete:
    exclusion here is a dataset-construction choice, recorded in the report).
    """
    N = len(source)
    source = np.asarray(source)
    badged = np.asarray(badged, dtype=bool)
    finite = np.isfinite(east) & np.isfinite(north)

    photo = np.isin(source, list(PHOTOGRAPHER_SOURCES))
    block1_mask = photo & ~badged & finite
    street_mask = ~photo & ~badged & finite
    block1_idx = np.flatnonzero(block1_mask).astype(np.int64)
    if len(block1_idx) == 0:
        _fail("no photographer (flickr/commons) rows found in the parent manifest")

    keys, _, _ = cell_keys(east, north, cell_m)

    # Block-1 cells + counts
    k1, c1 = np.unique(keys[block1_idx], return_counts=True)

    # Street pool restricted to Block-1 cells, grouped by cell
    street_idx = np.flatnonzero(street_mask).astype(np.int64)
    street_keys = keys[street_idx]
    in_cells = np.isin(street_keys, k1)
    pool_idx = street_idx[in_cells]
    pool_keys = street_keys[in_cells]
    order = np.argsort(pool_keys, kind="stable")   # stable ⇒ within-cell order = row order
    pool_idx = pool_idx[order]
    pool_keys = pool_keys[order]
    starts = np.searchsorted(pool_keys, k1, side="left")
    stops = np.searchsorted(pool_keys, k1, side="right")

    rng = np.random.default_rng(seed)
    picks = []
    per_cell = []
    n_zero_cells = 0
    n_short_cells = 0
    for j in range(len(k1)):                      # cells iterated in sorted-key order
        n1 = int(c1[j])
        cell_pool = pool_idx[starts[j]:stops[j]]
        n_pool = len(cell_pool)
        n_take = min(n1, n_pool)
        if n_take > 0:
            take = cell_pool if n_take == n_pool else rng.choice(
                cell_pool, size=n_take, replace=False)
            picks.append(np.sort(take))
        if n_pool == 0:
            n_zero_cells += 1
        elif n_pool < n1:
            n_short_cells += 1
        key = int(k1[j])
        per_cell.append({
            "cell_e": key // (1 << 24) - KEY_SHIFT,
            "cell_n": key % (1 << 24) - KEY_SHIFT,
            "n_block1": n1,
            "n_street_pool": n_pool,
            "n_street_sampled": n_take,
            "shortfall": n1 - n_take,
        })
    block2_idx = (np.sort(np.concatenate(picks)) if picks
                  else np.empty(0, dtype=np.int64))

    n1_total = len(block1_idx)
    n2_total = len(block2_idx)
    frames_zero = int(sum(r["n_block1"] for r in per_cell if r["n_street_pool"] == 0))
    summary = {
        "n_rows_parent": int(N),
        "n_badged_excluded_total": int(badged.sum()),
        "n_badged_excluded_photographer": int((photo & badged).sum()),
        "n_nonfinite_coord_excluded": int((~finite).sum()),
        "cell_size_m": float(cell_m),
        "seed": int(seed),
        "n_block1": int(n1_total),
        "n_block2": int(n2_total),
        # THE headline number: which fraction of the photographer block has a
        # coverage-matched street counterpart. Its complement is a finding, not a bug:
        # photographer frames from zero-street-coverage cells have no counterpart.
        "matched_subset_fraction": round(n2_total / n1_total, 6),
        "n_cells_block1": len(per_cell),
        "n_cells_zero_street_coverage": int(n_zero_cells),
        "n_cells_shortfall": int(n_short_cells),
        "n_cells_fully_matched": int(len(per_cell) - n_zero_cells - n_short_cells),
        "n_block1_frames_in_zero_coverage_cells": frames_zero,
        "block1_frames_in_covered_cells_fraction": round(1.0 - frames_zero / n1_total, 6),
        "total_shortfall_frames": int(n1_total - n2_total),
    }
    return block1_idx, block2_idx, per_cell, summary


# ---------------------------------------------------------------------------
# Export (dataset contract of v2_dedup/export_subsets.py, manifest streamed)
# ---------------------------------------------------------------------------
def gather_mmap(src_mmap_path, N, D, indices, out_path):
    """Chunked float16 row gather (peak RAM = one chunk, 512 MB)."""
    src = np.memmap(src_mmap_path, dtype=np.float16, mode="r", shape=(N, D))
    out = np.memmap(out_path, dtype=np.float16, mode="w+", shape=(len(indices), D))
    for i in range(0, len(indices), GATHER_CHUNK):
        out[i:i + GATHER_CHUNK] = src[indices[i:i + GATHER_CHUNK]]
    out.flush()
    del out, src


def stream_manifest_subset(man_path, indices, out_path):
    """Write the parent-manifest rows at `indices` (sorted) without loading the parent.

    Streams row batches; row order in the output = sorted parent order. global_index is
    rewritten to arange(n) (positional contract inside the dataset); the parent row index
    is appended as source_global_index.
    """
    pf = pq.ParquetFile(man_path)
    pieces = []
    row0 = 0
    lo = 0
    for batch in pf.iter_batches(batch_size=MANIFEST_BATCH):
        row1 = row0 + batch.num_rows
        hi = np.searchsorted(indices, row1, side="left")
        if hi > lo:
            local = (indices[lo:hi] - row0).astype(np.int64)
            pieces.append(batch.take(pa.array(local)))
            lo = hi
        row0 = row1
    if lo != len(indices):
        _fail(f"manifest stream consumed {lo}/{len(indices)} target rows — "
              f"indices out of range of the parent manifest ({row0:,} rows)")
    table = pa.Table.from_batches(pieces, schema=pf.schema_arrow)
    n = table.num_rows
    gi = table.schema.get_field_index("global_index")
    if gi < 0:
        _fail("parent manifest has no global_index column")
    table = table.set_column(gi, "global_index",
                             pa.array(np.arange(n, dtype=np.int64)))
    table = table.append_column("source_global_index",
                                pa.array(indices.astype(np.int64)))
    pq.write_table(table, out_path)
    return n


def export_block(parent_dir, name, indices, out_root, N, D, force=False, extra_meta=None):
    dset = os.path.join(out_root, name)
    check_dataset_dir(dset)
    if os.path.isdir(dset) and os.listdir(dset):
        if not force:
            _fail(f"dataset dir {dset} exists and is non-empty — the chain steps are "
                  f"checkpoint-driven, so stale kNN/label artifacts from a previous build "
                  f"would be silently resumed into. Pass --force to wipe and rebuild.")
        import shutil
        shutil.rmtree(dset)
        _log(f"--force: wiped {dset}")
    os.makedirs(dset, exist_ok=True)

    t0 = time.time()
    _log(f"[{name}] gathering {len(indices):,} x {D}-D float16 rows "
         f"(~{len(indices) * D * 2 / 2**30:.2f} GB) ...")
    gather_mmap(os.path.join(parent_dir, "embeddings_normed.mmap"), N, D, indices,
                os.path.join(dset, "embeddings_normed.mmap"))
    with open(os.path.join(dset, "embeddings_normed_shape.json"), "w") as f:
        json.dump({"shape": [int(len(indices)), int(D)], "dtype": "float16",
                   "complete": True}, f)

    _log(f"[{name}] streaming manifest subset ...")
    n_man = stream_manifest_subset(os.path.join(parent_dir, "manifest.parquet"),
                                   indices, os.path.join(dset, "manifest.parquet"))
    if n_man != len(indices):
        _fail(f"manifest subset rows ({n_man:,}) != index count ({len(indices):,})")
    np.save(os.path.join(dset, "subset_global_index.npy"), indices)

    rel = os.path.relpath(dset, GRAPH_DIR)
    env_line = (f"LANDSCAPE_VARIANT=synthetic SYNTH_OUT={rel} SYNTH_DIM={D} "
                f"REDUCTION_TAG=native{D}")
    meta = {
        "schema": "v2_subset_dataset/v1",
        "name": name,
        "variant": "7b_v2",
        "tag": f"native{D}",
        "n_rows": int(len(indices)),
        "dim": int(D),
        "parent_manifest": _stat_fp(os.path.join(parent_dir, "manifest.parquet")),
        "parent_mmap": _stat_fp(os.path.join(parent_dir, "embeddings_normed.mmap")),
        "injection_env": env_line,
        "note": ("M1 cross-capture-process replication block "
                 "(v2/GEOMETRY_TEST_PROGRAMME.md §2). Compare GEOMETRY between the paired "
                 "blocks — never partitions. Run the CERTIFIED s07g invocation only: "
                 "--gap-nulls 12 --gap-null manifold --gap-readout modes "
                 "--gap-ensemble-verdict."),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(dset, "subset_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    _log(f"[{name}] done ({time.time() - t0:.0f}s) → {dset}")
    return dset, env_line


# ---------------------------------------------------------------------------
# Real build
# ---------------------------------------------------------------------------
def build(parent_dir, badge_path, out_root, cell_m, seed, flickr_name, street_name,
          dry_run=False, force=False, skip_marker_check=False):
    t0 = time.time()
    marker = os.path.join(parent_dir, MARKER_NAME)
    if not os.path.exists(marker) and not skip_marker_check:
        _fail(f"{marker} missing — the parent manifest is not attested; pass "
              f"--skip-marker-check only for development.")

    man_path = os.path.join(parent_dir, "manifest.parquet")
    mmap_path = os.path.join(parent_dir, "embeddings_normed.mmap")
    shape_path = os.path.join(parent_dir, "embeddings_normed_shape.json")
    for p in (man_path, mmap_path, shape_path):
        if not os.path.exists(p):
            _fail(f"parent artifact missing: {p}")
    with open(shape_path) as f:
        smeta = json.load(f)
    N, D = (int(x) for x in smeta["shape"])
    if smeta.get("dtype", "float16") != "float16" or not smeta.get("complete", False):
        _fail(f"parent shape json not a complete float16 contract: {smeta}")
    exp_bytes = N * D * 2
    if os.path.getsize(mmap_path) != exp_bytes:
        _fail(f"parent mmap size {os.path.getsize(mmap_path):,} != N*D*2 ({exp_bytes:,})")

    _log(f"parent: {N:,} rows x {D}-D ({parent_dir})")
    _log("reading selection columns (column-projected — the full manifest is never in RAM) ...")
    sel = pq.read_table(man_path, columns=["global_index", "source", "lv95_easting",
                                           "lv95_northing", "is_zero_vector",
                                           "is_low_norm"])
    if sel.num_rows != N:
        _fail(f"parent manifest rows ({sel.num_rows:,}) != mmap N ({N:,}) — positional "
              f"contract broken; re-attest the parent first.")
    gidx = sel.column("global_index").to_numpy()
    if not np.array_equal(gidx, np.arange(N, dtype=gidx.dtype)):
        _fail("parent global_index != arange(N) — positional contract broken")
    source = sel.column("source").to_numpy(zero_copy_only=False)
    east = sel.column("lv95_easting").to_numpy()
    north = sel.column("lv95_northing").to_numpy()
    is_zero = sel.column("is_zero_vector").to_numpy(zero_copy_only=False).astype(bool)
    is_low = sel.column("is_low_norm").to_numpy(zero_copy_only=False).astype(bool)
    del sel, gidx

    badged = np.zeros(N, dtype=bool)
    badge_info = {"badge_file": None, "n_badge_rows": 0, "n_resolved": 0}
    if badge_path and badge_path.lower() != "none":
        bt = pq.read_table(badge_path, columns=["gid_7b"])
        gids = bt.column("gid_7b").to_numpy()
        ok = (gids >= 0) & (gids < N)
        if not ok.all():
            _fail(f"badge parquet has {int((~ok).sum())} gid_7b values outside [0,{N})")
        badged[gids] = True
        badge_info = {"badge_file": os.path.abspath(badge_path),
                      "n_badge_rows": int(len(gids)),
                      "n_resolved": int(badged.sum())}
        _log(f"badge: {badge_info['n_badge_rows']:,} rows → {badge_info['n_resolved']:,} "
             f"parent rows excluded")

    _log(f"selecting blocks (cell {cell_m:g} m, seed {seed}) ...")
    b1, b2, per_cell, summary = select_blocks(source, east, north, badged,
                                              cell_m=cell_m, seed=seed)

    def _src_counts(idx):
        u, c = np.unique(source[idx], return_counts=True)
        return {str(k): int(v) for k, v in
                sorted(zip(u, c), key=lambda kv: -kv[1])}

    report = {
        "schema": "m1_blocks_report/v1",
        "test": "M1 cross-capture-process replication (v2/GEOMETRY_TEST_PROGRAMME.md §2)",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "parent_dir": os.path.abspath(parent_dir),
        "blocks": {
            "block1_photographer": {
                "name": flickr_name,
                "definition": "all flickr+commons rows minus QC-badged rows",
                "n_rows": int(len(b1)),
                "source_counts": _src_counts(b1),
                "n_zero_vector": int(is_zero[b1].sum()),
                "n_low_norm": int(is_low[b1].sum()),
            },
            "block2_street": {
                "name": street_name,
                "definition": (f"street-level rows (all sources except "
                               f"{'/'.join(PHOTOGRAPHER_SOURCES)}) sampled from the same "
                               f"{cell_m:g} m LV95 cells, count-matched per cell where "
                               f"possible, seed {seed}, badged rows excluded"),
                "n_rows": int(len(b2)),
                "source_counts": _src_counts(b2),
                "n_zero_vector": int(is_zero[b2].sum()),
                "n_low_norm": int(is_low[b2].sum()),
            },
        },
        "matching": summary,
        "reading_note": (
            "matched_subset_fraction is the headline coverage number: the complement is the "
            "fraction of photographer frames with NO street counterpart at this cell size — "
            "a finding about where photographers go and vehicles do not, not a defect. "
            "Compare geometry between blocks on the matched construction as built; "
            "zero-vector/low-norm counts are informational (rows NOT filtered — only the QC "
            "badge is excluded, by construction)."),
        "badge": badge_info,
        "per_cell_stats": per_cell,
    }

    _log(f"BLOCK 1 (photographer): {len(b1):,} rows  {_src_counts(b1)}")
    _log(f"BLOCK 2 (street):       {len(b2):,} rows")
    _log(f"matched-subset fraction: {summary['matched_subset_fraction']:.4f}  "
         f"({summary['n_cells_zero_street_coverage']:,}/{summary['n_cells_block1']:,} "
         f"cells zero-coverage, holding "
         f"{summary['n_block1_frames_in_zero_coverage_cells']:,} Block-1 frames)")

    if dry_run:
        print(json.dumps({k: v for k, v in report.items() if k != "per_cell_stats"},
                         indent=2))
        _log(f"--dry-run: no files written ({time.time() - t0:.0f}s)")
        return report

    pair_meta_1 = {"m1_role": "block1_photographer", "m1_paired_block": street_name}
    pair_meta_2 = {"m1_role": "block2_street", "m1_paired_block": flickr_name,
                   "m1_cell_m": float(cell_m), "m1_seed": int(seed)}
    dset1, env1 = export_block(parent_dir, flickr_name, b1, out_root, N, D,
                               force=force, extra_meta=pair_meta_1)
    dset2, env2 = export_block(parent_dir, street_name, b2, out_root, N, D,
                               force=force, extra_meta=pair_meta_2)
    for d in (dset1, dset2):
        with open(os.path.join(d, "m1_report.json"), "w") as f:
            json.dump(report, f, indent=2)

    _log(f"ALL DONE ({time.time() - t0:.0f}s). Launch the chain per block under:")
    _log(f"  export {env1}")
    _log(f"  export {env2}")
    return report


# ---------------------------------------------------------------------------
# Selftest — synthetic mini-manifest
# ---------------------------------------------------------------------------
def _selftest():
    import tempfile
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory(prefix="build_m1_selftest_") as root:
        parent = os.path.join(root, "outputs_v2_fake")
        os.makedirs(parent)
        D = 16
        CELL = DEFAULT_CELL_M

        # Cell layout (LV95-ish coords; cell size 2500 m):
        #   cell A: 10 flickr (2 badged) + 30 google (3 badged)  -> full match (8 of 27)
        #   cell B: 20 commons + 5 apple                          -> shortfall 15
        #   cell C: 30 flickr + 0 street                          -> zero coverage
        #   cell Dx: 0 photographer + 40 mapillary_expansion      -> never sampled
        def cell_origin(i, j):
            return 2_500_000.0 + i * CELL, 1_100_000.0 + j * CELL

        rows = []       # (source, east, north)
        def add(source, n, ci, cj):
            e0, n0 = cell_origin(ci, cj)
            for _ in range(n):
                rows.append((source, e0 + rng.uniform(1, CELL - 1),
                             n0 + rng.uniform(1, CELL - 1)))
        add("flickr", 10, 0, 0); add("google", 30, 0, 0)           # A
        add("commons", 20, 1, 0); add("apple", 5, 1, 0)            # B
        add("flickr", 30, 2, 0)                                    # C
        add("mapillary_expansion", 40, 3, 0)                       # Dx
        rng.shuffle(rows)
        N = len(rows)
        source = np.array([r[0] for r in rows])
        east = np.array([r[1] for r in rows])
        north = np.array([r[2] for r in rows])

        # badge: 2 flickr rows in cell A, 3 google rows in cell A
        keysA = cell_keys(east, north, CELL)[0]
        kA = cell_keys([cell_origin(0, 0)[0] + 10], [cell_origin(0, 0)[1] + 10], CELL)[0][0]
        fl_A = np.flatnonzero((source == "flickr") & (keysA == kA))
        go_A = np.flatnonzero((source == "google") & (keysA == kA))
        badge_gids = np.concatenate([fl_A[:2], go_A[:3]]).astype(np.int64)
        badged = np.zeros(N, dtype=bool)
        badged[badge_gids] = True

        # --- selection unit checks (pure) --------------------------------------
        b1, b2, per_cell, summary = select_blocks(source, east, north, badged,
                                                  cell_m=CELL, seed=DEFAULT_SEED)
        exp_b1 = np.flatnonzero(np.isin(source, ["flickr", "commons"]) & ~badged)
        assert np.array_equal(b1, exp_b1), "block1 != flickr+commons minus badged"
        assert len(b1) == 10 - 2 + 20 + 30 == 58
        # block2: cell A -> min(8, 27) = 8; cell B -> min(20, 5) = 5; cell C -> 0
        assert len(b2) == 13, f"block2 n={len(b2)} != 13"
        assert not np.isin(source[b2], ["flickr", "commons"]).any()
        assert not badged[b2].any(), "badged rows leaked into block2"
        keys_all = cell_keys(east, north, CELL)[0]
        assert set(keys_all[b2]).issubset(set(keys_all[b1])), "block2 outside block1 cells"
        by_cell = {(r["cell_e"], r["cell_n"]): r for r in per_cell}
        assert len(per_cell) == 3
        A = by_cell[(1000, 440)]; B = by_cell[(1001, 440)]; C = by_cell[(1002, 440)]
        assert (A["n_block1"], A["n_street_pool"], A["n_street_sampled"]) == (8, 27, 8)
        assert (B["n_block1"], B["n_street_pool"], B["n_street_sampled"],
                B["shortfall"]) == (20, 5, 5, 15)
        assert (C["n_block1"], C["n_street_pool"], C["n_street_sampled"]) == (30, 0, 0)
        assert summary["n_cells_zero_street_coverage"] == 1
        assert summary["n_cells_shortfall"] == 1
        assert summary["n_block1_frames_in_zero_coverage_cells"] == 30
        assert summary["matched_subset_fraction"] == round(13 / 58, 6)
        # determinism
        b1r, b2r, _, _ = select_blocks(source, east, north, badged,
                                       cell_m=CELL, seed=DEFAULT_SEED)
        assert np.array_equal(b1, b1r) and np.array_equal(b2, b2r), "seeded rerun differs"
        b2s = select_blocks(source, east, north, badged, cell_m=CELL, seed=1)[1]
        assert len(b2s) == len(b2), "different seed changed matched COUNT (must not)"
        print("[selftest] selection contract PASS")

        # --- end-to-end build on the mini parent -------------------------------
        X = rng.standard_normal((N, D)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        mm = np.memmap(os.path.join(parent, "embeddings_normed.mmap"),
                       dtype=np.float16, mode="w+", shape=(N, D))
        mm[:] = X.astype(np.float16); mm.flush(); del mm
        with open(os.path.join(parent, "embeddings_normed_shape.json"), "w") as f:
            json.dump({"shape": [N, D], "dtype": "float16", "complete": True}, f)
        import pandas as pd
        pd.DataFrame({
            "image_id": [f"shard_{i:06d}" for i in range(N)],
            "global_index": np.arange(N, dtype=np.int64),
            "image_uid": [f"uid{i:04d}" for i in range(N)],
            "source": source,
            "lv95_easting": east,
            "lv95_northing": north,
            "is_zero_vector": np.zeros(N, dtype=bool),
            "is_low_norm": np.zeros(N, dtype=bool),
        }).to_parquet(os.path.join(parent, "manifest.parquet"), index=False,
                      row_group_size=37)          # force multi-row-group streaming
        pd.DataFrame({"gid_7b": badge_gids}).to_parquet(
            os.path.join(parent, "qc_badge.parquet"), index=False)
        with open(os.path.join(parent, MARKER_NAME), "w") as f:
            json.dump({"schema": "v2_alignment_attestation/v1"}, f)

        out_root = os.path.join(root, "outputs_synthetic")
        report = build(parent, os.path.join(parent, "qc_badge.parquet"), out_root,
                       CELL, DEFAULT_SEED, "m1_flickr_block", "m1_street_block")
        assert report["blocks"]["block1_photographer"]["n_rows"] == 58
        assert report["blocks"]["block2_street"]["n_rows"] == 13
        assert report["badge"]["n_resolved"] == 5

        parent_mm = np.memmap(os.path.join(parent, "embeddings_normed.mmap"),
                              dtype=np.float16, mode="r", shape=(N, D))
        for name, idx in (("m1_flickr_block", b1), ("m1_street_block", b2)):
            d = os.path.join(out_root, name)
            shape = json.load(open(os.path.join(d, "embeddings_normed_shape.json")))
            assert shape == {"shape": [len(idx), D], "dtype": "float16",
                             "complete": True}
            sub = np.memmap(os.path.join(d, "embeddings_normed.mmap"),
                            dtype=np.float16, mode="r", shape=(len(idx), D))
            assert np.array_equal(np.asarray(sub), np.asarray(parent_mm[idx])), \
                f"{name}: gathered embedding bytes differ from parent rows"
            sman = pd.read_parquet(os.path.join(d, "manifest.parquet"))
            assert (sman["global_index"].to_numpy() == np.arange(len(idx))).all()
            assert (sman["source_global_index"].to_numpy() == idx).all()
            assert (sman["image_uid"].to_numpy()
                    == np.array([f"uid{i:04d}" for i in idx])).all()
            assert np.array_equal(
                np.load(os.path.join(d, "subset_global_index.npy")), idx)
            rep = json.load(open(os.path.join(d, "m1_report.json")))
            assert rep["matching"]["matched_subset_fraction"] == round(13 / 58, 6)
            meta = json.load(open(os.path.join(d, "subset_meta.json")))
            assert f"SYNTH_DIM={D}" in meta["injection_env"]
            assert meta["m1_paired_block"] in ("m1_flickr_block", "m1_street_block")
        print("[selftest] end-to-end export contract PASS")

        # --- negatives ---------------------------------------------------------
        def expect_fail(desc, fn):
            try:
                fn()
            except RuntimeError as e:
                print(f"[selftest] negative '{desc}' correctly raised: "
                      f"{str(e).splitlines()[0][:90]}")
                return
            raise AssertionError(f"negative '{desc}' did NOT raise")

        expect_fail("existing non-empty dataset dir", lambda: build(
            parent, os.path.join(parent, "qc_badge.parquet"), out_root,
            CELL, DEFAULT_SEED, "m1_flickr_block", "m1_street_block"))
        build(parent, os.path.join(parent, "qc_badge.parquet"), out_root,
              CELL, DEFAULT_SEED, "m1_flickr_block", "m1_street_block",
              force=True)                          # --force works
        expect_fail("dataset inside a canonical dir", lambda: export_block(
            parent, "nope", b1, os.path.join(GRAPH_DIR, "outputs"), N, D))
        os.remove(os.path.join(parent, MARKER_NAME))
        expect_fail("missing attestation marker", lambda: build(
            parent, None, out_root, CELL, DEFAULT_SEED, "x1", "x2"))
        build(parent, None, out_root, CELL, DEFAULT_SEED, "x1", "x2",
              skip_marker_check=True, dry_run=True)   # escape hatch + dry-run work

        print("[selftest] ALL PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="prepare the two M1 cross-capture-process block datasets "
                    "(photographer vs coverage-matched street) for the certified "
                    "geometry chain — build only, runs NO pipeline steps")
    ap.add_argument("--parent-dir", default=DEFAULT_PARENT,
                    help=f"parent v2 outputs dir (default {DEFAULT_PARENT})")
    ap.add_argument("--badge", default=None,
                    help="QC badge parquet with gid_7b (default "
                         "<parent>/qc/aim_outlier_flag.parquet; 'none' to skip)")
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT,
                    help=f"isolated dataset root (default {DEFAULT_OUT_ROOT})")
    ap.add_argument("--cell-m", type=float, default=DEFAULT_CELL_M,
                    help=f"LV95 matching cell size in metres (default {DEFAULT_CELL_M:g})")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help=f"sampling seed (default {DEFAULT_SEED})")
    ap.add_argument("--flickr-name", default="m1_flickr_block")
    ap.add_argument("--street-name", default="m1_street_block")
    ap.add_argument("--dry-run", action="store_true",
                    help="selection + report to stdout only; write nothing")
    ap.add_argument("--force", action="store_true",
                    help="wipe + rebuild existing block dirs")
    ap.add_argument("--skip-marker-check", action="store_true",
                    help="proceed without V2_ALIGNMENT_ATTESTED.marker (development only)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    badge = args.badge or os.path.join(args.parent_dir, "qc", "aim_outlier_flag.parquet")
    build(args.parent_dir, badge, args.out_root, args.cell_m, args.seed,
          args.flickr_name, args.street_name, dry_run=args.dry_run,
          force=args.force, skip_marker_check=args.skip_marker_check)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
