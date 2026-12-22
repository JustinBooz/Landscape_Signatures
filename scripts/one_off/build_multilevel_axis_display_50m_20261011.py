#!/usr/bin/env python3
"""Bounded CPU preparation of actual occupied-50 m axis display means.

This is display aggregation of existing equal-recorded-capture scores, not new
inference, a fit, interpolation, a smoothed field, or geographic regionalization.
All raw axes and frozen signs survive. No web payload or publication is produced.

Default invocation prepares the input identity plan and shared geometry (binding
predicted mode reads every released prediction for SHA256). Heavy --run execution
must enter through scripts/one_off/_gated_run.sh with a 32 GiB allocation. One
float64 accumulator lives in RAM; bounded CSR blocks reduce each source shard.
Every 64 completed shards a full, immutable snapshot is committed by rename and
an atomic CURRENT.json pointer. Resume loads a fresh RAM copy, never an in-place
mutable checkpoint. An interrupted uncommitted batch is simply replayed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid
import zipfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
MANIFEST = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/places/places.json")
MEAN_CACHE = Path("/media/jubooz/DISK_4/human_study_options_20261009/model_cache")
STYLE = Path("/media/jubooz/DISK_4/multilevel_maps_500m_20261009/STYLED_MAPS.json")
OUT = Path("/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011")
SCHEMA = "occupied-50m-all-raw-axes-display-v1"
CELL_M = 50
BOUNDS = (2480000, 1070000, 2840000, 1310000)
SENTINEL = np.iinfo(np.uint32).max
GIB = 1024**3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def stat_identity(path):
    s = Path(path).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def write_array(path, array, rows=4096):
    """Write an NPY without a full-size temporary or mapping a writable checkpoint."""
    a = np.asarray(array)
    require(a.ndim >= 1 and a.flags.c_contiguous, "NPY writer needs a contiguous array")
    with Path(path).open("wb") as f:
        np.lib.format.write_array_header_2_0(
            f, dict(descr=np.lib.format.dtype_to_descr(a.dtype),
                    fortran_order=False, shape=a.shape))
        for start in range(0, len(a), rows):
            f.write(memoryview(a[start:start + rows]).cast("B"))
        f.flush()
        os.fsync(f.fileno())


def file_receipt(path):
    path = Path(path)
    return dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path))


def verify_file(path, receipt):
    require(Path(path).stat().st_size == receipt["bytes"], f"Size changed: {path}")
    require(sha(path) == receipt["sha256"], f"SHA256 changed: {path}")


@contextmanager
def exclusive_output(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".builder.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another producer holds {out}/.builder.lock") from exc
        yield


def log(event, **fields):
    print(json.dumps(dict(event=event, time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                          **fields)), flush=True)


def npz_header(path, member):
    with zipfile.ZipFile(path) as archive, archive.open(member + ".npy") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, order, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, order, dtype = np.lib.format.read_array_header_2_0(f)
    return shape, order, dtype


def freeze_inputs(manifest_path, mean_cache, style_path, expected_model=MODEL,
                  expected_axes=2112, mode="observed"):
    """Bind small release artifacts, source identities and expected full mean SHAs.

    The cached mean's full content is checked when consumed, after its shape and
    identity checks. This function does not read 80 GB of means merely to plan.
    """
    manifest_path, mean_cache, style_path = map(Path, (manifest_path, mean_cache, style_path))
    require(mode in ("observed", "predicted"), "Unknown aggregation mode")
    manifest = json.loads(manifest_path.read_text())
    require(manifest["model"] == expected_model, "Wrong model identity")
    require(manifest["axes"] == expected_axes, "Wrong axis count")
    metadata = Path(manifest["metadata"])
    require(len(manifest["observed_shards"]) > 0, "No observed score shards")
    require(len(set(manifest["observed_shards"])) == len(manifest["observed_shards"]),
            "Duplicate observed shard paths")
    styled = json.loads(style_path.read_text())
    require(styled["model"] == expected_model, "Style belongs to a different model")
    require(len(styled["axes"]) == expected_axes, "Incomplete frozen axis styles")
    styles = []
    for i, axis in enumerate(styled["axes"]):
        require(axis["axis_zero_based"] == i and axis["axis"] == i + 1,
                "Frozen style axis order mismatch")
        require(math.isfinite(axis["limit_abs"]) and axis["limit_abs"] > 0,
                "Invalid frozen colour limit")
        require(axis["zero"] == 0 and "coolwarm" in axis["colour"],
                "Unexpected frozen axis palette")
        styles.append({k: axis[k] for k in
                       ("axis", "axis_zero_based", "limit_abs", "clip_rule", "zero", "colour")})
    if mode == "predicted":
        require(len(manifest["place_predictions"]) == len(manifest["observed_shards"]),
                "Predicted and observed shard counts differ")
    shards = []
    for index, source_shard in enumerate(manifest["observed_shards"]):
        source_shard = Path(source_shard)
        before = stat_identity(source_shard)
        with np.load(source_shard, allow_pickle=False) as z:
            original_mean = Path(str(z["mean_path"]))
            ids = z["capture_id"]
            require(ids.dtype == np.dtype("int64") and ids.ndim == 1,
                    f"Invalid capture ID array: {source_shard}")
            require(len(ids) > 0 and (np.diff(ids) > 0).all(),
                    f"Capture IDs not strictly increasing: {source_shard}")
            n = len(ids)
        shard_sha = sha(source_shard)
        require(stat_identity(source_shard) == before, "Shard changed during identity read")
        entry = dict(shard=str(source_shard), shard_sha256=shard_sha, shard_identity=before, rows=n)
        if mode == "observed":
            cache = mean_cache / original_mean.name
            receipt_path = cache.with_suffix(".json")
            receipt = json.loads(receipt_path.read_text())
            source = receipt["source"]
            require(original_mean.resolve() == Path(source["path"]).resolve(),
                    f"Cached mean receipt refers to a different source: {cache}")
            require(stat_identity(original_mean) == {k: source[k] for k in ("bytes", "mtime_ns")},
                    f"Mean source identity changed: {original_mean}")
            require(stat_identity(cache) == dict(bytes=source["bytes"], mtime_ns=receipt["cache_mtime_ns"]),
                    f"Cached mean identity changed: {cache}")
            require(len(receipt["sha256"]) == 64, "Missing full cached mean SHA")
            x = np.load(cache, mmap_mode="r", allow_pickle=False)
            require(x.shape == (n, expected_axes) and x.dtype == np.dtype("float32"),
                    f"Cached mean shape/dtype mismatch: {cache}")
            del x
            entry.update(mean=str(cache), mean_sha256=receipt["sha256"], mean_identity=stat_identity(cache),
                         receipt=str(receipt_path), receipt_sha256=sha(receipt_path),
                         original_mean=str(original_mean), source=source)
        else:
            prediction = Path(manifest["place_predictions"][index])
            prediction_before = stat_identity(prediction)
            with np.load(prediction, allow_pickle=False) as z:
                require(np.array_equal(z["capture_id"], ids), "Predicted capture IDs differ from observed shard")
                require(int(z["reference_cells"]) == 64, "Unexpected predicted reference-cell count")
                require(not bool(z["reference_support_extrapolated"]), "Predictions use extrapolated reference support")
            shape, order, dtype = npz_header(prediction, "scores")
            require(shape == (n, expected_axes) and dtype == np.dtype("float16") and not order,
                    "Unexpected released predicted score shape/type/order")
            prediction_sha = sha(prediction)
            require(stat_identity(prediction) == prediction_before, "Prediction changed while bound")
            entry.update(prediction=str(prediction), prediction_sha256=prediction_sha,
                         prediction_identity=prediction_before)
        shards.append(entry)
    require(sum(s["rows"] for s in shards) == manifest["observed_captures"],
            "Shard rows do not conserve the release capture count")
    binding = dict(schema=SCHEMA, mode=mode, model=expected_model, axes=expected_axes,
                   cell_m=CELL_M, crs="EPSG:2056", axis_transform="none; raw unwhitened frozen signed axes",
                   weighting="one equal weight for each supported recorded capture; never per photograph/view",
                   bounds=list(BOUNDS), width=7200, height=4800,
                   cell_key="ascending uint32 (floor(n/50)-21400)*7200 + floor(e/50)-49600; south-up; original float64 coordinates",
                   prediction_values="exact released float16 scores converted losslessly to float64 for accumulation; no re-inference",
                   manifest=str(manifest_path), manifest_sha256=sha(manifest_path),
                   metadata=str(metadata), metadata_sha256=sha(metadata),
                   metadata_identity=stat_identity(metadata), observed_captures=manifest["observed_captures"],
                   styled_maps=str(style_path), styled_maps_sha256=sha(style_path),
                   frozen_axis_styles=styles, shards=shards, code_sha256=sha(Path(__file__)))
    return binding


@dataclass
class Geometry:
    capture_ids: np.ndarray
    capture_groups: np.ndarray
    cell_ids: np.ndarray
    expected_counts: np.ndarray
    mean_e: np.ndarray
    mean_n: np.ndarray
    id_to_cellindex: np.ndarray
    excluded: int


def global_cell_coordinates(east, north):
    """Floor original float64 coordinates, including negatives and exact boundaries."""
    require(np.asarray(east).dtype == np.float64 and np.asarray(north).dtype == np.float64,
            "Coordinates must be original float64; float32 point-display coordinates are not safe for grouping")
    ekey, nkey = np.floor(east / CELL_M), np.floor(north / CELL_M)
    require(np.isfinite(ekey).all() and np.isfinite(nkey).all(), "Nonfinite cell coordinates")
    require((np.abs(ekey) < 2**53).all() and (np.abs(nkey) < 2**53).all(),
            "Cell coordinates exceed exact integer representation")
    return ekey.astype(np.int64), nkey.astype(np.int64)


def make_geometry(ids, east, north, supported, bounds=BOUNDS):
    ids, east, north, supported = map(np.asarray, (ids, east, north, supported))
    require(ids.dtype == np.dtype("int64") and ids.ndim == 1, "Metadata IDs must be int64")
    require(east.shape == north.shape == supported.shape == ids.shape, "Metadata alignment mismatch")
    require(supported.dtype == np.dtype("bool"), "Support must be boolean without nulls")
    order = np.argsort(ids, kind="stable")
    ids, east, north, supported = (a[order] for a in (ids, east, north, supported))
    require(len(ids) > 0 and (np.diff(ids) > 0).all(), "Duplicate or empty metadata capture IDs")
    require(ids[0] >= 0, "Capture IDs must be nonnegative for ID-indexed mapping")
    require(ids[-1] < 4 * max(len(ids), 1024), "Sparse enormous capture ID domain exceeds bounded direct-map contract")
    valid = supported & np.isfinite(east) & np.isfinite(north)
    require(valid.any(), "No supported captures with finite coordinates")
    west, south, right, top = bounds
    require(all(v % CELL_M == 0 for v in bounds) and right > west and top > south, "Invalid grid bounds")
    width, height = (right - west) // CELL_M, (top - south) // CELL_M
    require(width * height <= SENTINEL, "Grid cannot be encoded in uint32")
    ekey, nkey = global_cell_coordinates(east[valid], north[valid])
    col, row = ekey - west // CELL_M, nkey - south // CELL_M
    require(((col >= 0) & (col < width) & (row >= 0) & (row < height)).all(),
            "Supported finite capture lies outside declared grid bounds")
    keys = (row * width + col).astype(np.uint32)
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    require(len(unique) < np.iinfo(np.int32).max, "Too many occupied cells for int32 group indices")
    groups = np.full(len(ids), -1, np.int32)
    groups[valid] = inverse
    means_e = np.bincount(inverse, weights=east[valid], minlength=len(unique)) / counts
    means_n = np.bincount(inverse, weights=north[valid], minlength=len(unique)) / counts
    id_map = np.full(int(ids[-1]) + 1, SENTINEL, np.uint32)
    id_map[ids[valid]] = inverse
    require(counts.max() <= SENTINEL, "Capture count cannot be encoded in uint32")
    return Geometry(ids, groups, unique, counts.astype(np.int64), means_e, means_n,
                    id_map, int((~valid).sum()))


def prepare(out, binding, expected_cells=None, memory_limit_gib=32):
    """``out`` is a mode directory; its parent holds shared geometry and means."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shared = out.parent
    metadata = pd.read_parquet(binding["metadata"],
                               columns=["capture_id", "capture_e", "capture_n", "capture_supported"])
    require(not metadata[["capture_id", "capture_supported"]].isna().any().any(),
            "Null capture IDs or support flags")
    geometry = make_geometry(*(metadata[c].to_numpy() for c in
                               ("capture_id", "capture_e", "capture_n", "capture_supported")))
    del metadata
    if expected_cells is not None:
        require(len(geometry.cell_ids) == expected_cells, "Occupied-cell inventory changed")
    sums_bytes = len(geometry.cell_ids) * binding["axes"] * 8
    # RAM sums + retained metadata/grouping + 2 GiB for Python, bounded sparse
    # reduction blocks, source mapping and output blocks. No all-shard score load.
    arrays_bytes = sum(a.nbytes for a in (geometry.capture_ids, geometry.capture_groups,
                                         geometry.cell_ids, geometry.expected_counts,
                                         geometry.mean_e, geometry.mean_n, geometry.id_to_cellindex))
    memory_estimate = sums_bytes + arrays_bytes + 2 * GIB
    require(memory_estimate <= memory_limit_gib * GIB,
            f"Estimated RAM {memory_estimate / GIB:.2f} GiB exceeds configured limit")
    plan = dict(binding=binding, binding_sha256=object_sha(binding),
                occupied_cells=len(geometry.cell_ids),
                eligible_captures=int(geometry.expected_counts.sum()),
                excluded_metadata_captures=geometry.excluded, sums_bytes=sums_bytes,
                means_bytes=sums_bytes // 2, estimated_memory_bytes=memory_estimate,
                peak_disk_bytes=2 * sums_bytes + sums_bytes // 2 + 2 * GIB,
                geometry="../GEOMETRY.json", output=f"../{binding['mode']}.npy",
                meaning="Actual 50 m occupied-cell display means of existing capture scores; not finer model inference. "
                        "Unoccupied cells are absent and must remain unsupported; no interpolation or filling.")
    geometry_binding = {k: binding[k] for k in ("model", "axes", "metadata", "metadata_sha256",
                        "bounds", "width", "height", "cell_m", "crs", "cell_key")}
    geometry_arrays = dict(cell_ids=geometry.cell_ids,
                           capture_counts=geometry.expected_counts.astype(np.uint32),
                           mean_e=geometry.mean_e, mean_n=geometry.mean_n,
                           capture_id_to_cellindex=geometry.id_to_cellindex)
    geometry_path = shared / "GEOMETRY.json"
    if geometry_path.exists():
        gr = json.loads(geometry_path.read_text())
        require(gr["binding"] == geometry_binding, "Shared geometry input binding changed")
        for name, a in geometry_arrays.items():
            path = shared / (name + ".npy")
            verify_file(path, gr["files"][name])
            back = np.load(path, mmap_mode="r", allow_pickle=False)
            require(back.dtype == a.dtype and np.array_equal(back, a), "Shared geometry differs between modes")
            del back
    else:
        for name, a in geometry_arrays.items():
            path = shared / (name + ".npy")
            tmp = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
            write_array(tmp, a)
            os.replace(tmp, path)
        fsync_dir(shared)
        gr = dict(binding=geometry_binding, occupied_cells=len(geometry.cell_ids),
                  eligible_captures=int(geometry.expected_counts.sum()),
                  coordinates="float64 mean of original capture coordinates for each occupied cell",
                  cell_ids="ascending numeric south-up row*7200+column; origin (2480000,1070000), cell size 50 m",
                  missing_capture_map_value=int(SENTINEL),
                  files={name: file_receipt(shared / (name + ".npy")) for name in geometry_arrays})
        atomic_json(geometry_path, gr)
    plan["geometry_receipt"] = dict(file="../GEOMETRY.json", bytes=geometry_path.stat().st_size,
                                     sha256=sha(geometry_path))
    plan_path = out / "PLAN.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        require(old["binding_sha256"] == plan["binding_sha256"], "Output binding changed; use a new output directory")
        require(old == plan, "Prepared geometry or resource plan changed")
        verify_file(geometry_path, old["geometry_receipt"])
    else:
        atomic_json(plan_path, plan)
    return geometry, json.loads(plan_path.read_text())


def sparse_add(sums, counts, groups, values):
    """Reduce one bounded capture block; duplicate coordinates contribute separately."""
    require(values.ndim == 2 and values.shape == (len(groups), sums.shape[1]), "Score block shape mismatch")
    require(np.isfinite(values).all(), "Nonfinite raw capture scores")
    valid = groups >= 0
    if not valid.any():
        return
    selected = groups[valid]
    unique, inverse = np.unique(selected, return_inverse=True)
    require(unique[-1] < len(sums), "Cell group out of range")
    cols = np.flatnonzero(valid)
    matrix = csr_matrix((np.ones(len(cols), np.float64), (inverse, cols)),
                        shape=(len(unique), len(groups)))
    delta = matrix @ values
    sums[unique] += delta
    counts[unique] += np.bincount(inverse, minlength=len(unique))


def consume_shard(entry, geometry, sums, counts, seen, axes, block_rows, mode="observed"):
    require(stat_identity(entry["shard"]) == entry["shard_identity"], "Shard identity changed")
    require(sha(entry["shard"]) == entry["shard_sha256"], "Shard content changed")
    with np.load(entry["shard"], allow_pickle=False) as z:
        ids = z["capture_id"]
    require(ids.dtype == np.dtype("int64") and ids.ndim == 1 and len(ids) == entry["rows"],
            "Shard capture ID shape/type changed")
    require((np.diff(ids) > 0).all(), "Duplicate or unsorted IDs inside a shard")
    positions = np.searchsorted(geometry.capture_ids, ids)
    require((positions < len(geometry.capture_ids)).all(), "Shard capture ID absent from metadata")
    require(np.array_equal(geometry.capture_ids[positions], ids), "Shard capture ID absent from metadata")
    require(not seen[positions].any(), "Capture appears in multiple score shards")
    # Verify full cached bytes before changing the RAM state, including when a
    # same-size corrupted NPY still has a plausible header or restored timestamp.
    if mode == "observed":
        require(stat_identity(entry["mean"]) == entry["mean_identity"], "Mean identity changed")
        require(sha(entry["receipt"]) == entry["receipt_sha256"], "Mean receipt changed")
        require(sha(entry["mean"]) == entry["mean_sha256"], "Cached mean content SHA mismatch")
        x = np.load(entry["mean"], mmap_mode="r", allow_pickle=False)
        require(x.shape == (len(ids), axes) and x.dtype == np.dtype("float32"), "Mean array shape/type changed")
    elif mode == "predicted":
        require(stat_identity(entry["prediction"]) == entry["prediction_identity"], "Prediction identity changed")
        require(sha(entry["prediction"]) == entry["prediction_sha256"], "Released prediction SHA mismatch")
        with np.load(entry["prediction"], allow_pickle=False) as z:
            require(np.array_equal(ids, z["capture_id"]), "Predicted capture ID alignment changed")
            x = z["scores"]
        require(x.shape == (len(ids), axes) and x.dtype == np.dtype("float16"), "Released prediction shape/type changed")
    else:
        raise ValueError("Unknown aggregation mode")
    for start in range(0, len(ids), block_rows):
        pos = positions[start:start + block_rows]
        # scipy's sparse kernels do not accept float16; promotion to float32 is
        # lossless for released float16 values, before float64-weighted reduction.
        values = x[start:start + block_rows]
        if values.dtype == np.float16:
            values = values.astype(np.float32)
        sparse_add(sums, counts, geometry.capture_groups[pos], values)
    del x
    value_key = "mean" if mode == "observed" else "prediction"
    require(stat_identity(entry[value_key]) == entry[value_key + "_identity"], "Scores changed while consumed")
    require(stat_identity(entry["shard"]) == entry["shard_identity"], "Shard changed while consumed")
    seen[positions] = True


def commit_checkpoint(out, binding_sha, next_shard, sums, counts, seen):
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    name = f"checkpoint_{next_shard:06d}_{uuid.uuid4().hex}"
    tmp, final = checkpoints / ("." + name + ".partial"), checkpoints / name
    tmp.mkdir()
    files = {}
    for filename, a in (("sums.npy", sums), ("counts.npy", counts), ("seen.npy", seen)):
        write_array(tmp / filename, a)
        files[filename] = file_receipt(tmp / filename)
    state = dict(binding_sha256=binding_sha, next_shard=int(next_shard),
                 captures_seen=int(seen.sum()), included_captures=int(counts.sum()), files=files)
    atomic_json(tmp / "STATE.json", state)
    fsync_dir(tmp)
    os.replace(tmp, final)
    fsync_dir(checkpoints)
    pointer = dict(directory=str(final.relative_to(out)), state_sha256=sha(final / "STATE.json"),
                   binding_sha256=binding_sha, next_shard=int(next_shard))
    atomic_json(out / "CURRENT.json", pointer)
    # Only after both durable commits is the previous immutable snapshot obsolete.
    # Orphaned partial directories are never consulted for resume.
    for previous in checkpoints.glob("checkpoint_*"):
        if previous != final and previous.is_dir():
            shutil.rmtree(previous)
    fsync_dir(checkpoints)
    log("checkpoint_committed", next_shard=next_shard, captures_seen=state["captures_seen"])


def restore_checkpoint(out, binding_sha, geometry, axes, total_shards, block_rows=4096):
    sums = np.zeros((len(geometry.cell_ids), axes), np.float64)
    counts = np.zeros(len(geometry.cell_ids), np.int64)
    seen = np.zeros(len(geometry.capture_ids), bool)
    pointer_path = out / "CURRENT.json"
    if not pointer_path.exists():
        return 0, sums, counts, seen
    pointer = json.loads(pointer_path.read_text())
    require(pointer["binding_sha256"] == binding_sha, "Checkpoint binding changed")
    directory = out / pointer["directory"]
    require(directory.resolve().parent == (out / "checkpoints").resolve(), "Invalid checkpoint directory")
    require(sha(directory / "STATE.json") == pointer["state_sha256"], "Checkpoint state SHA mismatch")
    state = json.loads((directory / "STATE.json").read_text())
    require(state["binding_sha256"] == binding_sha and state["next_shard"] == pointer["next_shard"],
            "Checkpoint state binding/offset mismatch")
    require(0 <= state["next_shard"] <= total_shards, "Invalid completed shard offset")
    for filename, target in (("sums.npy", sums), ("counts.npy", counts), ("seen.npy", seen)):
        path = directory / filename
        verify_file(path, state["files"][filename])
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        require(a.shape == target.shape and a.dtype == target.dtype, "Checkpoint array shape/type mismatch")
        for start in range(0, len(a), block_rows):
            block = a[start:start + block_rows]
            require(np.isfinite(block).all(), "Nonfinite checkpoint array")
            target[start:start + block_rows] = block
        del a
    require((counts >= 0).all() and (counts <= geometry.expected_counts).all(), "Invalid checkpoint counts")
    require(int(seen.sum()) == state["captures_seen"] and int(counts.sum()) == state["included_captures"],
            "Checkpoint count conservation failed")
    selected = geometry.capture_groups[seen]
    selected = selected[selected >= 0]
    require(np.array_equal(np.bincount(selected, minlength=len(counts)), counts),
            "Checkpoint seen-capture membership does not reproduce cell counts")
    return state["next_shard"], sums, counts, seen


def finalize(out, plan, geometry, sums, counts, seen, block_rows):
    binding = plan["binding"]
    shared = out.parent
    output_name = binding["mode"] + ".npy"
    require(int(seen.sum()) == binding["observed_captures"], "Release capture count not conserved")
    require(np.array_equal(counts, geometry.expected_counts), "Missing or duplicated eligible captures")
    require((counts > 0).all(), "Unsupported cell accidentally allocated")
    tmp = shared / (output_name + ".partial-" + uuid.uuid4().hex)
    with tmp.open("wb") as f:
        np.lib.format.write_array_header_2_0(
            f, dict(descr=np.lib.format.dtype_to_descr(np.dtype("float32")),
                    fortran_order=False, shape=sums.shape))
        for start in range(0, len(sums), block_rows):
            stop = start + block_rows
            values = (sums[start:stop] / counts[start:stop, None]).astype(np.float32)
            require(np.isfinite(values).all(), "Nonfinite cell means")
            f.write(memoryview(values).cast("B"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, shared / output_name)
    fsync_dir(shared)
    style = dict(model=binding["model"],
                styled_maps_sha256=binding["styled_maps_sha256"],
                limits_source="Frozen 500 m STYLED_MAPS observed limits, retained unchanged for cross-resolution display comparability",
                axes=binding["frozen_axis_styles"])
    if (shared / "AXIS_STYLE.json").exists():
        require(json.loads((shared / "AXIS_STYLE.json").read_text()) == style, "Shared frozen style changed")
    else:
        atomic_json(shared / "AXIS_STYLE.json", style)
    output_files = ["../" + name for name in
                    (output_name, "cell_ids.npy", "capture_counts.npy", "mean_e.npy", "mean_n.npy",
                     "capture_id_to_cellindex.npy", "GEOMETRY.json", "AXIS_STYLE.json")]
    output_files.append("PLAN.json")
    ready = dict(schema=SCHEMA, status="local_display_aggregation_complete", complete=True,
                 binding_sha256=plan["binding_sha256"], model=binding["model"], mode=binding["mode"],
                 axes=binding["axes"], cell_m=CELL_M, crs="EPSG:2056", occupied_cells=len(counts),
                 recorded_captures_in_means=int(counts.sum()), release_captures_seen=int(seen.sum()),
                 seen_excluded_from_display=int(seen.sum() - counts.sum()),
                 accumulation_dtype="float64", output_dtype="float32", meaning=plan["meaning"],
                 unsupported="absent; no interpolation, infilling, smoothing or implied support",
                 geometry_order=binding["cell_key"], capture_weighting=binding["weighting"],
                 independent_verification="pending; this receipt reports producer checks only",
                 web_payload="not prepared; output is local numeric data and geometry only",
                 files={name: file_receipt(out / name) for name in output_files},
                 finished_unix=time.time())
    # Metadata and NPY header readback precede the completion marker.
    back = np.load(shared / output_name, mmap_mode="r", allow_pickle=False)
    require(back.shape == sums.shape and back.dtype == np.float32, "Output readback shape mismatch")
    for start in range(0, len(sums), block_rows):
        expected = (sums[start:start + block_rows] / counts[start:start + block_rows, None]).astype(np.float32)
        require(np.array_equal(back[start:start + block_rows], expected), "Mean output readback differs")
    del back
    atomic_json(out / "READY.json", ready)
    return ready


def run(out, plan, geometry, checkpoint_shards=64, block_rows=4096, stop_after_shards=None):
    """The optional bounded stop is for restart tests/smokes; no output is declared ready."""
    require(checkpoint_shards > 0 and 0 < block_rows <= 8192, "Invalid memory/checkpoint chunk sizes")
    require(stop_after_shards is None or stop_after_shards > 0, "Invalid bounded-stop limit")
    out = Path(out)
    binding = plan["binding"]
    require(object_sha(binding) == plan["binding_sha256"], "Plan binding hash mismatch")
    if (out / "READY.json").exists():
        ready = json.loads((out / "READY.json").read_text())
        require(ready["binding_sha256"] == plan["binding_sha256"], "Completed output binding changed")
        for filename, receipt in ready["files"].items():
            verify_file(out / filename, receipt)
        return ready
    require(shutil.disk_usage(out).free >= plan["peak_disk_bytes"], "Insufficient free checkpoint/output disk space")
    entries = binding["shards"]
    start, sums, counts, seen = restore_checkpoint(out, plan["binding_sha256"], geometry,
                                                   binding["axes"], len(entries), block_rows)
    last_commit = start
    for j in range(start, len(entries)):
        t0 = time.monotonic()
        consume_shard(entries[j], geometry, sums, counts, seen, binding["axes"], block_rows, binding["mode"])
        log("shard_reduced", completed=j + 1, total=len(entries), seconds=round(time.monotonic() - t0, 3))
        bounded_stop = stop_after_shards is not None and j + 1 - start >= stop_after_shards
        if j + 1 - last_commit >= checkpoint_shards or j + 1 == len(entries) or bounded_stop:
            commit_checkpoint(out, plan["binding_sha256"], j + 1, sums, counts, seen)
            last_commit = j + 1
        if bounded_stop and j + 1 < len(entries):
            return dict(complete=False, next_shard=j + 1, reason="bounded smoke/test stop")
    return finalize(out, plan, geometry, sums, counts, seen, block_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--mean-cache", type=Path, default=MEAN_CACHE)
    parser.add_argument("--styled-maps", type=Path, default=STYLE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--mode", choices=("observed", "predicted", "both"), default="both")
    parser.add_argument("--expected-cells", type=int, default=1345937)
    parser.add_argument("--memory-limit-gib", type=float, default=32)
    parser.add_argument("--checkpoint-shards", type=int, default=64)
    parser.add_argument("--block-rows", type=int, default=4096)
    parser.add_argument("--run", action="store_true", help="Execute heavy aggregation; enter via the memory gate")
    args = parser.parse_args()
    with exclusive_output(args.out):
        modes = ("observed", "predicted") if args.mode == "both" else (args.mode,)
        for mode in modes:
            binding = freeze_inputs(args.manifest, args.mean_cache, args.styled_maps, mode=mode)
            mode_out = args.out / mode
            geometry, plan = prepare(mode_out, binding, args.expected_cells, args.memory_limit_gib)
            log("plan_ready", occupied_cells=plan["occupied_cells"], captures=plan["eligible_captures"],
                estimated_memory_gib=round(plan["estimated_memory_bytes"] / GIB, 3),
                sums_gib=round(plan["sums_bytes"] / GIB, 3), mode=mode, will_run=args.run)
            if args.run:
                result = run(mode_out, plan, geometry, args.checkpoint_shards, args.block_rows)
                log("complete", mode=mode,
                    **{k: result[k] for k in ("status", "occupied_cells", "recorded_captures_in_means")})
            del geometry


if __name__ == "__main__":
    main()
