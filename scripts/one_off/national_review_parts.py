"""Exact, bounded CPU explanations of a selected national-profile difference.

No fitting, backbone extraction, complete-corpus stream or photo manipulation.
One request reads at most two captures/eight views from the frozen sparse archive.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
from threadpoolctl import threadpool_limits

from national_review_photos import MODEL, _ids, _locked, _write_json

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
RELEASE = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007")
INSTRUMENT = RELEASE / "production/axes" / MODEL
REGISTRATION = ROOT / "v2/national_review_parts_registration_20261013.md"
LOCK = threading.Lock()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


@lru_cache(maxsize=24)
def _file_hash(path, size, mtime):
    del size, mtime
    return _sha(path)


def _bound_file(path):
    path = Path(path)
    st = path.stat()
    return dict(bytes=st.st_size, sha256=_file_hash(str(path), st.st_size, st.st_mtime_ns))


def _available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


@lru_cache(maxsize=1)
def _instrument(state_hash, axes_hash):
    del state_hash, axes_hash  # Hashes deliberately invalidate the resident cache.
    import torch
    from explanatory_axes.multilevel import model as M
    if _available() < 4 * 2**30:
        raise ValueError("Insufficient available host memory for a bounded part explanation")
    blob = torch.load(INSTRUMENT / "patch_state.pt", map_location="cpu", weights_only=True, mmap=True)
    if blob.get("extra", {}).get("trial_hash") != MODEL:
        raise ValueError("Wrong frozen national patch state")
    state = M.state_from_dict(blob["state"], device="cpu")
    if (state.D, state.H, state.Q) != (32768, 2048, 64):
        raise ValueError("Unexpected national patch-state dimensions")
    with np.load(INSTRUMENT / "axes.npz") as z:
        V = torch.as_tensor(np.asarray(z["scene_V"], np.float64))
        mean = torch.as_tensor(np.asarray(z["scene_mean"], np.float64))
    return state, V, mean


def _combine(batches):
    """One tiny view batch avoids repeating model footprint setup per archive part."""
    first = batches[0]
    counts = np.asarray([len(b.rows) for b in batches])
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    nz_offsets = np.r_[0, np.cumsum([len(b.idx) for b in batches])[:-1]]
    pointers = np.concatenate([b.indptr[:-1] + n for b, n in zip(batches, nz_offsets)] +
                              [np.asarray([sum(len(b.idx) for b in batches)], np.int64)])
    return replace(first,
        rows=np.concatenate([b.rows for b in batches]),
        capture=np.concatenate([b.capture for b in batches]),
        omega=np.concatenate([b.omega for b in batches]),
        n_cells=np.concatenate([b.n_cells for b in batches]),
        bits=np.concatenate([b.bits for b in batches]),
        tok_view=np.concatenate([b.tok_view + off for b, off in zip(batches, offsets)]).astype(np.int32),
        tok_cell=np.concatenate([b.tok_cell for b in batches]),
        indptr=pointers, idx=np.concatenate([b.idx for b in batches]),
        val=np.concatenate([b.val for b in batches]), coords=None)


def _capture_result(cid, role, archived, direction, batch, scores, contributions):
    selected = np.flatnonzero(batch.capture == cid)
    if not len(selected):
        raise ValueError("Missing supported views for a selected capture")
    exact = scores[selected].mean(axis=0)
    # Released per-view scores are float16, then capture means are stored float32.
    # For nearest rounding: |fl16(x)-x| <= 2^-11 |x| + 2^-25, including subnormals.
    axis_bound = (2.**-11 * np.abs(scores[selected]) + 2.**-25).mean(axis=0)
    axis_bound += 2.**-24 * (np.abs(exact) + axis_bound) + 2.**-150
    numerical_slack = 1e-9
    vector_excess = float(np.max(np.abs(exact - archived) - axis_bound))
    if vector_excess > numerical_slack:
        raise ValueError("Selected sparse inference differs from archived capture beyond storage quantization")
    exact_projection = float(exact @ direction)
    archived_projection = float(archived @ direction)
    bound = float(axis_bound @ np.abs(direction)) + numerical_slack
    views = []
    for i in selected:
        values = contributions["cells"][i]
        views.append(dict(global_index=int(batch.rows[i]),
            usable_bits_hex=f"{int(batch.bits[i]):016x}", n_usable=int(batch.n_cells[i]),
            projection=float(contributions["score"][i]), capture_weight=1. / len(selected),
            cell_values=[float(v) if np.isfinite(v) else None for v in values]))
    return dict(capture_id=cid, role=role, archived_projection=archived_projection,
        reconstructed_projection=exact_projection,
        quantization_error_bound=bound, projection_error=abs(exact_projection - archived_projection),
        vector_quantization_excess=vector_excess, views=views)


def explain_pair(query_id, match_id, query_profile, match_profile, cache_dir, *, threads=4):
    """Return exact signed crop-cell contributions in the pair's distance direction.

    The two raw profiles must be supplied from the frozen national release. They
    are validated against fresh selected-view inference before any grids return.
    ``sum(cell_values) + offset`` is a view's projection along the normalized
    query-minus-match vector. Cell subtraction across photographs is NOT assumed
    to establish visual correspondence; each view retains its own crop frame.
    """
    ids = _ids([query_id, match_id])
    if len(ids) != 2:
        raise ValueError("Choose two distinct captures for a difference explanation")
    if not isinstance(threads, int) or not 1 <= threads <= 4:
        raise ValueError("Part explanations use one to four CPU threads")
    q, m = [np.asarray(x, np.float64) for x in (query_profile, match_profile)]
    if q.shape != (2112,) or m.shape != (2112,) or not np.isfinite([q, m]).all():
        raise ValueError("Two finite frozen 2112-coordinate profiles are required")
    delta = q - m
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-14:
        raise ValueError("Indistinguishable archived profiles have no unique distance direction")
    direction = delta / distance
    cache = Path(cache_dir).expanduser().resolve()
    started = time.monotonic()
    with LOCK, _locked(cache):
        if str(GP) not in sys.path:
            sys.path.insert(0, str(GP))
        inputs = json.loads((RELEASE / "inputs.json").read_text())
        bound_inputs = {}
        for key in ("archive_complete", "archive_layout", "archive_token_l2", "primary_bits", "invalid_bits"):
            item = inputs[key]
            st = Path(item["path"]).stat()
            if st.st_size != item["bytes"] or st.st_mtime_ns != item["mtime_ns"]:
                raise ValueError(f"Frozen sparse input changed: {key}")
            bound_inputs[key] = item["sha256"]
        provenance = dict(model=MODEL, state=_bound_file(INSTRUMENT / "patch_state.pt"),
            axes=_bound_file(INSTRUMENT / "axes.npz"), sparse_inputs=bound_inputs,
            input_receipt_sha256=_sha(RELEASE / "inputs.json"), producer_sha256=_sha(__file__),
            registration_sha256=_sha(REGISTRATION) if REGISTRATION.exists() else None,
            profile_sha256=hashlib.sha256(np.stack([q, m]).tobytes()).hexdigest(),
            source_modules={name:_sha(GP / "explanatory_axes/multilevel" / f"{name}.py")
                            for name in ("archive", "model", "score", "geo_heads")})
        key = hashlib.sha256(json.dumps(dict(ids=ids, provenance=provenance), sort_keys=True).encode()).hexdigest()
        target = cache / f"{key}.json"
        if target.exists():
            result = json.loads(target.read_text())
            if result["provenance"] != provenance:
                raise ValueError("Part-explanation cache provenance mismatch")
            result.update(cache_hit=True, seconds=time.monotonic() - started)
            return result
        import pyarrow.parquet as pq
        import torch
        from explanatory_axes.multilevel import archive, model as M, score as SC
        views = pq.read_table(RELEASE / "views.parquet", columns=["global_index", "capture_id", "usable_bits", "n_usable"],
                              filters=[("capture_id", "in", ids)], use_threads=False).to_pandas()
        if not 2 <= len(views) <= 8 or set(views.capture_id) != set(ids) or views.global_index.duplicated().any():
            raise ValueError("Part explanations require two supported captures, at most eight unique views")
        if any((views.groupby("capture_id").size() < 1) | (views.groupby("capture_id").size() > 4)):
            raise ValueError("Unexpected supported-view count")
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(threads)
            with threadpool_limits(limits=threads), torch.inference_mode():
                state, V, mean = _instrument(provenance["state"]["sha256"], provenance["axes"]["sha256"])
                flat = archive.open_flat(check_pointers=False)
                batches = list(archive.flat_batches(flat, views, np.ones(len(views))/len(views), 8))
                batch = _combine(batches)
                w = V @ torch.from_numpy(direction)
                contributions = SC.token_contributions(batch, state, w[:,None], mean, 0)
                tb = M.as_torch(batch, "cpu")
                # The attribution helper computes token dots in float64. Use
                # that same precision for its independent algebraic check;
                # the production fast GEMM default is float32.
                scores = ((M.view_solve(tb, state, gemm=torch.float64) - mean) @ V).cpu().numpy()
                if not np.isfinite(scores).all() or np.max(np.abs(scores)) > 65504:
                    raise ValueError("Recomputed scores cannot be represented in the archived float16 format")
                exact_projection = scores @ direction
                additive_error = float(np.max(np.abs(exact_projection - contributions["score"])))
                if not np.allclose(exact_projection, contributions["score"], rtol=1e-8, atol=1e-10):
                    raise ValueError("Cell contributions do not reproduce selected exact scores")
                captures = [_capture_result(cid, role, profile, direction, batch, scores, contributions)
                    for cid, role, profile in ((ids[0], "query", q), (ids[1], "match", m))]
                reconstructed_distance = captures[0]["reconstructed_projection"] - captures[1]["reconstructed_projection"]
                bound = sum(c["quantization_error_bound"] for c in captures)
                if abs(reconstructed_distance - distance) > bound:
                    raise ValueError("Explained profile distance exceeds storage quantization tolerance")
                result = dict(schema="national-review-parts-v1", query_id=ids[0], match_id=ids[1],
                    direction="unit query-minus-match in raw2112", distance=distance,
                    offset=contributions["offset"], captures=captures,
                    meaning="Exact additive retained-cell score in this pair's distance direction, observed footprint fixed; not occlusion importance, cell correspondence, or a photographic overlay.",
                    validation=dict(additive_max_error=additive_error,
                        reconstructed_distance=reconstructed_distance,
                        distance_error=abs(reconstructed_distance-distance), quantization_error_bound=bound,
                        views_read=len(views), sparse_bytes_read=flat.stats["bytes"], gpu_used=False),
                    provenance=provenance, seconds=time.monotonic()-started, cache_hit=False)
                _write_json(target, result)
                return result
        finally:
            torch.set_num_threads(old_threads)
            if _available() < 8 * 2**30:
                _instrument.cache_clear()
