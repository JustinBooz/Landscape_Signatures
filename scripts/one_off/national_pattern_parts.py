"""Bounded CPU evidence for one raw national axis and same-view conditions.

Each request decodes at most one capture's four supported sparse views. A cell
value is an additive contribution with the observed 8x8 footprint held fixed;
it is neither a photograph overlay nor an occlusion effect. Conditions are
evaluated on individual views, not on independently averaged capture axes.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

import national_review_parts as parts
from national_review_photos import MODEL, _ids, _locked, _write_json


N_AXES = 2112
MAX_VIEWS = 4
MAX_CONDITIONS = 8
REGISTRATION = parts.ROOT / "v2/national_pattern_workbench_registration_20261013.md"


def _axis_index(axis):
    if isinstance(axis, bool) or not isinstance(axis, Integral) or not 0 <= int(axis) < N_AXES:
        raise ValueError("Axis must be an integer raw2112 coordinate from 0 through 2111")
    return int(axis)


def _capture_id(capture_id):
    ids = _ids([capture_id])
    if len(ids) != 1:
        raise ValueError("One capture identity is required")
    return ids[0]


def _conditions(conditions):
    if not isinstance(conditions, list) or not 1 <= len(conditions) <= MAX_CONDITIONS:
        raise ValueError("Supply one to eight raw-axis conditions")
    cleaned = []
    for condition in conditions:
        if not isinstance(condition, dict) or set(condition) != {"axis", "pole", "threshold"}:
            raise ValueError("Each condition needs axis, pole and threshold")
        axis = _axis_index(condition["axis"])
        pole = condition["pole"]
        if pole not in ("high", "low"):
            raise ValueError("Condition pole must be high or low")
        threshold = condition["threshold"]
        if isinstance(threshold, bool) or not isinstance(threshold, Real) or not np.isfinite(threshold):
            raise ValueError("Condition threshold must be finite")
        cleaned.append(dict(axis=axis, pole=pole, threshold=float(threshold)))
    return cleaned


def _provenance(profile=None):
    """Bind the exact selected-view inputs without hashing multi-terabyte data."""
    if str(parts.GP) not in sys.path:
        sys.path.insert(0, str(parts.GP))
    inputs = json.loads((parts.RELEASE / "inputs.json").read_text())
    bound_inputs = {}
    for key in ("archive_complete", "archive_layout", "archive_token_l2", "primary_bits", "invalid_bits"):
        item = inputs[key]
        stat = Path(item["path"]).stat()
        if stat.st_size != item["bytes"] or stat.st_mtime_ns != item["mtime_ns"]:
            raise ValueError(f"Frozen sparse input changed: {key}")
        bound_inputs[key] = item["sha256"]
    result = dict(model=MODEL,
        state=parts._bound_file(parts.INSTRUMENT / "patch_state.pt"),
        axes=parts._bound_file(parts.INSTRUMENT / "axes.npz"),
        sparse_inputs=bound_inputs,
        input_receipt_sha256=parts._sha(parts.RELEASE / "inputs.json"),
        producer_sha256=parts._sha(__file__),
        parts_registration_sha256=parts._sha(parts.REGISTRATION) if parts.REGISTRATION.exists() else None,
        pattern_registration_sha256=parts._sha(REGISTRATION),
        source_modules={name: parts._sha(parts.GP / "explanatory_axes/multilevel" / f"{name}.py")
                        for name in ("archive", "model", "score", "geo_heads")})
    result["scores_manifest_sha256"] = parts._sha(parts.RELEASE / "release/scores.json")
    if profile is not None:
        result["profile_sha256"] = hashlib.sha256(np.ascontiguousarray(profile).tobytes()).hexdigest()
    return result


def _view_index(capture_id):
    import pyarrow.parquet as pq

    views = pq.read_table(parts.RELEASE / "views.parquet",
        columns=["global_index", "capture_id", "usable_bits", "n_usable"],
        filters=[("capture_id", "==", capture_id)], use_threads=False).to_pandas()
    if not 1 <= len(views) <= MAX_VIEWS or set(views.capture_id) != {capture_id} or views.global_index.duplicated().any():
        raise ValueError("Capture needs one to four distinct supported sparse views")
    views = views.sort_values("global_index", kind="stable").reset_index(drop=True)
    for bits, n_cells in zip(views.usable_bits, views.n_usable):
        if int(bits).bit_count() != int(n_cells) or not 1 <= int(n_cells) <= 64:
            raise ValueError("Released view footprint differs from its retained-cell count")
    return views


def _selected_inference(capture_id, provenance, *, threads, axis=None):
    """Fresh frozen-model scores for one selected capture, plus optional cells."""
    import torch
    from explanatory_axes.multilevel import archive, model as M, score as SC

    views = _view_index(capture_id)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        with threadpool_limits(limits=threads), torch.inference_mode():
            state, V, mean = parts._instrument(provenance["state"]["sha256"], provenance["axes"]["sha256"])
            flat = archive.open_flat(check_pointers=False)
            batches = list(archive.flat_batches(flat, views, np.ones(len(views)) / len(views), MAX_VIEWS))
            if not batches:
                raise ValueError("Selected sparse archive returned no views")
            batch = parts._combine(batches)
            if len(batch.rows) != len(views) or not np.array_equal(batch.rows, views.global_index.to_numpy()):
                raise ValueError("Selected sparse rows differ from the frozen view index")
            for bits, n_cells in zip(batch.bits, batch.n_cells):
                if int(bits).bit_count() != int(n_cells) or not 1 <= int(n_cells) <= 64:
                    raise ValueError("Selected crop footprint differs from its retained-cell count")
            tb = M.as_torch(batch, "cpu")
            scores = ((M.view_solve(tb, state, gemm=torch.float64) - mean) @ V).cpu().numpy()
            if scores.shape != (len(views), N_AXES) or not np.isfinite(scores).all() or np.max(np.abs(scores)) > 65504:
                raise ValueError("Selected scores are invalid for the frozen float16 release")
            contributions = None
            if axis is not None:
                # This is the same released raw coordinate for every capture.
                # Passing one V column makes score.token_contributions' axis 0
                # exactly the selected global coordinate, not a pair direction.
                contributions = SC.token_contributions(batch, state, V[:, axis:axis + 1], mean, 0)
            return batch, scores, contributions, dict(views_read=len(views), sparse_bytes_read=flat.stats["bytes"], gpu_used=False)
    finally:
        torch.set_num_threads(old_threads)
        if parts._available() < 8 * 2**30:
            parts._instrument.cache_clear()


@lru_cache(maxsize=256)
def _score_shard_range(path, size, mtime_ns):
    """Read only a compressed shard's small global-index member for bisection."""
    path = Path(path)
    stat = path.stat()
    if stat.st_size != size or stat.st_mtime_ns != mtime_ns:
        raise ValueError("Released view-score shard identity changed")
    with np.load(path, allow_pickle=False) as stored:
        indices = stored["global_index"]
    if not 1 <= len(indices) <= 512 or np.any(np.diff(indices) <= 0):
        raise ValueError("Released view-score shard is not strictly ordered")
    return int(indices[0]), int(indices[-1])


def _archived_view_scores(capture_id, views):
    """Find at most four float16 score rows by bisection of released shards.

    The 32,593 shards are sorted by global index. Reading one compressed index
    member per bisection step avoids a national score pass or sparse decode.
    """
    from explanatory_axes.multilevel import store

    manifest_path = parts.RELEASE / "release/scores.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("model") != MODEL or manifest.get("axes") != N_AXES:
        raise ValueError("Wrong frozen national score release")
    record = manifest["view_scores"]
    if record.get("dtype") != "float16" or record.get("identity", {}).get("model") != MODEL:
        raise ValueError("Wrong released per-view score generation")
    files = record["files"]
    if not files:
        raise ValueError("Frozen per-view score manifest has no shards")
    by_shard = {}
    selected = []
    for view in views.itertuples(index=False):
        global_index = int(view.global_index)
        lo, hi = 0, len(files)
        while lo < hi:
            mid = (lo + hi) // 2
            entry = files[mid]
            _, last = _score_shard_range(entry["path"], entry["bytes"], entry["mtime_ns"])
            if last < global_index:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(files):
            raise ValueError("Selected supported view is absent from released scores")
        entry = files[lo]
        first, last = _score_shard_range(entry["path"], entry["bytes"], entry["mtime_ns"])
        if not first <= global_index <= last:
            raise ValueError("Selected supported view is absent from its addressed score shard")
        if lo not in by_shard:
            if not store.same_identity(entry):
                raise ValueError("Selected per-view score shard differs from its release identity")
            with np.load(entry["path"], allow_pickle=False) as stored:
                by_shard[lo] = {name: stored[name].copy() for name in
                    ("global_index", "capture_id", "scores", "support_bits", "observed_cells")}
        shard = by_shard[lo]
        offset = int(np.searchsorted(shard["global_index"], global_index))
        if offset >= len(shard["global_index"]) or int(shard["global_index"][offset]) != global_index:
            raise ValueError("Selected view is missing from its released score shard")
        if (int(shard["capture_id"][offset]) != capture_id
                or int(shard["support_bits"][offset]) != int(view.usable_bits)
                or int(shard["observed_cells"][offset]) != int(view.n_usable)):
            raise ValueError("Selected score row differs from its frozen view identity")
        values = shard["scores"][offset]
        if values.shape != (N_AXES,) or values.dtype != np.float16 or not np.isfinite(values).all():
            raise ValueError("Released per-view score has invalid coordinates")
        selected.append(values.astype(np.float64))
    return np.stack(selected), dict(score_source="released_float16_per_view",
        views_read=len(views), score_shards_read=len(by_shard), score_shard_indices=sorted(by_shard),
        sparse_bytes_read=0, gpu_used=False, view_score_identity=record["identity"])


def _validate_cached_score_shards(indices):
    from explanatory_axes.multilevel import store

    manifest = json.loads((parts.RELEASE / "release/scores.json").read_text())
    files = manifest["view_scores"]["files"]
    if any(not isinstance(i, int) or not 0 <= i < len(files) or not store.same_identity(files[i]) for i in indices):
        raise ValueError("Cached view conditions refer to a changed score shard")


def _axis_capture(capture_id, axis, profile, batch, scores, contributions):
    """Validate one signed 8x8 attribution against independent direct scores."""
    selected = np.flatnonzero(batch.capture == capture_id)
    if len(selected) != len(batch.rows):
        raise ValueError("Sparse inference contains another capture")
    axis_scores = scores[:, axis]
    attributed = np.asarray(contributions["score"], np.float64)
    if attributed.shape != axis_scores.shape or not np.allclose(axis_scores, attributed, rtol=1e-8, atol=1e-10):
        raise ValueError("Cell contributions do not reconstruct the selected raw axis")
    offset = float(contributions["offset"])
    if not np.isfinite(offset):
        raise ValueError("Invalid frozen-axis centering offset")
    for i, values in enumerate(contributions["cells"]):
        values = np.asarray(values, np.float64)
        supported = np.array([(int(batch.bits[i]) >> cell) & 1 for cell in range(64)], bool)
        if values.shape != (64,) or not np.array_equal(np.isfinite(values), supported):
            raise ValueError("Signed cell grid differs from the selected 8x8 support mask")
        if int(supported.sum()) != int(batch.n_cells[i]):
            raise ValueError("Cell grid differs from the supported-cell count")
        if not np.isclose(float(values[supported].sum()) + offset, axis_scores[i], rtol=1e-8, atol=1e-10):
            raise ValueError("Signed cell grid and offset do not reconstruct its view score")
    direction = np.zeros(N_AXES, np.float64)
    direction[axis] = 1.
    capture = parts._capture_result(capture_id, "selected", profile, direction, batch, scores, contributions)
    if not np.isclose(capture["reconstructed_projection"], float(np.mean(axis_scores)), rtol=1e-12, atol=1e-12):
        raise ValueError("Capture mean differs from its selected views")
    return capture, float(np.max(np.abs(axis_scores - attributed)))


def _float16_rounding_bound(score):
    stored = np.float16(score)
    lower = float(np.nextafter(stored, np.float16(-np.inf)))
    upper = float(np.nextafter(stored, np.float16(np.inf)))
    gaps = [abs(float(stored) - value) for value in (lower, upper) if np.isfinite(value)]
    return max(gaps) / 2


def _published_axis_check(capture, axis, batch, scores):
    """Check fresh float64 axis scores against selected released float16 rows."""
    import pandas as pd

    views = pd.DataFrame(dict(global_index=np.asarray(batch.rows, np.int64),
        capture_id=np.asarray(batch.capture, np.int64),
        usable_bits=np.asarray(batch.bits, np.uint64),
        n_usable=np.asarray(batch.n_cells, np.int8)))
    archived, score_diagnostic = _archived_view_scores(capture["capture_id"], views)
    stored = archived[:, axis]
    actual = scores[:, axis]
    rounding = np.array([_float16_rounding_bound(value) for value in stored])
    numerical_slack = 1e-6  # production view GEMM is float32; this solve is float64
    errors = np.abs(actual - stored)
    if np.any(errors > rounding + numerical_slack):
        raise ValueError("Fresh selected-view axis scores differ from the released score beyond storage and arithmetic tolerance")
    for view, score, error, bound in zip(capture["views"], stored, errors, rounding):
        view["stored_projection"] = float(score)
        view["stored_projection_error"] = float(error)
        view["stored_float16_rounding_bound"] = float(bound)
    return dict(stored_projection_max_error=float(max(errors)),
        stored_float16_rounding_max_bound=float(max(rounding)),
        stored_numeric_slack=numerical_slack,
        score_source=score_diagnostic["score_source"],
        score_shards_read=score_diagnostic["score_shards_read"],
        score_shard_indices=score_diagnostic["score_shard_indices"])


def explain_axis(capture_id, axis, profile, cache_dir, threads=4):
    """Explain a fixed raw2112 axis in one capture's original view grids.

    ``sum(view.cell_values) + offset`` reconstructs each view's raw axis score.
    ``profile`` is that capture's frozen raw2112 mean, independently checked
    against selected-view inference to the release's quantization bound.
    """
    capture_id = _capture_id(capture_id)
    axis = _axis_index(axis)
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 4:
        raise ValueError("Part explanations use one to four CPU threads")
    profile = np.asarray(profile, np.float64)
    if profile.shape != (N_AXES,) or not np.isfinite(profile).all():
        raise ValueError("A finite frozen raw2112 capture profile is required")
    cache = Path(cache_dir).expanduser().resolve()
    started = time.monotonic()
    with parts.LOCK, _locked(cache):
        provenance = _provenance(profile)
        key = hashlib.sha256(json.dumps(dict(capture_id=capture_id, axis=axis, provenance=provenance), sort_keys=True).encode()).hexdigest()
        target = cache / f"axis-{key}.json"
        if target.exists():
            result = json.loads(target.read_text())
            if result.get("provenance") != provenance or result.get("axis") != axis:
                raise ValueError("Axis-part cache provenance mismatch")
            _validate_cached_score_shards(result["validation"]["score_shard_indices"])
            result.update(cache_hit=True, seconds=time.monotonic() - started)
            return result
        batch, scores, contributions, diagnostic = _selected_inference(capture_id, provenance, threads=threads, axis=axis)
        capture, additive_error = _axis_capture(capture_id, axis, profile, batch, scores, contributions)
        published = _published_axis_check(capture, axis, batch, scores)
        result = dict(schema="national-pattern-parts-v1", capture_id=capture_id, axis=axis,
            direction="unit raw2112 coordinate axis", offset=float(contributions["offset"]), captures=[capture],
            meaning="Signed additive retained-cell score on one shared raw axis, observed crop footprint fixed; not occlusion importance or a photographic overlay.",
            validation=dict(additive_max_error=additive_error,
                projection_error=capture["projection_error"], quantization_error_bound=capture["quantization_error_bound"],
                **diagnostic, **published), provenance=provenance, seconds=time.monotonic() - started, cache_hit=False)
        _write_json(target, result)
        return result


def _condition_rows(batch, scores, conditions):
    """Evaluate conjunction only within a single view, preserving view identity."""
    rows = []
    for i, global_index in enumerate(batch.rows):
        selected = []
        for condition in conditions:
            score = float(scores[i, condition["axis"]])
            passes = score >= condition["threshold"] if condition["pole"] == "high" else score <= condition["threshold"]
            rounding_bound = _float16_rounding_bound(score)
            selected.append(dict(**condition, score=score, passes=bool(passes),
                float16_rounding_bound=rounding_bound,
                threshold_ambiguous=abs(score - condition["threshold"]) <= rounding_bound))
        rows.append(dict(global_index=int(global_index),
            usable_bits_hex=f"{int(batch.bits[i]):016x}", n_usable=int(batch.n_cells[i]),
            scores=[entry["score"] for entry in selected],
            condition_passes=[entry["passes"] for entry in selected],
            score_details=selected,
            all_conditions_pass=all(entry["passes"] for entry in selected),
            any_threshold_ambiguous=any(entry["threshold_ambiguous"] for entry in selected)))
    return rows


def view_conditions(capture_id, conditions, cache_dir):
    """Score raw-axis conditions on each supported view of one capture.

    ``any_view_all_conditions`` is true only if the *same* view passes all
    conditions. Capture means are reported as a diagnostic; a conjunction of
    capture means can be assembled from different views and says nothing about
    within-photo arrangement or co-occurrence.
    """
    capture_id = _capture_id(capture_id)
    conditions = _conditions(conditions)
    cache = Path(cache_dir).expanduser().resolve()
    started = time.monotonic()
    with parts.LOCK, _locked(cache):
        provenance = _provenance()
        key = hashlib.sha256(json.dumps(dict(capture_id=capture_id, conditions=conditions, provenance=provenance), sort_keys=True).encode()).hexdigest()
        target = cache / f"conditions-{key}.json"
        if target.exists():
            result = json.loads(target.read_text())
            if result.get("provenance") != provenance or result.get("conditions") != conditions:
                raise ValueError("View-condition cache provenance mismatch")
            _validate_cached_score_shards(result["validation"]["score_shard_indices"])
            result.update(cache_hit=True, seconds=time.monotonic() - started)
            return result
        views_index = _view_index(capture_id)
        scores, diagnostic = _archived_view_scores(capture_id, views_index)
        # The condition formatter only needs the released row identity fields.
        from types import SimpleNamespace
        batch = SimpleNamespace(rows=views_index.global_index.to_numpy(),
            bits=views_index.usable_bits.to_numpy(), n_cells=views_index.n_usable.to_numpy())
        views = _condition_rows(batch, scores, conditions)
        means = scores.mean(axis=0)
        capture_mean_conditions = []
        for condition in conditions:
            score = float(means[condition["axis"]])
            passes = score >= condition["threshold"] if condition["pole"] == "high" else score <= condition["threshold"]
            capture_mean_conditions.append(dict(**condition, score=score, passes=bool(passes)))
        result = dict(schema="national-pattern-view-conditions-v1", capture_id=capture_id,
            direction="fixed raw2112 coordinate axes", conditions=conditions, views=views,
            any_view_all_conditions=any(view["all_conditions_pass"] for view in views),
            capture_mean_conditions=capture_mean_conditions,
            capture_mean_all_conditions=all(entry["passes"] for entry in capture_mean_conditions),
            meaning="Same-view conjunction of released float16 visual scores. A threshold inside a view's float16 rounding interval is marked ambiguous for its pre-storage value. The displayed capture mean is recomputed from these views, may differ at a boundary from the stored float32 bank mean, and does not establish co-occurrence or arrangement within a photograph.",
            validation=diagnostic, provenance=provenance, seconds=time.monotonic() - started, cache_hit=False)
        _write_json(target, result)
        return result
