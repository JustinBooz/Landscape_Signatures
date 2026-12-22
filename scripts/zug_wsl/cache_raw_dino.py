#!/usr/bin/env python3
"""Persist verified existing native7B capture means for subsequent Zug reuse."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import alignment as a


def run(out):
    started = time.monotonic()
    target = out / "alignment"
    comparison = a.read(target / "RAW_DINO_COMPARISON.json")
    prepared = a.read(target / "PREPARED.json")
    binding = dict(prepared_sha256=a.sha(target / "PREPARED.json"),
        comparison_sha256=a.sha(target / "RAW_DINO_COMPARISON.json"),
        code_sha256=a.sha(__file__), helper_sha256=a.sha(a.__file__),
        matched_captures_sha256=a.sha(target / "raw_dino_matched_captures.parquet"))
    if (target / "RAW_FEATURE_CACHE.json").exists():
        prior = a.read(target / "RAW_FEATURE_CACHE.json")
        if prior["binding"] != binding or a.sha(target / "raw_dino_capture_scores.npy") != prior["array_sha256"]:
            raise ValueError("Raw cache changed")
        return prior
    if not comparison["complete"] or not prepared["complete"]:
        raise ValueError("Source generation incomplete")
    for n, digest in prepared["outputs"].items():
        if a.sha(target/n) != digest:
            raise ValueError("Prepared input changed")
    p = Path(comparison["binding"]["native_path"])
    stat = p.stat()
    if stat.st_size != comparison["binding"]["native_bytes"] or stat.st_mtime_ns != comparison["binding"]["native_mtime_ns"]:
        raise ValueError("Native input signature changed")
    captures = pd.read_parquet(target / "captures.parquet")
    views = pd.read_parquet(target / "views.parquet")
    views = views[views.capture_id.isin(captures.capture_id)].sort_values(["capture_id", "global_index"])
    mapped = np.searchsorted(captures.capture_id.to_numpy(), views.capture_id.to_numpy())
    counts = np.bincount(mapped, minlength=len(captures))
    if not np.array_equal(counts, captures.supported_views.to_numpy()):
        raise ValueError("Incomplete capture membership")
    raw = np.memmap(p, mode="r", dtype=np.float16, shape=(16576564, 4096))
    x = np.zeros((len(captures), 4096), np.float32)
    ids = views.global_index.to_numpy(np.int64)
    invalid = np.zeros(len(captures), bool)
    for start in range(0, len(ids), 1024):
        end = min(start+1024, len(ids))
        feature = raw[ids[start:end]].astype(np.float32)
        norm = np.linalg.norm(feature, axis=1)
        valid = np.isfinite(feature).all(axis=1) & (norm > .5) & (norm < 1.5)
        np.logical_or.at(invalid, mapped[start:end], ~valid)
        feature[~valid] = 0
        np.add.at(x, mapped[start:end], feature)
    x /= counts[:, None]
    digest = hashlib.sha256()
    for start in range(0, len(x), 1024):
        digest.update(x[start:start+1024].tobytes())
    if digest.hexdigest() != comparison["matched_native_capture_mean_sha256"]:
        raise ValueError("Independent gather differs from comparison capture features")
    matched = pd.read_parquet(target / "raw_dino_matched_captures.parquet")
    positions = np.searchsorted(captures.capture_id.to_numpy(), matched.capture_id.to_numpy())
    if not np.array_equal(captures.capture_id.to_numpy()[positions], matched.capture_id.to_numpy()) or invalid[positions].any():
        raise ValueError("Matched capture identities differ")
    x = np.ascontiguousarray(x[positions])
    a.save_array(target / "raw_dino_capture_scores.npy", x)
    # Independently recompute a bounded set of published native readout margins
    # from the reconstructed full training means, under the same frozen folds.
    y, known = a.bit_targets(matched.wsl_poly_bits, len(prepared["class_order"]))
    if not known.all():
        raise ValueError("Unknown POLY labels entered matched comparison")
    xy = matched[["e", "n"]].to_numpy()
    fold, _ = a.spatial_folds(xy, 1000)
    groups = matched.group_id.to_numpy()
    saved = np.load(target / "raw_dino_oof.npy", mmap_mode="r")[comparison["methods_order"].index("raw_dino7b_centroid")]
    maximum = 0.
    checked = 0
    with threadpool_limits(limits=4):
        for f in range(5):
            test = fold == f
            train = a.training_mask(test, groups, xy, 250)
            q = np.flatnonzero(test)[:16]
            if not len(q) or not train.any():
                continue
            pred, valid = a.centroid_scores(x[train], y[train], x[q])
            if not np.array_equal(np.isfinite(pred), np.isfinite(saved[q])):
                raise ValueError("Readout support differs")
            delta = np.abs(pred[:,valid]-saved[q][:,valid])
            maximum = max(maximum, float(delta.max(initial=0)))
            checked += int(delta.size)
    if maximum > 1e-6:
        raise ValueError("Native saved readout margins differ from independent gather")
    array_sha256 = a.sha(target / "raw_dino_capture_scores.npy")
    result = dict(complete=True, restricted=True, binding=binding, rows=len(x), dimensions=4096,
        shape=list(x.shape), dtype=str(x.dtype), sha256=array_sha256,
        matched_captures_sha256=binding["matched_captures_sha256"],
        prepared_sha256=binding["prepared_sha256"],
        row_identity="Exact row order of raw_dino_matched_captures.parquet",
        array_sha256=array_sha256,
        complete_preeligibility_capture_mean_hash_reproduced=True,
        readout_margin_values_checked=checked, maximum_margin_error=maximum,
        feature_scope="Stored native descriptors, mean of identical complete supported canonical views; no post-mean normalization",
        seconds=time.monotonic()-started)
    a.write(target / "RAW_FEATURE_CACHE.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=a.OUT)
    args = parser.parse_args()
    import json
    print(json.dumps(run(args.out), indent=2))
