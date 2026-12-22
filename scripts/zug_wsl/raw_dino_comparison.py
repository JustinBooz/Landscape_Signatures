#!/usr/bin/env python3
"""Matched raw DINOv3-7B vs national2112 exploratory Zug readout.

Existing frozen descriptors only. One fixed primary scaffold: 1km blocks,
five folds, shared acquisition-group purge, 250m camera exclusion buffer.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

import alignment as a


def run(out=a.OUT, threads=4):
    started = time.monotonic()
    target = out / "alignment"
    prepared = a.read(target / "PREPARED.json")
    native = a.ROOT / "graph_pipeline/outputs_v2_7b"
    path = native / "embeddings_normed.mmap"
    shape = a.read(native / "embeddings_normed_shape.json")
    if shape != dict(shape=[16576564, 4096], dtype="float16", complete=True):
        raise ValueError("Unexpected native7B descriptor generation")
    stat = path.stat()
    if stat.st_size != 16576564*4096*2:
        raise ValueError("Native7B descriptor byte count changed")
    binding = dict(code_sha256=a.sha(__file__), helper_sha256=a.sha(a.__file__),
        prepared_sha256=a.sha(target / "PREPARED.json"), native_shape_sha256=a.sha(native / "embeddings_normed_shape.json"),
        native_path=str(path.resolve()), native_bytes=stat.st_size, native_mtime_ns=stat.st_mtime_ns,
        block_m=1000, buffer_m=250, folds=5, seed=20261102, native_dimensions=4096)
    receipt = target / "RAW_DINO_COMPARISON.json"
    if receipt.exists():
        previous = a.read(receipt)
        if previous["binding"] != binding:
            raise ValueError("Comparison binding changed; use a new generation")
        for name, digest in previous["outputs"].items():
            if a.sha(target / name) != digest:
                raise ValueError("Comparison output changed")
        return previous
    for name, digest in prepared["outputs"].items():
        if a.sha(target / name) != digest:
            raise ValueError("Prepared national features changed")
    captures = pd.read_parquet(target / "captures.parquet")
    views = pd.read_parquet(target / "views.parquet")
    views = views[views.capture_id.isin(captures.capture_id)].copy()
    views = views.sort_values(["capture_id", "global_index"]).reset_index(drop=True)
    ids = views.global_index.to_numpy(np.int64)
    source = pq.read_table(native / "manifest.parquet", columns=["global_index", "image_uid"],
                           filters=[("global_index", "in", ids.tolist())]).to_pandas()
    identity = views[["global_index", "image_uid"]].merge(source, on="global_index", suffixes=("", "_native"), validate="1:1")
    if len(identity) != len(views) or not (identity.image_uid == identity.image_uid_native).all():
        raise ValueError("Native7B identities differ from national2112 views")
    raw = np.memmap(path, dtype="float16", shape=tuple(shape["shape"]), mode="r")
    x = np.zeros((len(captures), 4096), np.float32)
    invalid = np.zeros(len(captures), bool)
    mapped = np.searchsorted(captures.capture_id.to_numpy(), views.capture_id.to_numpy())
    if not np.array_equal(captures.capture_id.to_numpy()[mapped], views.capture_id.to_numpy()):
        raise ValueError("Capture feature mapping failed")
    count = np.bincount(mapped, minlength=len(captures))
    if not np.array_equal(count, captures.supported_views.to_numpy()):
        raise ValueError("Matched native features must use all supported views")
    for start in range(0, len(views), 1024):
        end = min(start+1024, len(views))
        feature = raw[ids[start:end]].astype(np.float32)
        norms = np.linalg.norm(feature, axis=1)
        valid = np.isfinite(feature).all(axis=1) & (norms > .5) & (norms < 1.5)
        np.logical_or.at(invalid, mapped[start:end], ~valid)
        # No new normalization: this is the stored native normalized geometry.
        feature[~valid] = 0
        np.add.at(x, mapped[start:end], feature)
    x /= count[:, None]
    native_selected_digest = __import__("hashlib").sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    y, known = a.bit_targets(captures.wsl_poly_bits, len(prepared["class_order"]))
    eligible = known & ~invalid
    selected = captures.loc[eligible].reset_index(drop=True)
    x = x[eligible]
    y = y[eligible]
    national = np.load(target / "capture_scores.npy", mmap_mode="r")[eligible]
    xy = selected[["e", "n"]].to_numpy()
    groups = selected.group_id.to_numpy()
    sources = selected.source.to_numpy()
    families = np.array(["mapillary" if s.startswith("mapillary") else s for s in sources])
    fold, blocks = a.spatial_folds(xy, 1000)
    methods = ["national2112_centroid", "raw_dino7b_centroid", "prevalence", "source_frequency", "provider_family_frequency", "coordinate_knn16"]
    predictions = {name: np.full(y.shape, np.nan, np.float32) for name in methods}
    rows, audit = [], []
    with threadpool_limits(limits=threads):
        for f in range(5):
            test = fold == f
            train = a.training_mask(test, groups, xy, 250)
            if not test.any() or not train.any():
                continue
            readouts = a.fold_predict(national, y, xy, sources, train, test)
            readouts["national2112_centroid"] = readouts.pop("visual_centroid")
            readouts["raw_dino7b_centroid"], _ = a.centroid_scores(x[train], y[train], x[test])
            family = readouts["prevalence"].copy()
            for name in np.unique(families[test]):
                same = train & (families == name)
                if same.any():
                    family[families[test] == name] = y[same].mean(axis=0)
            family[:, ~np.isfinite(readouts["prevalence"][0])] = np.nan
            readouts["provider_family_frequency"] = family
            for name, value in readouts.items():
                predictions[name][test] = value
                for j, code in enumerate(prepared["class_order"]):
                    for cohort, selected_test in [("all", np.ones(test.sum(), bool)),
                            ("axis_fit_exposed", selected.capture_track.to_numpy()[test] == 0),
                            ("not_axis_fit", selected.capture_track.to_numpy()[test] != 0)]:
                        yy = y[test, j][selected_test]
                        score = value[:, j][selected_test]
                        rows.append(dict(fold=f, model=name, code=code, cohort=cohort,
                            training_positive=int(y[train,j].sum()), training_negative=int(train.sum()-y[train,j].sum()),
                            test_positive=int(yy.sum()), test_negative=int(len(yy)-yy.sum()),
                            **a.metrics(yy, score, 0 if "centroid" in name else .5)))
            audit.append(dict(fold=f, train=int(train.sum()), test=int(test.sum()),
                training_blocks=int(len(np.unique(blocks[train]))), test_blocks=int(len(np.unique(blocks[test]))),
                purged=int((~test).sum()-train.sum()), shared_groups=int(len(np.intersect1d(groups[train & (groups>=0)], groups[test & (groups>=0)])))))
    table = pd.DataFrame(rows)
    table.to_parquet(target / "raw_dino_fold_metrics.parquet", index=False)
    selected.to_parquet(target / "raw_dino_matched_captures.parquet", index=False)
    a.save_array(target / "raw_dino_oof.npy", np.stack([predictions[n] for n in methods]))
    summaries = []
    for (model, cohort), part in table[table.supported].groupby(["model", "cohort"]):
        by_class = part.groupby("code")[["average_precision", "roc_auc", "balanced_accuracy"]].mean()
        summaries.append(dict(model=model, cohort=cohort, supported_classes=len(by_class),
            supported_class_folds=len(part), macro_average_precision=float(by_class.average_precision.mean()),
            macro_roc_auc=float(by_class.roc_auc.mean()), macro_balanced_accuracy=float(by_class.balanced_accuracy.mean())))
    names = ["raw_dino_fold_metrics.parquet", "raw_dino_matched_captures.parquet", "raw_dino_oof.npy"]
    result = dict(complete=True, restricted=True, binding=binding, capture_count=len(selected),
        unsupported_native_captures=int(invalid.sum()), unknown_label_captures=int((~known).sum()),
        matched_native_capture_mean_sha256=native_selected_digest, summary=summaries, folds=audit,
        methods_order=methods, model_fit_exposure=selected.model_fit_exposure.value_counts().to_dict(),
        native_geometry="All4096 stored L2-normalized nativeDINOv3-7B coordinates, averaged over the identical supported canonicalviews used by national2112; no renormalization after averaging.",
        source_baseline="source_frequency keeps original corpus sources, including Mapillary collection arms; provider_family_frequency pools those arms asMapillary.",
        scope="Conditional frozen-representation exploratory linear-centroid readout. The original visual encoder, dictionaries and axes are unchanged. New acquisition images are never read.",
        limitations=["The five diagnostic folds do not erase earlier representation fitting exposure; fit/nonfit results refer to axis fitting only.",
                     "The fixed 1km/250m scaffold is local spatial interpolation sensitivity, not established independent geographic transfer.",
                     "Simple readout success/failure does not establish optimal recoverability; coordinate and source baselines are separate comparisons.",
                     "Full native descriptor file is bound by size andmtime; this bounded job verifies selectedUIDs and hashes extracted capturefeatures rather than rehashing136GB."],
        seconds=time.monotonic()-started, outputs={n: a.sha(target/n) for n in names})
    a.write(receipt, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=a.OUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    import json
    print(json.dumps(run(args.out, args.threads), indent=2))
