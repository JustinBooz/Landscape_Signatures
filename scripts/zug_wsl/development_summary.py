#!/usr/bin/env python3
"""Development-only new-image readouts from matched existing frozen features.

Uses existing 1km fold membership, held-fold dependence-group purge, and 250m
camera separation including the new development cameras. Known shared sequence
groups are also purged. No new labels tune features, thresholds, or folds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

import alignment as A
from inventory import membership_bits
from new_images import WORK, sha, write


def checked_outputs(root, receipt):
    doc = json.loads((root/receipt).read_text())
    if not doc.get("complete"):
        raise ValueError(f"Incomplete prerequisite: {receipt}")
    for name, digest in doc["outputs"].items():
        if sha(root/name) != digest:
            raise ValueError(f"Changed prerequisite: {name}")
    return doc


def run(args):
    started = time.monotonic()
    cohort, existing = args.cohort, args.work/"alignment"
    national_receipt = checked_outputs(cohort, "NATIONAL_COMPLETE.json")
    native_receipt = checked_outputs(cohort, "NATIVE7B_COMPLETE.json")
    existing_receipt = checked_outputs(existing, "PREPARED.json")
    raw_receipt = checked_outputs(existing, "RAW_DINO_COMPARISON.json")
    raw_cache = json.loads((existing/"RAW_FEATURE_CACHE.json").read_text())
    cache_path = existing/"raw_dino_capture_scores.npy"
    if (not raw_cache.get("complete")
            or sha(cache_path) != raw_cache["sha256"]
            or raw_cache["matched_captures_sha256"] != sha(existing/"raw_dino_matched_captures.parquet")
            or raw_cache["prepared_sha256"] != sha(existing/"PREPARED.json")
            or raw_cache["binding"]["comparison_sha256"] != sha(existing/"RAW_DINO_COMPARISON.json")):
        raise ValueError("Existing raw feature cache changed")
    prepared_path = cohort/"PREPARED.json"
    prepared = json.loads(prepared_path.read_text())
    if national_receipt["prepared_sha256"] != sha(prepared_path) or native_receipt["binding"]["prepared_sha256"] != sha(prepared_path):
        raise ValueError("New encoders used different cohorts")
    meta = pd.DataFrame(prepared["views"])
    nat = pd.read_parquet(cohort/"national_views.parquet")
    native = pd.read_parquet(cohort/"native7b_views.parquet")
    if not nat.view_key.is_unique or not native.view_key.is_unique or set(nat.view_key) != set(meta.view_key) or set(native.view_key) != set(meta.view_key):
        raise ValueError("New feature view identities differ")
    ni = nat.set_index("view_key").index.get_indexer(meta.view_key)
    ri = native.set_index("view_key").index.get_indexer(meta.view_key)
    new_national = np.load(cohort/"national_scores.npy")[ni]
    new_raw = np.load(cohort/"native7b_scores.npy")[ri]
    supported = nat.iloc[ni].status.to_numpy() == "complete"
    if (new_national.shape != (len(meta), 2112) or new_raw.shape != (len(meta), 4096)
            or not np.isfinite(new_raw).all() or not np.isfinite(new_national[supported]).all()):
        raise ValueError("New feature dimensions or finite support differ")
    records, qnational, qraw = [], [], []
    for key, rows in meta.groupby("capture_key", sort=True):
        indexes = rows.index.to_numpy()
        use = indexes[supported[indexes]]
        first = rows.iloc[0]
        if rows[["e", "n"]].drop_duplicates().shape[0] != 1:
            raise ValueError("New capture has conflicting camera coordinates")
        records.append(dict(capture_key=key, provider=first.provider, e=first.e, n=first.n,
                            sequence_id=first.sequence_id, supplied_views=len(indexes), supported_views=len(use),
                            novelty=first.novelty, role="development"))
        qnational.append(new_national[use].mean(0) if len(use) else np.full(2112, np.nan))
        qraw.append(new_raw[use].mean(0) if len(use) else np.full(4096, np.nan))
    query = pd.DataFrame(records)
    qnational, qraw = np.asarray(qnational), np.asarray(qraw)
    reference = json.loads((args.work/"reference_inventory.json").read_text())
    spec = reference["layers"]["POLY"]
    if sha(spec["path"]) != spec["sha256"]:
        raise ValueError("Reference polygons changed")
    geom = gpd.read_file(spec["path"]).to_crs(2056).dissolve("lt").geometry
    query["wsl_poly_bits"] = membership_bits(shapely.points(query.e, query.n), [geom.loc[c] for c in spec["class_order"]])
    qy, known = A.bit_targets(query.wsl_poly_bits, len(spec["class_order"]))
    query["poly_label_known"] = known
    caps = pd.read_parquet(existing/"raw_dino_matched_captures.parquet")
    canonical = pd.read_parquet(existing/"captures.parquet")
    positions = pd.Index(canonical.capture_id).get_indexer(caps.capture_id)
    if np.any(positions < 0):
        raise ValueError("Existing matched capture identities differ")
    xnational = np.load(existing/"capture_scores.npy", mmap_mode="r")[positions]
    xraw = np.load(cache_path, mmap_mode="r")
    if (xraw.shape != (len(caps), 4096) or list(xraw.shape) != raw_cache["shape"]
            or str(xraw.dtype) != raw_cache["dtype"]
            or xnational.shape != (len(caps), 2112)
            or not np.isfinite(xraw).all() or not np.isfinite(xnational).all()):
        raise ValueError("Existing feature shape, dtype or finite support differs")
    y, all_known = A.bit_targets(caps.wsl_poly_bits, len(spec["class_order"]))
    if not all_known.all():
        raise ValueError("Existing matched cohort contains unknown labels")
    xy = caps[["e", "n"]].to_numpy()
    qxy = query[["e", "n"]].to_numpy()
    folds, blocks = A.spatial_folds(xy, 1000)
    grid = np.floor(xy/1000).astype(np.int64)
    fold_map = {tuple(cell): int(fold) for cell, fold in zip(grid, folds)}
    query["fold"] = [fold_map.get(tuple(cell), -1) for cell in np.floor(qxy/1000).astype(np.int64)]
    # Join known raw sequences to the release dependence groups, including groups
    # whose particular matched capture falls beyond this local study footprint.
    sequences = sorted(set(str(s) for s in query.sequence_id if s is not None and str(s) not in ("", "nan")))
    capfile = A.RELEASE/"captures_partition.parquet"
    canonical_query_keys = ["apple:"+key.split(":",1)[1].split("_",1)[0] if key.startswith("apple:") else key
                            for key in query.capture_key]
    identity_overlap = pq.read_table(capfile, columns=["capture_key", "group_id"],
                                    filters=[("capture_key", "in", canonical_query_keys)]).to_pandas()
    if len(identity_overlap):
        raise ValueError("A supposedly new development capture already occurs in the national release registry")
    relation = pq.read_table(capfile, columns=["capture_key", "sequence_id", "group_id"],
                             filters=[("sequence_id", "in", sequences)]).to_pandas() if sequences else pd.DataFrame(columns=["capture_key", "sequence_id", "group_id"])
    relation = relation[relation.capture_key.str.startswith("mapillary:") & (relation.group_id >= 0)]
    purge_groups = relation.group_id.to_numpy(np.int64)
    groups = caps.group_id.to_numpy()
    families = np.asarray(["mapillary" if s.startswith("mapillary") else s for s in caps.source])
    valid_query = known & (query.supported_views.to_numpy()>0) & (query.fold.to_numpy()>=0)
    methods = ["national2112_centroid", "raw_dino7b_centroid", "prevalence", "provider_family_frequency", "coordinate_knn16"]
    predictions = {m: np.full(qy.shape, np.nan) for m in methods}
    rows, audits = [], []
    with threadpool_limits(limits=args.threads):
        for fold in range(5):
            test = folds == fold
            qt = valid_query & (query.fold.to_numpy()==fold)
            if not qt.any():
                continue
            train = A.training_mask(test, groups, xy, 250)
            train &= ~np.isin(groups, purge_groups)
            idx = np.flatnonzero(train)
            distance = cKDTree(qxy[qt]).query(xy[idx], k=1)[0]
            train[idx[distance<250]] = False
            if not train.any():
                continue
            visual, supported_classes = A.centroid_scores(xnational[train], y[train], qnational[qt])
            native_score, _ = A.centroid_scores(xraw[train], y[train], qraw[qt])
            prior = np.broadcast_to(y[train].mean(0), (qt.sum(), y.shape[1])).copy()
            source = prior.copy()
            for provider in query.loc[qt, "provider"].unique():
                same = train & (families==provider)
                if same.any():
                    source[query.loc[qt, "provider"].to_numpy()==provider] = y[same].mean(0)
            _, nn = cKDTree(xy[train]).query(qxy[qt], k=min(16, train.sum()))
            geographic = y[train][np.asarray(nn).reshape(qt.sum(), -1)].mean(1)
            values = dict(zip(methods, [visual, native_score, prior, source, geographic]))
            for method, score in values.items():
                score[:, ~supported_classes] = np.nan
                predictions[method][qt] = score
                for j, code in enumerate(spec["class_order"]):
                    rows.append(dict(fold=fold, model=method, code=code,
                                     training_positive=int(y[train,j].sum()), training_negative=int(train.sum()-y[train,j].sum()),
                                     test_positive=int(qy[qt,j].sum()), test_negative=int(qt.sum()-qy[qt,j].sum()),
                                     **A.metrics(qy[qt,j], score[:,j], 0 if "centroid" in method else .5)))
            audits.append(dict(fold=fold, training_captures=int(train.sum()), query_captures=int(qt.sum()),
                               purged_existing_captures=int((~test).sum()-train.sum()),
                               minimum_new_train_camera_distance_m=float(cKDTree(xy[train]).query(qxy[qt],k=1)[0].min()),
                               shared_known_new_sequence_groups=int(len(np.intersect1d(groups[train],purge_groups)))))
    long = []
    for qi, q in query.iterrows():
        for j, code in enumerate(spec["class_order"]):
            long.append(dict(capture_key=q.capture_key, fold=int(q.fold), code=code, name=spec["class_names"][code],
                             recorded_membership=bool(qy[qi,j]) if known[qi] else None,
                             **{m: float(p[qi,j]) if np.isfinite(p[qi,j]) else None for m,p in predictions.items()}))
    target = cohort/"comparison"
    target.mkdir(exist_ok=True)
    query.to_parquet(target/"query_captures.parquet", index=False)
    relation.to_parquet(target/"sequence_group_matches.parquet", index=False)
    pd.DataFrame(long).to_parquet(target/"class_readouts.parquet", index=False)
    pd.DataFrame(rows).to_parquet(target/"fold_metrics.parquet", index=False)
    receipt = dict(complete=True, restricted=True, role="development_only", query_captures=len(query),
                   evaluated_query_captures=int(valid_query.sum()), unlabelled_queries=int((~known).sum()),
                   unsupported_profile_queries=int((query.supported_views==0).sum()),
                   outside_existing_fold_grid_queries=int((query.fold<0).sum()),
                   class_order=spec["class_order"], source_sequence_matches=len(relation),
                   exact_existing_capture_overlap=0,
                   known_new_sequence_groups=int(len(np.unique(purge_groups))), folds=audits,
                   encoder_compatibility=national_receipt["compatibility"],
                   bindings={"code_sha256":sha(__file__), "prepared_sha256":sha(prepared_path),
                             "existing_prepared_sha256":sha(existing/"PREPARED.json"),
                             "raw_feature_cache_sha256":sha(existing/"RAW_FEATURE_CACHE.json"),
                             "national_complete_sha256":sha(cohort/"NATIONAL_COMPLETE.json"),
                             "native_complete_sha256":sha(cohort/"NATIVE7B_COMPLETE.json")},
                   sequence_registry=dict(path=str(capfile), bytes=capfile.stat().st_size, mtime_ns=capfile.stat().st_mtime_ns),
                   outputs={n:sha(target/n) for n in ("query_captures.parquet", "class_readouts.parquet", "fold_metrics.parquet", "sequence_group_matches.parquet")},
                   limitations=["Small development cohort from currently downloaded captures; not the completed acquisition population or a blind final test.",
                                "National2112 CPU numerical drift is measured on one earlier original and is not an error bound.",
                                "Known provider sequences and existing groups are purged; unrecorded repeat visits and cross-provider duplicates remain unresolved.",
                                "The existing representation may have earlier geography/pretraining exposure. Only external-label readout fitting is held out here.",
                                "Per-fold class metrics require both labels; sparse unsupported comparisons are retained without a headline macro claim.",
                                "Centroid margins have model-specific scales; compare within each method, never their absolute sizes across models."],
                   seconds=time.monotonic()-started)
    write(target/"DEVELOPMENT_COMPARISON.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--cohort", type=Path, default=WORK/"new_images/development001")
    parser.add_argument("--threads", type=int, default=4)
    print(json.dumps(run(parser.parse_args()), indent=2))
