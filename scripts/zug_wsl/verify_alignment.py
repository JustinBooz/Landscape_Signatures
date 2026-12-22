#!/usr/bin/env python3
"""Read-back audit and restricted interpretation of existing Zug comparisons."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

import alignment as a


def independent_fold(xy, width):
    cells = np.floor(xy/width).astype(np.int64)
    keys = sorted(set(map(tuple, cells)))
    order = sorted(keys, key=lambda c: hashlib.sha256(f"20261102:{c[0]}:{c[1]}".encode()).digest())
    assignment = {key: rank % 5 for rank, key in enumerate(order)}
    return np.array([assignment[tuple(c)] for c in cells])


def run(out=a.OUT):
    target = out/"alignment"
    prepared = a.read(target/"PREPARED.json")
    probe = a.read(target/"PROBE.json")
    raw = a.read(target/"RAW_DINO_COMPARISON.json")
    for receipt in (prepared, raw):
        for name, digest in receipt["outputs"].items():
            if a.sha(target/name) != digest:
                raise ValueError(f"Changed output: {name}")
    for name, key in [("metrics.parquet", "metrics_sha256"), ("fold_metrics.parquet", "fold_metrics_sha256"), ("fold_audit.json", "fold_audit_sha256")]:
        if a.sha(target/name) != probe[key]:
            raise ValueError(f"Changed probe output: {name}")
    if prepared["binding"]["code_sha256"] != a.sha(a.__file__) or raw["binding"]["helper_sha256"] != a.sha(a.__file__):
        raise ValueError("Source identity mismatch")
    captures = pd.read_parquet(target/"captures.parquet")
    matched = pd.read_parquet(target/"raw_dino_matched_captures.parquet")
    known = captures.wsl_poly_bits.to_numpy() != 0
    if not np.array_equal(captures.loc[known, "capture_id"].to_numpy(), matched.capture_id.to_numpy()):
        raise ValueError("Raw and national primary comparison populations differ")
    if captures.capture_id.duplicated().any() or matched.capture_id.duplicated().any():
        raise ValueError("Repeated captures")
    xy = matched[["e", "n"]].to_numpy()
    groups = matched.group_id.to_numpy()
    y = ((matched.wsl_poly_bits.to_numpy(np.uint64)[:,None] >> np.arange(15, dtype=np.uint64)) & 1).astype(np.uint8)
    audits = []
    for width in (500, 1000, 2000):
        folds = independent_fold(xy, width)
        for buffer in ([0] if width == 500 else [0, 250]):
            for f in range(5):
                test = folds == f
                held = set(groups[test & (groups >= 0)])
                train = (~test) & np.array([g < 0 or g not in held for g in groups])
                ix = np.flatnonzero(train)
                distance = cKDTree(xy[test]).query(xy[ix])[0]
                train[ix[distance < buffer]] = False
                minimum = float(cKDTree(xy[test]).query(xy[train])[0].min())
                shared = len(set(groups[train & (groups >= 0)]) & held)
                source = [r for r in a.read(target/"fold_audit.json") if r["block_m"] == width and r["buffer_m"] == buffer and r["fold"] == f][0]
                if shared or minimum+1e-9 < buffer or source["training_captures"] != int(train.sum()) or abs(source["minimum_train_test_distance_m"]-minimum) > 1e-7:
                    raise ValueError("Independent split audit disagrees")
                audits.append(dict(block_m=width, buffer_m=buffer, fold=f, training_captures=int(train.sum()),
                    test_captures=int(test.sum()), shared_groups=shared, minimum_distance_m=minimum))
    folds = independent_fold(xy, 1000)
    saved = np.load(target/"raw_dino_oof.npy", mmap_mode="r")
    national_full_precision = np.load(target/"oof_1000m_buffer250m.npy", mmap_mode="r")[0]
    metrics = pd.read_parquet(target/"raw_dino_fold_metrics.parquet")
    maximum_delta = 0.
    maximum_national_storage_delta = 0.
    checks = 0
    for model_idx, model in enumerate(raw["methods_order"]):
        for f in range(5):
            test = folds == f
            for j, code in enumerate(prepared["class_order"]):
                row = metrics[(metrics.model == model) & (metrics.fold == f) & (metrics.code == code) & (metrics.cohort == "all")].iloc[0]
                value = saved[model_idx, test, j]
                if model == "national2112_centroid":
                    precise = national_full_precision[test, j]
                    if not np.array_equal(np.isfinite(value), np.isfinite(precise)) or not np.allclose(value, precise, rtol=1e-7, atol=1e-8, equal_nan=True):
                        raise ValueError("Matched national comparison differs from original full-precision predictions")
                    if row.supported:
                        ok = np.isfinite(value)
                        maximum_national_storage_delta = max(maximum_national_storage_delta,
                            abs(average_precision_score(y[test,j][ok], value[ok])-row.average_precision))
                    value = precise
                valid = np.isfinite(value)
                label = y[test, j][valid]
                supported = len(np.unique(label)) == 2
                if supported != row.supported:
                    raise ValueError("Metric support differs")
                if supported:
                    maximum_delta = max(maximum_delta, abs(average_precision_score(label,value[valid])-row.average_precision), abs(roc_auc_score(label,value[valid])-row.roc_auc))
                    checks += 2
    # Published table was computed from float64 margins; OOF is float32. Ties
    # can differ very slightly on storage; retain measured discrepancy.
    if maximum_delta > 1e-4:
        raise ValueError("Metric read-back exceeds float32 storage tolerance")
    perclass = pd.read_parquet(target/"fold_metrics.parquet")
    perclass = perclass[(perclass.block_m == 1000) & (perclass.buffer_m == 250) & (perclass.model == "visual_centroid")]
    support = perclass.groupby("code").agg(supported_folds=("supported", "sum"), positive_captures=("test_positive", "sum")).reset_index()
    cache = a.read(target/"RAW_FEATURE_CACHE.json") if (target/"RAW_FEATURE_CACHE.json").exists() else None
    result = dict(complete=True, restricted=True,
        input_hashes={n: a.sha(target/n) for n in ["PREPARED.json", "PROBE.json", "RAW_DINO_COMPARISON.json"]},
        verifier_sha256=a.sha(__file__), matched_captures=len(matched), observed_supported_captures=len(captures),
        unknown_POLY_captures_excluded=int((~known).sum()),
        primary="Five 1km geographic-block folds, acquisition-group purge and250m camera buffer; foldwise metrics then equal average across supported classes",
        supported_classes=14, class_support=support.to_dict("records"),
        findings=["Both the frozen national2112 profile and rawDINOv3-7B descriptor discriminate WSL membership above prevalence and source-only baselines with this simple readout.",
                  "RawDINO7B has higher macro average precision than national2112 in this bounded comparison. Neither simple visual readout beats the coordinate-neighbour baseline on average precision.",
                  "The evidence supports visual association with14 evaluable WSL types, not complete recovery of15 types, optimal recoverability, independently established spatial transfer or exact boundary detection.",
                  "a2 has133 observed positive captures but no supported primary folds after spatial/acquisition exclusions; i1 andi3 support fewer thanfive folds. More images at the same locations would not necessarily repair that limitation.",
                  "The camera's polygon membership is a reference label, not a verified label of everything visible in the photograph. Original POLY overlaps are retained; unlabelled gaps are excluded.",
                  "This baseline uses existing corpus data, some of which fitted the representation. Readout folds do not erase that prior exposure. Newly acquired development photographs and a later frozen final cohort are separate."],
        primary_results=[r for r in raw["summary"] if r["cohort"] == "all"],
        axis_fit_exposure_captures=prepared["model_fit_exposure_captures"],
        dictionary_fit_views=prepared["dictionary_exposure_views"].get("dictionary_fit", 0),
        independently_reconstructed_fold_audits=audits,
        all_shared_groups_zero=True,
        primary_minimum_train_test_camera_distance_m=min(r["minimum_distance_m"] for r in audits if r["block_m"] == 1000 and r["buffer_m"] == 250),
        independently_recomputed_metrics=checks, max_metric_float32_storage_delta=maximum_delta,
        national_oof_AP_float32_quantization_delta=maximum_national_storage_delta,
        national_metric_verification="Uses original float64 national OOF array, whose exact predictions match the float32 matched comparison within storage tolerance. Float32 quantization can merge nearly tied margins and slightly alter AP; the original metrics are unchanged.",
        raw_feature_cache_verified=bool(cache and cache["complete"]),
        raw_feature_cache_margin_error=None if cache is None else cache["maximum_margin_error"],
        limitations=["No confidence intervals or semantic validation are claimed by this initial exploratory screen.",
                     "Raw scores use all coordinates of each original geometry; no latent-dimension truncation, whitening or queryGPS enters visual features.",
                     "Dataset source arms and provider family are both shown as confounding baselines; geographic predictions from the separate national location model are not used.",
                     "Storage integrity is as stated in the bound preparation/descriptor receipts; fullmulti-terabyte upstream files were not rehashed by this bounded probe."])
    a.write(target/"FINDINGS.json", result)
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({k:v for k,v in result.items() if k not in ["independently_reconstructed_fold_audits", "primary_results", "class_support"]}, indent=2))
