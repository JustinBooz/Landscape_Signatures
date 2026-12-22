#!/usr/bin/env python3
"""Exploratory WSL-type readout of the exact region maps and axes shown on the Zug page.

This uses only frozen visual artifacts and the existing multi-label WSL membership
join. It asks whether the displayed K20/K500 map identities and first eight axes
rank WSL memberships at held-out camera locations. The map itself was fitted
before this readout and includes visual information from the existing corpus;
the test holds out WSL labels, not the construction of the visual map.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

# The established Zug comparison module imports its sibling by a script-local name.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scripts.zug_wsl import alignment as A
from scripts.zug_wsl.direct_alignment import paired_bootstrap_foldmean

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "v2_data/zug_wsl_20261102"
ALIGN = WORK / "alignment"
CITY = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_city_core_v2_20260928/production/50m/zug/window_00"
OUT = WORK / "region_axis_readout"
METHODS = ("full_visual_profile", "axes_1_to_8", "regions_20", "regions_500", "nearby_16", "prevalence")


def region_at_cameras(e: np.ndarray, n: np.ndarray, lattice, cuts, k: int) -> np.ndarray:
    w, h = int(lattice["W"]), int(lattice["H"])
    col = np.floor((e - float(lattice["x0"])) / float(lattice["cell"])).astype(int)
    row = np.floor((n - float(lattice["y0"])) / float(lattice["cell"])).astype(int)
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    cell_id = row * w + col
    index = np.full(w * h, -1, dtype=np.int32)
    cut = int(np.flatnonzero(cuts["K"] == k)[0])
    index[cuts["cells"]] = cuts["labels"][cut]
    result = np.full(len(e), -1, dtype=np.int32)
    result[inside] = index[cell_id[inside]]
    return result


def region_scores(region_train, y_train, region_test, k):
    """WSL membership frequency within a visual region; empty regions use prior."""
    count = np.bincount(region_train, minlength=k)
    sums = np.zeros((k, y_train.shape[1]), dtype=np.float64)
    np.add.at(sums, region_train, y_train)
    prior = y_train.mean(axis=0)
    frequency = np.repeat(prior[None, :], k, axis=0)
    nonempty = count > 0
    frequency[nonempty] = sums[nonempty] / count[nonempty, None]
    return frequency[region_test], int((count == 0).sum())


def run():
    receipt = json.loads((ALIGN / "PREPARED.json").read_text())
    caps = pd.read_parquet(ALIGN / "captures.parquet")
    known = caps.wsl_poly_known.to_numpy(dtype=bool)
    caps = caps.loc[known].reset_index(drop=True)
    raw_index = np.flatnonzero(known)
    lattice = np.load(CITY / "lattice.npz")
    cuts = np.load(CITY / "n00020_labels.npz")
    r20 = region_at_cameras(caps.e.to_numpy(), caps.n.to_numpy(), lattice, cuts, 20)
    r500 = region_at_cameras(caps.e.to_numpy(), caps.n.to_numpy(), lattice, cuts, 500)
    assert np.array_equal(r20 >= 0, r500 >= 0)
    in_frame = r20 >= 0
    caps = caps.loc[in_frame].reset_index(drop=True)
    raw_index = raw_index[in_frame]
    r20, r500 = r20[in_frame], r500[in_frame]
    assert len(caps) > 100_000 and (r20 < 20).all() and (r500 < 500).all()
    bits = caps.wsl_poly_bits.to_numpy(dtype=np.uint32)
    codes = receipt["class_order"]
    y = ((bits[:, None] >> np.arange(len(codes), dtype=np.uint32)) & 1).astype(np.uint8)
    scores = np.load(ALIGN / "capture_scores.npy", mmap_mode="r")
    profile = np.asarray(scores[raw_index], dtype=np.float32)
    axes = profile[:, :8].astype(np.float64)
    assert np.isfinite(profile).all() and len(caps) == len(axes)
    xy = caps[["e", "n"]].to_numpy(dtype=np.float64)
    groups = caps.group_id.to_numpy(dtype=np.int64)
    folds, block_id = A.spatial_folds(xy, 1000)
    predicted = {name: np.full((len(caps), len(codes)), np.nan, dtype=np.float32) for name in METHODS}
    audit, fold_rows = [], []
    with threadpool_limits(limits=4):
        for fold in range(5):
            test = folds == fold
            train = A.training_mask(test, groups, xy, 250)
            assert train.any() and test.any()
            distance = cKDTree(xy[test]).query(xy[train], k=1)[0]
            assert distance.min() >= 250
            # Standardise axes on training locations only. These eight are the
            # displayed leading directions, not a selected WSL-optimised subset.
            mu = axes[train].mean(axis=0)
            sd = axes[train].std(axis=0)
            assert (sd > 0).all()
            axis_train = (axes[train] - mu) / sd
            axis_test = (axes[test] - mu) / sd
            axis_score, valid = A.centroid_scores(axis_train, y[train], axis_test)
            profile_score, profile_valid = A.centroid_scores(profile[train], y[train], profile[test])
            assert np.array_equal(valid, profile_valid)
            pred = {
                "full_visual_profile": profile_score,
                "axes_1_to_8": axis_score,
                "regions_20": region_scores(r20[train], y[train], r20[test], 20)[0],
                "regions_500": region_scores(r500[train], y[train], r500[test], 500)[0],
                "prevalence": np.broadcast_to(y[train].mean(axis=0), (test.sum(), len(codes))),
            }
            _, nearest = cKDTree(xy[train]).query(xy[test], k=16)
            pred["nearby_16"] = y[train][nearest].mean(axis=1)
            for name, value in pred.items():
                value = np.asarray(value, dtype=np.float32).copy()
                value[:, ~valid] = np.nan
                predicted[name][test] = value
                for j, code in enumerate(codes):
                    yy = y[test, j]
                    if not valid[j] or yy.min() == yy.max():
                        ap = auc = np.nan
                    else:
                        ap = average_precision_score(yy, value[:, j])
                        auc = roc_auc_score(yy, value[:, j])
                    fold_rows.append(dict(fold=fold, code=code, method=name,
                                          test=int(test.sum()), positives=int(yy.sum()),
                                          train_positives=int(y[train, j].sum()),
                                          average_precision=ap, roc_auc=auc))
            audit.append(dict(fold=fold, train=int(train.sum()), test=int(test.sum()),
                              minimum_separation_m=float(distance.min()),
                              shared_known_groups=int(np.intersect1d(groups[train & (groups >= 0)], groups[test & (groups >= 0)]).size),
                              unseen_regions_20=region_scores(r20[train], y[train], r20[test], 20)[1],
                              unseen_regions_500=region_scores(r500[train], y[train], r500[test], 500)[1],
                              test_share_in_unseen_regions_20=float(np.mean(~np.isin(r20[test], r20[train]))),
                              test_share_in_unseen_regions_500=float(np.mean(~np.isin(r500[test], r500[train])))))
    table = pd.DataFrame(fold_rows)
    summary = (table.dropna(subset=["average_precision"]).groupby(["code", "method"])
               .agg(folds=("fold", "size"), positives=("positives", "sum"),
                    average_precision=("average_precision", "mean"), roc_auc=("roc_auc", "mean"))
               .reset_index())
    macro = (summary.groupby("method").agg(types=("code", "size"),
              average_precision=("average_precision", "mean"), roc_auc=("roc_auc", "mean"))
             .reset_index())
    _, pairs = paired_bootstrap_foldmean(
        predicted, y, block_id, folds, list(METHODS),
        [(m, "nearby_16") for m in METHODS if m not in ("nearby_16", "prevalence")],
        n_boot=200)
    pairs["code"] = pairs.class_index.map(dict(enumerate(codes)))
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT / "fold_metrics.parquet", index=False)
    summary.to_parquet(OUT / "type_metrics.parquet", index=False)
    pairs.to_parquet(OUT / "paired_uncertainty.parquet", index=False)
    result = dict(status="exploratory, not independent visual-map validation",
                  question="Can displayed visual regions or first eight axes rank overlapping WSL types at held-out camera locations?",
                  population="existing photographs inside the central 15 km Zug region-map frame and at least one WSL POLY type",
                  captures=len(caps), regions=[20, 500], axes="first eight displayed national directions",
                  folds="five 1 km geographic folds; known group purge; 250 m camera separation",
                  uncertainty="200 paired 1 km block resamples within folds; exploratory intervals",
                  methods=list(METHODS), macro=macro.to_dict("records"), audit=audit,
                  limitations=["The 20/500 region maps were fitted using the existing photograph corpus including some tested photos; only WSL labels are held out.",
                               "Region labels are map-estimated at camera coordinates, not direct region classifications of held-out photographs.",
                               "The first eight directions are a displayed subset, not a complete test of all 2,112 axes.",
                               "A mapped WSL type at a camera coordinate need not be visible in its photograph.",
                               "Average precision measures ranking among photographed locations, not percentage of WSL map recovered."],
                  inputs={"prepared_sha256":A.sha(ALIGN / "PREPARED.json"),
                          "captures_sha256":A.sha(ALIGN / "captures.parquet"),
                          "scores_sha256":A.sha(ALIGN / "capture_scores.npy"),
                          "region_labels_sha256":A.sha(CITY / "n00020_labels.npz")},
                  code_sha256=A.sha(__file__))
    A.write(OUT / "READOUT.json", result)
    print(macro.to_string(index=False))
    print(summary[summary.code.isin(["s2", "s4", "w1"])].to_string(index=False))
    print(pairs[pairs.code.isin(["s2", "s4", "w1"])].to_string(index=False))
    return result


if __name__ == "__main__":
    run()
