#!/usr/bin/env python3
"""Place-level comparison of the frozen visual representations with the WSL Zug differentiation.

The unit is the cell (100 / 250 / 500 m squares in EPSG:2056), not the photograph.
Every capture's frozen features (national 2,112 coordinates; raw DINOv3-7B 4,096)
are averaged per cell; every POLY membership is rasterized as an area fraction per
cell; MAP supplies one display label per cell as a sensitivity. Four registered
place-level questions follow, each with spatial, provider and count controls:

  A. boundary sharpness: visual distance of nearby cell pairs across a WSL type
     edge versus within the type, at matched separation, with a block bootstrap
     and a shifted-map null (the same polygons displaced by >= 2 km);
  B. held-out explained variation of cell profiles by WSL membership versus a
     spatial baseline and jointly (1-km blocks, 250-m buffer);
  C. held-out map recovery: fixed centroid readouts per type, AP / AUC and a map
     overlap at a threshold chosen on training folds only; coordinate baseline;
  D. unsupervised structure: clustering of cell profiles without labels, agreement
     with the WSL map against shifted-map and coordinate-only nulls.

AUDIT 2026-11-03 (user, read-only): the held-out cell-level readings (B explained
variation, C map recovery, E exposure strata) are VOID. The 250-m buffer was
evaluated on cell centres (at 250 m it removed no cell), no capture groups were
passed (0.4–0.9 m nearest train/test cameras, 346–465 shared groups per fold), and
row sets / block assignments were built per feature space (666 of 1,566 shared
cells differ). Do not promote these numbers; the per-capture direct test in
`direct_alignment.py` is the result. A corrected cell-level test must aggregate
training cells per fold from captures purged at the camera and group level.

Fit-exposure strata separate cells the national model saw in fitting from cells
it did not. New-capture cells (rolling feature store) are a separate population:
persistence of the place profile and recovery with readouts fitted on existing
cells only. Internal: the WSL prototype is non-public.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import alignment as A
from new_images import WORK, sha, write

SEED = 20261103
OUT = WORK / "spatial_map"
SPACES = {"national": 2112, "raw": 4096}
FAMILIES = {"mapillary_expansion": "mapillary", "mapillary_sequence": "mapillary", "mapillary_pano_ch": "mapillary",
            "mapillary_pano": "mapillary", "google": "google", "apple": "apple", "flickr": "flickr", "commons": "commons"}


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    """JSON-safe copy: NaN / inf become null, numpy scalars become Python scalars."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


# ----------------------------------------------------------------------------- cells
def cell_of(e, n, width):
    return np.floor(np.asarray(e) / width).astype(np.int64), np.floor(np.asarray(n) / width).astype(np.int64)


def cell_key(cx, cy):
    return np.asarray(cx, np.int64) * 100000 + np.asarray(cy, np.int64)


def footprint_cells(union, width):
    """Every cell whose square intersects the study footprint (not only occupied cells)."""
    e0, n0, e1, n1 = union.bounds
    cxs = np.arange(int(np.floor(e0 / width)), int(np.floor(e1 / width)) + 1)
    cys = np.arange(int(np.floor(n0 / width)), int(np.floor(n1 / width)) + 1)
    cx, cy = np.meshgrid(cxs, cys, indexing="ij")
    cx, cy = cx.ravel(), cy.ravel()
    boxes = shapely.box(cx * width, cy * width, (cx + 1) * width, (cy + 1) * width)
    shapely.prepare(union)
    keep = shapely.intersects(union, boxes)
    return pd.DataFrame(dict(cx=cx[keep], cy=cy[keep])), boxes[keep]


def type_fractions(boxes, geometries, width):
    """Area fraction of each type polygon inside each cell square (overlaps preserved)."""
    out = np.zeros((len(boxes), len(geometries)), np.float32)
    for j, geometry in enumerate(geometries):
        shapely.prepare(geometry)
        hit = shapely.intersects(geometry, boxes)
        if hit.any():
            out[hit, j] = shapely.area(shapely.intersection(boxes[hit], geometry)) / (width * width)
    return out


def bits_from_fractions(fractions, threshold):
    bits = np.zeros(len(fractions), np.uint32)
    for j in range(fractions.shape[1]):
        bits[fractions[:, j] >= threshold] |= np.uint32(1 << j)
    return bits


def primary_map_label(centres, map_frame, name_to_code):
    """One display label per cell centre from the non-overlapping MAP layer; -1 outside."""
    labels = np.full(len(centres), -1, np.int64)
    codes = []
    for geometry, name in zip(map_frame.geometry, map_frame["lt"]):
        code = name_to_code.get(name, name)
        if code not in codes:
            codes.append(code)
        shapely.prepare(geometry)
        labels[shapely.covers(geometry, centres)] = codes.index(code)
    return labels, codes


def aggregate(cell_index, n_cells, x):
    """Mean feature per cell through a sparse indicator (no dense cells × captures)."""
    count = np.bincount(cell_index, minlength=n_cells).astype(np.float64)
    m = sp.csr_matrix((np.ones(len(cell_index)), (cell_index, np.arange(len(cell_index)))), shape=(n_cells, len(cell_index)))
    total = m @ np.asarray(x, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total / count[:, None]).astype(np.float32), count


# ----------------------------------------------------------------------------- A. boundary sharpness
def sample_pairs(xy, lower, upper, cap, seed=SEED):
    tree = cKDTree(xy)
    pairs = tree.query_pairs(upper, output_type="ndarray")
    if len(pairs) == 0:
        return pairs
    separation = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    pairs = pairs[(separation >= lower) & (separation < upper)]
    if len(pairs) > cap:
        pairs = pairs[np.random.default_rng(seed).choice(len(pairs), cap, replace=False)]
    return pairs


def pair_ratio(distance, bits_i, bits_j, blocks, n_classes, n_boot=500, seed=SEED):
    """Across-boundary / within-type mean visual distance per type and overall, block bootstrap CI."""
    known = (bits_i != 0) & (bits_j != 0)
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(blocks, return_inverse=True)
    weights = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)[:, inverse].astype(np.float64)
    results = {}

    def ratio(mask_across, mask_within, w=None):
        w = np.ones(len(distance)) if w is None else w
        a, b = (w * mask_across).sum(), (w * mask_within).sum()
        if a == 0 or b == 0:
            return np.nan
        return float(((w * mask_across * distance).sum() / a) / ((w * mask_within * distance).sum() / b))

    def summary(mask_across, mask_within):
        point = ratio(mask_across, mask_within)
        boots = np.array([ratio(mask_across, mask_within, weights[b]) for b in range(n_boot)])
        boots = boots[np.isfinite(boots)]
        return dict(ratio=point, ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if len(boots) > 20 else None,
                    pairs_across=int(mask_across.sum()), pairs_within=int(mask_within.sum()), supported=bool(np.isfinite(point)))

    results["overall"] = summary(known & (bits_i != bits_j), known & (bits_i == bits_j))
    for k in range(n_classes):
        bit = np.uint32(1 << k)
        has_i, has_j = (bits_i & bit) != 0, (bits_j & bit) != 0
        results[k] = summary(known & (has_i != has_j), known & has_i & has_j)
    return results


def shifted_bits(cx, cy, raster, shift):
    """Membership of the cell displaced by `shift` cells; zero where the displaced cell is unknown."""
    keys = cell_key(cx + shift[0], cy + shift[1])
    return raster.reindex(keys).fillna(0).to_numpy().astype(np.uint32)


def shifts(width, minimum_m, extent_m, count, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        dx, dy = rng.integers(-extent_m // width, extent_m // width + 1, size=2)
        if np.hypot(dx, dy) * width >= minimum_m:
            out.append((int(dx), int(dy)))
    return out


# ----------------------------------------------------------------------------- B. explained variation
def ridge_fit(design, target, lam):
    d = np.asarray(design, np.float64)
    g = d.T @ d + lam * np.eye(d.shape[1])
    g[0, 0] -= lam        # intercept unpenalized
    return np.linalg.solve(g, d.T @ np.asarray(target, np.float64))


def r2(actual, predicted, baseline, weights):
    w = np.asarray(weights, np.float64)[:, None]
    res = (w * (actual - predicted) ** 2).sum()
    tot = (w * (actual - baseline) ** 2).sum()
    return float(1 - res / tot) if tot > 0 else np.nan


def spatial_baseline(train_xy, train_x, test_xy, sigma, cutoff):
    tree = cKDTree(train_xy)
    out = np.full((len(test_xy), train_x.shape[1]), np.nan, np.float64)
    for i, neighbours in enumerate(tree.query_ball_point(test_xy, cutoff)):
        if neighbours:
            d = np.linalg.norm(train_xy[neighbours] - test_xy[i], axis=1)
            w = np.exp(-0.5 * (d / sigma) ** 2)
            out[i] = (w[:, None] * train_x[neighbours]).sum(0) / w.sum()
    return out


def explained_variation(x, y, xy, folds, weights, buffer_m=250, sigma=500., cutoff=2000., lam_scale=1e-3):
    rows = []
    for fold in range(5):
        test = folds == fold
        train = A.training_mask(test, np.full(len(xy), -1), xy, buffer_m)
        if test.sum() < 5 or train.sum() < 20:
            rows.append(dict(fold=fold, supported=False, test_cells=int(test.sum()), train_cells=int(train.sum())))
            continue
        lam = lam_scale * train.sum()
        mean = x[train].mean(0)
        design = np.column_stack([np.ones(train.sum()), y[train]])
        beta = ridge_fit(design, x[train] - mean, lam)
        reference = mean + np.column_stack([np.ones(test.sum()), y[test]]) @ beta
        spatial = spatial_baseline(xy[train], x[train], xy[test], sigma, cutoff)
        ok = np.isfinite(spatial).all(1)
        spatial_train = spatial_baseline(xy[train], x[train], xy[train], sigma, cutoff)   # includes self; used only as a regressor
        ok_train = np.isfinite(spatial_train).all(1)
        joint_design = np.column_stack([np.ones(ok_train.sum()), y[train][ok_train], spatial_train[ok_train] - mean])
        gamma = ridge_fit(joint_design, x[train][ok_train] - mean, lam)
        joint = mean + np.column_stack([np.ones(ok.sum()), y[test][ok], spatial[ok] - mean]) @ gamma
        base = np.broadcast_to(mean, (test.sum(), x.shape[1]))
        rows.append(dict(fold=fold, supported=True, test_cells=int(test.sum()), train_cells=int(train.sum()), spatially_covered_test_cells=int(ok.sum()),
                         r2_reference_area=r2(x[test], reference, base, np.ones(test.sum())),
                         r2_reference_capture=r2(x[test], reference, base, weights[test]),
                         r2_spatial_area=r2(x[test][ok], spatial[ok], base[ok], np.ones(ok.sum())),
                         r2_spatial_capture=r2(x[test][ok], spatial[ok], base[ok], weights[test][ok]),
                         r2_joint_area=r2(x[test][ok], joint, base[ok], np.ones(ok.sum())),
                         r2_joint_capture=r2(x[test][ok], joint, base[ok], weights[test][ok])))
    frame = pd.DataFrame(rows)
    good = frame[frame.supported.astype(bool)] if "supported" in frame else frame
    summary = {c: float(good[c].mean()) for c in good.columns if c.startswith("r2_")} if len(good) else {}
    if summary:
        summary["increment_over_spatial_area"] = summary["r2_joint_area"] - summary["r2_spatial_area"]
        summary["increment_over_spatial_capture"] = summary["r2_joint_capture"] - summary["r2_spatial_capture"]
    return frame, dict(summary, supported_folds=int(len(good)), sigma_m=sigma, cutoff_m=cutoff, buffer_m=buffer_m)


# ----------------------------------------------------------------------------- C. map recovery
def best_f1_threshold(y, score):
    order = np.argsort(-score)
    tp = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (k + y.sum())
    i = int(np.argmax(f1))
    return float(score[order][i])


def recovery(x, y, xy, folds, n_classes, buffer_m=250, neighbours=16, test_subset=None):
    """Fixed centroid readouts and baselines on held-out cells; thresholds from training cells only."""
    methods = ["visual_centroid", "prevalence", "coordinate_knn16"]
    oof = {m: np.full(y.shape, np.nan) for m in methods}
    rows, thresholds = [], np.full((5, n_classes), np.nan)
    for fold in range(5):
        test = folds == fold
        if test_subset is not None:
            test &= test_subset
        train = A.training_mask(folds == fold, np.full(len(xy), -1), xy, buffer_m)
        if test_subset is not None:
            idx = np.flatnonzero(train)
            if test.any():
                d, _ = cKDTree(xy[test]).query(xy[idx], k=1)
                train[idx[d < buffer_m]] = False
        if not test.any() or train.sum() < 20:
            continue
        visual, valid = A.centroid_scores(x[train], y[train], x[test])
        in_sample, _ = A.centroid_scores(x[train], y[train], x[train])
        prior = np.broadcast_to(y[train].mean(0), (test.sum(), n_classes)).copy()
        _, nn = cKDTree(xy[train]).query(xy[test], k=min(neighbours, train.sum()))
        geographic = y[train][np.asarray(nn).reshape(test.sum(), -1)].mean(1)
        for method, score in zip(methods, [visual, prior, geographic]):
            score[:, ~valid] = np.nan
            oof[method][test] = score
        for j in range(n_classes):
            if valid[j] and len(np.unique(y[train, j])) == 2:
                thresholds[fold, j] = best_f1_threshold(y[train, j], in_sample[:, j])
            for method, score in zip(methods, [visual, prior, geographic]):
                metric = A.metrics(y[test, j], score[:, j], thresholds[fold, j] if method == "visual_centroid" else .5)
                record = dict(fold=fold, model=method, class_index=j, train_cells=int(train.sum()), test_cells=int(test.sum()),
                              train_positive=int(y[train, j].sum()), test_positive=int(y[test, j].sum()), **metric)
                if method == "visual_centroid" and metric.get("supported") and np.isfinite(thresholds[fold, j]):
                    predicted = score[:, j] >= thresholds[fold, j]
                    actual = y[test, j].astype(bool)
                    inter, union = int((predicted & actual).sum()), int((predicted | actual).sum())
                    record.update(threshold=float(thresholds[fold, j]), iou=inter / union if union else np.nan,
                                  recall=inter / actual.sum() if actual.sum() else np.nan,
                                  precision=inter / predicted.sum() if predicted.sum() else np.nan,
                                  predicted_cells=int(predicted.sum()))
                rows.append(record)
    return pd.DataFrame(rows), oof


def macro(frame, n_classes):
    """Mean over supported folds within type, then over the types supported by every method."""
    supported = frame[frame.supported.astype(bool)]
    per_type = supported.groupby(["model", "class_index"])[["average_precision", "roc_auc"]].mean().reset_index()
    counts = per_type.groupby("class_index").model.nunique()
    shared = sorted(counts[counts == per_type.model.nunique()].index)
    out = {}
    for model, part in per_type[per_type.class_index.isin(shared)].groupby("model"):
        out[model] = dict(average_precision=float(part.average_precision.mean()), roc_auc=float(part.roc_auc.mean()))
    return dict(shared_types=[int(s) for s in shared], values=out)


# ----------------------------------------------------------------------------- D. unsupervised structure
def cluster_profiles(x, ks, seed=SEED):
    labels = {}
    for k in ks:
        if len(x) <= k:
            continue
        labels[f"kmeans_{k}"] = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
    return labels


def leiden_profiles(x, resolutions, k=15, seed=SEED):
    try:
        import igraph as ig
        import leidenalg
    except ImportError:
        return {}
    unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    kk = min(k + 1, len(x))
    tree = cKDTree(unit)
    distance, index = tree.query(unit, k=kk)
    src = np.repeat(np.arange(len(x)), kk - 1)
    dst = index[:, 1:].ravel()
    weight = np.clip(1 - 0.5 * distance[:, 1:].ravel() ** 2, 1e-6, None)    # cosine similarity from unit chord
    graph = ig.Graph(n=len(x), edges=list(zip(src.tolist(), dst.tolist())), directed=False)
    graph.es["weight"] = weight.tolist()
    graph.simplify(combine_edges="max")
    out = {}
    for resolution in resolutions:
        part = leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                        resolution_parameter=resolution, seed=seed)
        out[f"leiden_r{resolution}"] = np.asarray(part.membership)
    return out


def weighted_ami(a, b, weights, cap=50):
    ok = (a >= 0) & (b >= 0)
    if ok.sum() < 5 or len(np.unique(b[ok])) < 2:
        return np.nan, np.nan
    area = float(adjusted_mutual_info_score(b[ok], a[ok]))
    rep = np.repeat(np.arange(ok.sum()), np.minimum(np.asarray(weights)[ok], cap).astype(int))
    capture = float(adjusted_mutual_info_score(b[ok][rep], a[ok][rep])) if len(rep) > 5 else np.nan
    return area, capture


def per_type_best_f1(labels, bits, n_classes):
    out = {}
    known = bits != 0
    for j in range(n_classes):
        actual = ((bits >> np.uint32(j)) & 1).astype(bool) & known
        best = (np.nan, None)
        if actual.sum() == 0:
            out[j] = dict(best_f1=np.nan, cluster=None, cells=0)
            continue
        for c in np.unique(labels[known]):
            member = (labels == c) & known
            inter = (member & actual).sum()
            f1 = 2 * inter / (member.sum() + actual.sum())
            if not np.isfinite(best[0]) or f1 > best[0]:
                best = (float(f1), int(c))
        out[j] = dict(best_f1=best[0], cluster=best[1], cells=int(actual.sum()))
    return out


# ----------------------------------------------------------------------------- figures
def figures(folder, cells, width, spec, oof, labels, map_codes, boundary, space, rows):
    """`rows` are the cell rows that carry profiles in this space; oof and labels align to them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    cx, cy = cells.cx.to_numpy(), cells.cy.to_numpy()
    x0, y0 = cx.min(), cy.min()
    shape = (cy.max() - y0 + 1, cx.max() - x0 + 1)

    def raster(values, fill=np.nan):
        img = np.full(shape, fill, np.float64)
        img[cy - y0, cx - x0] = values
        return img

    def expand(values, fill=np.nan):
        full = np.full(len(cells), fill, np.float64)
        full[rows] = values
        return full

    extent = [x0 * width, (cx.max() + 1) * width, y0 * width, (cy.max() + 1) * width]
    # WSL map and capture counts
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    occupied = cells["count"].to_numpy() > 0
    axes[0].imshow(np.ma.masked_less(raster(cells.map_primary.to_numpy().astype(float), -1), 0), origin="lower", extent=extent, cmap=plt.get_cmap("tab20", max(len(map_codes), 1)), interpolation="nearest")
    axes[0].set_title(f"WSL MAP display label ({len(map_codes)} labels), {width} m cells")
    axes[1].imshow(np.ma.masked_invalid(raster(np.where(occupied, np.log10(np.maximum(cells["count"].to_numpy(), 1)), np.nan))), origin="lower", extent=extent, cmap="viridis", interpolation="nearest")
    axes[1].set_title("log10 captures per cell (existing corpus)")
    axes[2].imshow(np.ma.masked_invalid(raster(np.where(occupied, cells.fit_share.to_numpy(), np.nan))), origin="lower", extent=extent, cmap="magma", interpolation="nearest", vmin=0, vmax=1)
    axes[2].set_title("share of captures exposed to national model fitting")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(folder / "reference_and_support.png", dpi=90); plt.close(fig)
    # POLY small multiples
    n = len(spec["class_order"])
    fig, axes = plt.subplots(3, 5, figsize=(20, 11))
    for j, ax in enumerate(axes.ravel()):
        if j < n:
            ax.imshow(np.ma.masked_invalid(raster(cells[f"frac_{j}"].to_numpy().astype(float))), origin="lower", extent=extent, cmap="Greens", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{spec['class_order'][j]}: {spec['class_names'][spec['class_order'][j]][:38]}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("WSL POLY area fraction per cell (overlapping types kept)")
    fig.tight_layout(); fig.savefig(folder / "poly_fractions.png", dpi=80); plt.close(fig)
    # clusters
    keys = [k for k in labels if k.startswith("kmeans_15")] + [k for k in labels if k.startswith("leiden")]
    if keys:
        fig, axes = plt.subplots(1, len(keys) + 1, figsize=(6 * (len(keys) + 1), 6))
        axes = np.atleast_1d(axes)
        axes[0].imshow(np.ma.masked_less(raster(cells.map_primary.to_numpy().astype(float), -1), 0), origin="lower", extent=extent, cmap=plt.get_cmap("tab20", max(len(map_codes), 1)), interpolation="nearest")
        axes[0].set_title("WSL MAP display label")
        for ax, key in zip(axes[1:], keys):
            lab = expand(labels[key], -1.)
            ax.imshow(np.ma.masked_less(raster(lab, -1), 0), origin="lower", extent=extent, cmap=plt.get_cmap("tab20", int(labels[key].max()) + 1), interpolation="nearest")
            ax.set_title(f"{space}: {key} ({int(labels[key].max()) + 1} groups), no labels used")
        for ax in axes:
            ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout(); fig.savefig(folder / f"clusters_{space}.png", dpi=90); plt.close(fig)
    # held-out score maps per type
    fig, axes = plt.subplots(3, 5, figsize=(20, 11))
    for j, ax in enumerate(axes.ravel()):
        if j < n:
            score = expand(oof["visual_centroid"][:, j])
            ax.imshow(np.ma.masked_invalid(raster(score)), origin="lower", extent=extent, cmap="coolwarm", interpolation="nearest")
            frac = raster(cells[f"frac_{j}"].to_numpy().astype(float))
            ax.contour(np.nan_to_num(frac), levels=[0.5], colors="k", linewidths=0.6, extent=extent, origin="lower")
            b = boundary.get(str(j)) or boundary.get(j) or {}
            ax.set_title(f"{spec['class_order'][j]} held-out centroid score; boundary ratio {b.get('ratio', float('nan')):.2f}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{space}: held-out centroid score per cell (red high) with the WSL type outline (fraction 0.5)")
    fig.tight_layout(); fig.savefig(folder / f"recovery_maps_{space}.png", dpi=80); plt.close(fig)


# ----------------------------------------------------------------------------- main
def load_existing(work):
    existing = work / "alignment"
    captures = pd.read_parquet(existing / "captures.parquet")
    national = np.load(existing / "capture_scores.npy", mmap_mode="r")
    raw_meta = pd.read_parquet(existing / "raw_dino_matched_captures.parquet")
    raw = np.load(existing / "raw_dino_capture_scores.npy", mmap_mode="r")
    position = pd.Index(captures.capture_id).get_indexer(raw_meta.capture_id)
    if np.any(position < 0) or national.shape != (len(captures), 2112) or raw.shape != (len(raw_meta), 4096):
        raise ValueError("Existing feature tables do not align")
    bindings = {name: sha(existing / name) for name in ("captures.parquet", "raw_dino_matched_captures.parquet")}
    bindings.update(capture_scores=json.loads((existing / "PREPARED.json").read_text())["outputs"].get("capture_scores.npy"),
                    raw_cache=json.loads((existing / "RAW_FEATURE_CACHE.json").read_text())["sha256"])
    return captures, national, raw_meta, raw, position, bindings


def load_new(store):
    latest = store / "FEATURES_LATEST.json"
    if not latest.exists():
        return None
    doc = json.loads(latest.read_text())
    if not doc.get("complete_views"):
        return None
    views = pd.read_parquet(store / "views_complete.parquet")
    national = np.load(store / "national_scores.npy")
    raw = np.load(store / "native7b_scores.npy")
    records, nat, rw = [], [], []
    for key, rows in views.groupby("capture_key", sort=True):
        idx = rows.index.to_numpy()
        ok = idx[rows.national_supported.to_numpy().astype(bool)]
        first = rows.iloc[0]
        records.append(dict(capture_key=key, provider=first.provider, source_family=first.source_family, e=first.e, n=first.n,
                            captured_at=first.captured_at, views=len(idx), national_views=len(ok), reused_from=first.reused_from))
        nat.append(national[ok].mean(0) if len(ok) else np.full(2112, np.nan))
        rw.append(raw[idx].mean(0))
    return dict(captures=pd.DataFrame(records), national=np.asarray(nat, np.float32), raw=np.asarray(rw, np.float32),
                receipt=doc.get("receipt_name"), sha=sha(latest))


def run(width, work=WORK, out=OUT, spaces=("national", "raw"), min_count=5, pair_cap=400000, n_shifts=50, n_boot=500, threads=8, store=None):
    started = time.monotonic()
    folder = out / f"w{width}"
    folder.mkdir(parents=True, exist_ok=True)
    reference = json.loads((work / "reference_inventory.json").read_text())
    spec = reference["layers"]["POLY"]
    map_spec = reference["layers"]["MAP"]
    for layer in (spec, map_spec):
        if sha(layer["path"]) != layer["sha256"]:
            raise ValueError("Reference layer changed")
    n_classes = len(spec["class_order"])
    poly = gpd.read_file(spec["path"]).to_crs(2056).dissolve("lt").geometry
    geometries = [poly.loc[c] for c in spec["class_order"]]
    map_frame = gpd.read_file(map_spec["path"]).to_crs(2056)
    name_to_code = {v: k for k, v in spec["class_names"].items()}
    union = gpd.read_file(work / "study_area_union_2056.geojson").to_crs(2056).geometry.union_all()
    captures, national_all, raw_meta, raw_all, raw_position, bindings = load_existing(work)
    # cells over the whole footprint; occupied cells carry profiles
    cells, boxes = footprint_cells(union, width)
    fractions = type_fractions(boxes, geometries, width)
    centres = shapely.points((cells.cx + 0.5) * width, (cells.cy + 0.5) * width)
    map_primary, map_codes = primary_map_label(centres, map_frame, name_to_code)
    cells["e"], cells["n"] = (cells.cx + 0.5) * width, (cells.cy + 0.5) * width
    for j in range(n_classes):
        cells[f"frac_{j}"] = fractions[:, j]
    cells["bits_50"] = bits_from_fractions(fractions, 0.5)
    cells["bits_any"] = bits_from_fractions(fractions, 1e-6)
    cells["map_primary"] = map_primary
    cells["key"] = cell_key(cells.cx, cells.cy)
    raster = pd.Series(cells.bits_50.to_numpy(), index=cells.key.to_numpy())
    # existing captures -> cells
    cx, cy = cell_of(captures.e, captures.n, width)
    keys = cell_key(cx, cy)
    cell_index = pd.Index(cells.key).get_indexer(keys)
    inside = cell_index >= 0
    captures = captures[inside].reset_index(drop=True)
    cell_index = cell_index[inside]
    family = captures.source.map(FAMILIES).fillna("other").to_numpy()
    count = np.bincount(cell_index, minlength=len(cells)).astype(np.int64)
    cells["count"] = count
    cells["groups"] = pd.Series(captures.group_id.to_numpy()).groupby(cell_index).nunique().reindex(range(len(cells))).fillna(0).astype(int).to_numpy()
    for fam in ("mapillary", "google", "apple", "flickr", "commons", "other"):
        cells[f"share_{fam}"] = np.where(count > 0, np.bincount(cell_index, weights=(family == fam), minlength=len(cells)) / np.maximum(count, 1), np.nan)
    cells["fit_share"] = np.where(count > 0, np.bincount(cell_index, weights=(captures.model_fit_exposure.to_numpy() == "fit"), minlength=len(cells)) / np.maximum(count, 1), np.nan)
    occupied = count >= 1
    profiles = {}
    with threadpool_limits(limits=threads):
        nat = np.asarray(national_all, np.float32)[inside]
        profiles["national"], _ = aggregate(cell_index, len(cells), nat)
        del nat
        raw_pos = pd.Index(captures.capture_id).get_indexer(raw_meta.capture_id)
        has_raw = raw_pos >= 0
        raw_cell = cell_index[raw_pos[has_raw]]
        raw_x = np.asarray(raw_all, np.float32)[has_raw]
        profiles["raw"], raw_count = aggregate(raw_cell, len(cells), raw_x)
        del raw_x
    cells["raw_count"] = raw_count.astype(int)
    cells.to_parquet(folder / "cells.parquet", index=False)
    results = dict(width=width, min_count=min_count, cells_in_footprint=int(len(cells)), occupied_cells=int(occupied.sum()),
                   cells_at_min_count=int((count >= min_count).sum()), captures_in_footprint=int(len(captures)),
                   poly_known_cells_50=int((cells.bits_50 != 0).sum()), map_labelled_cells=int((map_primary >= 0).sum()),
                   map_codes=map_codes, class_order=spec["class_order"], class_names=spec["class_names"], spaces={})
    shift_list = shifts(width, 2000, 6000, n_shifts)
    new = load_new(store) if store else None
    for space in spaces:
        x_all = profiles[space]
        use = (count >= min_count) & np.isfinite(x_all).all(1) if space == "national" else (raw_count >= min_count) & np.isfinite(x_all).all(1)
        idx = np.flatnonzero(use)
        x = x_all[idx]
        xy = cells.loc[idx, ["e", "n"]].to_numpy(np.float64)
        bits = cells.bits_50.to_numpy()[idx].astype(np.uint32)
        y, known = A.bit_targets(bits, n_classes)
        weights = (count if space == "national" else raw_count)[idx].astype(np.float64)
        blocks = cell_key(*cell_of(xy[:, 0], xy[:, 1], 1000))
        folds, _ = A.spatial_folds(xy, 1000)
        fit_share = cells.fit_share.to_numpy()[idx]
        space_result = dict(cells=int(len(idx)), known_cells=int(known.sum()), blocks_1km=int(len(np.unique(blocks))))
        np.save(folder / f"profiles_{space}.npy", x, allow_pickle=False)
        pd.DataFrame(dict(cell_row=idx, fold=folds, block=blocks)).to_parquet(folder / f"cells_{space}_used.parquet", index=False)
        # A. boundary sharpness
        pairs = sample_pairs(xy, width, 3 * width, pair_cap)
        if len(pairs):
            d = np.linalg.norm(x[pairs[:, 0]].astype(np.float64) - x[pairs[:, 1]].astype(np.float64), axis=1)
            observed = pair_ratio(d, bits[pairs[:, 0]], bits[pairs[:, 1]], blocks[pairs[:, 0]], n_classes, n_boot)
            null_overall, null_types = [], {k: [] for k in range(n_classes)}
            cxs, cys = cells.cx.to_numpy()[idx], cells.cy.to_numpy()[idx]
            for shift in shift_list:
                sb = shifted_bits(cxs, cys, raster, shift)
                r = pair_ratio(d, sb[pairs[:, 0]], sb[pairs[:, 1]], blocks[pairs[:, 0]], n_classes, n_boot=0)
                null_overall.append(r["overall"]["ratio"])
                for k in range(n_classes):
                    null_types[k].append(r[k]["ratio"])
            null_overall = np.array(null_overall, float)

            def null_summary(values):
                values = np.asarray(values, float)
                values = values[np.isfinite(values)]
                if len(values) < 10:
                    return dict(supported=False, shifts=int(len(values)))
                return dict(supported=True, shifts=int(len(values)), mean=float(values.mean()), p2_5=float(np.percentile(values, 2.5)), p97_5=float(np.percentile(values, 97.5)))

            boundary = {"overall": dict(observed["overall"], null=null_summary(null_overall),
                                        observed_above_null_fraction=float((null_overall[np.isfinite(null_overall)] < observed["overall"]["ratio"]).mean()) if np.isfinite(null_overall).any() else None)}
            for k in range(n_classes):
                nt = np.asarray(null_types[k], float)
                boundary[str(k)] = dict(observed[k], null=null_summary(nt),
                                        observed_above_null_fraction=float((nt[np.isfinite(nt)] < observed[k]["ratio"]).mean()) if np.isfinite(nt).any() and np.isfinite(observed[k]["ratio"]) else None)
            # count-matched sensitivity: both cells with >= 2*min_count captures
            heavy = (weights[pairs[:, 0]] >= 2 * min_count) & (weights[pairs[:, 1]] >= 2 * min_count)
            if heavy.sum() > 100:
                hv = pair_ratio(d[heavy], bits[pairs[heavy, 0]], bits[pairs[heavy, 1]], blocks[pairs[heavy, 0]], n_classes, n_boot=0)
                boundary["overall"]["count_matched_ratio"] = hv["overall"]["ratio"]
                boundary["overall"]["count_matched_pairs"] = int(heavy.sum())
            boundary["definition"] = dict(separation_m=[width, 3 * width], pairs=int(len(pairs)), distance="Euclidean between cell mean profiles in the native space",
                                          null=f"{len(shift_list)} displacements of the WSL map by >= 2 km (same polygons, other places)", bootstrap="1-km blocks of the first cell, 500 resamples")
            space_result["boundary"] = boundary
        # B. explained variation (known cells only)
        ev_frame, ev_summary = explained_variation(x[known], y[known], xy[known], folds[known], weights[known])
        ev_frame.to_parquet(folder / f"explained_variation_{space}.parquet", index=False)
        space_result["explained_variation"] = ev_summary
        # C. map recovery
        rec_frame, oof = recovery(x[known], y[known], xy[known], folds[known], n_classes)
        rec_frame["code"] = [spec["class_order"][j] for j in rec_frame.class_index]
        rec_frame.to_parquet(folder / f"recovery_{space}.parquet", index=False)
        oof_full = {m: np.full((len(idx), n_classes), np.nan) for m in oof}
        for m in oof:
            oof_full[m][known] = oof[m]
        np.save(folder / f"oof_{space}_visual_centroid.npy", oof_full["visual_centroid"], allow_pickle=False)
        space_result["recovery"] = dict(macro=macro(rec_frame, n_classes),
                                        per_type={spec["class_order"][j]: dict(
                                            average_precision=float(part[part.model == "visual_centroid"].average_precision.mean()),
                                            roc_auc=float(part[part.model == "visual_centroid"].roc_auc.mean()),
                                            coordinate_average_precision=float(part[part.model == "coordinate_knn16"].average_precision.mean()),
                                            prevalence=float(part[part.model == "prevalence"].average_precision.mean()),
                                            iou=float(part[part.model == "visual_centroid"].iou.mean()) if "iou" in part else None,
                                            recall=float(part[part.model == "visual_centroid"].recall.mean()) if "recall" in part else None,
                                            supported_folds=int(part[part.model == "visual_centroid"].supported.sum()),
                                            test_positive_cells=int(part[part.model == "visual_centroid"].test_positive.sum()))
                                            for j, part in rec_frame[rec_frame.supported.astype(bool)].groupby("class_index")})
        # E. exposure strata: held-out metrics on cells with no fitting exposure vs some
        strata = {}
        for name, mask in (("unexposed_cells", fit_share[known] == 0), ("exposed_cells", fit_share[known] > 0)):
            if mask.sum() >= 20:
                part, _ = recovery(x[known], y[known], xy[known], folds[known], n_classes, test_subset=mask)
                strata[name] = dict(cells=int(mask.sum()), macro=macro(part, n_classes))
        space_result["exposure_strata"] = strata
        # D. unsupervised structure
        labels = cluster_profiles(x, (5, 10, 15, 25))
        labels.update(leiden_profiles(x, (0.5, 1.0, 2.0)))
        coord_labels = cluster_profiles(xy, (15,))
        map_cat = cells.map_primary.to_numpy()[idx]
        set_cat = pd.factorize(pd.Series(bits))[0]
        set_cat[bits == 0] = -1
        agreement = {}
        for key, lab in labels.items():
            a_area, a_capture = weighted_ami(lab, map_cat, weights)
            s_area, _ = weighted_ami(lab, set_cat, weights)
            c_area, _ = weighted_ami(lab, coord_labels["kmeans_15"], weights)
            null = []
            cxs, cys = cells.cx.to_numpy()[idx], cells.cy.to_numpy()[idx]
            for shift in shift_list[:25]:
                sb = shifted_bits(cxs, cys, raster, shift)
                sc = pd.factorize(pd.Series(sb))[0]
                sc[sb == 0] = -1
                null.append(weighted_ami(lab, sc, weights)[0])
            null = np.asarray(null, float)
            null = null[np.isfinite(null)]
            agreement[key] = dict(groups=int(lab.max()) + 1, ami_map_area=a_area, ami_map_capture=a_capture, ami_label_set_area=s_area,
                                  ami_with_coordinate_kmeans15=c_area,
                                  null_label_set_ami=dict(mean=float(null.mean()), p97_5=float(np.percentile(null, 97.5))) if len(null) >= 5 else None,
                                  per_type_best_f1={spec["class_order"][j]: v for j, v in per_type_best_f1(lab, bits, n_classes).items()})
        g_area, _ = weighted_ami(coord_labels["kmeans_15"], map_cat, weights)
        gs_area, _ = weighted_ami(coord_labels["kmeans_15"], set_cat, weights)
        agreement["coordinate_only_kmeans_15"] = dict(groups=15, ami_map_area=g_area, ami_label_set_area=gs_area)
        pd.DataFrame(dict(cell_row=idx, **labels, coordinate_kmeans_15=coord_labels["kmeans_15"])).to_parquet(folder / f"clusters_{space}.parquet", index=False)
        space_result["agreement"] = agreement
        # F. new-capture population
        if new is not None:
            ncx, ncy = cell_of(new["captures"].e, new["captures"].n, width)
            nidx = pd.Index(cells.key).get_indexer(cell_key(ncx, ncy))
            ok = nidx >= 0
            nx_all = new[space][ok]
            good = np.isfinite(nx_all).all(1)
            nprof, ncount = aggregate(nidx[ok][good], len(cells), nx_all[good])
            persistence = []
            both = np.flatnonzero((ncount >= 1) & use)
            if len(both):
                row_of = {int(i): r for r, i in enumerate(idx)}
                ex = np.stack([x[row_of[int(i)]] for i in both]).astype(np.float64)
                nw = nprof[both].astype(np.float64)
                cos = (ex * nw).sum(1) / (np.linalg.norm(ex, axis=1) * np.linalg.norm(nw, axis=1))
                rng = np.random.default_rng(SEED)
                tree = cKDTree(xy)
                null_cos = []
                for r, i in enumerate(both):
                    far = tree.query_ball_point(cells.loc[i, ["e", "n"]].to_numpy(float), 2000)
                    far = [f for f in far if np.linalg.norm(xy[f] - cells.loc[i, ["e", "n"]].to_numpy(float)) >= 500]
                    if far:
                        f = rng.choice(far)
                        null_cos.append(float(x[f].astype(np.float64) @ nw[r] / (np.linalg.norm(x[f]) * np.linalg.norm(nw[r]))))
                null_cos = np.asarray(null_cos)
                persistence = dict(cells_with_both=int(len(both)), median_cosine_same_cell=float(np.median(cos)),
                                   median_cosine_other_cell_500_2000m=float(np.median(null_cos)) if len(null_cos) else None,
                                   fraction_same_above_null_p95=float((cos > np.percentile(null_cos, 95)).mean()) if len(null_cos) else None)
            # recovery of new cells with readouts fitted on existing cells (250 m purge around new cells)
            ncells = np.flatnonzero(ncount >= 1)
            nbits = cells.bits_50.to_numpy()[ncells].astype(np.uint32)
            ny, nknown = A.bit_targets(nbits, n_classes)
            nxy = cells.loc[ncells, ["e", "n"]].to_numpy(np.float64)
            new_rows = []
            if nknown.sum() >= 10:
                train = known.copy()
                d, _ = cKDTree(nxy[nknown]).query(xy, k=1)
                train &= d >= 250
                visual, valid = A.centroid_scores(x[train], y[train], nprof[ncells][nknown])
                _, nn = cKDTree(xy[train]).query(nxy[nknown], k=min(16, train.sum()))
                geographic = y[train][np.asarray(nn).reshape(nknown.sum(), -1)].mean(1)
                for j in range(n_classes):
                    for method, score in (("visual_centroid", visual), ("coordinate_knn16", geographic)):
                        s = score[:, j] if valid[j] else np.full(nknown.sum(), np.nan)
                        new_rows.append(dict(model=method, class_index=j, code=spec["class_order"][j], **A.metrics(ny[nknown, j], s, 0 if method == "visual_centroid" else .5)))
            new_frame = pd.DataFrame(new_rows)
            if len(new_frame):
                new_frame.to_parquet(folder / f"new_recovery_{space}.parquet", index=False)
            space_result["new_captures"] = dict(new_captures_in_footprint=int(ok.sum()), new_cells=int((ncount >= 1).sum()), new_known_cells=int(nknown.sum()),
                                                persistence=persistence,
                                                recovery_macro=macro(new_frame.assign(fold=0), n_classes) if len(new_frame) else None,
                                                feature_store=new["receipt"], feature_store_sha256=new["sha"])
        results["spaces"][space] = space_result
        figures(folder / "figures", cells, width, spec, oof_full, labels, map_codes, space_result.get("boundary", {}), space, idx)
    results.update(bindings=dict(existing=bindings, reference=dict(poly=spec["sha256"], map=map_spec["sha256"]), code_sha256=sha(__file__), alignment_sha256=sha(A.__file__)),
                   shifts=shift_list, seconds=time.monotonic() - started, created_utc=now(), restricted=True,
                   limitations=["Cell membership uses area fraction >= 0.5 of the POLY type; all overlapping memberships are kept; map-only or uncovered cells are unknown, never negatives.",
                                "Cell profiles average captures of unequal number, provider and date; count-matched sensitivities and provider shares are reported, not corrected.",
                                "The national model saw most existing captures in fitting; exposure strata separate cells by that share but do not remove backbone pretraining exposure.",
                                "Readouts are fixed centroid margins; thresholds for map overlap come from training folds only. AP/AUC rank cells; IoU/recall describe map overlap at that threshold.",
                                "Distinct 1-km blocks do not guarantee independent capture campaigns.",
                                "New-capture cells are a separate, growing population; their numbers are development material until the tranche is bound."])
    results = clean(results)
    write(folder / "SPATIAL_MAP.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[500, 250, 100])
    parser.add_argument("--spaces", nargs="+", default=["national", "raw"])
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--store", type=Path, default=WORK / "features")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for width in args.widths:
        result = run(width, spaces=tuple(args.spaces), min_count=args.min_count, threads=args.threads, store=args.store, out=args.out)
        print(json.dumps({k: v for k, v in result.items() if k in ("width", "occupied_cells", "cells_at_min_count", "seconds")}), flush=True)
        for space, r in result["spaces"].items():
            print(space, "boundary overall", json.dumps(r.get("boundary", {}).get("overall"), default=str)[:400])
            print(space, "explained", json.dumps(r.get("explained_variation"), default=str)[:400])
            print(space, "recovery macro", json.dumps(r["recovery"]["macro"], default=str)[:400])
            print(space, "agreement kmeans_15", json.dumps(r["agreement"].get("kmeans_15"), default=str)[:300])
