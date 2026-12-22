#!/usr/bin/env python3
"""Restricted, exploratory WSL Zug probes of already frozen visual features.

The native model and its training data are unchanged. `prepare` gathers exact
existing-corpus rows; `probe` fits only simple external-label diagnostic readouts.
Newly acquired images are never read here. No first-membership label collapse.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "v2_data/zug_wsl_20261102"
RELEASE = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007")
TILES = Path("/media/jubooz/EXTERNAL_2/national_image_structure_20261014")
MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
DIM = 2112
TRACKS = ["fit", "selection", "calibration", "test"]
STRATA = ["verified_sequence", "pair_only", "parent_only", "image_fallback"]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def save_array(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, value, allow_pickle=False)
    tmp.replace(path)


def bit_targets(bits, classes):
    """Each bit is its own label. Zero memberships are unknown, never negatives."""
    bits = np.asarray(bits, np.uint64)
    if np.any(bits >> np.uint64(classes)):
        raise ValueError("Membership contains unknown class bits")
    return ((bits[:, None] >> np.arange(classes, dtype=np.uint64)) & 1).astype(np.uint8), bits != 0


def dictionary_exposure(views):
    """Reconstruct s36's exact frame-level seed-20260902 five-km split."""
    p = ROOT / "graph_pipeline/outputs_v2_vitl/region_axes/gather/frames.parquet"
    fr = pq.read_table(p, columns=["uid", "stem", "row", "block5km"]).to_pandas()
    if fr.duplicated(["stem", "row"]).any():
        raise ValueError("Dictionary fitting-frame original row is not unique")
    unique = np.unique(fr.block5km.to_numpy())
    held = np.random.default_rng(20260902).choice(unique, size=max(1, int(len(unique) * .05)), replace=False)
    role = np.where(np.isin(fr.block5km, held), "dictionary_stopping_eval", "dictionary_fit")
    mapping = { (s, int(r)): (u, v) for s, r, u, v in zip(fr.stem, fr.row, fr.uid, role) }
    roles = []
    for row in views.itertuples(index=False):
        match = mapping.get((Path(row.embedding_file).stem, int(row.row_index_in_file)))
        if match is None:
            roles.append("not_in_dictionary_fit_panel")
        else:
            if match[0] != f"{row.sample_key}::{row.image_type}":
                raise ValueError("Dictionary original-row identity disagrees with historical sample key")
            roles.append(match[1])
    return np.array(roles), dict(
        path=str(p), sha256=sha(p), frame_count=len(fr),
        training_frames=int((role == "dictionary_fit").sum()),
        evaluation_frames=int((role == "dictionary_stopping_eval").sum()),
        method="Exact embedding-file stem and row join, crosschecked sample_key::image_type; s36_region_sae.py split_rows: sorted unique block5km; default_rng(20260902), fraction .05")


def prepare(out=OUT, release=RELEASE, tiles=TILES):
    started = time.monotonic()
    target = out / "alignment"
    target.mkdir(parents=True, exist_ok=True)
    reference = read(out / "reference_inventory.json")
    for layer in reference["layers"].values():
        if sha(layer["path"]) != layer["sha256"]:
            raise ValueError("WSL reference changed since inventory")
    binding = dict(model=MODEL, code_sha256=sha(__file__), inventory_sha256=sha(out / "corpus_inventory.parquet"),
                   reference_sha256=sha(out / "reference_inventory.json"),
                   study_area_sha256=sha(out / "study_area.gpkg"),
                   score_receipt_sha256=sha(release / "release/scores.json"),
                   tiles_receipt_sha256=sha(tiles / "TILES.json"),
                   views_sha256=sha(release / "views.parquet"),
                   source_metadata_sha256=sha(tiles / "metadata.parquet"))
    receipt = target / "PREPARED.json"
    if receipt.exists():
        previous = read(receipt)
        if previous["binding"] != binding:
            raise ValueError("Preparation input changed; use a new output generation")
        if not all(sha(target / n) == digest for n, digest in previous["outputs"].items()):
            raise ValueError("Prepared output changed")
        return previous
    score_receipt = read(release / "release/scores.json")
    if score_receipt["model"] != MODEL or score_receipt["axes"] != DIM:
        raise ValueError("Wrong national model")
    ingest = read(tiles / "INGEST_COMPLETE.json")
    if not ingest["complete"] or ingest["binding"]["model"] != MODEL:
        raise ValueError("Tile ingestion was not completed for this model")
    if ingest["binding"]["metadata_sha256"] != binding["source_metadata_sha256"]:
        raise ValueError("Tile metadata changed since verified ingestion")
    inventory = pd.read_parquet(out / "corpus_inventory.parquet").sort_values("global_index").reset_index(drop=True)
    if not inventory.global_index.is_unique:
        raise ValueError("Inventory repeats corpus rows")
    # Select from canonical release coordinates, including captures whose older
    # pair-anchor position missed the original inventory's footprint.
    import geopandas as gpd
    import shapely
    from inventory import membership_bits
    reference = read(out / "reference_inventory.json")
    xmin, ymin, xmax, ymax = reference["study_domain_bounds_lv95"]
    columns = ["global_index", "capture_id", "group_id", "capture_track", "n_usable", "usable_bits",
               "n_views_capture", "capture_e", "capture_n", "source_code", "identity_stratum", "development_only"]
    views = pq.read_table(release / "views.parquet", columns=columns,
        filters=[("capture_e", ">=", xmin), ("capture_e", "<=", xmax),
                 ("capture_n", ">=", ymin), ("capture_n", "<=", ymax)]).to_pandas()
    domain = gpd.read_file(out / "study_area.gpkg").to_crs(2056).geometry.union_all()
    shapely.prepare(domain)
    views = views.loc[shapely.covers(domain, shapely.points(views.capture_e, views.capture_n))].copy()
    ids = np.union1d(inventory.global_index.to_numpy(np.int64), views.global_index.to_numpy(np.int64))
    # Exact original UID agreement is required across 7B inventory and ViT-L release.
    manifest = pq.read_table(ROOT / "graph_pipeline/outputs_v2_vitl/manifest.parquet",
                             columns=["global_index", "image_uid", "source", "sample_key", "image_type", "lv95_easting", "lv95_northing", "embedding_file", "row_index_in_file"],
                             filters=[("global_index", "in", ids.tolist())]).to_pandas()
    check = inventory[["global_index", "image_uid"]].merge(manifest, on="global_index", suffixes=("", "_vitl"), validate="1:1")
    if len(check) != len(inventory) or not (check.image_uid == check.image_uid_vitl).all():
        raise ValueError("Inventory and frozen feature identities disagree")
    added_by_canonical = int((~views.global_index.isin(inventory.global_index)).sum())
    views = manifest.merge(views, on="global_index", how="inner", validate="1:1")
    views = views.sort_values("global_index").reset_index(drop=True)
    views["model_fit_exposure"] = [TRACKS[int(v)] for v in views.capture_track]
    views["dictionary_exposure"], dictionary = dictionary_exposure(views)
    all_ids = pq.read_table(tiles / "metadata.parquet", columns=["global_index"]).column(0).to_numpy()
    positions = np.searchsorted(all_ids, views.global_index.to_numpy())
    if np.any(positions >= len(all_ids)) or not np.array_equal(all_ids[positions], views.global_index.to_numpy()):
        raise ValueError("A supported view is missing from the complete score tiles")
    feature = np.full((len(views), DIM), np.nan, np.float16)
    assigned = np.zeros(len(views), np.uint8)
    touched = []
    for rec in read(tiles / "TILES.json"):
        use = np.flatnonzero((positions >= rec["start_row"]) & (positions < rec["start_row"] + rec["rows"]))
        if not len(use):
            continue
        p = tiles / "tiles" / f"{rec['tile']:05d}.npy"
        if p.stat().st_size != rec["bytes"]:
            raise ValueError("Stored tile size changed")
        x = np.load(p, mmap_mode="r")
        if x.shape != (rec["rows"], DIM) or x.dtype != np.float16:
            raise ValueError("Unexpected score tile shape or precision")
        feature[use] = x[positions[use] - rec["start_row"]]
        assigned[use] += 1
        touched.append(dict(tile=rec["tile"], rows=len(use), historical_full_sha256=rec["sha256"],
                            current_mtime_ns=p.stat().st_mtime_ns))
    if not (assigned == 1).all() or not np.isfinite(feature).all():
        raise ValueError("Missing, duplicate or nonfinite gathered visual scores")
    # Capture coordinates can repair historical sequence-pair anchors. Rejoin
    # polygons there; do not OR labels from inconsistent historical positions.
    poly = reference["layers"]["POLY"]
    geometry = gpd.read_file(poly["path"]).to_crs(2056).dissolve(by="lt").geometry
    capture_rows = []
    means = []
    excluded = dict(incomplete_capture=0, canonical_coordinate_outside_domain=0, missing_coordinate=0)
    for capture_id, v in views.groupby("capture_id", sort=True):
        for col in ["group_id", "capture_track", "n_views_capture", "capture_e", "capture_n", "identity_stratum"]:
            if v[col].nunique(dropna=False) != 1:
                raise ValueError(f"Frozen capture {capture_id} has inconsistent {col}")
        a = v.iloc[0]
        if len(v) != int(a.n_views_capture):
            excluded["incomplete_capture"] += 1
            continue
        if not np.isfinite([a.capture_e, a.capture_n]).all():
            excluded["missing_coordinate"] += 1
            continue
        if not domain.covers(shapely.Point(a.capture_e, a.capture_n)):
            excluded["canonical_coordinate_outside_domain"] += 1
            continue
        capture_rows.append(dict(capture_id=int(capture_id), group_id=int(a.group_id),
            capture_track=int(a.capture_track), source=str(a.source), source_code=int(a.source_code),
            identity_stratum=int(a.identity_stratum), e=float(a.capture_e), n=float(a.capture_n),
            supported_views=len(v), mean_retained_cells=float(v.n_usable.mean()),
            model_fit_exposure=TRACKS[int(a.capture_track)],
            any_dictionary_fit=bool((v.dictionary_exposure == "dictionary_fit").any()),
            any_dictionary_stopping_eval=bool((v.dictionary_exposure == "dictionary_stopping_eval").any()),
            historical_coordinate_max_shift_m=float(np.hypot(v.lv95_easting-a.capture_e, v.lv95_northing-a.capture_n).max())))
        means.append(feature[v.index].mean(axis=0, dtype=np.float32))
    captures = pd.DataFrame(capture_rows)
    if not len(captures):
        raise ValueError("No complete supported capture inside canonical study domain")
    captures["wsl_poly_bits"] = membership_bits(shapely.points(captures.e, captures.n), [geometry.loc[c] for c in poly["class_order"]])
    captures["wsl_poly_known"] = captures.wsl_poly_bits != 0
    views.to_parquet(target / "views.parquet", index=False)
    captures.to_parquet(target / "captures.parquet", index=False)
    save_array(target / "capture_scores.npy", np.stack(means))
    result = dict(complete=True, restricted=True, created_utc=datetime.now(timezone.utc).isoformat(), binding=binding,
        inventory_rows=len(inventory), supported_selected_views=len(views), capture_count=len(captures),
        views_added_by_canonical_coordinate_selection=added_by_canonical,
        poly_known_captures=int(captures.wsl_poly_known.sum()), excluded_captures=excluded,
        model_fit_exposure_views=views.model_fit_exposure.value_counts().to_dict(),
        model_fit_exposure_captures=captures.model_fit_exposure.value_counts().to_dict(),
        dictionary_exposure_views=views.dictionary_exposure.value_counts().to_dict(), dictionary=dictionary,
        known_identity_captures={STRATA[int(k)]: int(v) for k, v in captures.identity_stratum.value_counts().items()},
        class_order=poly["class_order"], feature_geometry="All 2112 raw unwhitened visual-only axes; equal mean over supported canonical views per recorded capture",
        source_tiles=touched, source_integrity="Full tile checksums were verified by the prior ingest. This bounded gather checks current metadata hash, tile size/shape and exact row identity; it does not reread 68GB to rehash every full tile.",
        limitations=["Canonical capture positions define this complete-supported-capture probe; historical-coordinate inventory coverage counts can differ and must not be substituted.",
                     "Dictionary and axis-fit exposure are distinct. Earlier backbone and region-token alignment fitting exposure is not established by these two flags.",
                     "Existing representation fit/test roles are preserved; this external-label experiment is exploratory and conditional on an already exposed frozen representation."],
        seconds=time.monotonic()-started,
        outputs={n: sha(target / n) for n in ["views.parquet", "captures.parquet", "capture_scores.npy"]})
    write(receipt, result)
    return result


def spatial_folds(xy, width, folds=5, seed=20261102):
    blocks = np.floor(np.asarray(xy) / width).astype(np.int64)
    unique, inverse = np.unique(blocks, axis=0, return_inverse=True)
    # Balanced block assignment independent of labels, source and features.
    order = sorted(range(len(unique)), key=lambda i: hashlib.sha256(f"{seed}:{unique[i,0]}:{unique[i,1]}".encode()).digest())
    assignment = np.empty(len(unique), np.int8)
    assignment[order] = np.arange(len(unique)) % folds
    return assignment[inverse], inverse


def training_mask(test, groups, xy, buffer_m):
    train = ~test
    held_groups = np.unique(groups[test & (groups >= 0)])
    train &= ~np.isin(groups, held_groups)
    if buffer_m > 0 and test.any() and train.any():
        idx = np.flatnonzero(train)
        distance, _ = cKDTree(xy[test]).query(xy[idx], k=1)
        train[idx[distance < buffer_m]] = False
    return train


def centroid_scores(train_x, train_y, test_x):
    """Half the negative-positive squared-distance contrast in original space."""
    y = np.asarray(train_y, np.float64)
    count = y.sum(axis=0)
    valid = (count > 0) & (count < len(y))
    score = np.full((len(test_x), y.shape[1]), np.nan)
    if valid.any():
        positive = y[:, valid].T @ train_x / count[valid, None]
        negative = ((1-y[:, valid]).T @ train_x) / (len(y)-count[valid, None])
        score[:, valid] = test_x @ (positive-negative).T - .5*(np.square(positive).sum(1)-np.square(negative).sum(1))
    return score, valid


def fold_predict(x, y, xy, sources, train, test, neighbours=16):
    scores = {}
    visual, valid = centroid_scores(x[train], y[train], x[test])
    scores["visual_centroid"] = visual
    prior = y[train].mean(axis=0)
    scores["prevalence"] = np.broadcast_to(prior, (test.sum(), y.shape[1])).copy()
    by_source = scores["prevalence"].copy()
    for source in np.unique(sources[test]):
        same = train & (sources == source)
        if same.any():
            by_source[sources[test] == source] = y[same].mean(axis=0)
    scores["source_frequency"] = by_source
    _, idx = cKDTree(xy[train]).query(xy[test], k=min(neighbours, train.sum()))
    idx = np.asarray(idx).reshape(test.sum(), -1)
    scores["coordinate_knn16"] = y[train][idx].mean(axis=1)
    for value in scores.values():
        value[:, ~valid] = np.nan
    return scores


def metrics(y, score, threshold, weights=None):
    ok = np.isfinite(score)
    if not ok.any() or len(np.unique(y[ok])) != 2:
        return dict(supported=False, evaluated=int(ok.sum()))
    w = None if weights is None else np.asarray(weights)[ok]
    actual = y[ok]
    return dict(supported=True, evaluated=int(ok.sum()), positives=int(actual.sum()),
        prevalence=float(np.average(actual, weights=w)),
        average_precision=float(average_precision_score(actual, score[ok], sample_weight=w)),
        roc_auc=float(roc_auc_score(actual, score[ok], sample_weight=w)),
        balanced_accuracy=float(balanced_accuracy_score(actual, score[ok] >= threshold, sample_weight=w)))


def probe(out=OUT, widths=(500, 1000, 2000), threads=4):
    started = time.monotonic()
    target = out / "alignment"
    prepared = read(target / "PREPARED.json")
    if not prepared["complete"]:
        raise ValueError("Preparation incomplete")
    for name, digest in prepared["outputs"].items():
        if sha(target / name) != digest:
            raise ValueError("Prepared features changed")
    captures = pd.read_parquet(target / "captures.parquet")
    x = np.load(target / "capture_scores.npy", mmap_mode="r")
    y, known = bit_targets(captures.wsl_poly_bits, len(prepared["class_order"]))
    captures = captures.loc[known].reset_index(drop=True)
    x = np.asarray(x[known], np.float32)
    y = y[known]
    xy = captures[["e", "n"]].to_numpy()
    groups = captures.group_id.to_numpy()
    sources = captures.source.to_numpy()
    binding = dict(prepared_sha256=sha(target / "PREPARED.json"), code_sha256=sha(__file__), widths=list(widths),
                   folds=5, seed=20261102, buffers="500m blocks:0; >=1km blocks:0 and250m", nearest_neighbours=16)
    if (target / "PROBE.json").exists():
        old = read(target / "PROBE.json")
        if old["binding"] != binding:
            raise ValueError("Probe definition changed; use a new output generation")
        if sha(target / "metrics.parquet") != old["metrics_sha256"]:
            raise ValueError("Probe metrics changed")
        return old
    metrics_rows, audits, fold_rows = [], [], []
    with threadpool_limits(limits=threads):
        for width in widths:
            folds, blocks = spatial_folds(xy, width)
            for buffer_m in ([0] if width < 1000 else [0, 250]):
                predictions = {name: np.full(y.shape, np.nan) for name in
                               ["visual_centroid", "prevalence", "source_frequency", "coordinate_knn16"]}
                for fold in range(5):
                    test = folds == fold
                    train = training_mask(test, groups, xy, buffer_m)
                    if not test.any() or not train.any():
                        continue
                    for name, value in fold_predict(x, y, xy, sources, train, test).items():
                        predictions[name][test] = value
                        for j, code in enumerate(prepared["class_order"]):
                            fold_rows.append(dict(block_m=width, buffer_m=buffer_m, fold=fold,
                                model=name, code=code, training_positive=int(y[train,j].sum()),
                                training_negative=int(train.sum()-y[train,j].sum()),
                                test_positive=int(y[test,j].sum()), test_negative=int(test.sum()-y[test,j].sum()),
                                test_positive_blocks=int(len(np.unique(blocks[test & (y[:,j] == 1)]))),
                                test_negative_blocks=int(len(np.unique(blocks[test & (y[:,j] == 0)]))),
                                **metrics(y[test,j], value[:,j], 0 if name == "visual_centroid" else .5)))
                    min_distance = float(cKDTree(xy[test]).query(xy[train], k=1)[0].min())
                    audits.append(dict(block_m=width, buffer_m=buffer_m, fold=fold,
                        training_captures=int(train.sum()), test_captures=int(test.sum()),
                        train_blocks=int(len(np.unique(blocks[train]))), test_blocks=int(len(np.unique(blocks[test]))),
                        purged_training_captures=int((~test).sum()-train.sum()), minimum_train_test_distance_m=min_distance,
                        shared_groups=int(len(np.intersect1d(groups[train & (groups >= 0)], groups[test & (groups >= 0)])))))
                # Parallel area measure is equal mass per occupied 250m cell.
                _, area = spatial_folds(xy, 250)
                area_w = 1/np.bincount(area)[area]
                for name, scores in predictions.items():
                    for j, code in enumerate(prepared["class_order"]):
                        for weighting, weight in [("capture", None), ("occupied_250m_cell", area_w)]:
                            record = metrics(y[:, j], scores[:, j], 0 if name == "visual_centroid" else .5, weight)
                            metrics_rows.append(dict(block_m=width, buffer_m=buffer_m, model=name, code=code,
                                weighting=weighting, positive_blocks=int(len(np.unique(blocks[y[:, j] == 1]))),
                                negative_blocks=int(len(np.unique(blocks[y[:, j] == 0]))), **record))
                save_array(target / f"oof_{width}m_buffer{buffer_m}m.npy", np.stack(list(predictions.values())))
    table = pd.DataFrame(metrics_rows)
    table.to_parquet(target / "metrics.parquet", index=False)
    fold_table = pd.DataFrame(fold_rows)
    fold_table.to_parquet(target / "fold_metrics.parquet", index=False)
    write(target / "fold_audit.json", audits)
    summary = []
    for key, part in table[table.supported].groupby(["block_m", "buffer_m", "model", "weighting"]):
        summary.append(dict(zip(["block_m", "buffer_m", "model", "weighting"],
                               [int(key[0]), int(key[1]), key[2], key[3]]),
            supported_classes=len(part), macro_average_precision=float(part.average_precision.mean()),
            macro_roc_auc=float(part.roc_auc.mean()), macro_balanced_accuracy=float(part.balanced_accuracy.mean())))
    fold_summary = []
    for key, part in fold_table[fold_table.supported].groupby(["block_m", "buffer_m", "model"]):
        # Equal average across supported folds within class, then equal across
        # classes. Different folds' uncalibrated margins are never rank-pooled.
        by_class = part.groupby("code")[["average_precision", "roc_auc", "balanced_accuracy"]].mean()
        fold_summary.append(dict(block_m=int(key[0]), buffer_m=int(key[1]), model=key[2],
            supported_classes=len(by_class), supported_class_folds=len(part),
            macro_average_precision=float(by_class.average_precision.mean()),
            macro_roc_auc=float(by_class.roc_auc.mean()), macro_balanced_accuracy=float(by_class.balanced_accuracy.mean())))
    result = dict(complete=True, restricted=True, binding=binding, capture_count=len(captures),
        unlabelled_captures_excluded=int((~known).sum()), raw_axes=DIM, summary=summary,
        primary_foldwise_summary=fold_summary,
        summary_note="summary is pooled out-of-fold diagnostic ranking; primary_foldwise_summary averages within supported folds then classes, avoiding between-fold uncalibrated margin ranking",
        metrics_sha256=sha(target / "metrics.parquet"), fold_audit_sha256=sha(target / "fold_audit.json"),
        fold_metrics_sha256=sha(target / "fold_metrics.parquet"),
        model_fit_exposure=captures.model_fit_exposure.value_counts().to_dict(), seconds=time.monotonic()-started,
        limitations=["This is exploratory external-label discriminability using an already exposed frozen representation. Test folds hold out diagnostic readout fitting, not previous visual-model fitting.",
                     "Block sizes are sensitivity choices, not measured independence ranges. 250m buffers separate sampled test/train camera positions; remaining spatial/campaign dependence may persist.",
                     "Uncovered POLY positions are excluded, never all-negative labels; overlapping types remain separate binary targets.",
                     "Raw visual centroids are a deliberately simple bounded probe, not an optimal recoverability estimate. Coordinate and source baselines are separately compared, not a conditional incremental-value test.",
                     "No confidence intervals or semantic validation are claimed by this initial probe. Rare labels and spatial support must be read per class.",
                     "The new-image cohort is not accessed. Report representation-fitting exposure and dictionary exposure separately from readout-fold membership."])
    write(target / "PROBE.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "probe"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    result = prepare(args.out) if args.mode == "prepare" else probe(args.out, threads=args.threads)
    print(json.dumps({k: v for k, v in result.items() if k not in ["source_tiles", "binding", "outputs"]}, indent=2))


if __name__ == "__main__":
    main()
