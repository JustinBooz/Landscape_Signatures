#!/usr/bin/env python3
"""Direct WSL-type alignment test: can frozen image features predict each overlapping POLY type?

Existing captures (training-exposed): the completed, audited per-capture probe on the common
132,975 POLY-covered captures (national 2112 and raw DINOv3-7B 4096 scored on identical rows
and 1-km block folds, 250-m camera buffer, dependence groups purged; `alignment/`). This module
reads its fold metrics and out-of-fold predictions and adds paired 1-km block-bootstrap
intervals of per-type differences (visual minus location, visual minus prevalence), computed
on the same resamples for every method.

New captures: a frozen developmental snapshot of every registry view that already has both
encoders is scored with the unchanged development comparison protocol
(`development_summary.run`: existing folds, release-group purge, 250-m separation from every
new query, five methods), then summarized per type with paired intervals over 1-km blocks of
new captures. Nothing is retrained; no clustering or boundary statistics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import alignment as A
from new_images import WORK, sha, write

OUT = WORK / "direct_alignment"
EXISTING = WORK / "alignment"
SEED = 20261103
LABELS = {"national2112_centroid": "national representation (2,112)", "raw_dino7b_centroid": "raw DINOv3-7B (4,096)",
          "coordinate_knn16": "location only (16 nearest training captures)", "prevalence": "prevalence (chance)",
          "provider_family_frequency": "provider family only", "source_frequency": "original source only"}
COMPARISONS = [("national2112_centroid", "coordinate_knn16"), ("raw_dino7b_centroid", "coordinate_knn16"),
               ("national2112_centroid", "prevalence"), ("raw_dino7b_centroid", "prevalence"),
               ("national2112_centroid", "raw_dino7b_centroid")]


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def block_ids(e, n, width=1000):
    return np.floor(np.asarray(e) / width).astype(np.int64) * 100000 + np.floor(np.asarray(n) / width).astype(np.int64)


def tie_ends(scores_sorted):
    """Last index of every group of equal scores in a descending-sorted score vector (distinct thresholds)."""
    s = np.asarray(scores_sorted)
    return np.flatnonzero(np.concatenate([s[1:] != s[:-1], [True]]))


def weighted_ap(ends, y_sorted, weights_sorted):
    """Average precision with sample weights, stepping only at distinct score thresholds.

    Matches sklearn.metrics.average_precision_score(y, s, sample_weight=w): cumulative weighted
    true/false positives are read at the end of every tie group, precision and recall are
    evaluated there, and AP = sum over thresholds of (R_n - R_{n-1}) * P_n. Rows with zero weight
    change nothing (a threshold made only of zero-weight rows repeats the previous recall, so its
    term is 0), which is how sklearn treats them (it drops them before computing thresholds).
    """
    tp = np.cumsum(weights_sorted * y_sorted)[ends]
    total = np.cumsum(weights_sorted)[ends]
    positives = tp[-1]
    if positives <= 0:
        return np.nan
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    recall = tp / positives
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def paired_bootstrap(predictions, y, blocks, methods, comparisons, n_boot=500, seed=SEED):
    """Per-type AP point values (pooled out-of-fold) and paired block-bootstrap intervals of differences.

    predictions: dict method -> (n, classes) scores; rows with a non-finite score in any compared
    method are excluded for that type. Blocks are resampled with replacement; the same resample
    weights every method, so the difference interval is paired.
    """
    rng = np.random.default_rng(seed)
    n_classes = y.shape[1]
    rows, pairs = [], []
    for j in range(n_classes):
        finite = np.ones(len(y), bool)
        for m in methods:
            finite &= np.isfinite(predictions[m][:, j])
        if finite.sum() < 20 or len(np.unique(y[finite, j])) < 2:
            rows.append(dict(class_index=j, supported=False, rows=int(finite.sum()), positives=int(y[finite, j].sum())))
            continue
        yj = y[finite, j].astype(np.float64)
        bj = blocks[finite]
        uniq, inverse = np.unique(bj, return_inverse=True)
        weights = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)
        orders, ys, ends = {}, {}, {}
        point = {}
        for m in methods:
            s = predictions[m][finite, j]
            order = np.argsort(-s, kind="stable")
            orders[m] = order
            ys[m] = yj[order]
            ends[m] = tie_ends(s[order])
            point[m] = float(average_precision_score(yj, s))
            check = weighted_ap(ends[m], ys[m], np.ones(len(order)))
            if abs(check - point[m]) > 1e-9:
                raise ValueError(f"Weighted AP helper disagrees with sklearn at unit weights ({m}, class {j}): {check} vs {point[m]}")
        boots = {m: np.empty(n_boot) for m in methods}
        for b in range(n_boot):
            w = weights[b][inverse].astype(np.float64)
            for m in methods:
                boots[m][b] = weighted_ap(ends[m], ys[m], w[orders[m]])
        rows.append(dict(class_index=j, supported=True, rows=int(finite.sum()), positives=int(yj.sum()), blocks=int(len(uniq)),
                         **{f"ap_pooled_{m}": point[m] for m in methods},
                         **{f"ap_boot_low_{m}": float(np.nanpercentile(boots[m], 2.5)) for m in methods},
                         **{f"ap_boot_high_{m}": float(np.nanpercentile(boots[m], 97.5)) for m in methods}))
        for a, b_ in comparisons:
            d = boots[a] - boots[b_]
            d = d[np.isfinite(d)]
            pairs.append(dict(class_index=j, better=a, than=b_, difference=point[a] - point[b_],
                              ci_low=float(np.percentile(d, 2.5)) if len(d) > 20 else np.nan,
                              ci_high=float(np.percentile(d, 97.5)) if len(d) > 20 else np.nan,
                              share_positive=float((d > 0).mean()) if len(d) else np.nan, resamples=int(len(d)), blocks=int(len(uniq))))
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def paired_bootstrap_foldmean(predictions, y, blocks, folds, methods, comparisons, n_boot=500, seed=SEED):
    """Same metric definition as the displayed scores: AP within each held-out fold, averaged over supported folds.

    Blocks are resampled within their fold (the same resample weights every method), fold AP uses the
    tie-grouped weighted formula, folds without both labels in a resample are dropped from that resample's
    mean, and the difference interval is paired. The point value equals the audited fold-mean AP.
    """
    rng = np.random.default_rng(seed)
    n_classes = y.shape[1]
    rows, pairs = [], []
    fold_ids = sorted(int(f) for f in np.unique(folds) if f >= 0)
    for j in range(n_classes):
        finite = np.ones(len(y), bool)
        for m in methods:
            finite &= np.isfinite(predictions[m][:, j])
        per_fold = []
        for f in fold_ids:
            sel = np.flatnonzero(finite & (folds == f))
            if len(sel) < 2 or len(np.unique(y[sel, j])) < 2:
                continue
            yf = y[sel, j].astype(np.float64)
            uniq, inverse = np.unique(blocks[sel], return_inverse=True)
            weights = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)[:, inverse].astype(np.float64)
            prep = {}
            for m in methods:
                s = predictions[m][sel, j]
                order = np.argsort(-s, kind="stable")
                prep[m] = (order, yf[order], tie_ends(s[order]), float(average_precision_score(yf, s)))
            per_fold.append((f, yf, weights, prep))
        if not per_fold:
            rows.append(dict(class_index=j, supported=False, supported_folds=0, rows=int(finite.sum()), positives=int(y[finite, j].sum())))
            continue
        point = {m: float(np.mean([p[3][m][3] for p in per_fold])) for m in methods}
        boots = {m: np.full(n_boot, np.nan) for m in methods}
        folds_used = np.zeros(n_boot, int)
        for b in range(n_boot):
            acc = {m: [] for m in methods}
            for f, yf, weights, prep in per_fold:
                w = weights[b]
                if (w * yf).sum() <= 0 or (w * (1 - yf)).sum() <= 0:
                    continue
                for m in methods:
                    order, ys, ends, _ = prep[m]
                    acc[m].append(weighted_ap(ends, ys, w[order]))
            if acc[methods[0]]:
                folds_used[b] = len(acc[methods[0]])
                for m in methods:
                    boots[m][b] = float(np.mean(acc[m]))
        rows.append(dict(class_index=j, supported=True, supported_folds=len(per_fold), rows=int(finite.sum()), positives=int(y[finite, j].sum()),
                         blocks=int(sum(len(np.unique(blocks[np.flatnonzero(finite & (folds == f))])) for f, *_ in per_fold)),
                         resamples_with_all_folds=int((folds_used == len(per_fold)).sum()),
                         **{f"ap_foldmean_{m}": point[m] for m in methods},
                         **{f"ap_boot_low_{m}": float(np.nanpercentile(boots[m], 2.5)) for m in methods},
                         **{f"ap_boot_high_{m}": float(np.nanpercentile(boots[m], 97.5)) for m in methods}))
        for a, b_ in comparisons:
            d = boots[a] - boots[b_]
            d = d[np.isfinite(d)]
            pairs.append(dict(class_index=j, better=a, than=b_, difference=point[a] - point[b_],
                              ci_low=float(np.percentile(d, 2.5)) if len(d) > 20 else np.nan,
                              ci_high=float(np.percentile(d, 97.5)) if len(d) > 20 else np.nan,
                              share_positive=float((d > 0).mean()) if len(d) else np.nan, resamples=int(len(d)), supported_folds=len(per_fold)))
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def fold_mean_table(fold_metrics, class_order):
    f = fold_metrics[fold_metrics.supported.astype(bool)]
    g = f.groupby(["code", "model"]).agg(folds=("fold", "size"), test_positive=("test_positive", "sum"),
                                         average_precision=("average_precision", "mean"), roc_auc=("roc_auc", "mean")).reset_index()
    g["class_index"] = [class_order.index(c) for c in g.code]
    return g


def existing_cohort(n_boot, spec):
    receipt = json.loads((EXISTING / "RAW_DINO_COMPARISON.json").read_text())
    for name, digest in receipt["outputs"].items():
        if sha(EXISTING / name) != digest:
            raise ValueError(f"Audited probe output changed: {name}")
    caps = pd.read_parquet(EXISTING / "raw_dino_matched_captures.parquet")
    fm = pd.read_parquet(EXISTING / "raw_dino_fold_metrics.parquet")
    fm = fm[fm.cohort == "all"]
    methods = receipt["methods_order"]
    oof = np.load(EXISTING / "raw_dino_oof.npy", mmap_mode="r")
    y, known = A.bit_targets(caps.wsl_poly_bits, len(spec["class_order"]))
    if not known.all():
        raise ValueError("Matched cohort contains unknown labels")
    predictions = {m: np.asarray(oof[i], np.float64) for i, m in enumerate(methods)}
    blocks = block_ids(caps.e, caps.n)
    table = fold_mean_table(fm, spec["class_order"])
    use = ["national2112_centroid", "raw_dino7b_centroid", "coordinate_knn16", "prevalence", "provider_family_frequency"]
    points, pairs = paired_bootstrap(predictions, y, blocks, use, COMPARISONS, n_boot)
    caps_xy = caps[["e", "n"]].to_numpy()
    folds, _ = A.spatial_folds(caps_xy, 1000)
    fm_points, fm_pairs = paired_bootstrap_foldmean(predictions, y, blocks, folds, use, COMPARISONS, n_boot)
    # the fold-mean point values must reproduce the audited receipt's fold-mean AP
    check = []
    for r in fm_points[fm_points.supported.astype(bool)].itertuples():
        for m in use:
            ref = table[(table.class_index == r.class_index) & (table.model == m)].average_precision
            if len(ref):
                check.append(abs(float(ref.iloc[0]) - getattr(r, f"ap_foldmean_{m}")))
    reproduction = dict(max_abs_difference_to_receipt_fold_mean=float(max(check)) if check else None, compared=len(check))
    macro = {r["model"]: dict(average_precision=r["macro_average_precision"], roc_auc=r["macro_roc_auc"],
                              supported_classes=r["supported_classes"], supported_class_folds=r["supported_class_folds"])
             for r in receipt["summary"] if r["cohort"] == "all"}
    return dict(captures=int(len(caps)), blocks_1km=int(len(np.unique(blocks))), methods=methods, fold_mean=table, pooled=points, paired=pairs,
                foldmean_points=fm_points, paired_foldmean=fm_pairs, fold_mean_reproduction=reproduction, macro=macro,
                exposure=receipt.get("model_fit_exposure"), binding=dict(comparison_sha256=sha(EXISTING / "RAW_DINO_COMPARISON.json"), **receipt["outputs"]),
                protocol="5 folds of 1-km blocks; 250-m camera separation train/test; known dependence groups purged; positive-vs-negative centroid margins in the full frozen space; identical captures and folds for every method")


def build_snapshot(store, name, target=None):
    """Freeze every registry view with both encoders (optionally restricted to a frozen target) into a cohort."""
    latest = json.loads((store / "FEATURES_LATEST.json").read_text())
    for key, digest in latest["outputs"].items():
        if sha(store / key) != digest:
            raise ValueError(f"Ledger output changed: {key}")
    views = pd.read_parquet(store / "views_complete.parquet")
    national = np.load(store / "national_scores.npy")
    raw = np.load(store / "native7b_scores.npy")
    if len(views) != len(national) or len(views) != len(raw):
        raise ValueError("Ledger tables misaligned")
    if target is not None:
        keep = views.capture_key.isin(set(target.capture_key)).to_numpy()
        views, national, raw = views[keep].reset_index(drop=True), national[keep], raw[keep]
    cohort = WORK / "new_images" / name
    if (cohort / "SNAPSHOT.json").exists():
        old = json.loads((cohort / "SNAPSHOT.json").read_text())
        if old["ledger_sha256"] != sha(store / "FEATURES_LATEST.json"):
            raise ValueError("Snapshot exists for another ledger; choose a new snapshot name")
        return cohort, old
    cohort.mkdir(parents=True, exist_ok=True)
    records = []
    for r in views.itertuples():
        records.append(dict(provider=r.provider, provider_id=str(r.provider_id), capture_key=r.capture_key, view_key=r.view_key, view=r.view,
                            e=float(r.e), n=float(r.n), captured_at=None if pd.isna(r.captured_at) else str(r.captured_at),
                            sequence_id=None if pd.isna(r.sequence_id) else str(r.sequence_id), role="developmental snapshot",
                            novelty="provider capture absent from the complete national catalogue; cross-provider/campaign and backbone-pretraining exposure not established",
                            input_sha256=r.input_sha256, reused_from=None if pd.isna(r.reused_from) else str(r.reused_from),
                            source_family=r.source_family, ground_level_unverified=bool(r.ground_level_unverified)))
    prepared = dict(complete=True, restricted=True, role="developmental snapshot of the rolling feature store; not a bound prospective tranche",
                    contract=dict(schema="zug-snapshot-v1", role="development; not final blind test", source_ledger=latest.get("receipt_name")),
                    created_utc=now(), views=records)
    write(cohort / "PREPARED.json", prepared)
    nat_views = pd.DataFrame(dict(view_key=views.view_key, capture_key=views.capture_key, provider=views.provider, view=views.view,
                                  status=np.where(views.national_supported.to_numpy(), "complete", views.national_status.to_numpy()),
                                  n_usable=views.n_usable, e=views.e, n=views.n))
    nat_views.to_parquet(cohort / "national_views.parquet", index=False)
    np.save(cohort / "national_scores.npy", national.astype(np.float64), allow_pickle=False)
    dev = json.loads((WORK / "new_images" / "development002" / "NATIONAL_COMPLETE.json").read_text())
    write(cohort / "NATIONAL_COMPLETE.json", dict(complete=True, restricted=True, role="developmental snapshot", prepared_sha256=sha(cohort / "PREPARED.json"),
                                                   compatibility=dev["compatibility"], model=latest["model"],
                                                   outputs={n: sha(cohort / n) for n in ("national_views.parquet", "national_scores.npy")}))
    raw_views = pd.DataFrame(dict(view_key=views.view_key, capture_key=views.capture_key, provider=views.provider, view=views.view, e=views.e, n=views.n))
    raw_views.to_parquet(cohort / "native7b_views.parquet", index=False)
    np.save(cohort / "native7b_scores.npy", raw.astype(np.float32), allow_pickle=False)
    write(cohort / "NATIVE7B_COMPLETE.json", dict(complete=True, restricted=True, role="developmental snapshot", binding=dict(prepared_sha256=sha(cohort / "PREPARED.json"), **(latest.get("binding") or {})),
                                                   outputs={n: sha(cohort / n) for n in ("native7b_views.parquet", "native7b_scores.npy")}))
    snapshot = dict(complete=True, restricted=True, name=name, created_utc=now(), ledger=latest.get("receipt_name"), ledger_sha256=sha(store / "FEATURES_LATEST.json"),
                    target_restricted=target is not None, target_captures=int(len(target)) if target is not None else None,
                    views=int(len(views)), captures=int(views.capture_key.nunique()), by_provider=views.groupby("provider").capture_key.nunique().to_dict(),
                    reused_development_views=int(views.reused_from.notna().sum()), national_supported_views=int(views.national_supported.sum()),
                    pending_in_store=latest.get("pending"), role="frozen developmental snapshot; later snapshots extend it; not a bound prospective tranche")
    write(cohort / "SNAPSHOT.json", snapshot)
    return cohort, snapshot


def new_cohort(cohort, spec, n_boot, threads):
    import development_summary as D
    comparison = cohort / "comparison" / "DEVELOPMENT_COMPARISON.json"
    if not comparison.exists():
        D.run(SimpleNamespace(work=WORK, cohort=cohort, threads=threads))
    receipt = json.loads(comparison.read_text())
    fm = pd.read_parquet(cohort / "comparison" / "fold_metrics.parquet")
    table = fold_mean_table(fm, spec["class_order"])
    readouts = pd.read_parquet(cohort / "comparison" / "class_readouts.parquet")
    query = pd.read_parquet(cohort / "comparison" / "query_captures.parquet")
    methods = ["national2112_centroid", "raw_dino7b_centroid", "coordinate_knn16", "prevalence", "provider_family_frequency"]
    keys = query.capture_key.tolist()
    index = {k: i for i, k in enumerate(keys)}
    n_classes = len(spec["class_order"])
    y = np.zeros((len(keys), n_classes), np.uint8)
    predictions = {m: np.full((len(keys), n_classes), np.nan) for m in methods}
    for r in readouts.itertuples():
        i, j = index[r.capture_key], spec["class_order"].index(r.code)
        if r.recorded_membership is not None and not pd.isna(r.recorded_membership):
            y[i, j] = int(bool(r.recorded_membership))
        for m in methods:
            v = getattr(r, m)
            if v is not None and not pd.isna(v):
                predictions[m][i, j] = float(v)
    blocks = block_ids(query.e, query.n)
    points, pairs = paired_bootstrap(predictions, y, blocks, methods, COMPARISONS, n_boot)
    qfolds = query.fold.to_numpy() if "fold" in query else np.full(len(query), -1)
    fm_points, fm_pairs = paired_bootstrap_foldmean(predictions, y, blocks, qfolds, methods, COMPARISONS, n_boot)
    audits = receipt["folds"]
    return dict(query_captures=receipt["query_captures"], evaluated=receipt["evaluated_query_captures"], unlabelled=receipt["unlabelled_queries"],
                unsupported_profiles=receipt["unsupported_profile_queries"], outside_fold_grid=receipt["outside_existing_fold_grid_queries"],
                known_new_sequence_groups=receipt["known_new_sequence_groups"], blocks_1km=int(len(np.unique(blocks[np.isfinite(predictions["prevalence"]).any(1)]))),
                min_new_query_to_training_camera_m=float(min(a["minimum_new_train_camera_distance_m"] for a in audits)) if audits else None,
                shared_groups_after_purge=int(sum(a["shared_known_new_sequence_groups"] for a in audits)) if audits else None,
                fold_mean=table, pooled=points, paired=pairs, foldmean_points=fm_points, paired_foldmean=fm_pairs,
                comparison_sha256=sha(comparison), providers=query.provider.value_counts().to_dict(),
                protocol="same existing 1-km folds; training = existing captures outside the fold, minus held groups, minus captures within 250 m of any new query, minus release groups linked by Mapillary sequence; readouts fitted on existing captures only")


def accounting(store, snapshot_dir):
    """Every existing and new image/capture in its own count unit, with the reason it is or is not evaluated."""
    rows = []

    def add(population, unit, count, state, note=""):
        rows.append(dict(population=population, unit=unit, count=int(count), state=state, note=note))

    inv = json.loads((WORK / "corpus_inventory.json").read_text())["counts"]
    prepared = json.loads((EXISTING / "PREPARED.json").read_text())
    probe = json.loads((EXISTING / "PROBE.json").read_text())
    raw = json.loads((EXISTING / "RAW_DINO_COMPARISON.json").read_text())
    add("existing corpus", "image rows", inv["bbox_image_rows"], "in the bounding box of the footprint", "original metadata positions")
    add("existing corpus", "image rows", inv["exact_aoi_image_rows"], "inside the exact WSL footprint", "original metadata positions")
    add("existing corpus", "provider captures", inv["distinct_provider_captures"], "inside the exact WSL footprint", "original-position census; panorama faces and sequence pairs collapse to one capture")
    add("existing corpus", "views", prepared["supported_selected_views"], "supported views in the canonical feature join", "all 2,112 national coordinates; canonical (repaired) coordinates")
    add("existing corpus", "captures", prepared["capture_count"], "complete captures in the canonical feature join", f"join exclusions: {json.dumps(prepared['excluded_captures'])}; {prepared.get('views_added_by_canonical_coordinate_selection', 0)} views recovered by canonical coordinates")
    add("existing corpus", "captures", inv["distinct_provider_captures"] - prepared["capture_count"], "in the original-position census but not in the canonical join", "canonical coordinates outside the footprint or no supported view; not evaluated; identities preserved in corpus_inventory.parquet")
    add("existing corpus", "captures", probe["unlabelled_captures_excluded"], "outside POLY coverage (unknown membership, never negative)", "canonical join; map-only or uncovered")
    add("existing corpus", "captures", probe["capture_count"], "evaluated, national representation", "POLY-covered; the national-only supported population")
    add("existing corpus", "captures", raw["capture_count"], "evaluated, raw DINO", f"{raw['unsupported_native_captures']} without native descriptor")
    add("existing corpus", "captures", min(probe["capture_count"], raw["capture_count"]), "identical-observation paired comparison (both representations)", "same captures and folds for every method")
    add("existing corpus", "captures", prepared["model_fit_exposure_captures"].get("fit", 0), "of the evaluated captures were in national axis fitting", "training-exposed; see RESULTS 2026-11-02")
    candidates = pd.read_parquet(WORK / "candidates.parquet")
    counts = json.loads((WORK / "acquisition_counts.json").read_text())
    unheld = candidates[candidates.held == 0]
    for provider, part in unheld.groupby("provider"):
        st = part.status.value_counts().to_dict()
        add("new acquisition", "provider captures", st.get("downloaded", 0), f"downloaded ({provider})", "original bytes stored; not yet a model-ready observation")
        add("new acquisition", "provider captures", st.get("failed", 0), f"download failed ({provider})", "retried by the collector; reasons in the ledger")
        add("new acquisition", "provider captures", st.get("candidate", 0), f"known, not downloaded yet ({provider})", "candidate metadata is not a photograph")
    add("new acquisition", "provider captures", int((candidates.held == 1).sum()), "already in the national corpus (held)", "not new captures; excluded from the new population")
    add("new acquisition", "provider captures", int((unheld.status == "downloaded").sum()), "downloaded, all providers", f"collector receipt {counts.get('written')}")
    views = pd.read_parquet(store / "views.parquet") if (store / "views.parquet").exists() else pd.DataFrame(columns=["capture_key", "provider", "reused_from"])
    refusals = pd.read_parquet(store / "refusals.parquet") if (store / "refusals.parquet").exists() else pd.DataFrame(columns=["reason"])
    add("new features", "captures", views.capture_key.nunique(), "registered in the feature store", f"by provider {json.dumps(views.groupby('provider').capture_key.nunique().to_dict())}")
    add("new features", "views", len(views), "registered views (panorama faces/yaws and native images)", f"{int(views.reused_from.notna().sum())} views reused from the development cohorts")
    add("new features", "captures", int((unheld.status == "downloaded").sum()) - views.capture_key.nunique() - len(refusals), "downloaded after the last registry extension", "picked up by the next feature cycle")
    for reason, n in refusals.reason.value_counts().items():
        add("new features", "captures", n, f"refused by the producer: {reason[:80]}", "identity kept in refusals.parquet")
    ledger = json.loads((store / "FEATURES_LATEST.json").read_text()) if (store / "FEATURES_LATEST.json").exists() else None
    if ledger:
        add("new features", "views", ledger["complete_views"], "with both encoders (latest ledger)", ledger.get("receipt_name", ""))
        add("new features", "captures", ledger["complete_captures"], "with both encoders (latest ledger)", f"national-supported views {ledger['national_supported_views']}")
        for state, n in ledger["pending"].items():
            if state == "superseded_by_derived":
                add("new features", "views", n, "refused format, superseded by an explicit derived input", "original kept; derivation recorded in the derived view's framing")
            elif state != "complete":
                add("new features", "views", n, f"awaiting features: {state}", "encoded by the running feature unit")
        for key, f in (ledger.get("national_failures") or {}).items():
            if not f.get("superseded"):
                add("new features", "views", 1, f"feature failed: {f['reason'][:70]}", f"{f['capture_key']} / {f['view']}")
    if snapshot_dir and (snapshot_dir / "comparison" / "DEVELOPMENT_COMPARISON.json").exists():
        s = json.loads((snapshot_dir / "SNAPSHOT.json").read_text())
        c = json.loads((snapshot_dir / "comparison" / "DEVELOPMENT_COMPARISON.json").read_text())
        add("new evaluation (interim snapshot)", "captures", s["captures"], f"frozen in {s['name']}", f"views {s['views']}; by provider {json.dumps(s['by_provider'])}")
        add("new evaluation (interim snapshot)", "captures", c["unlabelled_queries"], "outside POLY coverage (unknown membership, never negative)", "")
        add("new evaluation (interim snapshot)", "captures", c["unsupported_profile_queries"], "no supported national profile", "raw DINO available; excluded from the paired comparison only")
        add("new evaluation (interim snapshot)", "captures", c["outside_existing_fold_grid_queries"], "outside the existing fold grid", "overlaps with the unlabelled count")
        add("new evaluation (interim snapshot)", "captures", c["evaluated_query_captures"], "identical-observation paired comparison (both representations)", "labelled, supported, inside the fold grid")
        add("new evaluation (interim snapshot)", "captures", s["captures"] - c["unlabelled_queries"], "raw DINO single-model supported population", "labelled captures regardless of national support")
    frame = pd.DataFrame(rows)
    frame.to_parquet(OUT / "ACCOUNTING.parquet", index=False)
    try:
        text = frame.to_markdown(index=False)
    except ImportError:          # optional dependency (tabulate) absent: plain text table
        text = frame.to_string(index=False)
    (OUT / "ACCOUNTING.md").write_text(text)
    return rows


def reconcile_existing_views():
    """Itemize every inventory image row of the existing corpus against the supported canonical selection."""
    inv = pd.read_parquet(WORK / "corpus_inventory.parquet", columns=["global_index", "capture_key", "source", "coordinate_status", "corpus_role", "wsl_poly_covered"])
    views = pd.read_parquet(EXISTING / "views.parquet", columns=["global_index", "capture_id"])
    captures = pd.read_parquet(EXISTING / "captures.parquet", columns=["capture_id", "wsl_poly_known"])
    in_views = inv.global_index.isin(set(views.global_index))
    rows = [dict(unit="image rows", count=int(len(inv)), state="inventory rows inside the exact footprint (original positions)"),
            dict(unit="image rows", count=int(in_views.sum()), state="in the supported canonical selection (feature join)"),
            dict(unit="image rows", count=int((~in_views).sum()), state="not in the supported canonical selection")]
    missing = inv[~in_views]
    for (status, role), n in missing.groupby(["coordinate_status", "corpus_role"]).size().items():
        rows.append(dict(unit="image rows", count=int(n), state=f"not selected: coordinate_status={status}, corpus_role={role}"))
    extra = views[~views.global_index.isin(set(inv.global_index))]
    rows.append(dict(unit="image rows", count=int(len(extra)), state="selected by canonical coordinates although outside the original-position inventory"))
    known = captures.set_index("capture_id").wsl_poly_known
    rows.append(dict(unit="captures", count=int(len(captures)), state="complete captures in the canonical join"))
    rows.append(dict(unit="captures", count=int(known.sum()), state="POLY-covered (evaluated)"))
    rows.append(dict(unit="captures", count=int((~known).sum()), state="outside POLY coverage (unknown, never negative)"))
    return rows


def target_accounting(target, store, cohort):
    """Where every capture of the frozen target population stands after the full run."""
    views = registry_views = pd.read_parquet(store / "views.parquet")
    refusals = pd.read_parquet(store / "refusals.parquet") if (store / "refusals.parquet").exists() else pd.DataFrame(columns=["capture_key", "reason"])
    ledger = json.loads((store / "FEATURES_LATEST.json").read_text())
    complete = pd.read_parquet(store / "views_complete.parquet") if (store / "views_complete.parquet").exists() else pd.DataFrame(columns=["capture_key", "national_supported"])
    failures = ledger.get("national_failures", {})
    failed_captures = {v["capture_key"]: v for v in failures.values() if not v.get("superseded")}
    comparison = json.loads((cohort / "comparison" / "DEVELOPMENT_COMPARISON.json").read_text()) if (cohort / "comparison" / "DEVELOPMENT_COMPARISON.json").exists() else None
    query = pd.read_parquet(cohort / "comparison" / "query_captures.parquet") if comparison else pd.DataFrame(columns=["capture_key", "poly_label_known", "supported_views", "fold"])
    q = query.set_index("capture_key")
    registered = set(views.capture_key)
    completed = set(complete.capture_key)
    refused = dict(zip(refusals.capture_key, refusals.reason))
    states = []
    for key in target.capture_key:
        if key in q.index:
            r = q.loc[key]
            if not bool(r.poly_label_known):
                states.append("outside POLY coverage (unknown membership, never negative)")
            elif int(r.supported_views) == 0:
                states.append("labelled; no supported national profile (raw DINO only)")
            elif int(r.fold) < 0:
                states.append("labelled; outside the existing fold grid")
            else:
                states.append("evaluated in the identical-observation paired comparison")
        elif key in completed:
            states.append("features complete but not in the cohort (check)")
        elif key in failed_captures:
            states.append(f"feature failed: {failed_captures[key]['reason'][:60]}")
        elif key in refused:
            states.append(f"refused by the producer: {refused[key][:60]}")
        elif key in registered:
            states.append("registered; features still pending")
        else:
            states.append("downloaded; not registered (not eligible or not yet prepared)")
    frame = target.assign(state=states)
    summary = frame.groupby(["provider", "state"]).size().reset_index(name="captures")
    return frame, summary


def classify(existing_fm, existing_pairs, class_order):
    """Plain-language verdict per type from the existing-cohort test."""
    verdicts = {}
    for j, code in enumerate(class_order):
        rows = existing_fm[existing_fm.class_index == j]
        pairs = existing_pairs[existing_pairs.class_index == j]
        if rows.empty or pairs.empty:
            verdicts[code] = "unresolved: no supported held-out fold (too few captures or a single contiguous occurrence)"
            continue
        ap = {r.model: r.average_precision for r in rows.itertuples()}

        def ci(a, b):
            p = pairs[(pairs.better == a) & (pairs.than == b)]
            return (float(p.ci_low.iloc[0]), float(p.ci_high.iloc[0])) if len(p) and np.isfinite(p.ci_low.iloc[0]) else None

        beyond_loc = [ci(m, "coordinate_knn16") for m in ("national2112_centroid", "raw_dino7b_centroid")]
        beyond_prev = [ci(m, "prevalence") for m in ("national2112_centroid", "raw_dino7b_centroid")]
        if any(c and c[0] > 0 for c in beyond_loc):
            verdicts[code] = "evidence of alignment beyond location (visual features beat the location control, interval excludes 0)"
        elif all(c and c[0] > 0 for c in beyond_prev):
            if any(c and c[1] < 0 for c in beyond_loc):
                verdicts[code] = "visual signal above chance, but location predicts it better (interval excludes 0 in favour of location)"
            else:
                verdicts[code] = "visual signal above chance; not separable from location (interval includes 0)"
        else:
            verdicts[code] = "unresolved: visual features not reliably above chance on held-out blocks"
    return verdicts


def run(args):
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    reference = json.loads((WORK / "reference_inventory.json").read_text())
    spec = reference["layers"]["POLY"]
    existing = existing_cohort(args.boot, spec)
    tables = ("fold_mean", "pooled", "paired", "foldmean_points", "paired_foldmean")
    for n in tables:
        existing[n].to_parquet(OUT / f"existing_{n}.parquet", index=False)
    # verdicts use the fold-mean paired intervals (same metric definition as the displayed scores)
    verdicts = classify(existing["fold_mean"], existing["paired_foldmean"], spec["class_order"])
    result = dict(complete=True, restricted=True, created_utc=now(), class_order=spec["class_order"], class_names=spec["class_names"],
                  existing={k: v for k, v in existing.items() if k not in tables}, verdicts=verdicts,
                  uncertainty="paired 1-km block bootstrap within folds on the fold-mean AP (primary; tied scores grouped at distinct thresholds as scikit-learn); pooled-OOF intervals kept as secondary tables",
                  existing_tables={n: sha(OUT / f"existing_{n}.parquet") for n in tables})
    target = pd.read_parquet(args.target) if args.target else None
    frozen = WORK / "new_images" / args.snapshot / "SNAPSHOT.json"
    if frozen.exists():
        # Same frozen cohort: no feature rerun, no new snapshot, even if the rolling ledger moved on.
        cohort, snapshot = frozen.parent, json.loads(frozen.read_text())
        new = new_cohort(cohort, spec, args.boot, args.threads)
    elif args.store and (args.store / "FEATURES_LATEST.json").exists():
        cohort, snapshot = build_snapshot(args.store, args.snapshot, target)
        new = new_cohort(cohort, spec, args.boot, args.threads)
    else:
        cohort, new = None, None
    if new is not None:
        for n in tables:
            new[n].to_parquet(OUT / f"new_{n}.parquet", index=False)
        result["snapshot"] = snapshot
        result["new"] = {k: v for k, v in new.items() if k not in tables}
        result["new_verdicts"] = classify(new["fold_mean"], new["paired_foldmean"], spec["class_order"])
        result["new_tables"] = {n: sha(OUT / f"new_{n}.parquet") for n in tables}
    result["accounting"] = accounting(args.store, cohort)
    result["existing_view_reconciliation"] = reconcile_existing_views()
    if target is not None and cohort is not None:
        frame, summary = target_accounting(target, args.store, cohort)
        frame.to_parquet(OUT / "target_states.parquet", index=False)
        summary.to_parquet(OUT / "target_state_summary.parquet", index=False)
        result["target"] = dict(path=str(args.target), sha256=sha(args.target), captures=int(len(target)),
                                by_state=frame.state.value_counts().to_dict(), by_provider_state=summary.to_dict("records"))
        result["full_run"] = True
    result["scope"] = ("all Zug photographs: the entire existing corpus plus every eligible newly acquired capture (user 2026-11-03 18:10 UTC); "
                       "the new-capture evaluation is an interim snapshot that grows with each completed feature generation")
    result.update(seconds=time.monotonic() - started, code_sha256=sha(__file__),
                  limitations=["Existing captures: the national model saw most of them in fitting (exposure in the receipt); this is a diagnostic of accessible discrimination, not an untouched test; the backbone's pretraining exposure is unknown for both spaces.",
                               "AP ranks captures; it is not a share of the WSL map recovered. Prevalence is the chance level and differs per type.",
                               "Paired intervals resample 1-km blocks of captures; distinct blocks do not guarantee independent capture campaigns.",
                               "New captures: a developmental snapshot of whatever had both encoders when frozen; near duplicates across providers and unrecorded repeat campaigns are not excluded; Flickr photographs have unverified ground-level suitability.",
                               "Types with a single contiguous occurrence (Alplandschaften, Abbau/Deponie, Tourismus) cannot show transfer across places and remain unresolved."])
    write(OUT / "DIRECT_ALIGNMENT.json", clean(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=WORK / "features")
    parser.add_argument("--snapshot", default=f"snapshot_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M')}Z")
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--target", type=Path, default=None, help="frozen target population parquet (provider, provider_id, capture_key) for a full run")
    r = run(parser.parse_args())
    print(json.dumps({k: v for k, v in r.items() if k in ("verdicts", "snapshot", "seconds")}, indent=1, ensure_ascii=False, default=str))
