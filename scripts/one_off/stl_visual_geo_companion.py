#!/usr/bin/env python3
"""Read-only geographic support companion to the frozen STL visual-feature screen.

The outputs distinguish exact full-corpus STL label geography from the sparse,
caption-selected pool on which feature scores exist. No axis, atom or region is fit.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


REPO = Path(__file__).resolve().parents[2]
INPUT = REPO / "graph_pipeline/outputs_v2_7b/stl_visual_features_20260923"
OUTPUT = REPO / "graph_pipeline/outputs_v2_7b/stl_visual_geography_20260923"
PARTITION = REPO / "v2/partition"
STL = REPO / "graph_pipeline/outputs_v2_7b/stl_point_validation.parquet"


def file_identity(path):
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_parquet(name, data):
    target = OUTPUT / name
    tmp = target.with_suffix(".tmp.parquet")
    data.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def write_json(name, data):
    target = OUTPUT / name
    tmp = target.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    os.replace(tmp, target)


def full_label_counts(cells, pool):
    """Count labels by adaptive cell, checking the selected pool's row+UID join."""
    ids = cells.cell_id.to_numpy(np.int64)
    owner = np.load(PARTITION / "frame_cell.npy", mmap_mode="r")
    pf = pq.ParquetFile(STL)
    assert len(owner) == pf.metadata.num_rows == int(cells.n_frames.sum())
    assert np.all(ids[1:] > ids[:-1])
    n_code = 41  # slot 0 = -1 Unknown; slot 1 = unused 0; slots 2..40 = 1..39
    count = np.zeros((len(ids), n_code), np.int64)
    rows = pool.native_7b_row.to_numpy(np.int64)
    assert len(rows) == len(np.unique(rows)) and rows.min() >= 0 and rows.max() < len(owner)
    checked = 0
    start = 0
    for group in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(group, columns=["TYP_NR", "image_uid"])
        label = table.column("TYP_NR").to_numpy().astype(np.int64)
        n = len(label)
        cell_ids = np.asarray(owner[start:start + n])
        index = np.searchsorted(ids, cell_ids)
        assert np.array_equal(ids[index], cell_ids)
        assert np.isin(label, [-1, *range(1, 40)]).all()
        count += np.bincount(index * n_code + label + 1,
                             minlength=len(ids) * n_code).reshape(len(ids), n_code)
        match = np.flatnonzero((rows >= start) & (rows < start + n))
        if len(match):
            local = rows[match] - start
            uid = table.column("image_uid").take(local).to_pylist()
            assert uid == pool.image_uid.iloc[match].tolist(), "STL/native UID mismatch"
            assert np.array_equal(label[local], pool.stl_type.to_numpy()[match]), "STL type mismatch"
            assert np.array_equal(cell_ids[local], pool.adaptive_cell.to_numpy()[match]), "partition cell mismatch"
            checked += len(match)
        start += n
    assert start == len(owner) and checked == len(pool)
    assert np.array_equal(count.sum(1), cells.n_frames.to_numpy())
    ix, code = np.nonzero(count)
    full = pd.DataFrame({"adaptive_cell": ids[ix], "stl_type": code - 1,
                         "full_frames": count[ix, code]})
    full["full_cell_share"] = full.full_frames.to_numpy() / cells.n_frames.to_numpy()[ix]
    return count, full, checked


def selected_support(pool, full):
    keys = ["adaptive_cell", "stl_type"]
    p = pool.copy()
    p["known_group"] = p.capture_group.where(p.capture_known)
    g = p.groupby(keys, sort=True)
    selected = g.agg(selected_images=("image_uid", "size"),
                     scene_weight_sum=("scene_weight", "sum"),
                     n_sources=("source", "nunique"),
                     known_capture_images=("capture_known", "sum"),
                     n_known_capture_groups=("known_group", "nunique"),
                     region_codes_available=("region_code_available", "sum"),
                     spatial_test_images=("spatial_test", "sum"),
                     strict_test_images=("strict_test", "sum")).reset_index()
    for fold in range(4):
        count = p[p.fold == fold].groupby(keys).size()
        selected[f"fold{fold}_images"] = count.reindex(pd.MultiIndex.from_frame(selected[keys]),
                                                       fill_value=0).to_numpy(np.int32)
    selected = selected.merge(full, on=keys, how="left", validate="one_to_one")
    assert selected.full_frames.notna().all()
    assert (selected.selected_images <= selected.full_frames).all()
    return selected


def cell_support(cells, full_count, selected, pool):
    out = cells.drop(columns=["members"]).rename(columns={"cell_id": "adaptive_cell",
                                                     "n_frames": "full_frames"}).copy()
    out["full_typed_frames"] = full_count[:, 2:].sum(1)
    out["full_unknown_frames"] = full_count[:, 0]
    out["full_landscape_frames"] = full_count[:, 2:40].sum(1)
    out["full_lake_frames"] = full_count[:, 40]
    out["n_landscape_types_full"] = (full_count[:, 2:40] > 0).sum(1)
    out["n_positive_types_full"] = (full_count[:, 2:] > 0).sum(1)
    out["mixed_positive_types_full"] = out.n_positive_types_full > 1
    group = pool.groupby("adaptive_cell")
    sample = group.agg(selected_images=("image_uid", "size"),
                       selected_scene_weight=("scene_weight", "sum"),
                       selected_sources=("source", "nunique"),
                       selected_landscape_images=("stl_landscape_label", "sum"),
                       selected_region_codes=("region_code_available", "sum"),
                       selected_spatial_test=("spatial_test", "sum"),
                       selected_strict_test=("strict_test", "sum")).reset_index()
    sample["selected_types"] = group.stl_type.nunique().to_numpy()
    out = out.merge(sample, on="adaptive_cell", how="left", validate="one_to_one")
    for name in sample.columns:
        if name != "adaptive_cell":
            out[name] = out[name].fillna(0).astype(np.int64 if name != "selected_scene_weight" else np.float64)
    out["selected_pool_present"] = out.selected_images > 0
    out["selected_pool_n3"] = out.selected_images >= 3
    assert int(out.selected_images.sum()) == len(pool)
    assert int(out.full_frames.sum()) == 16_576_564
    return out


def card_scores(pool, selected):
    cards = pd.read_parquet(INPUT / "photo_selections.parquet",
                            columns=["card_type", "feature"]).drop_duplicates()
    evidence = pd.read_parquet(INPUT / "evidence.parquet",
                               columns=["stl_type", "feature", "family", "feature_id"])
    cards = cards.merge(evidence, left_on=["card_type", "feature"],
                        right_on=["stl_type", "feature"], validate="one_to_one")
    scored = np.load(INPUT / "selected_features.npz", allow_pickle=False)
    matrix = scored["features"]
    feature_index = {int(f): j for j, f in enumerate(scored["feature_indices"])}
    assert matrix.shape[0] == len(pool)
    assert set(cards.feature).issubset(feature_index)
    rows = []
    for card in cards.itertuples(index=False):
        ix = np.flatnonzero(pool.stl_type.to_numpy() == card.card_type)
        if not len(ix):
            continue
        score = matrix[ix, feature_index[card.feature]].astype(np.float64)
        weight = pool.scene_weight.to_numpy()[ix]
        assert np.isfinite(score).all() and np.isfinite(weight).all() and (weight > 0).all()
        frame = pd.DataFrame({"adaptive_cell": pool.adaptive_cell.to_numpy()[ix],
                              "wx": score * weight, "wx2": score * score * weight,
                              "weight": weight})
        agg = frame.groupby("adaptive_cell").agg(weight_sum=("weight", "sum"),
                                                  wx=("wx", "sum"), wx2=("wx2", "sum")).reset_index()
        agg["score_mean"] = agg.wx / agg.weight_sum
        agg["score_sd"] = np.sqrt(np.maximum(agg.wx2 / agg.weight_sum - agg.score_mean ** 2, 0))
        agg["stl_type"] = int(card.card_type)
        agg["feature"] = int(card.feature)
        agg["family"] = card.family
        agg["feature_id"] = card.feature_id
        rows.append(agg.drop(columns=["wx", "wx2"]))
    result = pd.concat(rows, ignore_index=True)
    result = result.merge(selected[["adaptive_cell", "stl_type", "selected_images",
                                    "n_sources", "n_known_capture_groups", "full_frames"]],
                          on=["adaptive_cell", "stl_type"], validate="many_to_one")
    result["support_n3"] = result.selected_images >= 3
    assert len(cards) == 72
    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(INPUT / "pool.parquet")
    axes = np.load(INPUT / "axis_scores.npz", allow_pickle=False)
    assert axes["scores"].shape == (len(pool), 175)
    assert np.array_equal(axes["uids"], pool.image_uid.to_numpy())
    assert pool.image_uid.is_unique and pool.native_7b_row.is_unique
    cells = pd.read_parquet(PARTITION / "cells.parquet")
    full_count, full, verified = full_label_counts(cells, pool)
    selected = selected_support(pool, full)
    support = cell_support(cells, full_count, selected, pool)
    cards = card_scores(pool, selected)
    write_parquet("full_cell_type.parquet", full)
    write_parquet("selected_cell_type.parquet", selected)
    write_parquet("cell_support.parquet", support)
    write_parquet("selected_card_cell_type_scores.parquet", cards)
    reached = support.selected_pool_present.to_numpy()
    summary = {
        "standing": "descriptive geographic support only; no spatial significance, newly fitted directions, or full-corpus feature-score map",
        "coordinate_system": "EPSG:2056",
        "full_frames": int(support.full_frames.sum()),
        "full_cells": len(support),
        "full_cell_type_rows": len(full),
        "full_typed_cells": int((support.n_positive_types_full > 0).sum()),
        "full_mixed_positive_type_cells": int(support.mixed_positive_types_full.sum()),
        "selected_images": len(pool),
        "selected_landscape_images": int(pool.stl_landscape_label.sum()),
        "selected_cells": int(reached.sum()),
        "selected_cell_fraction": float(reached.mean()),
        "selected_cells_n3": int(support.selected_pool_n3.sum()),
        "selected_cell_area_km2": float(support.area_m2[reached].sum() / 1e6),
        "full_partition_square_area_km2": float(support.area_m2.sum() / 1e6),
        "selected_cell_area_fraction": float(support.area_m2[reached].sum() / support.area_m2.sum()),
        "full_frames_in_selected_cells": int(support.full_frames[reached].sum()),
        "selected_cell_type_rows": len(selected),
        "selected_cell_type_rows_n3": int((selected.selected_images >= 3).sum()),
        "card_cell_type_score_rows": len(cards),
        "card_cell_type_score_rows_n3": int(cards.support_n3.sum()),
        "cards": int(cards[["stl_type", "feature"]].drop_duplicates().shape[0]),
        "verified_selected_uid_row_cell_type_joins": verified,
        "type_38": "Felsensteppenlandschaft",
        "type_39": "Seeflaeche: retained as lake surface, excluded from 38 landscape-type candidate contrasts",
        "caveat": "The selected pool is sparse and caption-selected; a reached cell has a median of one image. Area is adaptive partition square area, not Swiss land area. Cell×type score means are illustrative and always carry support counts.",
    }
    inputs = {str(p): file_identity(p) for p in [INPUT / "pool.parquet", INPUT / "score.done.json",
               INPUT / "evidence.parquet", INPUT / "selected_features.npz",
               INPUT / "photo_selections.parquet", STL, PARTITION / "cells.parquet",
               PARTITION / "frame_cell.npy"]}
    inputs[str(INPUT / "pool.parquet")]["sha256"] = sha256(INPUT / "pool.parquet")
    inputs[str(INPUT / "evidence.parquet")]["sha256"] = sha256(INPUT / "evidence.parquet")
    summary["inputs"] = inputs
    write_json("summary.json", summary)
    write_json("done.json", {"inputs": inputs, "outputs": {name: file_identity(OUTPUT / name)
                              for name in ["full_cell_type.parquet", "selected_cell_type.parquet",
                                           "cell_support.parquet", "selected_card_cell_type_scores.parquet",
                                           "summary.json"]}})
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
