#!/usr/bin/env python3
"""Exact, overlap-preserving local corpus inventory for the restricted WSL Zug study.

Registration: v2/zug_wsl_experiment_20261102.md. This inventories metadata only;
corpus membership is not model-fitting exposure and a crop is not a capture.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import shapely

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "v2_data/zug_wsl_20261102"
DEFAULT_META = ROOT / "graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def provider_identity(source, key, image_type):
    """Decode the actual source image; preserve underscores in Google pano IDs."""
    provider = "mapillary" if source.startswith("mapillary") else source
    key = re.sub(r"^(?:unified_|mlypanoch_)", "", str(key))
    if source == "mapillary_sequence":
        match = re.fullmatch(r"(\d+)_(\d+)_seq", key)
        if not match or image_type not in ("img1", "img2"):
            raise ValueError(f"Unrecognized sequence identity: {key} / {image_type}")
        return provider, match.group(1 if image_type == "img1" else 2)
    if source == "apple":
        match = re.fullmatch(r"(\d+)_face\d+_face\d+", key)
        if not match:
            raise ValueError(f"Unrecognized Apple identity: {key}")
        return provider, match.group(1)
    if source in ("google", "mapillary_pano", "mapillary_pano_ch"):
        parts = key.rsplit("_", 2)
        if len(parts) != 3 or not all(p.isdigit() for p in parts[1:]):
            raise ValueError(f"Unrecognized panorama identity: {key}")
        return provider, parts[0]
    return provider, key


def membership_bits(points, geometries):
    bits = np.zeros(len(points), dtype=np.uint32)
    for index, geometry in enumerate(geometries):
        shapely.prepare(geometry)
        # covers includes a point on a boundary; all intersected types survive.
        bits[shapely.covers(geometry, points)] |= np.uint32(1 << index)
    return bits


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    reference = json.loads((out / "reference_inventory.json").read_text())
    for layer, layer_spec in reference["layers"].items():
        if sha256(layer_spec["path"]) != layer_spec["sha256"]:
            raise RuntimeError(f"Source {layer} geometry changed since reference audit")
    source_signature = {
        "script": sha256(__file__),
        "reference": sha256(out / "reference_inventory.json"),
        "aoi": sha256(out / "study_area.gpkg"),
        "metadata": [{"path": str(p.resolve()), "bytes": p.stat().st_size,
                      "mtime_ns": p.stat().st_mtime_ns} for p in sorted(args.metadata.glob("*.parquet"))],
    }
    receipt = out / "corpus_inventory.json"
    required = [out / p for p in ("corpus_inventory.parquet", "held_provider_ids.parquet", "coverage_cells.parquet", "coverage_classes.parquet")]
    if receipt.exists() and all(p.exists() for p in required):
        previous = json.loads(receipt.read_text())
        if previous.get("input_signature") == source_signature and all(
                previous.get("output_sha256", {}).get(p.name) == sha256(p) for p in required):
            print(json.dumps({"status": "resumed_complete", **previous["counts"]}, indent=2))
            return
        raise RuntimeError("Existing inventory binding changed. Use a new output generation.")
    xmin, ymin, xmax, ymax = reference["study_domain_bounds_lv95"]
    data = ds.dataset(args.metadata, format="parquet")
    flt = ((ds.field("lv95_easting") >= xmin) & (ds.field("lv95_easting") <= xmax)
           & (ds.field("lv95_northing") >= ymin) & (ds.field("lv95_northing") <= ymax))
    frame = data.to_table(filter=flt).to_pandas()
    bbox_rows = len(frame)
    aoi = gpd.read_file(out / "study_area.gpkg").to_crs(2056).geometry.union_all()
    shapely.prepare(aoi)
    points = shapely.points(frame.lv95_easting, frame.lv95_northing)
    keep = shapely.covers(aoi, points)
    frame = frame.loc[keep].copy().reset_index(drop=True)
    points = points[keep]
    assert frame.global_index.is_unique and frame.image_uid.is_unique
    for layer, spec in reference["layers"].items():
        geometry = gpd.read_file(spec["path"]).to_crs(2056).dissolve(by="lt").geometry
        frame[f"wsl_{layer.lower()}_bits"] = membership_bits(points, [geometry.loc[c] for c in spec["class_order"]])
    identities = [provider_identity(s, k, t) for s, k, t in
                  zip(frame.source, frame.sample_key, frame.image_type)]
    frame["provider"] = [v[0] for v in identities]
    frame["provider_id"] = [v[1] for v in identities]
    frame["capture_key"] = frame.provider + ":" + frame.provider_id
    frame["corpus_role"] = "existing_corpus; model_fit_exposure_requires_release_join"
    frame["coordinate_status"] = np.where(
        (frame.source == "mapillary_sequence") & (frame.image_type == "img2"),
        "pair_second_anchor; canonical_coordinate_join_required", "original_manifest")
    frame["wsl_poly_covered"] = frame.wsl_poly_bits != 0
    frame["wsl_poly_memberships"] = [int(v).bit_count() for v in frame.wsl_poly_bits]
    # Exact coordinates are also retained; grid scales are engineering summaries.
    for width in (100, 250, 500, 1000, 2000):
        frame[f"cell_{width}m"] = (np.floor(frame.lv95_easting / width).astype(int).astype(str)
                                    + ":" + np.floor(frame.lv95_northing / width).astype(int).astype(str))
    frame.sort_values("global_index").to_parquet(required[0], index=False)
    held = frame[["provider", "provider_id"]].drop_duplicates().sort_values(["provider", "provider_id"])
    held.to_parquet(required[1], index=False)
    coverage = []
    for width in (100, 250, 500, 1000, 2000):
        c = frame.groupby([f"cell_{width}m", "provider"]).agg(
            image_rows=("global_index", "size"), provider_captures=("capture_key", "nunique"),
            easting=("lv95_easting", "mean"), northing=("lv95_northing", "mean")).reset_index()
        c = c.rename(columns={f"cell_{width}m": "cell"})
        c["width_m"] = width
        coverage.append(c)
    pd.concat(coverage, ignore_index=True).to_parquet(required[2], index=False)
    classes = []
    for layer, spec in reference["layers"].items():
        for i, label in enumerate(spec["class_order"]):
            sub = frame[(frame[f"wsl_{layer.lower()}_bits"] & (1 << i)) != 0]
            classes.append(dict(layer=layer, code=label, name=spec["class_names"][label],
                                image_rows=len(sub), provider_captures=sub.capture_key.nunique(),
                                occupied_500m_cells=sub.cell_500m.nunique(),
                                by_provider=sub.groupby("provider").size().to_dict()))
    pd.DataFrame(classes).to_parquet(required[3], index=False)
    counts = dict(bbox_image_rows=bbox_rows, exact_aoi_image_rows=len(frame),
                  distinct_provider_captures=len(held), poly_covered_rows=int(frame.wsl_poly_covered.sum()),
                  poly_unlabelled_rows=int((~frame.wsl_poly_covered).sum()),
                  overlapping_poly_rows=int((frame.wsl_poly_memberships > 1).sum()),
                  by_source=frame.source.value_counts().to_dict(),
                  provider_captures=held.provider.value_counts().to_dict())
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), restricted=True,
                  status="metadata_inventory_complete", input_signature=source_signature,
                  counts=counts, output_sha256={p.name: sha256(p) for p in required},
                  limitations=["Corpus membership is not evidence of model-fitting exposure.",
                               "Provider captures are not independent capture campaigns or visits.",
                               "POLY-unlabelled MAP gaps are excluded from POLY recovery, not all-negative targets.",
                               "Archived image pixels and member integrity have not been rechecked by this metadata inventory."])
    receipt.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META)
    run(parser.parse_args())
