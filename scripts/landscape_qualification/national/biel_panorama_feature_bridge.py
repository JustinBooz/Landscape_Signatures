"""Metadata-only bridge from frozen Biel capture parents to four-view inputs.

This does not open image, teacher, atom, attention, relation, or model arrays.
It identifies exact four-face Google/Apple parent locations for a later frozen
representation-context comparison, with per-face recorded FOV and identities.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


REQUIRED_VIEWS = {
    "google": ("0_180.img1", "90_270.img1", "0_180.img2", "90_270.img2"),
    "apple": ("face0_face2.img1", "face1_face3.img1", "face0_face2.img2", "face1_face3.img2"),
}
PARTITION_COLUMNS = ("observation_id", "provider", "source_capture_group", "split", "global_index")
LEDGER_COLUMNS = ("observation_id", "provider_view", "stored_hfov_deg", "provider_id")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _schema_cost(path: Path, columns: tuple[str, ...]) -> dict:
    pf = pq.ParquetFile(path)
    indices = [pf.schema_arrow.get_field_index(name) for name in columns]
    if any(index < 0 for index in indices):
        raise ValueError(f"missing columns in {path}: {columns}")
    compressed = sum(pf.metadata.row_group(i).column(j).total_compressed_size
                     for i in range(pf.metadata.num_row_groups) for j in indices)
    return {"rows": pf.metadata.num_rows, "selected_compressed_bytes": compressed,
            "columns": list(columns), "path": str(path.resolve()), "file_bytes": path.stat().st_size}


def build(parent_csv: Path, partition: Path, ledger: Path, output_dir: Path,
          cache_manifest: Path) -> Path:
    began = time.monotonic()
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    parent_rows = []
    with parent_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source"] not in REQUIRED_VIEWS:
                continue
            region = json.loads(row["regions"])
            splits = json.loads(row["original_splits"])
            coords = json.loads(row["exact_lv95_locations_m"])
            if len(coords) != 1 or not set(splits) <= {"train", "val"}:
                raise ValueError("parent adapter violates exact coordinate or split policy")
            parent_rows.append({"parent_key": row["source"] + ":" + row["pano_id"],
                                "source": row["source"], "pano_id": row["pano_id"],
                                "region": "core" if "core" in region else "context",
                                "x": float(coords[0][0]), "y": float(coords[0][1]),
                                "original_splits_json": json.dumps(splits)})
    parents = pd.DataFrame(parent_rows).set_index("parent_key", verify_integrity=True)
    part_cost = _schema_cost(partition, PARTITION_COLUMNS)
    ledger_cost = _schema_cost(ledger, LEDGER_COLUMNS)
    part = pq.read_table(partition, columns=list(PARTITION_COLUMNS)).to_pandas()
    part["parent_key"] = part.provider + ":" + part.source_capture_group
    part = part.loc[part.parent_key.isin(parents.index)]
    if not set(part.split.unique()) <= {"train", "val"}:
        raise ValueError("protected split leaked through parent binding")
    if part.observation_id.isna().any() or part.observation_id.duplicated().any():
        raise ValueError("partition observation identity missing or duplicated")
    led = pq.read_table(ledger, columns=list(LEDGER_COLUMNS)).to_pandas()
    if led.observation_id.isna().any() or led.observation_id.duplicated().any():
        raise ValueError("ledger observation identity missing or duplicated")
    rows = part.merge(led, on="observation_id", how="left", validate="one_to_one")
    if rows.provider_view.isna().any():
        raise ValueError("eligible partition observation missing from ledger")
    cache = json.loads(cache_manifest.read_text())
    if cache.get("status") != "complete" or cache["rows"]["n"] != 220105:
        raise ValueError("expected frozen completed train/validation cache")
    # Cache identity is the frozen partition. Its per-view y_img/y_bands and
    # relation targets exist, but no cached panorama-native context is inferred.
    if cache["data_identity"]["partition_sha256"] != _sha(partition):
        raise ValueError("cache and partition source hashes differ")
    if len(rows) != 170098:
        raise ValueError(f"eligible parent observation count changed: {len(rows)}")
    records = []
    incomplete = Counter()
    for key, group in rows.groupby("parent_key", sort=True):
        info = parents.loc[key]
        expected = REQUIRED_VIEWS[info.source]
        actual = set(group.provider_view.astype(str))
        if len(group) != 4 or actual != set(expected):
            incomplete[f"{info.source}_{info.region}"] += 1
            continue
        ordered = group.set_index("provider_view").loc[list(expected)]
        fovs = ordered.stored_hfov_deg.astype(float).tolist()
        if not all(0 < fov <= 90 for fov in fovs):
            incomplete[f"{info.source}_{info.region}_invalid_fov"] += 1
            continue
        ids = ordered.provider_id.astype(str).unique()
        if len(ids) != 1:
            incomplete[f"{info.source}_{info.region}_mixed_provider_id"] += 1
            continue
        records.append({"parent_key": key, "provider": info.source,
                        "provider_id": ids[0], "region": info.region,
                        "x": float(info.x), "y": float(info.y),
                        "original_splits_json": info.original_splits_json,
                        "view_labels_json": json.dumps(expected),
                        "observation_ids_json": json.dumps(ordered.observation_id.astype(str).tolist()),
                        "partition_global_indices_json": json.dumps(ordered.global_index.astype(int).tolist()),
                        "fov_deg_by_slot_json": json.dumps(fovs),
                        "four_view_geometry": "google_equilib_90" if info.source == "google"
                                               else "apple_raw_face_capped_fov"})
    out = output_dir / "four_view_candidates.parquet"
    pq.write_table(pa.Table.from_pylist(records), out, compression="zstd")
    counts = Counter((record["provider"], record["region"]) for record in records)
    site_counts = len({(record["x"], record["y"]) for record in records})
    inputs = {"parent_csv": {"path": str(parent_csv.resolve()), "bytes": parent_csv.stat().st_size,
                             "sha256": _sha(parent_csv)},
              "partition": {**part_cost, "sha256": _sha(partition)},
              "ledger": ledger_cost,
              "cache_manifest": {"path": str(cache_manifest.resolve()),
                                 "sha256": _sha(cache_manifest), "bytes": cache_manifest.stat().st_size}}
    result = {"schema": "biel_panorama_feature_bridge/1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "status": "metadata_only_candidates", "inputs": inputs,
              "code_sha256": _sha(Path(__file__)),
              "selected_compressed_parquet_bytes": part_cost["selected_compressed_bytes"] + ledger_cost["selected_compressed_bytes"],
              "eligible_parent_count": len(parents), "eligible_observation_rows": len(rows),
              "complete_four_view_parent_count": len(records), "complete_four_view_exact_site_count": site_counts,
              "complete_four_view_by_provider_region": {f"{a}_{b}": n for (a, b), n in counts.items()},
              "incomplete_or_rejected_by_provider_region": dict(incomplete),
              "cache": {"rows_train_val": cache["rows"], "targets": cache["targets"],
                        "precision": cache["precision"], "code_support": cache["code_support"]},
              "output": {"path": str(out), "bytes": out.stat().st_size, "sha256": _sha(out)},
              "elapsed_seconds": time.monotonic() - began,
              "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (output_dir / "inputs.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-csv", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.parent_csv, args.partition, args.ledger, args.output_dir,
                args.cache_manifest))


if __name__ == "__main__":
    main()
