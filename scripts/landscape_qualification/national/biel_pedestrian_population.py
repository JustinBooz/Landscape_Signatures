"""Adapt frozen Biel capture groups to the pedestrian pilot's parent CSV.

Capture groups are qualified over *all* partition splits before any spatial
filter. Only exact single-coordinate Apple/Google groups entirely in train/val
enter the 13 km halo; the inner 5 km box supplies targets. This reads metadata
columns only and does not use historical image UID/global index availability.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import pandas as pd
import pyarrow.parquet as pq


CORE = (2582947.325446364, 1218153.5603120516, 2587947.325446364, 1223153.5603120516)
HALO = (2578947.325446364, 1214153.5603120516, 2591947.325446364, 1227153.5603120516)
COLUMNS = ("provider", "camera_e", "camera_n", "source_capture_group", "split", "observation_id")
FIELDNAMES = ("source", "pano_id", "eligibility_basis", "regions", "spatial_splits",
              "exact_lv95_locations_m", "coordinate_conflict_over_10m",
              "original_splits", "observation_count")


def _inside(x: float, y: float, bbox: tuple[float, float, float, float]) -> bool:
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(partition: Path, output_dir: Path) -> Path:
    start = time.monotonic()
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = output_dir.parent / f".{output_dir.name}.{os.getpid()}.partial"
    if temp_dir.exists():
        raise FileExistsError(f"temporary directory already exists: {temp_dir}")
    temp_dir.mkdir()
    try:
        table = pq.read_table(partition, columns=list(COLUMNS))
        frame = table.to_pandas()
        if frame["observation_id"].isna().any() or frame["observation_id"].duplicated().any():
            raise ValueError("partition observation IDs must be nonmissing and unique")
        source_rows = len(frame)
        selected_bytes = int(frame.memory_usage(index=True, deep=True).sum())
        frame = frame.loc[frame["provider"].isin(("apple", "google"))].copy()
        if frame["source_capture_group"].isna().any():
            raise ValueError("Apple/Google capture group missing")
        grouped = frame.groupby(["provider", "source_capture_group"], sort=True, dropna=False)
        coords = grouped.agg(camera_e_min=("camera_e", "min"),
                             camera_e_max=("camera_e", "max"),
                             camera_n_min=("camera_n", "min"),
                             camera_n_max=("camera_n", "max"),
                             observation_count=("observation_id", "size"))
        splits = grouped["split"].agg(lambda values: tuple(sorted(set(values))))
        coords["splits"] = splits
        counters = Counter()
        counters["partition_rows"] = source_rows
        counters["apple_google_rows"] = len(frame)
        counters["all_apple_google_capture_groups"] = len(coords)
        path = temp_dir / "panorama_parent_bindings.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
            writer.writeheader()
            for (provider, capture_group), row in coords.iterrows():
                split_set = set(row.splits)
                if not split_set or not split_set <= {"train", "val"}:
                    counters["excluded_non_trainval_or_mixed_split"] += 1
                    continue
                x, y = float(row.camera_e_min), float(row.camera_n_min)
                if not all(math.isfinite(v) for v in (x, y, row.camera_e_max, row.camera_n_max)):
                    counters["excluded_nonfinite_coordinate"] += 1
                    continue
                if x != float(row.camera_e_max) or y != float(row.camera_n_max):
                    counters["excluded_nonexact_coordinate"] += 1
                    continue
                if not _inside(x, y, HALO):
                    counters["excluded_outside_halo"] += 1
                    continue
                region = "core" if _inside(x, y, CORE) else "context"
                n = int(row.observation_count)
                writer.writerow({"source": provider, "pano_id": capture_group,
                                 "eligibility_basis": "eligible_provider_pano_parent",
                                 "regions": json.dumps({region: n}, separators=(",", ":")),
                                 "spatial_splits": json.dumps({"dev": n}, separators=(",", ":")),
                                 "exact_lv95_locations_m": json.dumps([[x, y]], separators=(",", ":")),
                                 "coordinate_conflict_over_10m": "False",
                                 "original_splits": json.dumps(sorted(split_set), separators=(",", ":")),
                                 "observation_count": n})
                counters["eligible_parents"] += 1
                counters[f"eligible_{provider}_{region}_parents"] += 1
                counters[f"eligible_{region}_parents"] += 1
                counters["eligible_observation_rows"] += n
        del frame, table, coords, splits
        source = {"path": str(partition.resolve()), "bytes": partition.stat().st_size,
                  "sha256": _sha256(partition), "columns": list(COLUMNS)}
        script = Path(__file__)
        receipt = {"schema": "biel_pedestrian_population_adapter/1",
                   "created_utc": datetime.now(timezone.utc).isoformat(),
                   "source": source,
                   "code": {"path": str(script.resolve()), "sha256": _sha256(script)},
                   "policy": {"coordinate_frame": "EPSG:2056", "core_bbox": CORE,
                              "halo_bbox": HALO, "grouping": "provider + source_capture_group across all splits",
                              "split": "entire group split set must be subset of train,val; reported as dev for driver",
                              "coordinate": "one exact camera_e,camera_n per group; no proximity merge",
                              "provider": "Apple and Google only in this adapter",
                              "availability": "partition observation identity; historical image_uid/global_index ignored",
                              "ledger": "not read; root verified partition observation_id membership independently"},
                   "counts": dict(counters), "selected_dataframe_bytes": selected_bytes,
                   "elapsed_seconds": time.monotonic() - start,
                   "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "output": {"path": str(output_dir / path.name), "bytes": path.stat().st_size,
                              "sha256": _sha256(path)}}
        (temp_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
        temp_dir.rename(output_dir)
        return output_dir
    except Exception:
        # The partial directory is retained for a diagnosed, targeted retry.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.partition, args.output_dir))


if __name__ == "__main__":
    main()
