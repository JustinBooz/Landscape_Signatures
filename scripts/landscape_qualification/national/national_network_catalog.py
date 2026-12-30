"""Nationwide panorama metadata for the frozen-model network conditioner.

No score payload is opened here. Original partition labels survive unchanged;
test observations can have geometric attachments but never supply query scores
or context in this implementation. Partial panorama support remains explicit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "national-network-catalog-1"
PANORAMA_CODES = (0, 1, 2, 3)
SOURCE_NAMES = ("google", "mapillary_pano", "mapillary_pano_ch", "apple")
COLUMNS = ["capture_id", "source_code", "capture_e", "capture_n", "group_id",
           "capture_track", "n_canonical_views", "n_supported_views",
           "capture_supported", "development_only", "season", "year",
           "identity_stratum", "coord_basis", "population"]


def stamp(path):
    p = Path(path).resolve(); s = p.stat()
    return {"path": str(p), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def build(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = {"version": VERSION, "source": stamp(source), "columns": COLUMNS,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    receipt_path = output / "manifest.json"
    result = output / "catalog.parquet"
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        if old["binding"] != binding or old["output"] != stamp(result):
            raise ValueError("Existing catalog binding changed; choose a new output directory")
        return old
    started = time.monotonic()
    source_file = pq.ParquetFile(source)
    compressed_bytes = sum(source_file.metadata.row_group(i).column(
        source_file.schema_arrow.get_field_index(c)).total_compressed_size
        for i in range(source_file.num_row_groups) for c in COLUMNS)
    census, groups = Counter(), Counter()
    writer = None
    temp = result.with_suffix(".partial.parquet")
    previous_id = -1
    try:
        for batch in source_file.iter_batches(columns=COLUMNS, batch_size=262144):
            frame = batch.to_pandas()
            ids = frame.capture_id.to_numpy()
            if len(ids) and (ids[0] <= previous_id or np.any(np.diff(ids) <= 0)):
                raise ValueError("Capture IDs must be unique and increasing")
            if len(ids): previous_id = int(ids[-1])
            census["all_released_captures"] += len(frame)
            pano = frame.source_code.isin(PANORAMA_CODES)
            coords = np.isfinite(frame.capture_e) & np.isfinite(frame.capture_n)
            support = frame.capture_supported & (frame.n_supported_views > 0)
            valid_track = frame.capture_track.isin((0, 1, 2, 3))
            if not valid_track.all():
                raise ValueError("Unknown partition code; fail closed")
            if ((frame.n_supported_views < 0) |
                (frame.n_supported_views > frame.n_canonical_views)).any():
                raise ValueError("Inconsistent capture support")
            census["non_panorama_source"] += int((~pano).sum())
            census["panorama_source"] += int(pano.sum())
            census["panorama_missing_coordinates"] += int((pano & ~coords).sum())
            census["panorama_no_supported_view"] += int((pano & ~support).sum())
            selected = frame.loc[pano & coords & support].copy()
            selected["complete_four_supported"] = ((selected.n_canonical_views == 4) &
                                                   (selected.n_supported_views == 4))
            selected["score_access"] = selected.capture_track != 3
            selected["fit_context_access"] = selected.capture_track == 0
            selected["source_name"] = [SOURCE_NAMES[int(i)] for i in selected.source_code]
            census["catalog_rows"] += len(selected)
            census["score_access_rows"] += int(selected.score_access.sum())
            census["fit_context_rows"] += int(selected.fit_context_access.sum())
            census["test_metadata_only_rows"] += int((~selected.score_access).sum())
            census["complete_four_supported_rows"] += int(selected.complete_four_supported.sum())
            grouped = selected.groupby(["source_name", "capture_track",
                                        "n_canonical_views", "n_supported_views"]).size()
            groups.update({tuple(str(x) for x in k): int(v) for k, v in grouped.items()})
            table = pa.Table.from_pandas(selected, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
            writer.write_table(table)
        if writer is None:
            raise ValueError("No input batches")
        writer.close(); writer = None
        temp.replace(result)
    finally:
        if writer is not None: writer.close()
    if stamp(source) != binding["source"]:
        raise ValueError("Source metadata changed during catalog construction")
    receipt = {"binding": binding, "census": dict(census),
               "source_track_support_counts": [{"key": list(k), "n": v}
                   for k, v in sorted(groups.items())],
               "output": stamp(result), "elapsed_seconds": time.monotonic()-started,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "selected_compressed_source_bytes": compressed_bytes,
               "physical_io_metered": False,
               "score_payloads_read": False,
               "policy": {"panoramas": "source enum from national schema; no heuristic frame classifier",
                          "partial_views": "retained, with original view counts; not called complete rings",
                          "protected_test": "metadata and attachment only; no score access",
                          "context_default": "fit track only; no test or calibration leakage",
                          "use": "descriptive conditioning; no new fitting or confirmation claims"}}
    receipt_path.write_text(json.dumps(receipt, indent=2)+"\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    record = build(args.source, args.output)
    print(json.dumps({"census": record["census"], "elapsed_seconds": record["elapsed_seconds"],
                      "output": record["output"]}, indent=2))
