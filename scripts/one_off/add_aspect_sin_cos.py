"""Add aspect_sin / aspect_cos columns to geodata_enriched.parquet.

Reads aspect_deg (range [0, 360), nulls preserved), computes
sin(2π·deg/360) and cos(2π·deg/360), and rewrites the parquet atomically.
Null aspect_deg → null aspect_sin and aspect_cos (data.py owns mask handling).
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "graph_pipeline"),
)
import config  # noqa: E402

SRC = os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet")
DST_TMP = SRC + ".tmp"
BACKUP = SRC + ".bak"


def main() -> None:
    if not os.path.exists(SRC):
        raise SystemExit(f"missing: {SRC}")

    table = pq.read_table(SRC)
    cols = table.column_names
    if "aspect_deg" not in cols:
        raise SystemExit("geodata_enriched.parquet has no aspect_deg column")
    if "aspect_sin" in cols or "aspect_cos" in cols:
        print("aspect_sin / aspect_cos already present — nothing to do")
        return

    aspect = table["aspect_deg"].to_pandas().astype("float32")
    rad = np.deg2rad(aspect.to_numpy())
    sin_vals = np.sin(rad).astype("float32")
    cos_vals = np.cos(rad).astype("float32")
    mask = aspect.isna().to_numpy()
    sin_vals[mask] = np.nan
    cos_vals[mask] = np.nan

    n_nan = int(mask.sum())
    print(f"rows: {len(aspect):,}  aspect_deg null: {n_nan:,}")

    sin_arr = pa.array(sin_vals, type=pa.float32())
    cos_arr = pa.array(cos_vals, type=pa.float32())

    new_table = table.append_column("aspect_sin", sin_arr).append_column("aspect_cos", cos_arr)

    pq.write_table(new_table, DST_TMP, compression="snappy")

    if not os.path.exists(BACKUP):
        os.link(SRC, BACKUP)
        print(f"hard-linked backup at {BACKUP}")
    os.replace(DST_TMP, SRC)
    print(f"wrote {SRC}  cols: {len(new_table.column_names)}")


if __name__ == "__main__":
    main()
