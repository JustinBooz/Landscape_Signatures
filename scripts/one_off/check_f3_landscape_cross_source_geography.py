#!/usr/bin/env python3
"""Compare candidate F3 coordinate fields within the same 1-km cells across sources."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "graph_pipeline/outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso/full_axis_projection_axes_2_3_4/geographic_diagnostic_1km"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def correlation(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def main():
    receipt = json.loads((BASE / "complete.json").read_text())
    assert receipt["complete"] and receipt["products"]["cell_sources.parquet"] == sha(BASE / "cell_sources.parquet")
    data = pd.read_parquet(BASE / "cell_sources.parquet")
    out = BASE / "cross_source_field_20260924.json"
    result = dict(scope="Within the same 1-km EPSG:2056 cell, per-source means; exploratory field replication, not photographic identity or season control.",
                  input_sha256=sha(BASE / "cell_sources.parquet"), script_sha256=sha(__file__), min_frames_per_source_cell=10,
                  populations={})
    for population in ("t08_n05", "t05_n05"):
        frame = data[(data.population == population) & (data.n >= 10)].copy()
        frame["cell"] = frame.cell_x_km * 10000 + frame.cell_y_km
        sources = sorted(frame.source.unique())
        pop = dict(qualifying_cell_source_rows=int(len(frame)), source_pairs={})
        for first, second in itertools.combinations(sources, 2):
            a = frame.loc[frame.source == first].set_index("cell")
            b = frame.loc[frame.source == second].set_index("cell")
            joined = a[[f"mean_axis_{i}" for i in (2, 3, 4)]].join(
                b[[f"mean_axis_{i}" for i in (2, 3, 4)]], how="inner", lsuffix="_a", rsuffix="_b")
            if len(joined) < 30:
                continue
            item = dict(cells=int(len(joined)))
            for axis in (2, 3, 4):
                x = joined[f"mean_axis_{axis}_a"].to_numpy(np.float64)
                y = joined[f"mean_axis_{axis}_b"].to_numpy(np.float64)
                item[f"axis_{axis}"] = dict(pearson=correlation(x, y),
                    same_direction_fraction=float(np.mean((x - np.median(x)) * (y - np.median(y)) >= 0)),
                    mean_difference=float(np.mean(x-y)), sd_difference=float(np.std(x-y)))
            pop["source_pairs"][first+"__"+second] = item
        result["populations"][population] = pop
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(out)
    print(json.dumps({p: {"pairs":len(v["source_pairs"]), "cells_min":min([x["cells"] for x in v["source_pairs"].values()], default=0)} for p,v in result["populations"].items()}, indent=2))


if __name__ == "__main__":
    main()
