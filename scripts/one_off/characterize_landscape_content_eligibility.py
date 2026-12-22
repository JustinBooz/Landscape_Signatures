#!/usr/bin/env python3
"""Audit which sources and places the photo-guided scene screen retains."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
INDEX = GP / "outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context"
ELIG = GP / "outputs_v2_vitl_tunnel_filtered_20260924/landscape_content_eligibility_t08_n05"
MANIFEST = GP / "outputs_v2_vitl_iso/manifest.parquet"
GEODATA = GP / "outputs_v2_vitl_iso/geodata_enriched.parquet"
OUT = ELIG / "coverage"


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    er = json.loads((ELIG / "complete.json").read_text())
    assert er["complete"]
    scores = np.load(INDEX / "scores.npy", mmap_mode="r")
    eligible = np.load(ELIG / "eligible.npy", mmap_mode="r")
    mf = pq.ParquetFile(MANIFEST)
    gf = pq.ParquetFile(GEODATA)
    assert mf.num_row_groups == gf.num_row_groups == 16
    counts = Counter()
    cells = Counter()
    start = 0
    for part in range(mf.num_row_groups):
        m = mf.read_row_group(part, columns=["global_index", "source", "lv95_easting", "lv95_northing"])
        g = gf.read_row_group(part, columns=["global_index", "canton"])
        end = start + len(m)
        assert len(m) == len(g)
        assert np.array_equal(m["global_index"].to_numpy(), np.arange(start, end))
        assert np.array_equal(g["global_index"].to_numpy(), np.arange(start, end))
        t, n = scores[start:end, 0], scores[start:end, 1]
        defined = np.isfinite(t) & np.isfinite(n)
        state = np.full(len(m), "eligible", dtype="U9")
        state[~defined] = "undefined"
        state[defined & (t >= 0.08)] = "tunnel"
        state[defined & (t < 0.08) & (n >= 0.05)] = "night"
        assert np.array_equal(state == "eligible", eligible[start:end])
        source = m["source"].to_pandas().astype(str).to_numpy()
        canton = g["canton"].to_pandas().fillna("unknown").astype(str).to_numpy()
        frame = pd.DataFrame({"source": source, "canton": canton, "state": state})
        for (s, c, z), number in frame.groupby(["source", "canton", "state"], dropna=False).size().items():
            counts[(str(s), str(c), str(z))] += int(number)
        east = np.floor(m["lv95_easting"].to_numpy() / 1000).astype(np.int64)
        north = np.floor(m["lv95_northing"].to_numpy() / 1000).astype(np.int64)
        key = (east << 32) | (north & 0xffffffff)
        for z in ["eligible", "tunnel", "night", "undefined"]:
            unique, number = np.unique(key[state == z], return_counts=True)
            cells.update({(int(k), z): int(v) for k, v in zip(unique, number)})
        start = end
        print("coverage", part + 1, "/", mf.num_row_groups, start, flush=True)
    assert start == er["rows"]
    frame = pd.DataFrame([(s, c, z, v) for (s, c, z), v in counts.items()],
                         columns=["source", "canton", "state", "images"])
    by_source = frame.groupby(["source", "state"], as_index=False).images.sum()
    by_canton = frame.groupby(["canton", "state"], as_index=False).images.sum()
    cell_rows = {}
    for (key, state), number in cells.items():
        cell_rows.setdefault(key, {"cell_key": key, "easting_km": key >> 32,
                                   "northing_km": key & 0xffffffff})[state] = number
    cell_frame = pd.DataFrame(cell_rows.values()).fillna(0)
    for z in ["eligible", "tunnel", "night", "undefined"]:
        cell_frame[z] = cell_frame[z].astype(np.int32)
    cell_frame["total"] = cell_frame[["eligible", "tunnel", "night", "undefined"]].sum(axis=1)
    cell_frame["retention"] = cell_frame.eligible / cell_frame.total
    OUT.mkdir(parents=True, exist_ok=True)
    by_source.to_csv(OUT / "source.csv", index=False)
    by_canton.to_csv(OUT / "canton.csv", index=False)
    frame.to_csv(OUT / "source_canton.csv", index=False)
    cell_frame.to_parquet(OUT / "cells_1km.parquet", index=False)
    source_summary = by_source.pivot(index="source", columns="state", values="images").fillna(0).astype(int)
    source_summary["total"] = source_summary.sum(axis=1)
    source_summary["retention"] = source_summary.get("eligible", 0) / source_summary.total
    result = dict(complete=True, rows=start, cells=len(cell_frame),
                  cells_without_eligible=int((cell_frame.eligible == 0).sum()),
                  cells_with_at_least_20=int((cell_frame.total >= 20).sum()),
                  source_retention={str(k): float(v) for k, v in source_summary.retention.items()},
                  products={p.name: sha(p) for p in OUT.iterdir() if p.suffix in [".csv", ".parquet"]},
                  inputs={str(p): sha(p) for p in [ELIG / "complete.json", MANIFEST, GEODATA, Path(__file__)]},
                  scope="Coverage-bias audit only. Canton and 1-km cells describe where photographs were retained; they are not evidence of photographed landscape content.")
    (OUT / "complete.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"source_retention": result["source_retention"],
                      "cells_without_eligible": result["cells_without_eligible"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
