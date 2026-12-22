#!/usr/bin/env python3
"""Checkpoint-guarded, source-aware 1-km field summary of t08 F3 candidates."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
PROJ = GP / "outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso/full_axis_projection_axes_2_3_4"
CONTEXT = GP / "outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context"
MANIFEST = GP / "outputs_v2_7b/manifest.parquet"
OUT = PROJ / "geographic_diagnostic_1km"
SPEC = ROOT / "v2/f3_geographic_diagnostic_20260924.md"
SOURCES = ("apple", "commons", "flickr", "google", "mapillary_expansion",
           "mapillary_pano", "mapillary_pano_ch", "mapillary_sequence")
POPS = ("t08_n05", "t05_n05")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def save(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main():
    projection = json.loads((PROJ / "complete.json").read_text())
    assert projection["complete"] and projection["axes"] == [2, 3, 4]
    assert projection["scores_sha256"] == sha(PROJ / "scores.npy")
    context = json.loads((CONTEXT / "complete.json").read_text())
    assert context["complete"] and context["rows"] == projection["rows"]
    assert context["scores_sha256"] == sha(CONTEXT / "scores.npy")
    assert pq.ParquetFile(MANIFEST).metadata.num_rows == projection["rows"]
    OUT.mkdir(exist_ok=True)
    expected = dict(projection_sha256=sha(PROJ / "complete.json"),
                    context_sha256=sha(CONTEXT / "complete.json"),
                    manifest=identity(MANIFEST), spec_sha256=sha(SPEC),
                    script_sha256=sha(__file__), axes=[2, 3, 4],
                    populations=list(POPS), cell_m=1000, crs="EPSG:2056")
    prepared = OUT / "prepared.json"
    if prepared.exists():
        assert json.loads(prepared.read_text()) == expected
    else:
        save(prepared, expected)
    if (OUT / "complete.json").exists():
        result = json.loads((OUT / "complete.json").read_text())
        assert result["complete"] and result["prepared_sha256"] == sha(prepared)
        for name, digest in result["products"].items():
            assert sha(OUT / name) == digest
        print("verified completed geographic diagnostic", flush=True)
        return
    scores = np.load(PROJ / "scores.npy", mmap_mode="r")
    exposure = np.load(CONTEXT / "scores.npy", mmap_mode="r")
    assert scores.shape == (projection["rows"], 3) and len(exposure) == len(scores)
    prepared_hash = sha(prepared)
    batch_dir = OUT / "batches"
    batch_dir.mkdir(exist_ok=True)
    accum = {}
    read = 0
    eligible = np.zeros(2, np.int64)
    admitted = np.zeros(2, np.int64)
    file = pq.ParquetFile(MANIFEST)
    for batch in file.iter_batches(batch_size=250_000,
            columns=["global_index", "lv95_easting", "lv95_northing", "source"]):
        frame = batch.to_pandas()
        count = len(frame)
        stop = read + count
        row = frame.global_index.to_numpy(np.int64)
        assert np.array_equal(row, np.arange(read, stop, dtype=np.int64))
        shard = batch_dir / f"batch_{read:08d}_{stop:08d}.parquet"
        checkpoint = batch_dir / f"batch_{read:08d}_{stop:08d}.json"
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            assert state["prepared_sha256"] == prepared_hash
            assert state["start"] == read and state["stop"] == stop
            assert state["product_sha256"] == sha(shard)
            local = pd.read_parquet(shard)
            eligible += np.asarray(state["eligible"], np.int64)
            admitted += np.asarray(state["admitted"], np.int64)
            for item in local.itertuples(index=False):
                stats = np.asarray(item[1:], np.float64)
                old = accum.get(int(item.key))
                if old is None:
                    accum[int(item.key)] = stats
                else:
                    old += stats
            read = stop
            continue
        x = frame.lv95_easting.to_numpy(np.float64)
        y = frame.lv95_northing.to_numpy(np.float64)
        source = pd.Categorical(frame.source, categories=SOURCES).codes.astype(np.int64)
        assert (source >= 0).all()
        value = np.asarray(scores[read:stop], np.float32)
        response = np.asarray(exposure[read:stop, :2], np.float32)
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(value).all(1) & np.isfinite(response).all(1)
        cell_x = np.floor(np.where(np.isfinite(x), x, 0) / 1000).astype(np.int64)
        cell_y = np.floor(np.where(np.isfinite(y), y, 0) / 1000).astype(np.int64)
        assert ((cell_x[finite] > 0) & (cell_y[finite] > 0) & (cell_y[finite] < 10000)).all()
        local_eligible = np.zeros(2, np.int64)
        local_admitted = np.zeros(2, np.int64)
        local_rows = []
        for pop, threshold in enumerate((.08, .05)):
            exposure_keep = np.isfinite(response).all(1) & (response[:, 0] < threshold) & (response[:, 1] < .05)
            local_eligible[pop] = int(exposure_keep.sum())
            keep = finite & exposure_keep
            local_admitted[pop] = int(keep.sum())
            if not keep.any():
                continue
            # Population, source and 1-km cell are all encoded in a unique int64 key.
            key = ((cell_x[keep] * 10000 + cell_y[keep]) * len(SOURCES) + source[keep]) * 2 + pop
            unique, inverse = np.unique(key, return_inverse=True)
            z = value[keep]
            sums = np.stack([np.bincount(inverse),
                *[np.bincount(inverse, weights=z[:, i]) for i in range(3)],
                *[np.bincount(inverse, weights=z[:, i] ** 2) for i in range(3)]], axis=1)
            for key_, stats in zip(unique, sums):
                local_rows.append((int(key_), *stats.tolist()))
                old = accum.get(int(key_))
                if old is None:
                    accum[int(key_)] = stats
                else:
                    old += stats
        pd.DataFrame(local_rows, columns=["key", "n", "sum_2", "sum_3", "sum_4",
                                         "sq_2", "sq_3", "sq_4"]).to_parquet(shard, index=False)
        save(checkpoint, dict(start=read, stop=stop, eligible=local_eligible.tolist(),
                              admitted=local_admitted.tolist(), prepared_sha256=prepared_hash,
                              product_sha256=sha(shard)))
        eligible += local_eligible
        admitted += local_admitted
        read = stop
        if read % 2_000_000 < count:
            print(f"aggregated {read:,}/{len(scores):,}", flush=True)
    assert read == len(scores)
    assert tuple(eligible) == (15_669_707, 15_420_542), tuple(eligible)
    rows = []
    for key, stats in sorted(accum.items()):
        pop = key % 2
        source = (key // 2) % len(SOURCES)
        cell = key // (2 * len(SOURCES))
        n = int(stats[0])
        mean = stats[1:4] / n
        variance = np.maximum(stats[4:7] / n - mean ** 2, 0)
        rows.append(dict(population=POPS[pop], source=SOURCES[source],
                         cell_x_km=cell // 10000, cell_y_km=cell % 10000,
                         n=n, **{f"mean_axis_{a}": float(mean[i]) for i, a in enumerate((2, 3, 4))},
                         **{f"sd_axis_{a}": float(np.sqrt(variance[i])) for i, a in enumerate((2, 3, 4))}))
    detail = pd.DataFrame(rows)
    detail.to_parquet(OUT / "cell_sources.parquet", index=False)
    support = detail[detail.n >= 5]
    grouped = support.groupby(["population", "cell_x_km", "cell_y_km"], sort=True)
    cells = grouped.agg(supported_sources=("source", "nunique"),
                        supported_frames=("n", "sum"),
                        **{f"balanced_axis_{a}": (f"mean_axis_{a}", "mean") for a in (2, 3, 4)}).reset_index()
    cells["multi_source"] = cells.supported_sources >= 2
    cells.to_parquet(OUT / "cells.parquet", index=False)
    result = dict(complete=True, prepared_sha256=sha(prepared), rows=read,
                  eligible={POPS[i]: int(eligible[i]) for i in range(2)},
                  admitted={POPS[i]: int(admitted[i]) for i in range(2)},
                  cell_source_rows=len(detail), cell_rows=len(cells),
                  multi_source_cells=int(cells.multi_source.sum()),
                  products={name: sha(OUT / name) for name in ("cell_sources.parquet", "cells.parquet")},
                  scope="Descriptive score geography only; no pictured-content or STL inference.")
    save(OUT / "complete.json", result)
    print(json.dumps({k: result[k] for k in ("eligible", "admitted", "cell_source_rows", "cell_rows", "multi_source_cells")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
