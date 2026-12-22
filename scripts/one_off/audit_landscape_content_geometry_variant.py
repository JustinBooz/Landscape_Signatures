#!/usr/bin/env python3
"""Independent full UID/index and spread-vector audit of eligible geometry."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
OUT = GP / "outputs_v2_vitl_content_geometry"
SOURCE = GP / "outputs_v2_vitl_iso"
SOURCE_VECTOR = GP / "outputs_v2_vitl_tunnel_filtered_20260924/iso_embeddings_normed.mmap"
ELIG = GP / "outputs_v2_vitl_tunnel_filtered_20260924/landscape_content_eligibility_t08_n05"
N, D = 16_576_564, 1024


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    receipt = json.loads((OUT / "complete.json").read_text())
    assert receipt["complete"] and receipt["original_rows"] == N
    m = receipt["rows"]
    eligible = np.load(ELIG / "eligible.npy", mmap_mode="r")
    original = np.load(OUT / "original_row.npy", mmap_mode="r")
    assert len(eligible) == N and len(original) == m and original.dtype == np.int32
    assert np.array_equal(np.flatnonzero(eligible), original)
    src = pq.ParquetFile(SOURCE / "manifest.parquet")
    dst = pq.ParquetFile(OUT / "manifest.parquet")
    geo = pq.ParquetFile(OUT / "geodata_enriched.parquet")
    assert src.num_row_groups == dst.num_row_groups == geo.num_row_groups == 16
    source_start = output_start = 0
    groups = []
    for part in range(src.num_row_groups):
        a = src.read_row_group(part, columns=["image_uid", "global_index"])
        b = dst.read_row_group(part, columns=["image_uid", "global_index", "original_global_index"])
        g = geo.read_row_group(part, columns=["image_uid", "global_index", "original_global_index"])
        source_end = source_start + len(a)
        output_end = output_start + int(eligible[source_start:source_end].sum())
        assert len(b) == len(g) == output_end - output_start
        filtered = a.filter(pa.array(eligible[source_start:source_end]))
        assert pc.all(pc.equal(filtered["image_uid"], b["image_uid"])).as_py()
        assert pc.all(pc.equal(b["image_uid"], g["image_uid"])).as_py()
        expected_original = np.asarray(original[output_start:output_end], np.int64)
        expected_new = np.arange(output_start, output_end, dtype=np.int64)
        assert np.array_equal(filtered["global_index"].to_numpy(), expected_original)
        for table in [b, g]:
            assert np.array_equal(table["original_global_index"].to_numpy(), expected_original)
            assert np.array_equal(table["global_index"].to_numpy(), expected_new)
        groups.append(dict(source_start=source_start, source_end=source_end,
                           output_start=output_start, output_end=output_end))
        source_start, output_start = source_end, output_end
        print("UID/index group", part + 1, "/", src.num_row_groups, output_end, flush=True)
    assert source_start == N and output_start == m
    old = np.memmap(SOURCE_VECTOR, dtype=np.float16, mode="r", shape=(N, D))
    new = np.memmap(OUT / "embeddings_normed.mmap", dtype=np.float16, mode="r", shape=(m, D))
    sample = np.unique(np.linspace(0, m - 1, 257, dtype=np.int64))
    assert len(sample) == 257
    assert np.array_equal(np.asarray(old[original[sample]]), np.asarray(new[sample]))
    result = dict(ok=True, rows=m, original_rows=N, full_uid_index_rows=m,
                  full_uid_index_groups=groups, exact_vector_samples=len(sample),
                  source_vector_sha256=sha(SOURCE_VECTOR),
                  inputs={str(path): sha(path) for path in
                          [OUT / "complete.json", ELIG / "complete.json", Path(__file__)]},
                  scope="All eligible manifest and geodata UIDs/indexes exact in original order; 257 spread fp16 vector rows exact")
    target = OUT / "audit.json"
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, indent=2) + "\n")
    print("AUDIT PASS", m, "full UID/index rows,", len(sample), "exact vectors", flush=True)


if __name__ == "__main__":
    main()
