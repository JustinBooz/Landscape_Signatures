#!/usr/bin/env python3
"""Build a dense, original-row-auditable full eligible-image geometry variant."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
ELIG = GP / "outputs_v2_vitl_tunnel_filtered_20260924/landscape_content_eligibility_t08_n05"
SOURCE = GP / "outputs_v2_vitl_tunnel_filtered_20260924/iso_embeddings_normed.mmap"
META = GP / "outputs_v2_vitl_iso"
OUT = GP / "outputs_v2_vitl_content_geometry"
SPEC = ROOT / "v2/f3_landscape_content_eligibility_20260924.md"
N, D = 16_576_564, 1024


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(content, indent=2) + "\n")
    tmp.replace(path)


def identity(path):
    st = path.stat()
    return dict(path=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def array_sha(values):
    digest = hashlib.sha256()
    for start in range(0, len(values), 8192):
        digest.update(np.ascontiguousarray(values[start:start + 8192]).tobytes())
    return digest.hexdigest()


def put_column(table, name, values):
    idx = table.schema.get_field_index(name)
    assert idx >= 0
    return table.set_column(idx, name, pa.array(values, type=table.schema.field(idx).type))


def build_vector(mask, rows, starts):
    target = OUT / "embeddings_normed.mmap"
    receipts = OUT / "vector_parts"
    receipts.mkdir(exist_ok=True)
    existing = list(receipts.glob("*.json"))
    if target.exists():
        assert target.stat().st_size == len(rows) * D * 2
    else:
        assert not existing, "Receipts without vector output"
        with open(target, "wb") as handle:
            handle.truncate(len(rows) * D * 2)
    src = np.memmap(SOURCE, dtype=np.float16, mode="r", shape=(N, D))
    dst = np.memmap(target, dtype=np.float16, mode="r+", shape=(len(rows), D))
    for part in range(len(starts) - 1):
        start, end = starts[part:part + 2]
        output_start = int(np.searchsorted(rows, start))
        output_end = int(np.searchsorted(rows, end))
        rp = receipts / f"{part:02d}.json"
        if rp.exists():
            recorded = json.loads(rp.read_text())
            assert recorded["source_start"] == start and recorded["source_end"] == end
            assert recorded["output_start"] == output_start and recorded["output_end"] == output_end
            assert recorded["sha256"] == array_sha(dst[output_start:output_end])
        else:
            subset = rows[output_start:output_end]
            assert len(subset) == int(mask[start:end].sum())
            for j in range(0, len(subset), 8192):
                take = subset[j:j + 8192]
                dst[output_start + j:output_start + j + len(take)] = src[take]
            dst.flush()
            recorded = dict(source_start=start, source_end=end,
                            output_start=output_start, output_end=output_end,
                            sha256=array_sha(dst[output_start:output_end]))
            save(rp, recorded)
        print("vectors", part + 1, "/", len(starts) - 1, output_end, "/", len(rows), flush=True)
    del dst, src
    return {p.name: sha(p) for p in sorted(receipts.glob("*.json"))}


def build_tables(mask, rows, starts):
    manifest_path = OUT / "manifest.parquet"
    geodata_path = OUT / "geodata_enriched.parquet"
    align_path = OUT / "cross_variant_alignment_vitl_content.parquet"
    if all(p.exists() for p in [manifest_path, geodata_path, align_path]):
        assert pq.ParquetFile(manifest_path).metadata.num_rows == len(rows)
        assert pq.ParquetFile(geodata_path).metadata.num_rows == len(rows)
        assert pq.ParquetFile(align_path).metadata.num_rows == len(rows)
        return
    for p in [manifest_path, geodata_path, align_path]:
        assert not p.exists(), "Partial final table; refuse mixed generation"
    source_manifest = pq.ParquetFile(META / "manifest.parquet")
    source_geodata = pq.ParquetFile(META / "geodata_enriched.parquet")
    assert source_manifest.num_row_groups == source_geodata.num_row_groups == len(starts) - 1
    tmp_m = manifest_path.with_suffix(".tmp.parquet")
    tmp_g = geodata_path.with_suffix(".tmp.parquet")
    tmp_a = align_path.with_suffix(".tmp.parquet")
    for p in [tmp_m, tmp_g, tmp_a]:
        p.unlink(missing_ok=True)
    writers = [None, None, None]
    try:
        for part in range(source_manifest.num_row_groups):
            start, end = starts[part:part + 2]
            local = pa.array(mask[start:end])
            manifest = source_manifest.read_row_group(part)
            geo = source_geodata.read_row_group(part)
            assert len(manifest) == len(geo) == end - start
            assert pc.all(pc.equal(manifest["image_uid"], geo["image_uid"])).as_py()
            assert np.array_equal(manifest["global_index"].to_numpy(), np.arange(start, end))
            assert np.array_equal(geo["global_index"].to_numpy(), np.arange(start, end))
            manifest = manifest.filter(local)
            geo = geo.filter(local)
            output_start = int(np.searchsorted(rows, start))
            output_end = int(np.searchsorted(rows, end))
            assert len(manifest) == len(geo) == output_end - output_start
            original = np.asarray(rows[output_start:output_end], np.int64)
            new = np.arange(output_start, output_end, dtype=np.int64)
            manifest = manifest.append_column("original_global_index", pa.array(original))
            geo = geo.append_column("original_global_index", pa.array(original))
            manifest = put_column(manifest, "global_index", new)
            geo = put_column(geo, "global_index", new)
            assert pc.all(pc.equal(manifest["image_uid"], geo["image_uid"])).as_py()
            alignment = pa.table({
                "image_uid": manifest["image_uid"],
                "image_id_vitl_v2": manifest["image_id"],
                "image_id_vitl_content_v2": manifest["image_id"],
                "global_index_vitl_v2": pa.array(original),
                "global_index_vitl_content_v2": pa.array(new),
                "confident": pa.array(np.ones(len(new), dtype=bool)),
            })
            for i, (table, path) in enumerate([(manifest, tmp_m), (geo, tmp_g), (alignment, tmp_a)]):
                if writers[i] is None:
                    writers[i] = pq.ParquetWriter(path, table.schema, compression="zstd")
                writers[i].write_table(table)
            print("tables", part + 1, "/", source_manifest.num_row_groups, output_end, flush=True)
    finally:
        for writer in writers:
            if writer is not None:
                writer.close()
    for tmp, final in [(tmp_m, manifest_path), (tmp_g, geodata_path), (tmp_a, align_path)]:
        assert pq.ParquetFile(tmp).metadata.num_rows == len(rows)
        os.replace(tmp, final)


def main():
    er = json.loads((ELIG / "complete.json").read_text())
    assert er["complete"] and er["rows"] == N
    assert sha(ELIG / "eligible.npy") == er["products"]["eligible.npy"]
    assert sha(ELIG / "original_row.npy") == er["products"]["original_row.npy"]
    assert SOURCE.stat().st_size == N * D * 2
    mask = np.load(ELIG / "eligible.npy", mmap_mode="r")
    rows = np.load(ELIG / "original_row.npy", mmap_mode="r")
    assert mask.shape == (N,) and len(rows) == er["eligible"]
    assert mask.dtype == bool and rows.dtype == np.int32
    OUT.mkdir(parents=True, exist_ok=True)
    row_link = OUT / "original_row.npy"
    if row_link.is_symlink():
        assert row_link.resolve() == (ELIG / "original_row.npy").resolve()
    else:
        assert not row_link.exists()
        row_link.symlink_to(ELIG / "original_row.npy")
    mf = pq.ParquetFile(META / "manifest.parquet")
    starts = [0]
    for part in range(mf.num_row_groups):
        starts.append(starts[-1] + mf.metadata.row_group(part).num_rows)
    assert starts[-1] == N
    vector_parts = build_vector(mask, rows, starts)
    build_tables(mask, rows, starts)
    shape = dict(shape=[len(rows), D], dtype="float16", complete=True,
                 variant="vitl_content_v2", original_rows=N,
                 original_row_sha256=sha(OUT / "original_row.npy"),
                 source_vector=identity(SOURCE),
                 eligibility_receipt_sha256=sha(ELIG / "complete.json"))
    save(OUT / "embeddings_normed_shape.json", shape)
    products = {name: sha(OUT / name) for name in
                ["embeddings_normed.mmap", "manifest.parquet", "geodata_enriched.parquet",
                 "cross_variant_alignment_vitl_content.parquet", "embeddings_normed_shape.json"]}
    receipt = dict(complete=True, variant="vitl_content_v2", rows=len(rows), original_rows=N,
                   products=products, vector_parts=vector_parts,
                   inputs={str(path): sha(path) for path in
                           [ELIG / "complete.json", META / "manifest.parquet",
                            META / "geodata_enriched.parquet", SPEC, Path(__file__)]},
                   source_vector=identity(SOURCE),
                   scope="Every content-eligible original row once in original order; full eligible population, not a geographic subsample")
    if (OUT / "complete.json").exists():
        assert json.loads((OUT / "complete.json").read_text()) == receipt
    else:
        save(OUT / "complete.json", receipt)
    marker = dict(schema="v2_alignment_attestation/v1", variant="vitl_content_v2",
                  rows=len(rows), original_rows=N, source_receipt_sha256=sha(OUT / "complete.json"))
    save(OUT / "V2_ALIGNMENT_ATTESTED.marker", marker)
    print("Content geometry variant complete", len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
