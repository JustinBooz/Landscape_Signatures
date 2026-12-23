"""Synthetic identity and representation-boundary checks, without inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.representation_catalog.attention import (
    AttentionArtifactError, DTYPES, SHAPES, read_attention,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture_store(tmp_path, *, sidecar_global=57, row_ok=True, status="ok"):
    store = tmp_path / "store"
    store.mkdir()
    stem = "native__synthetic-000001"
    arrays = {key: np.zeros((1, *shape), DTYPES[key]) for key, shape in SHAPES.items()}
    arrays.update(global_index=np.array([57], np.int32), row_ok=np.array([row_ok]))
    # Deliberately asymmetric measured attention: an adapter must not replace
    # this with symmetric affinities or force unsupported mass to sum to one.
    arrays["pp"][0, 1, 0, 1] = .25
    arrays["pp"][0, 1, 1, 0] = .125
    arrays["nonE_share"][0, 1, 0] = .75
    np.savez(store / f"{stem}.npz", **arrays)
    sidecar = store / f"{stem}.sidecar.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "global_index": sidecar_global, "array_row": 0, "status": status,
        "image_uid": "a" * 40, "pixel_sha256": "b" * 64,
        "embedding_file": f"{stem}.pt", "row_index_in_file": 3,
        "sample_key": "synthetic", "image_type": "img",
    }]), sidecar)
    receipt = {"complete": True, "schema": "scene_graph_v2_20260928", "rows": 1,
               "npz_sha256": digest(store / f"{stem}.npz"),
               "sidecar_sha256": digest(sidecar), "rule": "U8E8"}
    (store / f"{stem}.receipt.json").write_text(json.dumps(receipt))
    return stem


def injected_reader(path, *, sha256):
    assert digest(path) == sha256
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def test_directed_measured_values_identity_and_explicit_feature_gap(tmp_path):
    stem = fixture_store(tmp_path)
    result = read_attention(tmp_path, f"{stem}.pt", 0, reader_factory=injected_reader)
    arrays, meta = result["arrays"], result["metadata"]
    assert arrays["pp"][1, 0, 1] == .25
    assert arrays["pp"][1, 1, 0] == .125
    assert arrays["nonE_share"][1, 0] == .75
    assert not arrays["pp"].flags.writeable
    with pytest.raises(ValueError):
        arrays["pp"][1, 0, 1] = 0
    assert meta["provenance"]["global_index"] == 57
    assert meta["provenance"]["array_row"] == 0
    assert meta["provenance"]["row_index_in_file"] == 3
    assert meta["intermediate_tokens"]["status"] == "not_retained"
    assert "Final-layer-24" in meta["intermediate_tokens"]["stored_raw_vectors"]
    assert meta["layers"] == [6, 12, 18, 24]
    assert "not_retained" in meta["attention_semantics"]["part_to_part_heads"]
    json.dumps(meta)  # Consumer provenance must remain JSON serializable.


@pytest.mark.parametrize("kwargs", [
    {"sidecar_global": 58}, {"row_ok": False}, {"status": "failed"},
])
def test_refuses_mismatched_or_unmeasured_rows(tmp_path, kwargs):
    stem = fixture_store(tmp_path, **kwargs)
    with pytest.raises(AttentionArtifactError):
        read_attention(tmp_path, f"{stem}.pt", 0, reader_factory=injected_reader)


def test_changed_sidecar_is_refused_before_array_read(tmp_path):
    stem = fixture_store(tmp_path)
    path = tmp_path / "store" / f"{stem}.sidecar.parquet"
    path.write_bytes(path.read_bytes() + b"changed")
    def reader_must_not_run(*args, **kwargs):
        raise AssertionError("corrupt sidecar must be rejected before opening arrays")
    with pytest.raises(AttentionArtifactError, match="checksum"):
        read_attention(tmp_path, f"{stem}.pt", 0, reader_factory=reader_must_not_run)


def test_rejects_path_escape_and_global_index_as_array_row(tmp_path):
    stem = fixture_store(tmp_path)
    with pytest.raises(AttentionArtifactError, match="basename"):
        read_attention(tmp_path, f"../{stem}.pt", 0, reader_factory=injected_reader)
    with pytest.raises(AttentionArtifactError):
        read_attention(tmp_path, f"{stem}.pt", 57, reader_factory=injected_reader)
