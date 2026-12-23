"""Join bounded, exact-crop layer measurements back to the original image."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from graph_pipeline.attention_lane.layer_features import LAYERS, N_PARTS, PATCHES, WIDTH

# Output of layers.measure_rows. Never load an unbounded token cache here.
_SPEC = {
    "layers": ((4,), "int16"),
    "part_means": ((4, N_PARTS, WIDTH), "float32"),
    "counts": ((4, N_PARTS), "uint16"),
    "valid": ((4, N_PARTS), "bool"),
    "hook_rel_err": ((4,), "float64"),
    "attention_query_ids": ((3,), "int16"),
    "attention": ((4, 16, 3, PATCHES + 5), "float32"),
}


def _snapshot(layer_dir, row):
    if layer_dir is None:
        return None
    folder = Path(layer_dir)
    if not folder.is_dir():
        raise ValueError("Layer directory is not available")
    index = int(row["global_index"])
    receipt = folder / f"{index}.receipt.json"
    data = folder / f"{index}.npz"
    if not receipt.exists() and not data.exists():
        return None
    if (
        not receipt.is_file()
        or not data.is_file()
        or receipt.stat().st_size > 1024 * 1024
        or data.stat().st_size > 2 << 20
    ):
        raise ValueError("Missing or oversized layer artifact")
    meta, raw = receipt.read_bytes(), data.read_bytes()
    record = json.loads(meta)
    keys = {
        "receipt_sha256": hashlib.sha256(meta).hexdigest(),
        "npz_sha256": hashlib.sha256(raw).hexdigest(),
    }
    if (
        not isinstance(record, dict)
        or record.get("complete") is not True
        or record.get("bytes") != len(raw)
        or record.get("sha256") != keys["npz_sha256"]
        or not all(isinstance(record.get(k), dict) for k in ("binding", "checks", "arrays"))
        or record["binding"].get("identity") != row
    ):
        raise ValueError("Layer receipt does not match image or file")
    return keys, record, raw


def layer_identity(layer_dir, row):
    """Include in export bindings. Detect a late arrival or replacement on resume."""
    snapshot = _snapshot(layer_dir, row)
    return None if snapshot is None else snapshot[0]


def _decode(record, raw):
    arrays = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        if len(members) != len(_SPEC) or set(archive.namelist()) != {
            f"{k}.npy" for k in _SPEC
        }:
            raise ValueError("Layer archive columns changed")
        for key, (shape, dtype) in _SPEC.items():
            descriptor = {"array": key, "shape": list(shape), "dtype": dtype}
            if record["arrays"].get(key) != descriptor:
                raise ValueError(f"Unexpected layer descriptor for {key}")
            member = archive.getinfo(key + ".npy")
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if not nbytes < member.file_size <= nbytes + 1024:
                raise ValueError(f"Unexpected layer member size for {key}")
            stream = io.BytesIO(archive.read(member))
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError("Expected bounded np.savez NPY v1 member")
            dims, fortran, typ = np.lib.format.read_array_header_1_0(stream)
            if (
                dims != shape
                or typ != np.dtype(dtype)
                or stream.tell() + nbytes != member.file_size
            ):
                raise ValueError(f"Unexpected layer array layout for {key}")
            arrays[key] = np.frombuffer(stream.read(), dtype=typ).reshape(
                shape, order="F" if fortran else "C"
            )
    return arrays


def read_layers(layer_dir, row, attention):
    """Read one verified measurement without loading torch, any model or a photograph."""
    snapshot = _snapshot(layer_dir, row)
    if snapshot is None:
        reason = (
            "no_layer_directory" if layer_dir is None else "no_exact_crop_measurement"
        )
        return {"status": "unavailable", "arrays": {}, "provenance": {"reason": reason}}
    keys, record, raw = snapshot
    binding, checks = record["binding"], record["checks"]
    source = attention["metadata"]["provenance"]
    if (
        binding.get("attention_sha256") != source["sha256"]
        or binding.get("dinotxt") != source["dependencies"]["models"]["dinotxt"]
        or checks.get("layer24_quantization_parity") is not True
        or checks.get("earlier_layers_distinct") != [True, True, True]
    ):
        raise ValueError(
            "Layer model, attention source or historical comparison differs"
        )
    try:
        arrays = _decode(record, raw)
    except (zipfile.BadZipFile, EOFError, KeyError) as exc:
        raise ValueError("Invalid layer cache") from exc
    valid, means = arrays["valid"], arrays["part_means"]
    hooks, weights = arrays["hook_rel_err"], arrays["attention"]
    if (
        not np.array_equal(arrays["layers"], LAYERS)
        or not np.array_equal(arrays["attention_query_ids"], (-1, 0, 544))
        or not np.array_equal(arrays["counts"], attention["arrays"]["cnt"])
        or not np.array_equal(valid, arrays["counts"] > 0)
        or not np.isfinite(means[valid]).all()
        or not np.isnan(means[~valid]).all()
        or not ((hooks >= 0) & (hooks < 1e-4)).all()
        or not ((weights >= 0) & (weights <= 1)).all()
        or not np.allclose(weights.sum(-1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid layer measurements or inconsistent part support")
    return {
        "status": "available",
        "arrays": arrays,
        "provenance": {**keys, "binding": binding, "checks": checks},
        "geometry": {
            "part_means": "Block features after the final LayerNorm, pooled on each block's own parts",
            "attention": "FP32 softmax over CLS, four registers and 1089 patches before patch renormalization",
        },
    }
