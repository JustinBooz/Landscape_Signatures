"""Read one existing native-corpus city scene graph; never construct a graph.

This adapter deliberately does not accept the expanded Biel teacher bundle's
local student row IDs. Its input identity is the national global_index plus the
canonical manifest image_uid, not the separate sample_key::image_type key.
"""
from __future__ import annotations

from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq


SCHEMA = "scene_graph_v2_20260928"
LAYERS = (6, 12, 18, 24)
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_ARRAY_BYTES = 64 * 1024 * 1024
_ARRAY_SHAPES = {
    "labels": (4, 1089), "support": (137,), "cell_depth": (33, 33),
    "cell_valid": (33, 33), "cell_normals": (33, 33, 3),
}


def _json_native(value):
    if isinstance(value, dict):
        return {str(k): _json_native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_json_native(v) for v in value]
    if isinstance(value, np.generic):
        return _json_native(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bounded(path, limit=MAX_FILE_BYTES):
    if not path.is_file():
        raise FileNotFoundError(f"Missing spatial artifact: {path.name}")
    if path.stat().st_size > limit:
        raise ValueError(f"Spatial artifact exceeds the bounded reader limit: {path.name}")


def _document(path):
    _bounded(path, 8 * 1024 * 1024)
    return json.loads(path.read_text(encoding="utf8"))


def _verified(path, expected):
    _bounded(path)
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"Missing artifact digest: {path.name}")
    if _digest(path) != expected:
        raise ValueError(f"Spatial artifact digest mismatch: {path.name}")


def _rows(path, global_index):
    footer = pq.ParquetFile(path)
    expanded = sum(footer.metadata.row_group(i).total_byte_size
                   for i in range(footer.metadata.num_row_groups))
    if expanded > MAX_FILE_BYTES:
        raise ValueError(f"Spatial table exceeds the decoded reader limit: {path.name}")
    if "global_index" not in footer.schema_arrow.names:
        raise ValueError(f"Missing native global_index: {path.name}")
    return ds.dataset(path, format="parquet").to_table(
        filter=ds.field("global_index") == global_index
    ).to_pylist()


def _one(rows, name):
    if len(rows) != 1:
        raise ValueError(f"Expected one matching {name}; found {len(rows)}")
    return rows[0]


def _check_identity(row, embedding_file, global_index, image_uid):
    if (row.get("global_index") != global_index or row.get("image_uid") != image_uid
            or row.get("embedding_file") != embedding_file):
        raise ValueError("Spatial native row / canonical image_uid / shard identity mismatch")


def _stored_arrays(path, array_row, global_index, sha256, reader_factory=None):
    from graph_pipeline.attention_lane.packed_rows import PackedRows

    with (reader_factory or PackedRows)(path, sha256=sha256) as store:
        ids = store["global_index"]
        if ids.ndim != 1 or not 0 <= array_row < len(ids):
            raise ValueError("Spatial sidecar array_row is out of bounds")
        if int(ids[array_row]) != global_index or np.count_nonzero(ids == global_index) != 1:
            raise ValueError("Spatial store / sidecar native row identity mismatch")
        out = {}
        for key, tail in _ARRAY_SHAPES.items():
            values = store[key]
            if values.shape != (len(ids), *tail):
                raise ValueError(f"Unexpected spatial array shape: {key}")
            if math.prod(tail) * values.dtype.itemsize > MAX_ARRAY_BYTES:
                raise ValueError(f"Spatial array row exceeds the reader limit: {key}")
        selected = store.read_row(array_row, global_index=global_index, fields=_ARRAY_SHAPES)
        for key, row in selected.items():
            out[key] = {"dtype": str(row.dtype), "shape": list(row.shape),
                        "values": _json_native(row)}
        labels = np.asarray(out["labels"]["values"])
        if not np.isin(labels, (*range(8), 255)).all():
            raise ValueError("Invalid spatial part label")
        packed = np.asarray(out["support"]["values"], dtype=np.uint8)
        support = np.unpackbits(packed, bitorder="big")
        if support[1089:].any():
            raise ValueError("Nonzero spatial support padding")
        out["retained"] = {"dtype": "bool", "shape": [1089],
                           "values": support[:1089].astype(bool).tolist()}
        return out


def read_spatial(graph_root, embedding_file, global_index, image_uid, *, reader_factory=None):
    """Return one verified native city graph as JSON-native rows and arrays.

    Reads only the selected shard. File/table limits are 256 MiB and each returned
    array row is capped at 64 MiB; oversized shards fail explicitly. Missing depth
    represented by nonfinite stored numbers is returned as JSON null. No model,
    producer, acquisition module or persistent cache is imported or invoked.
    """
    if (not isinstance(embedding_file, str) or Path(embedding_file).name != embedding_file
            or not re.fullmatch(r"[A-Za-z0-9_.-]+\.pt", embedding_file)):
        raise ValueError("Expected a native embedding shard basename ending in .pt")
    if isinstance(global_index, bool) or not isinstance(global_index, (int, np.integer)) or global_index < 0:
        raise ValueError("Expected a nonnegative native global_index")
    if not isinstance(image_uid, str) or not re.fullmatch(r"[0-9a-f]{40}", image_uid):
        raise ValueError("Expected the canonical 40-character manifest image_uid")
    global_index = int(global_index)
    root, stem = Path(graph_root), embedding_file[:-3]
    verified = _document(root / "verify_complete.json")
    if (verified.get("schema") != SCHEMA or verified.get("complete") is not True
            or verified.get("all_rows_covered") is not True or verified.get("bad_count") != 0
            or verified.get("uid_mismatches") != 0):
        raise ValueError("Spatial generation is not a complete verified native city generation")
    receipt = _document(root / "graphs" / f"{stem}.receipt.json")
    store_receipt = _document(root / "store" / f"{stem}.receipt.json")
    for record in (receipt, store_receipt):
        if record.get("schema") != SCHEMA or record.get("complete") is not True or record.get("stem") != stem:
            raise ValueError("Spatial shard receipt is incomplete or has a different identity")
    if receipt.get("atoms_format") != "part_atom_csr_v1":
        raise ValueError("Unsupported spatial atom-association format")
    dependencies = receipt.get("dependencies", {})
    for key in ("sidecar_sha256", "store_sha256"):
        other = "npz_sha256" if key == "store_sha256" else key
        if dependencies.get(key) != store_receipt.get(other):
            raise ValueError("Spatial graph and store receipts describe different inputs")
    sidecar = root / "store" / f"{stem}.sidecar.parquet"
    _verified(sidecar, store_receipt.get("sidecar_sha256"))
    identity = _one(_rows(sidecar, global_index), "sidecar row")
    _check_identity(identity, embedding_file, global_index, image_uid)
    if type(identity.get("array_row")) is not int or identity["array_row"] < 0:
        raise ValueError("Expected a nonnegative integer sidecar array_row")
    if identity.get("status") != "ok":
        raise ValueError("Spatial extraction row is unavailable")
    tables = {}
    for name in ("scenes", "nodes", "edges", "relations"):
        path = root / "graphs" / f"{stem}.{name}.parquet"
        _verified(path, receipt.get(name + "_sha256"))
        tables[name] = _rows(path, global_index)
    scene = _one(tables.pop("scenes"), "scene")
    _check_identity(scene, embedding_file, global_index, image_uid)
    if scene.get("schema") != SCHEMA or scene.get("status") != "ok":
        raise ValueError("Spatial scene has an unsupported schema or failed extraction")
    for key in ("row_index_in_file", "sample_key", "image_type", "pixel_sha256", "atom_codes_sha256"):
        if scene.get(key) != identity.get(key):
            raise ValueError(f"Spatial scene / sidecar mismatch: {key}")
    keys = {"nodes": ("layer", "heap_id"), "edges": ("layer", "node_a", "node_b"),
            "relations": ("layer", "node_middle", "node_a", "node_b")}
    for name, rows in tables.items():
        identities = [tuple(row.get(k) for k in keys[name]) for row in rows]
        if len(set(identities)) != len(identities):
            raise ValueError(f"Duplicate spatial {name} identity")
        if any(key[0] not in LAYERS or any(x not in range(7, 15) for x in key[1:]) for key in identities):
            raise ValueError(f"Invalid spatial {name} layer or node identity")
        rows.sort(key=lambda row: tuple(row[k] for k in keys[name]))
    if len(tables["nodes"]) != 32 or len(tables["edges"]) != 112 or len(tables["relations"]) != 672:
        raise ValueError("Spatial scene tables are incomplete")
    path = root / "store" / f"{stem}.npz"
    _bounded(path)
    arrays = _stored_arrays(path, identity["array_row"], global_index,
                            store_receipt.get("npz_sha256"), reader_factory)
    part_atoms = root / "graphs" / f"{stem}.part_atoms.npz"
    _verified(part_atoms, receipt.get("part_atoms_sha256"))
    retained = sum(arrays["retained"]["values"])
    if retained != identity.get("support_patches") or retained != scene.get("support_patches"):
        raise ValueError("Spatial support count differs from scene or sidecar")
    return _json_native({
        "schema": "representation-catalog.spatial/1",
        "identity": {**{k: identity[k] for k in ("global_index", "image_uid", "embedding_file",
                     "row_index_in_file", "sample_key", "image_type", "array_row")},
                     "namespace": "national-native-global_index",
                     "stream_key": f"{identity['sample_key']}::{identity['image_type']}"},
        "source": {"schema": SCHEMA, "scope": verified.get("scope"),
                   "production_complete": verified.get("production_complete"),
                   "rows_covered": verified.get("rows_covered"),
                   "store": f"store/{stem}.npz", "store_sha256": store_receipt["npz_sha256"],
                   "graph_receipt_sha256": _digest(root / "graphs" / f"{stem}.receipt.json"),
                   "verification_sha256": _digest(root / "verify_complete.json")},
        "geometry": {"crop_pixels": [518, 518], "patch_grid": [33, 33], "layers": list(LAYERS),
                     "cell_order": "row-major; rows down, columns right",
                     "patch_pixel_edges": np.round(np.arange(34) * 518 / 33).astype(int).tolist(),
                     "part_label": "0..7; 255 means excluded or absent; heap_id = slot + 7",
                     "support_bits": "np.packbits big-endian; 1089 cells then seven zero padding bits",
                     "node_centroids": "native grid coordinates 0..32, not normalized positions",
                     "depth": "MoGe-3 monocular optical-axis depth estimate in metres; not surveyed truth",
                     "nonfinite_storage": "JSON null, never a zero measurement"},
        "edge_semantics": {"rows": "one unordered node pair per layer, containing both directed attention measurements",
                           "attention_fields": "attention_a_to_b and attention_b_to_a are archived conditional ViT-L patch attention; not generic graph weights or causal importance",
                           "spatial_fields": "touch, image-plane order, relative depth and occlusion preserve the stored definitions and missing reasons",
                           "triples": "centroid projection and depth order only; not certified 3D betweenness",
                           "words": "stored DINO.txt associations, not validated object or relationship names"},
        "scene": scene, **tables, "arrays": arrays,
        "part_atoms": {"file": f"graphs/{stem}.part_atoms.npz", "sha256": receipt["part_atoms_sha256"],
                       "format": "part_atom_csr_v1", "dimensions": 32768,
                       "index": ["global_index", "layer", "heap_id"],
                       "activation": "part-intersection-area weighted activation divided by atom firing area",
                       "other_fields": {"ov": "overlap area in crop pixels", "cnt": "contributing 8x8 firing-cell count"},
                       "coefficients_loaded": False},
        "spatial_atom_pattern": {"source": "existing national region sparse bank", "global_index": global_index,
                                 "shape": [64, 32768], "token_row": "global_index * 64 + cell",
                                 "cell_order": "row-major 8x8; retain original cell IDs and exterior mask",
                                 "independent_bank": False,
                                 "note": "Use banks.py's region coefficients with positions; no pooling or new feature fit. CountSketch summaries are candidate retrieval only."},
    })
