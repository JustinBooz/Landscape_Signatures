"""Read genuine pooled DINOv3 attention from the native scene-graph store.

This adapter does not load a model, infer missing values, or write artifacts.
Layer labels describe the source of attention and the part partition. Stored
``raw_q/raw_s`` vectors are final-layer backbone features pooled by those parts,
not intermediate-layer feature vectors.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np


LAYERS = (6, 12, 18, 24)
FIELDS = (
    "labels", "cls_part", "pp", "pp_sd", "cls_removed", "patch_removed",
    "nonE_share", "cnt", "support", "raw_q", "raw_s", "al_q", "al_s",
)
SHAPES = {
    "labels": (4, 1089), "cls_part": (4, 16, 8), "pp": (4, 8, 8),
    "pp_sd": (4, 8, 8), "cls_removed": (4, 16, 2),
    "patch_removed": (4, 16, 8, 2), "nonE_share": (4, 8),
    "cnt": (4, 8), "support": (137,), "raw_q": (4, 8, 1024),
    "raw_s": (4, 8), "al_q": (4, 8, 1024), "al_s": (4, 8),
}
DTYPES = {
    "labels": "uint8", "cls_part": "float16", "pp": "float16",
    "pp_sd": "float16", "cls_removed": "float32", "patch_removed": "float32",
    "nonE_share": "float16", "cnt": "uint16", "support": "uint8",
    "raw_q": "int8", "raw_s": "float16", "al_q": "int8", "al_s": "float16",
}


class AttentionArtifactError(ValueError):
    """A stored attention row is missing, inconsistent, or not measured."""


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _packed_rows(path: Path, *, sha256: str):
    # Import only when a stored row is requested. Catalog discovery never needs
    # the packed-data reader, torch, model initialization, or writable caches.
    from graph_pipeline.attention_lane.packed_rows import PackedRows

    return PackedRows(path, sha256=sha256)


def _stem(embedding_file: str) -> str:
    name = Path(embedding_file)
    if name.name != embedding_file or name.name in ("", ".", ".."):
        raise AttentionArtifactError("embedding_file must be a basename")
    if name.suffix not in (".pt", ".npz"):
        raise AttentionArtifactError("embedding_file must end in .pt or .npz")
    return name.stem


def _identity(sidecar: Path, row: int, expected_sha256: str) -> dict[str, Any]:
    if _digest(sidecar) != expected_sha256:
        raise AttentionArtifactError("attention sidecar checksum differs from its receipt")
    import pyarrow.parquet as pq

    values = pq.read_table(sidecar, filters=[("array_row", "=", row)]).to_pylist()
    if len(values) != 1:
        raise AttentionArtifactError("attention row must have exactly one identity sidecar record")
    identity = values[0]
    if identity.get("status") != "ok":
        raise AttentionArtifactError("attention row is not a successful measurement")
    if not identity.get("image_uid") or not identity.get("pixel_sha256"):
        raise AttentionArtifactError("attention row lacks image or pixel identity")
    return identity


def intermediate_token_gap() -> dict[str, Any]:
    """Describe the absent feature family without silently substituting vectors."""
    return {
        "status": "not_retained",
        "layers": list(LAYERS),
        "shape_per_image": [4, 1089, 1024],
        "reason": "Layer-normalized patch tokens were used for cuts but not written to this store.",
        "stored_raw_vectors": "Final-layer-24 backbone tokens averaged over each layer's own parts.",
        "bounded_backfill": {
            "automatic": False,
            "suggested_initial_images": 256,
            "reuse": [
                "graph_pipeline.attention_lane.corpus_pass.Tower.forward",
                "graph_pipeline.attention_lane.corpus_pass.norm_like_gil",
                "scripts.cloud.biel.teacher_core.reduce_attention",
            ],
            "requirements": [
                "Exact canonical 518-pixel crop with verified pixel SHA-256.",
                "Frozen model, preprocessing, layer indices, normalization and code identities.",
                "A new versioned output on a mounted data disk and resumable per-image receipts.",
                "Bounded extraction through the existing shared memory gate.",
            ],
            "bytes_per_image_fp16": 8921088,
            "bytes_per_image_int8_with_fp16_scale": 4469256,
            "bytes_per_256_images_fp16": 2283798528,
            "bytes_per_256_images_int8_with_fp16_scale": 1144129536,
            "int8_status": "Requires per-layer fidelity checks; final-layer checks do not certify intermediate layers.",
            "attention_storage": "Reuse measured pooled attention; do not persist dense patch-by-patch matrices.",
        },
    }


def read_attention(
    store_root: str | Path,
    embedding_file: str,
    array_row: int,
    *,
    reader_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Return ``arrays`` and JSON-safe ``metadata`` for one native stored row.

    ``store_root`` may be the campaign root or its ``store`` directory. The
    explicit ``array_row`` is the compact NPZ row, not the native global index.
    The sidecar's recorded native identity is checked against both arguments and
    the packed data. Arrays are bounded read-only row copies; no whole shard is
    materialized, and the source descriptor closes before this call returns.
    An injectable reader supports bounded synthetic tests of the identity gate.
    """
    if isinstance(array_row, bool) or not isinstance(array_row, (int, np.integer)) or array_row < 0:
        raise AttentionArtifactError("array_row must be a nonnegative integer")
    array_row = int(array_row)
    stem = _stem(embedding_file)
    root = Path(store_root)
    if (root / "store").is_dir():
        root = root / "store"
    path = root / f"{stem}.npz"
    receipt_path = root / f"{stem}.receipt.json"
    sidecar_path = root / f"{stem}.sidecar.parquet"
    for required in (path, receipt_path, sidecar_path):
        if not required.is_file():
            raise AttentionArtifactError(f"attention artifact unavailable: {required}")
    receipt = json.loads(receipt_path.read_text())
    if not receipt.get("complete") or receipt.get("schema") != "scene_graph_v2_20260928":
        raise AttentionArtifactError("attention receipt is incomplete or has an unsupported schema")
    for key in ("npz_sha256", "sidecar_sha256"):
        digest = receipt.get(key)
        if not isinstance(digest, str) or len(digest) != 64:
            raise AttentionArtifactError(f"attention receipt lacks {key}")
    identity = _identity(sidecar_path, array_row, receipt["sidecar_sha256"])
    if identity.get("embedding_file") != f"{stem}.pt":
        raise AttentionArtifactError("attention sidecar belongs to a different embedding file")
    reader = (reader_factory or _packed_rows)(path, sha256=receipt["npz_sha256"])
    context = reader if hasattr(reader, "__enter__") else nullcontext(reader)
    with context as packed:
        if "global_index" not in packed or "row_ok" not in packed:
            raise AttentionArtifactError("attention store lacks measured-row identity arrays")
        n = len(packed["global_index"])
        if array_row >= n or n != int(receipt.get("rows", -1)):
            raise AttentionArtifactError("attention row count differs from its receipt")
        if not bool(packed["row_ok"][array_row]):
            raise AttentionArtifactError("attention row is not marked measured in the store")
        global_index = int(packed["global_index"][array_row])
        if global_index != int(identity["global_index"]):
            raise AttentionArtifactError("attention native global index differs from its sidecar")
        for key in FIELDS:
            if (key not in packed or packed[key].shape != (n, *SHAPES[key])
                    or packed[key].dtype != np.dtype(DTYPES[key])):
                raise AttentionArtifactError(f"attention field has missing or incompatible shape/dtype: {key}")
        arrays = (packed.read_row(array_row, global_index=global_index, fields=FIELDS)
                  if hasattr(packed, "read_row") else
                  {key: np.array(packed[key][array_row], copy=True) for key in FIELDS})
        for value in arrays.values():
            value.setflags(write=False)
    metadata = {
        "family": "dinov3_vitl_transformer_attention",
        "representation": "measured_pooled_attention",
        "layers": list(LAYERS),
        "block_indices": [5, 11, 17, 23],
        "heads": 16,
        "token_geometry": {
            "canonical_crop_hw": [518, 518], "model_input_hw": [528, 528],
            "patch_size": 16, "patch_grid_hw": [33, 33], "patch_count": 1089,
            "patch_order": "row_major", "embedding_dimension": 1024,
            "head_dimension": 64, "cls_tokens": 1, "register_tokens": 4,
            "token_order": "CLS, four registers, then row-major patches",
            "part_labels": "Independent depth-3 spectral cuts at each layer; labels 0..7, unsupported 255.",
            "support_encoding": "np.packbits of 1089 booleans, default big bit order; discard final seven padding bits.",
        },
        "attention_semantics": {
            "source": "softmax(q @ k.T * scale) from each frozen backbone block after RoPE",
            "direction": "query part to key part; no symmetrization",
            "conditioning": "Remove CLS/register keys and renormalize across all 1089 patch keys, including non-E patches.",
            "pp": "Mean query attention mass from one part to another, averaged over 16 heads.",
            "pp_sd": "Population standard deviation over 16 head-specific part matrices.",
            "cls_part": "CLS-to-part conditional patch attention, retaining all 16 heads.",
            "nonE_share": "Mean attention mass to unsupported patch keys; pp rows may sum below one.",
            "removed_mass": "cls_removed and patch_removed separately retain CLS and register key masses.",
            "part_to_part_heads": "not_retained_in_this_store; mean and population SD are available",
            "not_attention": "Spectral cosine affinities, cut costs, atom activations and retrieval scores are separate measurements.",
        },
        "intermediate_tokens": intermediate_token_gap(),
        "provenance": {
            "path": str(path.resolve()), "receipt_path": str(receipt_path.resolve()),
            "sidecar_path": str(sidecar_path.resolve()),
            "sha256": receipt["npz_sha256"], "sidecar_sha256": receipt["sidecar_sha256"],
            "schema": receipt["schema"], "embedding_file": identity["embedding_file"],
            "array_row": array_row, "global_index": global_index,
            "identity_namespace": "native_corpus_global_index",
            "image_uid": str(identity["image_uid"]),
            "sample_key": str(identity.get("sample_key", "")),
            "image_type": str(identity.get("image_type", "")),
            "row_index_in_file": int(identity["row_index_in_file"]),
            "pixel_sha256": str(identity["pixel_sha256"]),
            "status": identity["status"], "rule": receipt.get("rule"),
            "dependencies": receipt.get("dependencies", {}),
        },
    }
    return {"arrays": arrays, "metadata": metadata}
