"""True DINOv3 ViT-L block outputs for a verified scene-graph row, on demand.

The archive's raw_q/al_q are *final* tokens pooled on four different
partitions. Here the token values AND the partition come from block L.
The caller joins labels and cnt by UID, verifies the graph receipt, and
provides the original CHW crop. No depth estimation, new segmentation,
model training, data writes or national token cache.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

LAYERS = (6, 12, 18, 24)
PATCHES = 33 * 33
WIDTH = 1024
N_PARTS = 8
# Historical scene_graph_pass uses index 255 for excluded patches.
EXCLUDED = 255


def _validate_partitions(labels, cnt):
    labels, cnt = np.asarray(labels), np.asarray(cnt)
    if (labels.shape != (4, PATCHES) or labels.dtype.kind not in "ui"
            or cnt.shape != (4, N_PARTS) or cnt.dtype.kind not in "ui"):
        raise ValueError("Expected one native scene graph with four 33x33 part maps")
    support = labels != EXCLUDED
    if not np.all(support == support[0]) or support[0].sum() < 8:
        raise ValueError("Inconsistent or insufficient supported patches")
    if np.any((labels[support] < 0) | (labels[support] >= N_PARTS)):
        raise ValueError("Unknown part label")
    counts = np.stack([np.count_nonzero(labels == j, axis=1) for j in range(N_PARTS)], axis=1)
    if not np.array_equal(counts, cnt):
        raise ValueError("Part counts disagree with patch labels")
    return labels, counts.astype(np.uint16)


def _validate_tower(tower, dinotxt):
    if (tuple(tower.layers) != LAYERS or tuple(tower.blocks0) != tuple(i - 1 for i in LAYERS)):
        raise ValueError("Expected one-based block IDs 6, 12, 18, 24")
    observed = tower.provenance.get("dinotxt")
    if not isinstance(dinotxt, dict) or not isinstance(observed, dict):
        raise ValueError("Missing DINO.txt provenance")
    for name in ("backbone_sha256", "head_sha256"):
        expected = dinotxt.get(name)
        if (not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected)
                or observed.get(name) != expected):
            raise ValueError(f"Incorrect model binding: {name}")


def _one(tensor):
    value = tensor.detach().cpu().numpy()
    if value.shape != (1, PATCHES, WIDTH) or value.dtype.kind != "f" or not np.isfinite(value).all():
        raise ValueError("Invalid intermediate patch tensor")
    return value[0].astype(np.float32, copy=False)


def _selected_attention(tower, output, queries):
    """Patch query IDs are 0..1088, with -1 indicating CLS.

    Return the original pre-renormalization mass on the CLS token, four
    registers and all 1089 patch keys, in that order. The graph's pp and
    cls_part apply a subsequent renormalization over patch keys.
    """
    torch = tower.torch
    rows = [0 if int(q) == -1 else int(q) + 5 for q in queries]
    values = []
    with torch.no_grad(), tower.fp32_matmul():
        for layer in LAYERS:
            q, k = output["qk"][layer]
            if tuple(q.shape) != (1, 16, PATCHES + 5, 64) or q.shape != k.shape:
                raise ValueError("Unexpected query or key tensor")
            logits = (q[0, :, rows, :].float() @ k[0].float().transpose(-1, -2)) * tower.scale[layer - 1]
            prob = torch.softmax(logits, dim=-1).cpu().numpy()
            if not np.isfinite(prob).all() or not np.allclose(prob.sum(-1), 1.0, atol=1e-5):
                raise ValueError("Invalid attention probabilities")
            values.append(prob)
    return np.stack(values)


def measure(tower, chw, *, pixel_sha256, dinotxt, labels, cnt, include_tokens=False,
            attention_queries=()):
    """Measure four actual block outputs. Load the frozen tower only once per job.

    Default result is 4 x 8 x 1024 float32 means plus counts, validity,
    block IDs and hook checks. An empty part is NaN, never a measured zero.
    include_tokens=True retains all normalized patch tokens for this one
    image in memory. Optional attention queries return [layer, head, query,
    key] for at most 16 requested patch/CLS positions per call.
    """
    _validate_tower(tower, dinotxt)
    labels, counts = _validate_partitions(labels, cnt)
    x = np.asarray(chw)
    if x.dtype != np.uint8 or x.shape != (3, 518, 518):
        raise ValueError("Use the exact uint8 RGB 3x518x518 crop")
    x = x.copy(order="C")
    if hashlib.sha256(x.tobytes()).hexdigest() != pixel_sha256:
        raise ValueError("Pixels differ from the recorded scene graph crop")
    queries = tuple(attention_queries)
    if (len(queries) > 16 or any(isinstance(q, (bool, np.bool_))
            or not isinstance(q, (int, np.integer)) or not -1 <= int(q) < PATCHES for q in queries)
            or len(set(queries)) != len(queries)):
        raise ValueError("Request at most 16 distinct patch IDs, or -1 for CLS")
    torch = tower.torch
    with torch.no_grad():
        output = tower.forward(torch.from_numpy(x[None]).to(tower.device), check=True)
    if set(output["tokens"]) != set(LAYERS):
        raise ValueError("Missing or unregistered layer")
    # Apply the existing corpus_pass.CFG hook error gate to this forward pass.
    hook_errors = [output["hook_rel_err"].get(layer) for layer in LAYERS]
    if any(e is None or not np.isfinite(e) or e < 0 or e >= 1e-4 for e in hook_errors):
        raise ValueError("Attention hook did not reproduce the backbone")
    means = np.full((4, N_PARTS, WIDTH), np.nan, np.float32)
    valid = counts > 0
    result = dict(layers=np.asarray(LAYERS, np.int16), part_means=means,
                  counts=counts, valid=valid, hook_rel_err=np.asarray(hook_errors, np.float64))
    if include_tokens:
        result["tokens"] = np.empty((4, PATCHES, WIDTH), np.float32)
    for i, layer in enumerate(LAYERS):
        patches = _one(output["tokens"][layer])
        if layer == 24 and not np.allclose(patches, _one(output["pt_raw"]), rtol=1e-5, atol=1e-6):
            raise ValueError("Block 24 does not reproduce the final raw features")
        if include_tokens:
            result["tokens"][i] = patches
        for part in np.flatnonzero(valid[i]):
            means[i, part] = patches[labels[i] == part].mean(axis=0, dtype=np.float64)
    if queries:
        result["attention_query_ids"] = np.asarray(queries, np.int16)
        result["attention"] = _selected_attention(tower, output, queries)
    return result
