"""Pure pooling adapter for one already-computed Tower.forward output.

No image decode, model call, partition construction, or durable producer write.
The caller must establish exact crop/model/partition provenance separately.
"""
from __future__ import annotations

import numpy as np

LAYERS = (6, 12, 18, 24)
PATCHES = 33 * 33
WIDTH = 1024
PARTS = 8
EXCLUDED = 255


def _as_numpy(value):
    """Accept a completed torch tensor or an ndarray without invoking a model."""
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _patches(value):
    a = _as_numpy(value)
    if a.shape != (1, PATCHES, WIDTH) or a.dtype.kind != 'f' or not np.isfinite(a).all():
        raise ValueError('Invalid intermediate patch tensor')
    return a[0].astype(np.float32, copy=False)


def _partitions(labels, cnt):
    labels, cnt = np.asarray(labels), np.asarray(cnt)
    if (labels.shape != (4, PATCHES) or labels.dtype.kind not in 'ui'
            or cnt.shape != (4, PARTS) or cnt.dtype.kind not in 'ui'):
        raise ValueError('Expected four native 33x33 eight-part maps and counts')
    support = labels != EXCLUDED
    if not np.all(support == support[0]) or int(support[0].sum()) < 8:
        raise ValueError('Inconsistent or insufficient supported patches')
    if np.any((labels[support] < 0) | (labels[support] >= PARTS)):
        raise ValueError('Unknown part label')
    counts = np.stack([np.count_nonzero(labels == j, axis=1) for j in range(PARTS)], axis=1)
    if not np.array_equal(counts, cnt):
        raise ValueError('Part counts disagree with patch labels')
    if not np.array_equal(counts.sum(axis=1), support.sum(axis=1)):
        raise ValueError('Part counts do not conserve supported patches')
    return labels, counts.astype(np.uint16), support


def pool_forward(output, labels, cnt, *, early_stopped=None):
    """Return current helper's FP32 4x8x1024 true-layer means and support.

    `early_stopped` is optional exact producer metadata, boolean (4,8), for
    empty uncreated slots. Without it, an empty slot remains `empty_unknown`;
    labels/counts alone cannot distinguish an early stop from another empty slot.
    Excluded patches are reported separately, never averaged into a part.
    """
    labels, counts, support = _partitions(labels, cnt)
    if not isinstance(output, dict) or not isinstance(output.get('tokens'), dict) or set(output['tokens']) != set(LAYERS):
        raise ValueError('Missing or unregistered layer')
    errors = output.get('hook_rel_err')
    if not isinstance(errors, dict):
        raise ValueError('Missing attention hook checks')
    hook = np.array([errors.get(layer, np.nan) for layer in LAYERS], dtype=np.float64)
    if not np.isfinite(hook).all() or np.any(hook < 0) or np.any(hook >= 1e-4):
        raise ValueError('Attention hook did not reproduce backbone')
    if 'pt_raw' not in output:
        raise ValueError('Missing final raw patch tensor')
    raw = _patches(output['pt_raw'])
    if early_stopped is None:
        early = np.zeros((4, PARTS), dtype=bool)
    else:
        early = np.asarray(early_stopped)
        if early.shape != (4, PARTS) or early.dtype != np.dtype('bool'):
            raise ValueError('early_stopped must be boolean (4,8)')
    valid = counts > 0
    if np.any(early & valid):
        raise ValueError('early_stopped conflicts with nonempty part')
    means = np.full((4, PARTS, WIDTH), np.nan, dtype=np.float32)
    status = np.full((4, PARTS), 'empty_unknown', dtype='<U16')
    status[early] = 'early_stopped'
    status[valid] = 'measured'
    for i, layer in enumerate(LAYERS):
        patches = _patches(output['tokens'][layer])
        if layer == 24 and not np.allclose(patches, raw, rtol=1e-5, atol=1e-6):
            raise ValueError('Block 24 does not reproduce final raw features')
        for part in np.flatnonzero(valid[i]):
            means[i, part] = patches[labels[i] == part].mean(axis=0, dtype=np.float64)
    return dict(layers=np.asarray(LAYERS, dtype=np.int16), part_means=means,
                counts=counts, valid=valid, part_status=status,
                excluded_mask=~support, excluded_patch_counts=(~support).sum(axis=1).astype(np.uint16),
                hook_rel_err=hook)
