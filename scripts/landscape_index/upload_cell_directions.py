"""Exact fixed-footprint 8×8 contributions to an uploaded photo's visual axes.

These signed terms add to the frozen score after the training-centering offset.
They are not occlusion importance: removing a cell would change the mask solve.
"""
from __future__ import annotations

import numpy as np


MAX_DIRECTIONS = 8
RECONSTRUCTION_ATOL = 1e-7


def build_cell_directions(batch, state, V, mean, scores, thresholds, usable, limit=MAX_DIRECTIONS):
    """Return up to eight leading axes, each with 64 exact additive cell terms.

    `batch` is the already-scored single-view sparse-token batch. The comparison
    is against its unrounded float64 score, before JSON serialization.
    """
    from explanatory_axes.multilevel import score as SC

    scores = np.asarray(scores, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    usable = np.asarray(usable, dtype=bool)
    axes = int(V.shape[1])
    if (not 1 <= limit <= MAX_DIRECTIONS or scores.shape != (axes,)
            or thresholds.shape != (2, axes) or usable.shape != (64,)
            or batch.n_views != 1 or int(batch.n_cells[0]) != int(usable.sum())
            or int(batch.bits[0]) != sum(1 << int(c) for c in np.flatnonzero(usable))
            or not np.isfinite(scores).all() or not np.isfinite(thresholds).all()):
        raise ValueError('Uploaded cell-direction inputs differ from the scored footprint')
    if not usable.any():
        return []
    scale = np.maximum(np.maximum(abs(thresholds[0]), abs(thresholds[1])), 1e-12)
    relative = abs(scores) / scale
    # Match the service's threshold-normalized ranking, with an explicit stable
    # tie break. This chooses axes only; their signed terms are never normalized.
    selected = np.lexsort((np.arange(axes), -relative))[:min(limit, axes)]
    bits_hex = f'{int(batch.bits[0]):016x}'
    rows = []
    for axis in selected:
        raw = SC.token_contributions(batch, state, V, mean, int(axis))
        values = np.asarray(raw['cells'], dtype=np.float64)
        if values.shape != (1, 64) or not np.array_equal(np.isfinite(values[0]), usable):
            raise ValueError('Frozen cell contributions differ from retained support')
        sum_cells = float(np.sum(values[0, usable]))
        offset = float(raw['offset'])
        reconstructed = sum_cells + offset
        score = float(scores[axis])
        error = reconstructed - score
        if (not np.isfinite(reconstructed) or not np.isfinite(offset)
                or abs(error) > RECONSTRUCTION_ATOL
                or abs(float(raw['score'][0]) - score) > RECONSTRUCTION_ATOL):
            raise ValueError('Frozen cell contributions fail score reconciliation')
        rows.append(dict(axis=int(axis), axis_number=int(axis) + 1,
                         score=score, relative_magnitude=float(relative[axis]),
                         offset=offset,
                         cell_contributions=[float(v) if observed else None
                                             for v, observed in zip(values[0], usable)],
                         sum_cells=sum_cells, reconstructed_score=reconstructed,
                         additive_error=error, support_bits_hex=bits_hex,
                         n_usable=int(usable.sum())))
    return rows
