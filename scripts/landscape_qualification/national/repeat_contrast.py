"""Finite descriptive repeat contrasts; eligibility is an external prerequisite.

No significance test or independence claim follows from these moment identities.
Rows are distinct selected places, never individual panorama crops or pair edges.
"""
from __future__ import annotations

import numpy as np


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Average cross-visit difference product without constructing all pairs.

    The denominator is the average of the two single-visit squared contrasts.
    It gives a descriptive normalized alignment, not a causal variance fraction.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.shape != a.shape or a.shape[0] < 2 or a.shape[1] < 1:
        raise ValueError("Two aligned arrays with at least two places are required")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Every retained coefficient must be finite")
    ac, bc = a-a.mean(axis=0), b-b.mean(axis=0)
    c = float(2*np.sum(ac*bc, dtype=np.float64)/(len(a)-1))
    da = float(2*np.sum(ac*ac, dtype=np.float64)/(len(a)-1))
    db = float(2*np.sum(bc*bc, dtype=np.float64)/(len(a)-1))
    d = (da+db)/2
    if not np.isfinite([c, da, db, d]).all():
        raise ValueError("Moment arithmetic overflowed")
    return {"places": len(a), "contrast": c, "visit_a_squared_contrast": da,
            "visit_b_squared_contrast": db, "normalizer": d,
            "alignment": c/d if d > 0 else None}


def pool_by_place_count(strata: list[dict]) -> dict:
    """Predeclared place-count weights, applied to contrasts before division."""
    if not strata or any(s["places"] < 2 for s in strata):
        raise ValueError("At least one supported stratum is required")
    n = sum(s["places"] for s in strata)
    c = sum(s["places"]*s["contrast"] for s in strata)/n
    d = sum(s["places"]*s["normalizer"] for s in strata)/n
    return {"places": n, "strata": len(strata), "contrast": c,
            "normalizer": d, "alignment": c/d if d > 0 else None}
