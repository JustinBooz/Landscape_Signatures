#!/usr/bin/env python3
"""Residualize the structured-sphere block targets against capture SOURCE
(phase-6c, 2026-07-09). Phase-6b found the design contradiction: the arch/veg
subspace COORDS themselves encode source, so supervising a block to predict them
faithfully FORCES source in — no adversary can remove what the supervision
demands (source_adv_acc rose to ~0.38 as the block hit near-perfect target fit).

Fix: residualize the TARGET. Subtract the per-source mean of each coordinate, so
predicting the residualized target faithfully is source-invariant BY CONSTRUCTION
(the linear, per-source-mean part a source classifier reads is gone; the adversary
becomes light nonlinear cleanup). Verifies the linear source-predictability drops
to ~chance after residualization.

Reuses the existing arch_coords/veg_coords/source_id (no embedding read). CPU.
Writes {arch,veg}_coords_resid.npy + residualize_meta.json to outputs/subspaces/.
"""
import json
import os

import numpy as np

from . import data as _data

SUB = os.path.join(_data.gp_config.OUTPUT_DIR, "subspaces")
N_SRC = 6


def _residualize(coords: np.ndarray, sid: np.ndarray) -> np.ndarray:
    """Subtract the per-source mean of each coordinate (rows may be NaN=masked)."""
    out = coords.astype(np.float32).copy()
    for s in range(N_SRC):
        m = sid == s
        if not m.any():
            continue
        valid = m & np.isfinite(coords).all(axis=1)
        if valid.sum() < 2:
            continue
        mu = coords[valid].mean(axis=0)
        out[m] = out[m] - mu                       # NaN rows stay NaN
    return out


def _linear_source_acc(coords: np.ndarray, sid: np.ndarray, n=200000, seed=0) -> float:
    """Held-out balanced-accuracy of a linear classifier reading coords -> source
    (the quantity the adversary fights). Lower = less linear source signal."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    ok = np.isfinite(coords).all(axis=1)
    idx = np.where(ok)[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(idx, min(n, len(idx)), replace=False)
    X, y = coords[idx], sid[idx]
    cut = len(idx) // 2
    clf = LogisticRegression(max_iter=200, C=1.0).fit(X[:cut], y[:cut])
    return float(balanced_accuracy_score(y[cut:], clf.predict(X[cut:])))


def main():
    sid = np.load(f"{SUB}/source_id.npy").astype(np.int64)
    present = np.load(f"{SUB}/arch_present.npy")
    report = {}
    for name in ("arch_coords", "veg_coords"):
        coords = np.load(f"{SUB}/{name}.npy").astype(np.float32)
        # arch_coords are already NaN off building-present frames? No — precompute
        # saved dense coords; present-masking happens in the aux loader. For the
        # arch linear-check restrict to building-present (where it's supervised).
        chk_mask = present if name == "arch_coords" else np.ones(len(sid), bool)
        before = _linear_source_acc(coords[chk_mask], sid[chk_mask])
        resid = _residualize(coords, sid)
        after = _linear_source_acc(resid[chk_mask], sid[chk_mask])
        np.save(f"{SUB}/{name}_resid.npy", resid)
        report[name] = dict(linear_source_bal_acc_before=round(before, 3),
                            linear_source_bal_acc_after=round(after, 3),
                            chance=round(1.0 / N_SRC, 3))
        print(f"[resid] {name}: linear source bal-acc {before:.3f} -> {after:.3f} "
              f"(chance {1/N_SRC:.3f})", flush=True)
    json.dump(report, open(f"{SUB}/residualize_meta.json", "w"), indent=2)
    print(f"[resid] wrote {{arch,veg}}_coords_resid.npy + residualize_meta.json", flush=True)


if __name__ == "__main__":
    main()
