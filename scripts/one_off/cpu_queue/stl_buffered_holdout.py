#!/usr/bin/env python
"""Distance-buffered spatial hold-out for the STL typology check (review 2026-09-17, parked → queued 13:05).

s49 `stl` holds out contiguous 5-km blocks; neighbouring training blocks touch the test blocks, so part of the
recovery measures spatial autocorrelation. This re-runs the UNCHANGED s49 `stl` with a buffered GroupKFold: for
each fold every training block whose centroid lies within B km of any test block's centroid is dropped
(B ∈ {5, 10}), into separate roots (`content_regions/stl_check_buffer{B}km/`), and reports accuracy vs buffer width
beside the unbuffered number (the sensitivity curve). The block id encoding (units.blocks: id = (floor(cx/5000) << 20) + floor(cy/5000)) is verified on the fly: decoded centroids must fall inside the LV95 extent of
Switzerland, otherwise the run refuses.
"""
import os, sys, json, time, types
import numpy as np, pandas as pd
G = "/home/jubooz/landscape_signatures/graph_pipeline"; sys.path.insert(0, G)
import s44_content_regions as S44   # noqa: E402
import s49_persistence_stl as S49   # noqa: E402
import sklearn.model_selection as skms  # noqa: E402
from interrogation import io as iio  # noqa: E402
ROOT0 = S44.out_root()
BUFFERS = [5.0, 10.0]


def log(m):
    print(f"[stl-buffer {time.strftime('%H:%M:%S')}] {m}", flush=True)


class BufferedGroupKFold:
    buffer_km = 5.0

    def __init__(self, n_splits=5):
        self.n_splits = n_splits; self.base = skms.GroupKFold.__wrapped__(n_splits=n_splits) if hasattr(skms.GroupKFold, "__wrapped__") else _ORIG(n_splits=n_splits)

    def split(self, X, y=None, groups=None):
        g = np.asarray(groups)
        bx = (g >> 20).astype(np.float64) * 5.0 + 2.5; by = (g & ((1 << 20) - 1)).astype(np.float64) * 5.0 + 2.5   # units.blocks(5000): (floor(cx/5000) << 20) + floor(cy/5000); centroids in km
        if not ((bx.min() > 2400) and (bx.max() < 2900) and (by.min() > 1000) and (by.max() < 1350)):
            raise SystemExit(f"[stl-buffer] REFUSE: block ids do not decode to Swiss LV95 centroids (E {bx.min():.0f}–{bx.max():.0f}, N {by.min():.0f}–{by.max():.0f})")
        ub, inv = np.unique(g, return_inverse=True); cb = np.stack([np.zeros(len(ub)), np.zeros(len(ub))], 1)
        cb[:, 0] = np.bincount(inv, weights=bx) / np.bincount(inv); cb[:, 1] = np.bincount(inv, weights=by) / np.bincount(inv)
        for tr, te in self.base.split(X, y, groups):
            test_blocks = np.unique(inv[te]); tb = cb[test_blocks]
            d = np.sqrt(((cb[:, None, :] - tb[None, :, :]) ** 2).sum(-1)).min(1)          # each block's distance to the nearest test block
            near = np.flatnonzero(d <= self.buffer_km); near_blocks = set(near.tolist()) - set(test_blocks.tolist())
            keep = np.array([inv[i] not in near_blocks for i in tr]); tr2 = tr[keep]
            log(f"  fold: test blocks {len(test_blocks)}, training cells {len(tr):,} → {len(tr2):,} after the {self.buffer_km:.0f}-km buffer ({len(near_blocks)} blocks dropped)")
            yield tr2, te

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


_ORIG = skms.GroupKFold


def main():
    results = {}
    for B in BUFFERS:
        root = os.path.join(iio.out_dir(S44.ANCHOR), f"content_regions_stl_buffer{int(B)}km")
        os.makedirs(root, exist_ok=True)
        for fr in ("F3", "FD", "RAW"):
            src = os.path.join(ROOT0, fr); dst = os.path.join(root, fr)
            if os.path.isdir(src) and not os.path.exists(dst):
                os.symlink(src, dst)
        for extra in ("persistence",):
            src = os.path.join(ROOT0, extra); dst = os.path.join(root, extra)
            if os.path.isdir(src) and not os.path.exists(dst):
                os.symlink(src, dst)
        S44.out_root = lambda r=root: r
        BufferedGroupKFold.buffer_km = B; skms.GroupKFold = BufferedGroupKFold
        log(f"=== buffer {B:.0f} km ===")
        S49.cmd_stl(types.SimpleNamespace(frames="F3,FD,RAW", seed=0))
        skms.GroupKFold = _ORIG
        rp = os.path.join(root, "stl_check", "stl_check.json")
        if os.path.exists(rp):
            results[f"{int(B)}km"] = json.load(open(rp))
    base = os.path.join(ROOT0, "stl_check", "stl_check.json")
    if os.path.exists(base):
        results["0km"] = json.load(open(base))
    json.dump(results, open(os.path.join(ROOT0, "stl_check_buffer_sensitivity.json"), "w"), indent=1, default=str)
    log("DONE; per-buffer reports under content_regions_stl_buffer{5,10}km/stl_check/; summary stl_check_buffer_sensitivity.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
