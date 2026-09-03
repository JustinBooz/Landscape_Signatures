"""Equivalence test: s07e._coassoc_streamed == rigor.co_association_stability
(the streamed form replaced the (R, m) stack after the 2026-09-02 v2 OOM).
Run: LANDSCAPE_VARIANT=synthetic CUDA_VISIBLE_DEVICES= conda run -n baukultur_vpr \
     python scripts/one_off/test_s07e_streamed_coassoc.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "graph_pipeline"))
os.environ.setdefault("LANDSCAPE_VARIANT", "synthetic")
import numpy as np
import rigor
import s07e_cross_method_consensus as s07e

rng = np.random.default_rng(0)
for trial in range(5):
    m = int(rng.integers(50, 3000))
    anchor = rng.integers(0, int(rng.integers(2, 40)), size=m)
    mask = rng.random(m) < 0.05  # sprinkle singleton-ish ref ids
    anchor[mask] = rng.integers(10_000, 10_100, size=int(mask.sum()))
    labs = [rng.integers(-5, int(rng.integers(2, 500)), size=m) for _ in range(int(rng.integers(1, 12)))]
    ref = rigor.co_association_stability(labs, anchor, np.arange(m))
    new = s07e._coassoc_streamed(labs, anchor)
    assert ref.keys() == new.keys(), (trial, set(ref) ^ set(new))
    for k in ref:
        assert abs(ref[k] - new[k]) <= 1e-12, (trial, k, ref[k], new[k])
    print(f"trial {trial}: m={m} K={len(ref)} R={len(labs)} identical")
print("PASS: streamed co-association == rigor.co_association_stability")
