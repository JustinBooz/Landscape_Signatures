"""Equivalence: s07e._ami_fast == sklearn adjusted_mutual_info_score (singleton-heavy labelings)."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "graph_pipeline"))
os.environ.setdefault("LANDSCAPE_VARIANT", "synthetic")
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score as ami
import s07e_cross_method_consensus as s07e
rng = np.random.default_rng(1)
cases = []
for t in range(6):
    n = int(rng.integers(500, 20000)); R = int(rng.integers(2, 60))
    a = rng.integers(0, R, n)
    b = rng.integers(0, int(rng.integers(2, 40)), n)
    noise = rng.random(n) < rng.choice([0.0, 0.3, 0.8, 0.95])
    b[noise] = -1 - np.arange(int(noise.sum()))          # distinct singletons
    cases.append((a, b))
cases.append((np.zeros(100, int), np.arange(100)))       # all singletons
cases.append((np.arange(100), np.arange(100)))           # identity
for i, (a, b) in enumerate(cases):
    t0 = time.time(); ref = ami(a, b); t1 = time.time(); new = s07e._ami_fast(a, b); t2 = time.time()
    assert abs(ref - new) < 1e-9, (i, ref, new)
    print(f"case {i}: n={a.size} R={len(set(a))} C={len(set(b))} ami={ref:.6f} | sklearn {t1-t0:.2f}s fast {t2-t1:.2f}s")
print("PASS: _ami_fast == sklearn AMI")
