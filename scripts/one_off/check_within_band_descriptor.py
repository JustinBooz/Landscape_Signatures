"""Validate the --descriptor path of eval_texture_within_band: gather correctness + alignment guard.

Builds a descriptor = z_img for a flora-covered sample, confirms _gather_descriptor reproduces
load_emb exactly and that the alignment guard raises on a missing global_index. CPU-only, read-only
(writes only a throwaway _hc/ dir under outputs/flora_arch_gate, removed by the caller).
"""
import os
import numpy as np
from bidirectional_model import eval_texture_arch_gate as G
from bidirectional_model import eval_texture_within_band as W

dd, dim = f"{G.GP}/outputs", 4096
nrows = os.path.getsize(f"{dd}/embeddings_normed.mmap") // (dim * 2)
d, _, _ = G.support_texture(dd)
gi = np.sort(d.global_index.values[np.random.default_rng(0).choice(len(d), 60000, replace=False)])
X = G.load_emb(dd, dim, nrows, gi)                       # already L2-normed
hc = f"{G.OUT}/_hc"
os.makedirs(hc, exist_ok=True)
np.save(f"{hc}/desc.npy", X.astype(np.float32))
np.save(f"{hc}/gi.npy", gi)

W._load_descriptor(f"{hc}/desc.npy", f"{hc}/gi.npy", True)
sub = gi[:1000]
gathered = W._gather_descriptor(sub)
ref = G.load_emb(dd, dim, nrows, sub)
print("gather reproduces load_emb:", bool(np.allclose(gathered, ref, atol=1e-5)))
try:
    W._gather_descriptor(np.array([gi.max() + 1]))
    print("alignment guard: FAILED (no raise)")
except ValueError:
    print("alignment guard: OK (raises on missing gi)")
print("descriptor written ->", hc)
