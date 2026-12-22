import numpy as np, pandas as pd, sys, time
sys.path.insert(0, "graph_pipeline"); import s35_region_axes as S
fr = pd.read_parquet("graph_pipeline/outputs_v2_vitl/region_axes/gather/frames.parquet", columns=["block5km"])
blocks = np.repeat(fr.block5km.values, 16); n = len(blocks); nf = n // 16
order_of, by_size = S.S32._blocks_index(blocks); rng = np.random.default_rng(20260902)
bad = 0; t0 = time.time(); N = 20000
for i in range(N):
    perm = S.S32._block_perm(order_of, by_size, rng, n)
    b0 = np.flatnonzero((perm < 0) | (perm >= n))
    out = rng.permuted(perm.reshape(nf, 16), axis=1).reshape(-1)
    b1 = np.flatnonzero((out < 0) | (out >= n))
    if b0.size or b1.size:
        bad += 1; print(f"BAD draw {i}: block_perm bad {b0.size} (pos {b0[:3].tolist()} vals {perm[b0[:3]].tolist()}), cell_shuffle bad {b1.size} (pos {b1[:3].tolist()} vals {out[b1[:3]].tolist()})", flush=True)
    if i % 2000 == 0: print(f"{i} draws, bad {bad}, {time.time()-t0:.0f}s", flush=True)
print("DONE bad", bad, "of", N, flush=True)
