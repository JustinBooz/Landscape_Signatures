"""Supplementary characterization (not a gate): seed stability of the primary region SAE by decoder-direction
cosine (mutual-best across seeds), and atom energy inside the reg-1 8x8 axis subspace. CPU, chunked."""
import os, sys, json, numpy as np
R = "graph_pipeline/outputs_v2_vitl/region_sae"
TAG = os.environ.get("S36_TAG", ""); SFX = f"_{TAG}" if TAG else ""
W = {s: np.load(f"{R}/lattice8_vitl_m32768_k64_s{s}{SFX}/atoms.npy").astype(np.float32) for s in range(3)}
for s in W: W[s] /= np.maximum(np.linalg.norm(W[s], axis=1, keepdims=True), 1e-12)
out = {}
def best(A, B):
    bm = np.empty(len(A), np.int64); bc = np.empty(len(A), np.float32)
    for i in range(0, len(A), 4096):
        C = A[i:i+4096] @ B.T; bm[i:i+4096] = C.argmax(1); bc[i:i+4096] = C.max(1)
    return bm, bc
stable = np.ones(len(W[0]), bool)
for a, b in [(0, 1), (0, 2), (1, 2)]:
    ma, ca = best(W[a], W[b]); mb, cb = best(W[b], W[a])
    mutual = mb[ma] == np.arange(len(ma))
    q = np.quantile(ca, [.1, .25, .5, .75, .9]).round(3).tolist()
    out[f"seed_{a}_{b}"] = {"best_cos_quantiles": q, "n_mutual_best": int(mutual.sum()),
                            **{f"n_cos_ge_{t}": int((ca >= t).sum()) for t in (0.7, 0.8, 0.9, 0.95)},
                            **{f"n_mutual_cos_ge_{t}": int((mutual & (ca >= t)).sum()) for t in (0.7, 0.8, 0.9)}}
    if a == 0: stable &= mutual & (ca >= 0.8)
out["n_stable_mutual_cos_ge_0.8_all_pairs_from_seed0"] = int(stable.sum())
z = np.load("graph_pipeline/outputs_v2_vitl/region_axes/lattice8/raw/projector_vitl8.npz"); V = z["V"][:, :int(z["K"])]
Q, _ = np.linalg.qr(V.astype(np.float32)); e = np.square(W[0] @ Q).sum(1)
rnd = np.random.default_rng(0).standard_normal((4096, W[0].shape[1]), dtype=np.float32); rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
out["axis_subspace_energy"] = {"K": int(z["K"]), "atom_quantiles": np.quantile(e, [.1, .5, .9]).round(3).tolist(),
                               "random_dir_median": float(np.median(np.square(rnd @ Q).sum(1)))}
json.dump(out, open(f"{R}/lattice8_vitl_m32768_k64_s0{SFX}/seed_cos_diag.json", "w"), indent=1); print(json.dumps(out, indent=1))
