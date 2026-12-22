"""Read-only CPU measurement on a few fit-sample shards of the native-seed lane (D1 design evidence).
Loads one shard at a time (seeds.npz, contrib.npy from EXTERNAL_3; sidecar for region norms); never the full index."""
import os, sys, json, time, resource
import numpy as np, pandas as pd
from scipy import sparse

REPO = "/home/jubooz/landscape_signatures"
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
CFG = f"{REPO}/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv"
ROOTS = ["/media/jubooz/EXTERNAL_4/v2_patch_vitl", "/media/jubooz/DISK_2/v2_patch_vitl", "/media/jubooz/DISK_1/v2_patch_vitl"]
G, L = 33, 8
TOKEN_PX = 16.0 * 518.0 / 528.0

def area_weights_1d(G, Lout):
    W = np.zeros((Lout, G))
    for i in range(Lout):
        a0, a1 = i / Lout, (i + 1) / Lout
        for g in range(G):
            b0, b1 = g / G, (g + 1) / G
            ov = min(a1, b1) - max(a0, b0)
            if ov > 0: W[i, g] = ov
    return W / W.sum(1, keepdims=True)
W1 = area_weights_1d(G, L); P = np.kron(W1, W1)          # (64, 1089)
HOME = P.argmax(0); STRAD = (P > 0).sum(0) > 1
TOK_R, TOK_C = np.divmod(np.arange(G * G), G)

def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

atoms = pd.read_parquet(f"{CFG}/atoms.parquet")
core = (atoms.consensus_mutual_best.fillna(False).astype(bool) | atoms.seed_stable.fillna(False).astype(bool)).to_numpy()
tau = pd.read_parquet(f"{REPO}/graph_pipeline/outputs_v2_vitl/native_seeds/tau.parquet").set_index("atom").tau.to_numpy()

import torch
p = torch.load(f"{CFG}/params.pt", map_location="cpu", weights_only=False)
W_enc = p["W_enc"].float().numpy(); b_enc = p["b_enc"].float().numpy(); b_dec = p["b_dec"].float().numpy()
beta = b_enc - b_dec @ W_enc                                  # c = <x,e>/n + beta
del p, W_enc
print(f"straddling token share {STRAD.mean():.4f}; params loaded; rss {rss_gb():.2f} GB", flush=True)

def jacc_matrix(tok_lists):
    n = len(tok_lists)
    rows = np.concatenate([np.full(len(t), i) for i, t in enumerate(tok_lists)]); cols = np.concatenate(tok_lists)
    A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, G * G))
    inter = (A @ A.T).toarray(); sz = np.asarray(A.sum(1)).ravel()
    union = sz[:, None] + sz[None, :] - inter
    return inter / np.maximum(union, 1)

def union_find(J, at):
    n = len(at); parent = np.arange(n)
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    ii, jj = np.nonzero(np.triu(J >= 0.5, 1))
    for i, j in zip(ii, jj):
        if at[i] != at[j]:
            parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(n)])
    return roots

def star(J, at, mass):
    n = len(at); order = np.argsort(-mass); assigned = np.full(n, -1)
    for i in order:
        if assigned[i] >= 0: continue
        assigned[i] = i
        cand = np.flatnonzero((J[i] >= 0.5) & (assigned < 0) & (at != at[i]))
        assigned[cand] = i
    return assigned

def box_cov(tok_sets):
    t = np.concatenate(tok_sets); r, c = TOK_R[t], TOK_C[t]
    return (r.max() - r.min() + 1) * (c.max() - c.min() + 1) / (G * G)

stems = sys.argv[1:]
frames = pd.read_parquet(f"{REPO}/graph_pipeline/outputs_v2_vitl/region_axes/gather/frames.parquet", columns=["uid", "stem", "source"])
frames["fit_idx"] = np.arange(len(frames))
out = {"per_frame": [], "seed_ntok": [], "seed_ntok_core": [], "strad": []}
atom_counts = np.zeros(len(core), np.int64)
for stem in stems:
    t0 = time.time()
    z = np.load(f"{FIT}/{stem}.seeds.npz"); S = pd.DataFrame(z["seeds"])
    C = np.load(f"{FIT}/{stem}.contrib.npy", allow_pickle=True)
    side = None
    for r in ROOTS:
        pp = f"{r}/{stem}.vitl.sample8x8_fp16.pt"
        if os.path.exists(pp):
            side = torch.load(pp, map_location="cpu", weights_only=False); break
    sub = frames[frames.stem == stem].set_index("uid"); pos = {u: i for i, u in enumerate(side["uids"])}
    fi2pos = {int(sub.loc[u, "fit_idx"]): pos[u] for u in sub.index if u in pos}
    np.add.at(atom_counts, S.atom.to_numpy().astype(np.int64), 1)
    # contrib entries in the same order as seeds rows (appended together in s40)
    assert len(C) == len(S), (len(C), len(S))
    fis = S.fit_idx.to_numpy()
    for fi in np.unique(fis):
        idx = np.flatnonzero(fis == fi)
        at = S.atom.to_numpy()[idx].astype(np.int64); mass = S.mass.to_numpy()[idx].astype(np.float64)
        toks = [np.asarray(C[k][2], np.int64) for k in idx]
        ntok = np.array([len(t) for t in toks]); iscore = core[at]
        out["seed_ntok"] += ntok.tolist(); out["seed_ntok_core"] += ntok[iscore].tolist()
        J = jacc_matrix(toks)
        roots = union_find(J, at); ug = pd.Series(roots).value_counts()
        ucov = [box_cov([toks[i] for i in np.flatnonzero(roots == rt)]) for rt in ug.index]
        st = star(J, at, mass); sg = pd.Series(st).value_counts()
        scov = [box_cov([toks[a]]) for a in sg.index]                 # the anchor's own box is the prompt
        scov_union = [box_cov([toks[i] for i in np.flatnonzero(st == a)]) for a in sg.index]
        # core-only star
        ci = np.flatnonzero(iscore)
        if len(ci) > 1:
            Jc = J[np.ix_(ci, ci)]; stc = star(Jc, at[ci], mass[ci]); ncore_groups = len(np.unique(stc))
        else:
            ncore_groups = len(ci)
        # straddling analysis on seeded tokens (region norms from the fp16 pooled sidecar vectors)
        nr = np.linalg.norm(side["aligned"][fi2pos[int(fi)]].float().numpy(), axis=1)
        nflip = nstr = ntot = 0; ratios = []
        for k, t in zip(idx, toks):
            a = int(S.atom.to_numpy()[k]); v = np.asarray(C[k][3], np.float64); ntot += len(t)
            sm = STRAD[t]
            for tok, val in zip(t[sm], v[sm]):
                nstr += 1; h = HOME[tok]; others = np.flatnonzero(P[:, tok] > 0); others = others[others != h]
                rr = nr[h] / nr[others]; ratios += rr.tolist()
                alt = (val - beta[a]) * rr + beta[a]
                nflip += int((alt < tau[a]).any())
        out["strad"].append((ntot, nstr, nflip)); out.setdefault("ratios", []).extend(ratios[:50])
        out["per_frame"].append({"stem": stem, "fit_idx": int(fi), "n_seeds": len(idx), "n_core_seeds": int(iscore.sum()), "n_atoms": len(np.unique(at)),
                                 "uf_groups": len(ug), "uf_max_members": int(ug.max()), "uf_box_gt50": int(np.sum(np.array(ucov) > 0.5)), "uf_box_gt75": int(np.sum(np.array(ucov) > 0.75)),
                                 "star_groups": len(sg), "star_max_members": int(sg.max()), "star_anchor_box_gt50": int(np.sum(np.array(scov) > 0.5)), "star_union_box_gt50": int(np.sum(np.array(scov_union) > 0.5)),
                                 "star_core_groups": int(ncore_groups)})
    print(f"{stem}: {len(np.unique(fis))} frames, {len(S):,} seeds, {time.time() - t0:.0f}s, rss {rss_gb():.2f} GB", flush=True)
    del C, S, side

pf = pd.DataFrame(out["per_frame"])
pd.set_option("display.width", 200)
print(pf.describe(percentiles=[0.1, 0.5, 0.9]).T[["mean", "10%", "50%", "90%", "max"]].round(1))
nt = np.array(out["seed_ntok"]); ntc = np.array(out["seed_ntok_core"])
print(f"seed n_tokens (all): share==2 {np.mean(nt == 2):.3f}, <=4 {np.mean(nt <= 4):.3f}, >=9 {np.mean(nt >= 9):.3f}, median {np.median(nt)}, p90 {np.quantile(nt, .9)}")
print(f"seed n_tokens (core): n {len(ntc)}, share==2 {np.mean(ntc == 2):.3f}, <=4 {np.mean(ntc <= 4):.3f}, >=9 {np.mean(ntc >= 9):.3f}, median {np.median(ntc)}, p90 {np.quantile(ntc, .9)}")
s = np.array(out["strad"]).sum(0)
print(f"seeded tokens {s[0]:,}; straddling {s[1]:,} ({s[1] / s[0]:.3f}); straddling tokens that fall below tau under a straddled neighbour's norm {s[2]:,} ({s[2] / max(s[1], 1):.4f} of straddling, {s[2] / s[0]:.4f} of all seeded)")
r = np.array(out["ratios"]); print(f"norm ratio home/neighbour: p1 {np.quantile(r, .01):.3f} p50 {np.median(r):.3f} p99 {np.quantile(r, .99):.3f} (n {len(r)})")
print(f"core-atom share of seeds: {len(ntc) / len(nt):.3f}")
print(f"peak rss {rss_gb():.2f} GB")
