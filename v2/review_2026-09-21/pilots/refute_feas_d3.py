"""Feasibility probe for the D3 CPU sweep (read-only; one shard at a time; <4 GB RSS).
Measures per shard: contrib load time + RSS, c/tau label-map rebuild time over eligible atoms, token coverage of the
eligible-seed map, and the pair workload (unique overlapping / touching eligible-seed pairs per frame)."""
import os, sys, time, resource
import numpy as np, pandas as pd
from scipy import ndimage

FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
REPO = "/home/jubooz/landscape_signatures/graph_pipeline"
G = 33
a = pd.read_parquet(os.path.join(REPO, "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet"),
                    columns=["atom", "consensus_mutual_best", "layout", "nuisance_suspect"])
elig = np.zeros(32768, bool)
elig[a.atom[(a.consensus_mutual_best & ~a.layout & ~a.nuisance_suspect)].to_numpy()] = True
tau = pd.read_parquet(os.path.join(REPO, "outputs_v2_vitl/native_seeds/tau.parquet")).set_index("atom").tau.reindex(range(32768)).to_numpy(np.float32)

# 8-neighbour dilation lookup per token
nb = []
for p in range(G * G):
    r, c = divmod(p, G)
    s = [(r + dr) * G + (c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if 0 <= r + dr < G and 0 <= c + dc < G]
    nb.append(np.array(s, np.int32))


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


for stem in sys.argv[1:]:
    t0 = time.time()
    arr = np.load(os.path.join(FIT, f"{stem}.contrib.npy"), allow_pickle=True)
    t_load = time.time() - t0
    lab = np.load(os.path.join(FIT, f"{stem}.labels33.npz"))
    t1 = time.time()
    fi = np.fromiter((e[0] for e in arr), np.int64, len(arr))
    at = np.fromiter((e[1] for e in arr), np.int64, len(arr))
    keep = elig[at]
    frames = np.unique(fi)
    fpos = {f: i for i, f in enumerate(frames)}
    best = np.full((len(frames), G * G), -np.inf, np.float32); top = np.full((len(frames), G * G), -1, np.int32)
    cover = np.zeros((len(frames), G * G), np.int32)
    for e, k in zip(arr, keep):
        if not k:
            continue
        i = fpos[e[0]]; tok = e[2].astype(np.int64); v = e[3].astype(np.float32) / tau[e[1]]
        cover[i, tok] += 1
        m = v > best[i, tok]
        best[i, tok[m]] = v[m]; top[i, tok[m]] = e[1]
    t_map = time.time() - t1
    # pair workload on up to 10 frames
    t2 = time.time(); ov_pairs, touch_pairs, nseeds = [], [], []
    idx_by_frame = {}
    for j, (e, k) in enumerate(zip(arr, keep)):
        if k:
            idx_by_frame.setdefault(e[0], []).append(j)
    sample_frames = list(idx_by_frame)[:10]
    for f in sample_frames:
        ids = idx_by_frame[f]; nseeds.append(len(ids))
        # token -> seeds incidence
        tok_lists = [arr[j][2].astype(np.int64) for j in ids]
        inc_tok = np.concatenate(tok_lists); inc_seed = np.repeat(np.arange(len(ids)), [len(t) for t in tok_lists])
        # overlap pairs: seeds sharing a token
        order = np.argsort(inc_tok, kind="stable"); T = inc_tok[order]; S = inc_seed[order]
        bounds = np.flatnonzero(np.diff(T)) + 1; groups = np.split(S, bounds)
        keys = []
        for g in groups:
            if len(g) > 1:
                ii, jj = np.triu_indices(len(g), 1); keys.append(g[ii] * 100000 + g[jj])
        ov = np.unique(np.concatenate(keys)) if keys else np.array([])
        ov_pairs.append(len(ov))
        # touching-or-overlapping: dilate each seed by one token
        dil_lists = [np.unique(np.concatenate([nb[p] for p in t])) for t in tok_lists]
        dtok = np.concatenate(dil_lists); dseed = np.repeat(np.arange(len(ids)), [len(t) for t in dil_lists])
        # pairs (a dilated, b original) sharing a token
        tok_to_seeds = {}
        for s_, t_ in zip(inc_seed, inc_tok):
            tok_to_seeds.setdefault(int(t_), []).append(int(s_))
        kk = []
        for s_, t_ in zip(dseed, dtok):
            for b in tok_to_seeds.get(int(t_), ()):
                if b > s_:
                    kk.append(s_ * 100000 + b)
        touch_pairs.append(len(np.unique(np.asarray(kk))) if kk else 0)
    t_pairs = (time.time() - t2) / max(len(sample_frames), 1)
    raw = lab["atom"]; share3213 = float((raw == 3213).mean())
    tops = top[top >= 0]; vc = pd.Series(tops).value_counts(normalize=True)
    print(f"{stem}: file {os.path.getsize(os.path.join(FIT, stem + '.contrib.npy'))/1e6:.1f} MB, entries {len(arr):,}, frames {len(frames)}, "
          f"load {t_load:.2f}s, map {t_map:.2f}s, maxRSS {rss_gb():.2f} GB | eligible-seed token coverage {float((cover > 0).mean()):.3f}, "
          f"median eligible seeds/token {float(np.median(cover)):.0f} | raw 3213 share {share3213:.3f}; c/tau top atom share {vc.iloc[0]:.3f} (atom {vc.index[0]}) | "
          f"eligible seeds/frame median {np.median(nseeds):.0f}; overlap pairs/frame median {np.median(ov_pairs):,.0f}; touch-or-overlap pairs/frame median {np.median(touch_pairs):,.0f}; "
          f"python pair time {t_pairs:.2f}s/frame", flush=True)
    del arr
