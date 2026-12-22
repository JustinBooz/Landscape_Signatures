"""Read-only probe for design D2 (masks first): what would a mask-sized window contain, measured on stored fit-sample
seeds / contributions / labels33 of a few shards. CPU only, one shard in memory at a time (<1 GB)."""
import json, os, sys, resource
import numpy as np, pandas as pd
from scipy import ndimage

FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
CFG = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv"
G = 33
SHARDS = ["fov90__corrected-google-000021", "fov90__corrected-mapillary_pano_ch-000150", "fov_capped__corrected-apple-000080",
          "native__corrected-flickrcore-000089", "native_corrected__expansion-mapillary_expansion-000368",
          "native__corrected-commonscore-000010", "native__corrected-mapillary_sequence-001010"]
MAXF = int(sys.argv[1]) if len(sys.argv) > 1 else 25
a = pd.read_parquet(os.path.join(CFG, "atoms.parquet"), columns=["atom", "consensus_mutual_best", "seed_stable", "nuisance_suspect"])
core = np.zeros(32768, bool)
core[a.atom[(a.consensus_mutual_best.fillna(False).astype(bool) | a.seed_stable.fillna(False).astype(bool))].to_numpy()] = True
rng = np.random.default_rng(1)
rows, win_rows, own_rows, lab_rows = [], [], [], []
for stem in SHARDS:
    C = np.load(os.path.join(FIT, f"{stem}.contrib.npy"), allow_pickle=True)
    L = np.load(os.path.join(FIT, f"{stem}.labels33.npz"))
    S = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))
    fidx = S["fit_idx"]
    by = {}
    for fi, at, toks, vals in C:
        by.setdefault(int(fi), []).append((int(at), toks.astype(np.int64), vals.astype(np.float32)))
    pick = list(range(len(fidx)))[:MAXF]
    for k in pick:
        fi = int(fidx[k]); seeds = by.get(fi, [])
        if not seeds:
            continue
        atoms_f = sorted({s[0] for s in seeds}); amap = {x: i for i, x in enumerate(atoms_f)}
        Mass = np.zeros((len(atoms_f), G * G), np.float32); depth = np.zeros(G * G, np.int32)
        for at, toks, vals in seeds:
            np.add.at(Mass[amap[at]], toks, vals); depth[toks] += 1
        isc = core[np.array(atoms_f)]
        rows.append({"stem": stem, "fi": fi, "n_seeds": len(seeds), "n_atoms": len(atoms_f), "n_core_atoms": int(isc.sum()),
                     "core_seed_share": float(np.mean([core[s[0]] for s in seeds])),
                     "core_mass_share": float(Mass[isc].sum() / Mass.sum()),
                     "coverage": float((depth > 0).mean()), "depth_median_covered": float(np.median(depth[depth > 0])),
                     "depth_mean": float(depth.mean()), "atoms_per_token_median": float(np.median((Mass > 0).sum(0)[depth > 0])),
                     "seed_tokens_median": float(np.median([len(s[1]) for s in seeds])),
                     "seed_tokens_p90": float(np.quantile([len(s[1]) for s in seeds], 0.9))})
        # a seed's own-footprint share: the atom's mass on its own component tokens / all seeded mass on those tokens
        for at, toks, vals in seeds[:: max(1, len(seeds) // 200)]:
            tot = Mass[:, toks].sum(); own_rows.append({"n_tokens": len(toks), "share": float(vals.sum() / tot), "core": bool(core[at]),
                                                        "rank_in_footprint": int((Mass[:, toks].sum(1) > vals.sum()).sum()) + 1})
        # random square windows as a stand-in for masks of 9 / 36 / 100 / 256 / 529 tokens
        for side in (3, 6, 10, 16, 23):
            for _ in range(8):
                r0, c0 = rng.integers(0, G - side + 1, 2)
                w = np.zeros((G, G), bool); w[r0:r0 + side, c0:c0 + side] = True; w = w.ravel()
                m = Mass[:, w].sum(1); pos = m > 0
                if not pos.any():
                    win_rows.append({"side": side, "n_atoms": 0}); continue
                p = m[pos] / m[pos].sum(); H = -(p * np.log(p)).sum()
                win_rows.append({"side": side, "n_atoms": int(pos.sum()), "top_share": float(p.max()), "eff_n": float(np.exp(H)),
                                 "core_share": float(m[isc].sum() / m.sum()), "top_is_core": bool(isc[pos][np.argmax(p)])})
    # labels33 top-1 map: distinct labels and same-label 8-connected component sizes
    A = L["atom"]
    for k in pick:
        lab = A[k].astype(np.int64)
        u = np.unique(lab[lab >= 0]); sizes = []
        for x in u:
            cc, n = ndimage.label((lab == x).reshape(G, G), structure=np.ones((3, 3), bool))
            sizes += list(np.bincount(cc.ravel())[1:])
        lab_rows.append({"stem": stem, "distinct_top1": len(u), "n_components": len(sizes), "comp_median": float(np.median(sizes)),
                         "comp_p90": float(np.quantile(sizes, 0.9)), "tokens_in_comp_ge9": float(sum(s for s in sizes if s >= 9) / (G * G)),
                         "top1_core_share": float(core[lab[lab >= 0]].mean()), "unlabelled": float((lab < 0).mean())})
    del C, by
df, W, O, LB = pd.DataFrame(rows), pd.DataFrame(win_rows), pd.DataFrame(own_rows), pd.DataFrame(lab_rows)
print("frames", len(df), "shards", df.stem.nunique())
print(df.drop(columns=["stem", "fi"]).describe(percentiles=[.1, .5, .9]).T[["10%", "50%", "90%"]].round(3).to_string())
print("\nwindow composition by side (tokens = side^2):")
print(W.groupby("side").agg(n_atoms_med=("n_atoms", "median"), top_share_med=("top_share", "median"), top_share_p90=("top_share", lambda s: s.quantile(.9)),
                            eff_n_med=("eff_n", "median"), core_share_med=("core_share", "median"), top_is_core=("top_is_core", "mean")).round(3).to_string())
print("\nseed own-footprint share (atom's mass / all seeded mass on its own tokens):")
print(O.groupby(pd.cut(O.n_tokens, [1, 3, 9, 36, 100, 2000])).agg(n=("share", "size"), share_med=("share", "median"), share_p90=("share", lambda s: s.quantile(.9)),
                                                                   rank1=("rank_in_footprint", lambda s: (s == 1).mean())).round(3).to_string())
print("core only:", O[O.core].share.median().round(4), "non-core:", O[~O.core].share.median().round(4))
print("\nlabels33 top-1 map:")
print(LB.drop(columns=["stem"]).describe(percentiles=[.1, .5, .9]).T[["10%", "50%", "90%"]].round(3).to_string())
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
