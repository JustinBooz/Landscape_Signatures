"""Read-only: re-derive a bar-normalised label map from the stored per-seed contributions (contrib.npy) on CPU and compare it
with the stored raw top-1 map (labels33). Small shard sample only."""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy import ndimage

FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"; R = "/home/jubooz/landscape_signatures/graph_pipeline"; G = 33
atoms = pd.read_parquet(os.path.join(R, "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet"))
core = atoms.consensus_mutual_best.to_numpy(bool); layout = atoms.layout.to_numpy(bool); nuis = atoms.nuisance_suspect.to_numpy(bool)
freq = atoms.freq.to_numpy(float)
tau = pd.read_parquet(os.path.join(R, "outputs_v2_vitl/native_seeds/tau.parquet")).set_index("atom").tau.fillna(np.inf).to_numpy(np.float32)
eligible = core & ~layout & ~nuis & (np.arange(32768) < int(os.environ["PREFIX"]))
S8 = np.ones((3, 3), bool)

def summarise(maps, name):
    cnt = np.zeros(32768, np.int64); distinct = []; comps2 = []; single = []; big = []; unl = []; sizes_all = []
    for a in maps:
        ok = a >= 0; unl.append(1 - ok.mean())
        c = np.bincount(a[ok], minlength=32768); cnt += c; u = np.flatnonzero(c)
        distinct.append(len(u)); big.append(c.max() / 1089 if ok.any() else 0)
        a2 = a.reshape(G, G); n2 = 0
        for at in u:
            lab, n = ndimage.label(a2 == at, structure=S8); s = np.bincount(lab.ravel())[1:]; sizes_all.extend(s.tolist()); n2 += int((s >= 2).sum())
        comps2.append(n2)
    tot = cnt.sum(); cum = np.cumsum(np.sort(cnt)[::-1]) / max(tot, 1)
    sz = np.asarray(sizes_all)
    return {"map": name, "unlabelled_share_median": float(np.median(unl)), "atoms_ever_top1": int((cnt > 0).sum()),
            "top1_atom_share": float(cum[0]), "top5_share": float(cum[4]), "n_atoms_for_50pct": int(np.searchsorted(cum, 0.5)) + 1,
            "n_atoms_for_90pct": int(np.searchsorted(cum, 0.9)) + 1,
            "distinct_per_frame_q10_50_90": np.quantile(distinct, [.1, .5, .9]).tolist(),
            "components_ge2_per_frame_q10_50_90": np.quantile(comps2, [.1, .5, .9]).tolist(),
            "component_singleton_share": float((sz == 1).mean()), "component_size_q50_90_99": np.quantile(sz, [.5, .9, .99]).tolist(),
            "largest_label_share_q50": float(np.median(big)),
            "top_atoms": [int(x) for x in np.argsort(-cnt)[:8]], "top_atoms_share": [round(float(cnt[x] / tot), 4) for x in np.argsort(-cnt)[:8]]}

raw_maps, norm_all, norm_elig = [], [], []
depth_elig = []; seeds_elig_frame = []; t_load = []
for stem in sys.argv[1:]:
    t0 = time.time()
    A = np.load(os.path.join(FIT, f"{stem}.labels33.npz"))["atom"].astype(np.int64)
    fidx = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))["fit_idx"]
    C = np.load(os.path.join(FIT, f"{stem}.contrib.npy"), allow_pickle=True)
    t_load.append(time.time() - t0)
    pos = {int(f): i for i, f in enumerate(fidx)}
    best_all = np.full((len(fidx), 1089), -np.inf, np.float32); lab_all = np.full((len(fidx), 1089), -1, np.int64)
    best_el = best_all.copy(); lab_el = lab_all.copy(); dep = np.zeros((len(fidx), 1089), np.int32); nse = np.zeros(len(fidx), np.int64)
    for fi, at, toks, vals in C:
        i = pos[int(fi)]; r = vals.astype(np.float32) / tau[at]; t = toks.astype(np.int64)
        b = r > best_all[i, t]; best_all[i, t[b]] = r[b]; lab_all[i, t[b]] = at
        if eligible[at]:
            b = r > best_el[i, t]; best_el[i, t[b]] = r[b]; lab_el[i, t[b]] = at; dep[i, t] += 1; nse[i] += 1
    raw_maps.extend(list(A)); norm_all.extend(list(lab_all)); norm_elig.extend(list(lab_el))
    depth_elig.extend(np.median(dep, 1).tolist()); seeds_elig_frame.extend(nse.tolist())
    t_load[-1] = time.time() - t0
res = [summarise(raw_maps, "stored labels33 (raw top-1 contribution, all firing atoms)"),
       summarise(norm_all, "re-derived: top-1 of c/tau over seeded tokens, all atoms"),
       summarise(norm_elig, "re-derived: top-1 of c/tau over seeded tokens, core & not layout & not nuisance")]
# agreement between stored and re-derived eligible map
ag = np.mean([np.mean(a == b) for a, b in zip(raw_maps, norm_elig)])
print(json.dumps({"frames": len(raw_maps), "shards": len(sys.argv) - 1, "seconds_per_shard_load+derive_median": float(np.median(t_load)),
                  "eligible_atoms": int(eligible.sum()), "token_agreement_stored_vs_eligible_norm": float(ag),
                  "eligible_seed_depth_per_token_median_over_frames": float(np.median(depth_elig)),
                  "eligible_seeds_per_frame_q10_50_90": np.quantile(seeds_elig_frame, [.1, .5, .9]).tolist(), "maps": res}, indent=1))
