"""Read-only characterisation of labels33 + seeds for design D3 (dictionary-native). Small sample of shards only."""
import json, os, sys, time
import numpy as np, pandas as pd
from scipy import ndimage

FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
R = "/home/jubooz/landscape_signatures/graph_pipeline"
G, L = 33, 8

def area_weights_1d(G, Lout):
    W = np.zeros((Lout, G), np.float64)
    for i in range(Lout):
        a0, a1 = i / Lout, (i + 1) / Lout
        for g in range(G):
            b0, b1 = g / G, (g + 1) / G
            ov = min(a1, b1) - max(a0, b0)
            if ov > 0:
                W[i, g] = ov
    W /= W.sum(1, keepdims=True)
    return W
W1 = area_weights_1d(G, L); P = np.kron(W1, W1)
HOME = P.argmax(0); HOME2 = HOME.reshape(G, G)

atoms = pd.read_parquet(os.path.join(R, "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet"))
core = atoms.consensus_mutual_best.to_numpy(bool); stable = atoms.seed_stable.to_numpy(bool)
nuis = atoms.nuisance_suspect.to_numpy(bool); layout = atoms.layout.to_numpy(bool)
tau = pd.read_parquet(os.path.join(R, "outputs_v2_vitl/native_seeds/tau.parquet")).set_index("atom").tau.fillna(np.inf).to_numpy(np.float32)

stems = sys.argv[1:]
out = {}
agg = {"frames": 0, "tok": 0, "unlab": 0, "core": 0, "stable": 0, "nuis": 0, "layout": 0, "meaningful": 0, "meaningful_core": 0,
       "distinct": [], "distinct_core": [], "comp_n": [], "comp_n_ge2": [], "comp_sizes": [], "comp_sizes_core": [],
       "h_pairs": 0, "h_change": 0, "h_cross": 0, "h_change_cross": 0,
       "top1_share_of_frame": [], "seeds_per_frame": [], "seed_depth": [], "seed_big": 0, "seed_n": 0, "seed_core": 0,
       "seed_top1_agree": [], "norm_q": [], "comp_touch_region_only": 0, "comp_total": 0,
       "labcomp_one_region": 0, "labcomp_total_ge2": 0}
for stem in stems:
    lab = np.load(os.path.join(FIT, f"{stem}.labels33.npz"))
    A, V, N = lab["atom"], lab["val"].astype(np.float32), lab["norm"].astype(np.float32)
    sd = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))
    seeds, fidx = sd["seeds"], sd["fit_idx"]
    assert A.shape[0] == len(fidx), (A.shape, len(fidx))
    agg["frames"] += A.shape[0]
    for i in range(A.shape[0]):
        a = A[i].astype(np.int64); v = V[i]
        agg["tok"] += a.size; ok = a >= 0; agg["unlab"] += int((~ok).sum())
        ac = np.where(ok, a, 0)
        agg["core"] += int((core[ac] & ok).sum()); agg["stable"] += int((stable[ac] & ok).sum())
        agg["nuis"] += int((nuis[ac] & ok).sum()); agg["layout"] += int((layout[ac] & ok).sum())
        mean = ok & (v >= tau[ac]); agg["meaningful"] += int(mean.sum()); agg["meaningful_core"] += int((mean & core[ac]).sum())
        u, cnt = np.unique(a[ok], return_counts=True)
        agg["distinct"].append(len(u)); agg["distinct_core"].append(int(core[u].sum()))
        agg["top1_share_of_frame"].append(cnt.max() / 1089.0)
        a2 = a.reshape(G, G)
        # lattice alignment: horizontal+vertical neighbour pairs, label change vs home-region change
        for x, y, hx, hy in ((a2[:, :-1], a2[:, 1:], HOME2[:, :-1], HOME2[:, 1:]), (a2[:-1, :], a2[1:, :], HOME2[:-1, :], HOME2[1:, :])):
            ch = x != y; cr = hx != hy
            agg["h_pairs"] += ch.size; agg["h_change"] += int(ch.sum()); agg["h_cross"] += int(cr.sum()); agg["h_change_cross"] += int((ch & cr).sum())
        # same-label 8-connected components
        ncomp = 0; nge2 = 0
        for at in u:
            m = a2 == at
            lab_, n = ndimage.label(m, structure=np.ones((3, 3), bool))
            sizes = np.bincount(lab_.ravel())[1:]
            ncomp += n; nge2 += int((sizes >= 2).sum())
            agg["comp_sizes"].extend(sizes.tolist())
            if core[at]:
                agg["comp_sizes_core"].extend(sizes.tolist())
            for k in range(1, n + 1):
                if sizes[k - 1] >= 2:
                    regs = np.unique(HOME2[lab_ == k])
                    agg["labcomp_total_ge2"] += 1; agg["labcomp_one_region"] += int(len(regs) == 1)
        agg["comp_n"].append(ncomp); agg["comp_n_ge2"].append(nge2)
        agg["norm_q"].append(np.quantile(N[i], [0.1, 0.5, 0.9, 0.99]).tolist())
        # seeds of this frame
        s = seeds[seeds["fit_idx"] == fidx[i]]
        agg["seeds_per_frame"].append(len(s)); agg["seed_n"] += len(s)
        agg["seed_depth"].append(float(s["n_tokens"].astype(np.int64).sum()) / 1089.0)
        area = (s["r1"].astype(int) - s["r0"] + 1) * (s["c1"].astype(int) - s["c0"] + 1)
        agg["seed_big"] += int((area > 0.5 * 1089).sum()); agg["seed_core"] += int(core[s["atom"].astype(np.int64)].sum())
out = {
    "frames": agg["frames"],
    "unlabelled_token_share": agg["unlab"] / agg["tok"],
    "token_share_label_core": agg["core"] / agg["tok"], "token_share_label_seed_stable": agg["stable"] / agg["tok"],
    "token_share_label_nuisance": agg["nuis"] / agg["tok"], "token_share_label_layout": agg["layout"] / agg["tok"],
    "token_share_meaningful(val>=tau of top1)": agg["meaningful"] / agg["tok"], "token_share_meaningful_core": agg["meaningful_core"] / agg["tok"],
    "distinct_atoms_per_frame_q10_50_90": np.quantile(agg["distinct"], [0.1, 0.5, 0.9]).tolist(),
    "distinct_core_atoms_per_frame_q10_50_90": np.quantile(agg["distinct_core"], [0.1, 0.5, 0.9]).tolist(),
    "largest_label_share_of_frame_q10_50_90": np.quantile(agg["top1_share_of_frame"], [0.1, 0.5, 0.9]).tolist(),
    "samelabel_components_per_frame_q10_50_90": np.quantile(agg["comp_n"], [0.1, 0.5, 0.9]).tolist(),
    "samelabel_components_ge2_per_frame_q10_50_90": np.quantile(agg["comp_n_ge2"], [0.1, 0.5, 0.9]).tolist(),
    "component_size_q50_q90_q99": np.quantile(agg["comp_sizes"], [0.5, 0.9, 0.99]).tolist(),
    "component_singleton_share": float(np.mean(np.asarray(agg["comp_sizes"]) == 1)),
    "core_component_size_q50_q90_q99": np.quantile(agg["comp_sizes_core"], [0.5, 0.9, 0.99]).tolist() if agg["comp_sizes_core"] else None,
    "neighbour_pairs_crossing_region_share": agg["h_cross"] / agg["h_pairs"],
    "label_change_rate_within_region": (agg["h_change"] - agg["h_change_cross"]) / (agg["h_pairs"] - agg["h_cross"]),
    "label_change_rate_across_region_boundary": agg["h_change_cross"] / agg["h_cross"],
    "share_of_label_changes_on_region_boundaries": agg["h_change_cross"] / max(agg["h_change"], 1),
    "labcomp_ge2_inside_one_region_share": agg["labcomp_one_region"] / max(agg["labcomp_total_ge2"], 1),
    "token_norm_q10_50_90_99_median_over_frames": np.median(np.asarray(agg["norm_q"]), 0).tolist(),
    "seeds_per_frame_q10_50_90": np.quantile(agg["seeds_per_frame"], [0.1, 0.5, 0.9]).tolist(),
    "seed_depth_tokens_per_token_q50": float(np.median(agg["seed_depth"])),
    "seed_share_bbox_gt_half_frame": agg["seed_big"] / max(agg["seed_n"], 1),
    "seed_share_core_atom": agg["seed_core"] / max(agg["seed_n"], 1),
}
print(json.dumps(out, indent=1))
