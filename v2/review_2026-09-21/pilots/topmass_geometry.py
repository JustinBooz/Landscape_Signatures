# Read-only: sizes of the components the stage-A caption draw would pick (top mass per core atom), from a
# stratified 1.5 % shard sample, plus top-1 label-map component structure per core atom.
import numpy as np, pandas as pd, json, glob, os
from scipy import ndimage
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit/"
G = 33; TOKPX = 16 * 518 / 528
fr = pd.read_parquet("/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_axes/gather/frames.parquet", columns=["stem", "source"])
stems = fr.groupby("stem").source.first()
rng = np.random.default_rng(7)
pick = []
for src, g in stems.groupby(stems):
    k = max(2, int(round(30 * len(g) / len(stems))))
    pick += list(rng.choice(g.index.to_numpy(), min(k, len(g)), replace=False))
sel = pd.read_parquet("/media/jubooz/DISK_1/v2_caption_stores/region_crops/atoms_selected.parquet")
core = np.array(sorted(sel.atom.tolist())); coreset = set(core.tolist())
parts = []; labcomp = []; nfr = 0
struct = np.ones((3, 3), bool)
for st in pick:
    z = np.load(FIT + st + ".seeds.npz"); S = pd.DataFrame(z["seeds"]); nfr += len(z["fit_idx"])
    S = S[S.atom.isin(coreset)][["fit_idx", "atom", "n_tokens", "mass", "r0", "r1", "c0", "c1"]]
    parts.append(S)
    L = np.load(FIT + st + ".labels33.npz")["atom"]
    for f in range(0, len(L), 4):            # every 4th frame: top-1 label components per core atom
        lab = L[f].reshape(G, G)
        for a in np.unique(lab):
            if int(a) not in coreset:
                continue
            cc, n = ndimage.label(lab == a, structure=struct)
            sizes = np.bincount(cc.ravel())[1:]
            labcomp.append((int(a), int(sizes.max()), int(sizes.sum()), int(n)))
S = pd.concat(parts, ignore_index=True)
S["h"] = S.r1.astype(int) - S.r0 + 1; S["w"] = S.c1.astype(int) - S.c0 + 1
S["side_px"] = np.maximum(S.h, S.w) * TOKPX
S["mass"] = S.mass.astype(np.float32)
frac = nfr / 199021.0
out = {"shards": len(pick), "frames": nfr, "sample_frac": frac, "core_seeds": int(len(S)), "core_seeds_per_frame": len(S) / nfr}
# per atom: estimated total components in the fit sample; the top-100-by-mass quantile; sizes above it
rows = []
for a, g in S.groupby("atom"):
    n_est = len(g) / frac
    q = 1.0 - min(1.0, 100.0 / max(n_est, 1))
    thr = np.quantile(g.mass.to_numpy(), q)
    top = g[g.mass >= thr]
    rows.append({"atom": a, "n_est_fit": n_est, "top_med_tokens": float(top.n_tokens.median()), "top_med_side_px": float(top.side_px.median()),
                 "all_med_tokens": float(g.n_tokens.median()), "n_in_sample": len(g)})
R = pd.DataFrame(rows)
Rp = R[R.n_in_sample >= 50]
out["atoms_with_ge50_sampled_components"] = int(len(Rp))
out["est_components_per_core_atom_fit_q"] = np.percentile(R.n_est_fit, [10, 50, 90]).tolist()
out["top100mass_med_tokens_per_atom_q"] = np.percentile(Rp.top_med_tokens, [10, 25, 50, 75, 90]).tolist()
out["top100mass_med_side_px_per_atom_q"] = np.percentile(Rp.top_med_side_px, [10, 25, 50, 75, 90]).tolist()
out["share_atoms_top_side_lt_194px"] = float((Rp.top_med_side_px < 194).mean())
out["share_atoms_top_side_lt_100px"] = float((Rp.top_med_side_px < 100).mean())
LC = pd.DataFrame(labcomp, columns=["atom", "maxcomp", "area", "ncomp"])
pa = LC.groupby("atom").agg(maxcomp=("maxcomp", "median"), area=("area", "median"), ncomp=("ncomp", "median"), n=("atom", "size"))
pa = pa[pa.n >= 10]
out["labels33_core_atoms_ge10_frames"] = int(len(pa))
out["labels33_top1_area_tokens_per_frame_q"] = np.percentile(pa.area, [10, 25, 50, 75, 90]).tolist()
out["labels33_top1_largest_component_q"] = np.percentile(pa.maxcomp, [10, 25, 50, 75, 90]).tolist()
out["labels33_top1_ncomp_q"] = np.percentile(pa.ncomp, [10, 25, 50, 75, 90]).tolist()
R.to_parquet("topmass_per_atom.parquet"); pa.reset_index().to_parquet("labels_per_atom.parquet")
print(json.dumps(out, indent=1))
