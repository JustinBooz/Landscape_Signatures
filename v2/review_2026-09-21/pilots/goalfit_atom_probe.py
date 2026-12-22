"""Per-atom shape of seeds in a few shards: are the core atoms object-like (compact, several instances) or stuff-like?"""
import os, sys, json
import numpy as np, pandas as pd
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
CFG = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv"
G = 33
atoms = pd.read_parquet(os.path.join(CFG, "atoms.parquet"), columns=["atom", "consensus_mutual_best", "seed_stable", "freq"])
core = (atoms.consensus_mutual_best.fillna(False).astype(bool) | atoms.seed_stable.fillna(False).astype(bool)).to_numpy()
parts = []
for stem in sys.argv[1:]:
    s = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))["seeds"]
    df = pd.DataFrame({k: s[k] for k in ("fit_idx", "atom", "r0", "c0", "r1", "c1", "n_tokens", "mass")})
    df["mass"] = df["mass"].astype(np.float32)
    df["bbox_frac"] = (df.r1.astype(int) - df.r0 + 1) * (df.c1.astype(int) - df.c0 + 1) / (G * G)
    parts.append(df)
df = pd.concat(parts, ignore_index=True)
nfr = df.fit_idx.nunique()
per = df.groupby("atom").agg(n_seeds=("n_tokens", "size"), n_frames=("fit_idx", "nunique"), med_tok=("n_tokens", "median"),
                             big=("bbox_frac", lambda x: float((x > 0.5).mean())), med_bbox=("bbox_frac", "median"))
per["comp_per_frame"] = per.n_seeds / per.n_frames
per["core"] = core[per.index.to_numpy()]
out = {"frames": int(nfr), "atoms_seen": int(len(per)), "core_atoms_seen": int(per.core.sum())}
for tag, sub in (("core", per[per.core]), ("noncore", per[~per.core])):
    w = sub.n_seeds / sub.n_seeds.sum()
    out[tag] = {"n_atoms": int(len(sub)), "frames_per_atom_median": float(sub.n_frames.median()),
                "comp_per_frame_median": round(float(sub.comp_per_frame.median()), 2),
                "median_tokens_median_atom": float(sub.med_tok.median()),
                "share_atoms_mostly_big_bbox(>50% of comps >0.5 frame)": round(float((sub.big > 0.5).mean()), 4),
                "median_bbox_frac_median_atom": round(float(sub.med_bbox.median()), 4),
                "share_atoms_single_comp_per_frame(<=1.2)": round(float((sub.comp_per_frame <= 1.2).mean()), 3)}
# mass-ranked top components (what stage A would caption): size of the top-mass decile of core components
cd = df[core[df.atom.to_numpy()]]
thr = cd.groupby("atom")["mass"].transform(lambda x: x.quantile(0.9))
top = cd[cd["mass"] >= thr]
out["core_top_mass_decile"] = {"median_tokens": float(top.n_tokens.median()), "median_bbox_frac": round(float(top.bbox_frac.median()), 4),
                               "share_bbox_gt_0.5": round(float((top.bbox_frac > 0.5).mean()), 4), "share_bbox_gt_0.75": round(float((top.bbox_frac > 0.75).mean()), 4)}
out["core_all_components"] = {"median_tokens": float(cd.n_tokens.median()), "share_le4_tokens": round(float((cd.n_tokens <= 4).mean()), 4)}
print(json.dumps(out, indent=1))
