"""Same-atom components within a frame: how far apart are their bounding boxes? (gap in tokens, Chebyshev)"""
import os, sys, json
import numpy as np, pandas as pd
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
CFG = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv"
atoms = pd.read_parquet(os.path.join(CFG, "atoms.parquet"), columns=["atom", "consensus_mutual_best", "seed_stable"])
core = (atoms.consensus_mutual_best.fillna(False).astype(bool) | atoms.seed_stable.fillna(False).astype(bool)).to_numpy()
gaps = []; npairs = 0
for stem in sys.argv[1:]:
    s = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))["seeds"]
    df = pd.DataFrame({k: s[k].astype(int) for k in ("fit_idx", "atom", "r0", "c0", "r1", "c1", "n_tokens")})
    df = df[core[df.atom.to_numpy()]]
    for (fi, at), g in df.groupby(["fit_idx", "atom"]):
        if len(g) < 2: continue
        b = g[["r0", "c0", "r1", "c1"]].to_numpy()
        for i in range(len(b)):
            for j in range(i + 1, len(b)):
                dr = max(b[j, 0] - b[i, 2], b[i, 0] - b[j, 2], 0); dc = max(b[j, 1] - b[i, 3], b[i, 1] - b[j, 3], 0)
                gaps.append(max(dr, dc)); npairs += 1
g = np.asarray(gaps)
print(json.dumps({"same_atom_pairs": int(npairs), "share_gap_le1": round(float((g <= 1).mean()), 3), "share_gap_le2": round(float((g <= 2).mean()), 3),
                  "share_gap_ge5": round(float((g >= 5).mean()), 3), "median_gap": float(np.median(g))}, indent=1))
