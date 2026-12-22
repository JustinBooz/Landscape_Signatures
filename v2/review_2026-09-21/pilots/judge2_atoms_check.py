import pandas as pd, numpy as np
p = "/media/jubooz/DISK_1/v2_region_sae_conv/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet"
A = pd.read_parquet(p)
print(A.columns.tolist())
cols = [c for c in A.columns if c in ("atom","consensus_mutual_best","seed_stable","layout","nuisance_suspect","n_fire","frac_fire","frames_present_frac")]
idx = "atom" if "atom" in A.columns else None
B = A.set_index("atom") if idx else A
print(B.loc[[3213,1587,2334,711,2086,1708], [c for c in cols if c!="atom"]])
print("core n", int(B.consensus_mutual_best.sum()) if "consensus_mutual_best" in B else None)
S = pd.read_parquet("/media/jubooz/DISK_1/v2_caption_stores/region_crops/atoms_selected.parquet")
print(S.columns.tolist()[:30]); print(len(S), int((~S.underpowered).sum()) if "underpowered" in S else None)
