"""Read-only probe of a few native-seed fit shards: what the seeds and the 33x33 label map actually contain.
Memory: one shard at a time (<100 MB)."""
import glob, json, os, sys, resource
import numpy as np, pandas as pd
from scipy import ndimage

FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
CFG = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv"
TAU = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/native_seeds/tau.parquet"
G = 33
atoms = pd.read_parquet(os.path.join(CFG, "atoms.parquet"), columns=["atom", "consensus_mutual_best", "seed_stable", "nuisance_suspect", "layout"])
core = (atoms.consensus_mutual_best.fillna(False).astype(bool) | atoms.seed_stable.fillna(False).astype(bool)).to_numpy()
tau = pd.read_parquet(TAU).set_index("atom").tau.reindex(range(32768)).to_numpy(np.float32)
shell = np.digitize(np.arange(32768), [4096, 8192, 16384])

stems = sys.argv[1:]
agg = {k: [] for k in ["seeds_pf", "atoms_pf", "comp_per_atom", "bbox_gt50", "bbox_gt75", "ntok_le4", "core_share", "shell3_share",
                       "cover", "mult", "lab_atoms_pf", "lab_comps_pf", "lab_core_tok", "lab_shell3_tok", "lab_meaningful_tok",
                       "core_seeds_pf", "core_atoms_pf", "lab_largest_label_share"]}
for stem in stems:
    s = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))["seeds"]
    lab = np.load(os.path.join(FIT, f"{stem}.labels33.npz"))
    fidx = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))["fit_idx"]
    df = pd.DataFrame({k: s[k] for k in s.dtype.names})
    df["area"] = (df.r1.astype(int) - df.r0 + 1) * (df.c1.astype(int) - df.c0 + 1) / (G * G)
    df["core"] = core[df.atom.to_numpy()]; df["shell"] = shell[df.atom.to_numpy()]
    for fi, g in df.groupby("fit_idx"):
        agg["seeds_pf"].append(len(g)); agg["atoms_pf"].append(g.atom.nunique())
        agg["comp_per_atom"].append(len(g) / max(g.atom.nunique(), 1))
        agg["bbox_gt50"].append(int((g.area > 0.5).sum())); agg["bbox_gt75"].append(int((g.area > 0.75).sum()))
        agg["ntok_le4"].append(float((g.n_tokens <= 4).mean()))
        agg["core_share"].append(float(g.core.mean())); agg["shell3_share"].append(float((g.shell == 3).mean()))
        agg["core_seeds_pf"].append(int(g.core.sum())); agg["core_atoms_pf"].append(int(g[g.core].atom.nunique()))
    # token coverage + multiplicity from the contribution records
    c = np.load(os.path.join(FIT, f"{stem}.contrib.npy"), allow_pickle=True)
    cov = {}
    for fi, at, toks, vals in c:
        m = cov.setdefault(int(fi), np.zeros(G * G, np.int32)); m[np.asarray(toks, np.int64)] += 1
    for fi, m in cov.items():
        agg["cover"].append(float((m > 0).mean())); agg["mult"].append(float(m.mean()))
    del c
    A, V = lab["atom"], lab["val"].astype(np.float32)
    for i in range(A.shape[0]):
        a = A[i]; v = V[i]
        u, cnt = np.unique(a, return_counts=True)
        agg["lab_atoms_pf"].append(len(u)); agg["lab_largest_label_share"].append(float(cnt.max() / a.size))
        grid = a.reshape(G, G); nc = 0
        for at in u:
            _, n = ndimage.label(grid == at, structure=np.ones((3, 3))); nc += n
        agg["lab_comps_pf"].append(nc)
        valid = a >= 0
        agg["lab_core_tok"].append(float(core[a[valid]].mean()))
        agg["lab_shell3_tok"].append(float((shell[a[valid]] == 3).mean()))
        agg["lab_meaningful_tok"].append(float((v[valid] >= tau[a[valid]]).mean()))
    print(stem, "frames", len(fidx), "labels rows", A.shape[0], file=sys.stderr)

q = lambda x: [round(float(np.quantile(x, p)), 3) for p in (0.1, 0.5, 0.9)]
out = {k: {"p10_p50_p90": q(v), "mean": round(float(np.mean(v)), 3), "n": len(v)} for k, v in agg.items() if len(v)}
out["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(json.dumps(out, indent=1))
