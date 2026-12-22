"""Read-only probe 2: containment of atoms in mask-sized windows, and top-1 label purity of windows (CPU, one shard at a time)."""
import os, sys, resource
import numpy as np, pandas as pd
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"; G = 33
SHARDS = ["fov90__corrected-google-000021", "fov90__corrected-mapillary_pano_ch-000150", "fov_capped__corrected-apple-000080",
          "native__corrected-flickrcore-000089", "native_corrected__expansion-mapillary_expansion-000368",
          "native__corrected-commonscore-000010", "native__corrected-mapillary_sequence-001010"]
rng = np.random.default_rng(2); out = []; comp_rows = []
for stem in SHARDS:
    C = np.load(os.path.join(FIT, f"{stem}.contrib.npy"), allow_pickle=True); L = np.load(os.path.join(FIT, f"{stem}.labels33.npz")); S = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))
    fidx = S["fit_idx"]; by = {}
    for fi, at, toks, vals in C:
        by.setdefault(int(fi), []).append((int(at), toks.astype(np.int64), vals.astype(np.float32)))
    for k in range(min(20, len(fidx))):
        seeds = by.get(int(fidx[k]), [])
        if not seeds: continue
        atoms_f = sorted({s[0] for s in seeds}); amap = {x: i for i, x in enumerate(atoms_f)}
        Mass = np.zeros((len(atoms_f), G * G), np.float32); ncomp = np.zeros(len(atoms_f), np.int32)
        for at, toks, vals in seeds:
            np.add.at(Mass[amap[at]], toks, vals); ncomp[amap[at]] += 1
        tot = Mass.sum(1); lab = L["atom"][k].astype(np.int64)
        comp_rows.append({"comps_per_atom_med": float(np.median(ncomp)), "atoms_multi_comp": float((ncomp > 1).mean()),
                          "atom_extent_med_tokens": float(np.median((Mass > 0).sum(1)))})
        for side in (3, 6, 10, 16):
            for _ in range(8):
                r0, c0 = rng.integers(0, G - side + 1, 2); w = np.zeros((G, G), bool); w[r0:r0 + side, c0:c0 + side] = True; w = w.ravel()
                inside = Mass[:, w].sum(1); pres = inside > 0; cont = inside[pres] / tot[pres]
                vals, cnt = np.unique(lab[w], return_counts=True)
                out.append({"side": side, "area_share": w.mean(), "present": int(pres.sum()), "cont_ge_0.8": int((cont >= 0.8).sum()),
                            "cont_ge_0.5": int((cont >= 0.5).sum()), "top1_modal_share": float(cnt.max() / w.sum()), "top1_distinct": len(vals)})
    del C, by
O = pd.DataFrame(out)
print(O.groupby("side").agg(area=("area_share", "first"), present=("present", "median"), cont80=("cont_ge_0.8", "median"), cont50=("cont_ge_0.5", "median"),
                            top1_modal=("top1_modal_share", "median"), top1_distinct=("top1_distinct", "median")).round(3).to_string())
print(pd.DataFrame(comp_rows).describe(percentiles=[.1, .5, .9]).T[["10%", "50%", "90%"]].round(3).to_string())
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
