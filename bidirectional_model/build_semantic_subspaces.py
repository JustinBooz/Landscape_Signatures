#!/usr/bin/env python3
"""F-1 step 1 (project_semantic_subspaces.md): fit the global veg / arch subspace
projectors + validate that the ARCHITECTURAL-STYLE subspace carries regional
geographic signal (user 2026-07-08: "arch style must be recoverable and carry
geographic signal — not just density/year").

- Subspaces fit against the DELTA (crop − grayed control) => channel-SPECIFIC.
- Arch is orthogonalized against veg (B_arch ⊥ B_veg) => 'architecture beyond
  vegetation/terrain', the specifically-architectural style axis.
- Style-geography validation on the building frames: is architecturally-similar
  appearance regionally clustered (canton agreement + geographic neighbour
  distance, co-located <1 km neighbours excluded), BEYOND urbanization (density)
  and BEYOND vegetation/elevation (a partialled residual variant)?

Saves projectors to outputs/subspaces/ (for the tag-materialization step) and a
report to outputs/subspaces/style_geography.{md,json}. CPU-only, read-only inputs.
"""
import argparse
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np

from . import data as _data
from .eval_field import _gather_embeddings
from .eval_subspace_cca import fit_projector

GP = _data.gp_config.OUTPUT_DIR
SUB = f"{GP}/subspaces"
VEG = dict(crop=f"{GP}/flora_vflora/v_flora.npy", ctrl=f"{GP}/flora_vflora/nonveg.npy",
           gi=f"{GP}/flora_vflora/v_flora_gi.npy")
ARCH = dict(crop=f"{GP}/arch_varch/v_arch.npy", ctrl=f"{GP}/arch_varch/nonarch.npy",
            gi=f"{GP}/arch_varch/v_arch_gi.npy")


def _l2(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def _load_channel(cfg, mm, n=None):
    gi = np.load(cfg["gi"]).astype(np.int64)
    rows = np.arange(len(gi))
    if n and len(gi) > n:
        rows = np.sort(np.random.default_rng(0).choice(len(gi), n, replace=False))
        gi = gi[rows]
    crop = _l2(np.load(cfg["crop"], mmap_mode="r")[rows].astype(np.float32))
    ctrl = _l2(np.load(cfg["ctrl"], mmap_mode="r")[rows].astype(np.float32))
    z = _l2(_gather_embeddings(mm, gi))
    return gi, z, crop - ctrl


def _orthonormal_complement(B_arch, B_veg):
    """Component of the arch subspace orthogonal to the veg subspace (Gram-Schmidt)."""
    Bp = B_arch - B_veg @ (B_veg.T @ B_arch)
    Bp, _ = np.linalg.qr(Bp)
    # drop near-zero columns (dirs that lived entirely in the veg subspace)
    norms = np.linalg.norm(B_arch - B_veg @ (B_veg.T @ B_arch), axis=0)
    keep = norms > 0.1
    return Bp[:, keep], int(keep.sum())


def _sidecars(gi):
    import pyarrow.parquet as pq
    man = pq.read_table(_data.gp_config.manifest_path(),
                        columns=["global_index", "lv95_easting", "lv95_northing"])
    assert np.array_equal(man.column("global_index").to_numpy(zero_copy_only=False),
                          np.arange(man.num_rows))
    geo = pq.read_table(f"{GP}/geodata_enriched.parquet",
                        columns=["global_index", "canton", "elevation_m", "building_density_100m"])
    return dict(
        E=man.column("lv95_easting").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
        N=man.column("lv95_northing").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
        canton=np.asarray(geo.column("canton").to_pandas().astype(str))[gi],
        elevation=geo.column("elevation_m").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
        density=geo.column("building_density_100m").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
    )


def _neighbour_geo_canton(desc, coords, canton, exclude_m=1000.0, K=30):
    """For each frame, nearest descriptor-neighbour at least exclude_m away:
    median geographic distance + canton agreement, vs a random baseline."""
    import faiss
    faiss.omp_set_num_threads(8)
    X = _l2(desc.astype(np.float32))
    idx = faiss.IndexFlatIP(X.shape[1]); idx.add(X)
    _, I = idx.search(X, K + 1)                       # includes self
    n = len(X)
    rng = np.random.default_rng(0)
    nbr_d, nbr_same, rnd_d, rnd_same = [], [], [], []
    for i in range(n):
        # first neighbour (not self) farther than exclude_m
        pick = -1
        for j in I[i]:
            if j == i:
                continue
            d = np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1])
            if d >= exclude_m:
                pick = j; pick_d = d; break
        if pick < 0:
            continue
        nbr_d.append(pick_d); nbr_same.append(canton[i] == canton[pick])
        r = rng.integers(0, n)
        rnd_d.append(np.hypot(coords[i, 0] - coords[r, 0], coords[i, 1] - coords[r, 1]))
        rnd_same.append(canton[i] == canton[r])
    nbr_d, rnd_d = np.array(nbr_d), np.array(rnd_d)
    nbr_same, rnd_same = np.array(nbr_same), np.array(rnd_same)
    return dict(
        median_nbr_km=round(float(np.median(nbr_d) / 1000), 1),
        median_rnd_km=round(float(np.median(rnd_d) / 1000), 1),
        geo_ratio=round(float(np.median(nbr_d) / max(np.median(rnd_d), 1e-9)), 3),
        canton_agree_nbr=round(float(nbr_same.mean()), 3),
        canton_agree_rnd=round(float(rnd_same.mean()), 3),
        canton_lift=round(float(nbr_same.mean() / max(rnd_same.mean(), 1e-9)), 2),
    )


def _partial_out(target, covars):
    """Residual of target (n,k) after ridge-regressing on covars (n,m)."""
    from sklearn.linear_model import Ridge
    C = covars.copy()
    C = (C - C.mean(0)) / np.clip(C.std(0), 1e-8, None)
    return target - Ridge(alpha=1.0).fit(C, target).predict(C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pca", type=int, default=128)
    ap.add_argument("--veg-dim", type=int, default=16)
    ap.add_argument("--arch-dim", type=int, default=48, help="style needs more dims than year/density")
    ap.add_argument("--fit-n", type=int, default=60000, help="max frames for subspace fit")
    args = ap.parse_args()
    os.makedirs(SUB, exist_ok=True)
    t0 = time.time()
    mm = _data.open_embedding_memmap()

    _, zv, dv = _load_channel(VEG, mm, args.fit_n)
    s_v, _, B_veg, _ = fit_projector(zv, dv, args.n_pca, args.veg_dim)
    giA, zA, dA = _load_channel(ARCH, mm, args.fit_n)
    s_a, _, B_arch, _ = fit_projector(zA, dA, args.n_pca, args.arch_dim)
    B_arch_perp, arch_eff = _orthonormal_complement(B_arch, B_veg)
    print(f"[subspaces] fit veg={B_veg.shape[1]}d arch={B_arch.shape[1]}d "
          f"arch⊥veg={arch_eff}d ({time.time()-t0:.0f}s)", flush=True)

    # global z-mean for the decomposition (large random sample of all rows)
    N = mm.shape[0]
    samp = np.sort(np.random.default_rng(1).choice(N, 200000, replace=False))
    zmean = _l2(np.ascontiguousarray(mm[samp]).astype(np.float32)).mean(0)
    np.save(f"{SUB}/B_veg.npy", B_veg.astype(np.float32))
    np.save(f"{SUB}/B_arch_perp.npy", B_arch_perp.astype(np.float32))
    np.save(f"{SUB}/z_mean.npy", zmean.astype(np.float32))
    with open(f"{SUB}/subspaces_meta.json", "w") as f:
        json.dump(dict(veg_dim=int(B_veg.shape[1]), arch_dim=int(B_arch.shape[1]),
                       arch_perp_dim=arch_eff, n_pca=args.n_pca,
                       veg_corr_top5=[round(float(x), 3) for x in s_v[:5]],
                       arch_corr_top5=[round(float(x), 3) for x in s_a[:5]]), f, indent=2)

    # ---- style-geography validation on the ARCH frames ----
    side = _sidecars(giA)
    coords = np.stack([side["E"], side["N"]], axis=1)
    zc = _l2(zA) - zmean
    z_arch = zc @ B_arch_perp                              # architecture-specific coords
    z_veg = zc @ B_veg
    dens1d = np.log1p(side["density"]).reshape(-1, 1)
    covars = np.concatenate([z_veg, side["elevation"].reshape(-1, 1), dens1d], axis=1)
    z_arch_resid = _partial_out(z_arch, covars)           # arch beyond veg+elev+density

    descriptors = {
        "arch_style (⊥veg)": z_arch,
        "arch_style_residual (⊥veg,elev,density)": z_arch_resid,
        "veg": z_veg,
        "full_z": zc,
        "density_only_1d": dens1d,
    }
    val = {name: _neighbour_geo_canton(d, coords, side["canton"])
           for name, d in descriptors.items()}
    for name, r in val.items():
        print(f"  {name:42s} geo_ratio {r['geo_ratio']:.2f}  canton_lift {r['canton_lift']:.2f}",
              flush=True)

    result = dict(
        veg_dim=int(B_veg.shape[1]), arch_dim=int(B_arch.shape[1]), arch_perp_dim=arch_eff,
        n_arch_frames=int(len(giA)), style_geography=val, elapsed_s=round(time.time() - t0, 1),
    )
    with open(f"{SUB}/style_geography.json", "w") as f:
        json.dump(result, f, indent=2)
    _write_md(result)
    print(f"[subspaces] saved projectors + {SUB}/style_geography.md ({result['elapsed_s']}s)",
          flush=True)


def _write_md(r):
    L = ["# Architectural-style subspace — geographic-signal validation\n",
         f"_arch subspace ⊥ vegetation ({r['arch_perp_dim']}d of {r['arch_dim']}); "
         f"canton agreement + geo neighbour distance, co-located <1 km excluded · "
         f"{r['n_arch_frames']:,} building frames · CPU_\n",
         "| descriptor | geo ratio (nbr/rand, <1 better) | canton lift (>1 = regional) |",
         "| --- | --- | --- |"]
    for name, v in r["style_geography"].items():
        L.append(f"| {name} | {v['geo_ratio']} ({v['median_nbr_km']} vs {v['median_rnd_km']} km) "
                 f"| {v['canton_lift']} ({v['canton_agree_nbr']} vs {v['canton_agree_rnd']}) |")
    L.append("\n> Read: arch_style geo_ratio << 1 and canton_lift >> 1 ⇒ architecturally-similar "
             "buildings are regionally clustered — style carries geographic signal. If the "
             "RESIDUAL variant (arch beyond vegetation+elevation+density) keeps the lift, the "
             "regional signal is SPECIFICALLY architectural, not terrain/urbanization bleed.")
    with open(f"{SUB}/style_geography.md", "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
