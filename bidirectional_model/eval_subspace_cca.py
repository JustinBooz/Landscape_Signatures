#!/usr/bin/env python3
"""Semantic-subspace diagnostic (project_semantic_subspaces.md, 2026-07-08).

Do 'vegetation' and 'architecture' subspaces exist WITHIN z_img, what do they
encode, do they overlap, and — the headline question — are they CONSISTENT across
images, or does the subspace ROTATE with context (and does it need to)?

We isolate the channel-specific signal with the grayed-out CONTROLS: the target
is the DELTA (crop_embed − control_embed), which cancels the shared scene/backbone
component and leaves the veg/arch-SPECIFIC contribution. Then:

  1. EXISTENCE/DIM — PLS-SVD of the whitened cross-covariance z_img <-> delta:
     canonical-correlation spectrum; subspace dim = #(corr >= 0.3).
  2. SEMANTIC     — does the projected z predict NDVI/elevation (veg) or building
     year/density (arch)? spatial-block CV R^2 (a real subspace means what we think).
  3. OVERLAP      — principal angles between the veg and arch subspaces (shared
     directions = alpine-vernacular-building co-varies with alpine vegetation).
  4. CONSISTENCY  — fit the subspace SEPARATELY per elevation band; principal
     angles vs the global subspace (does it rotate?), AND whether the GLOBAL
     projection's semantic R^2 holds within each band vs a band-local projector
     (does it NEED to be consistent?).

CPU-only, read-only. Writes outputs/arch_varch/subspace_cca_report.{md,json}.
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
from .eval_texture_arch_gate import block_id, make_folds, train_mask

GP = _data.gp_config.OUTPUT_DIR
NDVI = "labes_ind_neu14_ndvi_input_2020"
CHANNELS = {
    "veg": dict(
        crop=f"{GP}/flora_vflora/v_flora.npy", ctrl=f"{GP}/flora_vflora/nonveg.npy",
        gi=f"{GP}/flora_vflora/v_flora_gi.npy",
        targets=["_ndvi", "elevation_m"],
    ),
    "arch": dict(
        crop=f"{GP}/arch_varch/v_arch.npy", ctrl=f"{GP}/arch_varch/nonarch.npy",
        gi=f"{GP}/arch_varch/v_arch_gi.npy",
        targets=["nearest_building_year", "building_density_100m"],
    ),
}
OUT_MD = f"{GP}/arch_varch/subspace_cca_report.md"
OUT_JSON = f"{GP}/arch_varch/subspace_cca_report.json"


def _l2(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def _sidecars(gi):
    """Context (elevation, coords) + validation targets at the descriptor rows."""
    import pyarrow.parquet as pq

    man = pq.read_table(_data.gp_config.manifest_path(),
                        columns=["global_index", "lv95_easting", "lv95_northing"])
    g = man.column("global_index").to_numpy(zero_copy_only=False)
    assert np.array_equal(g, np.arange(len(g))), "manifest not global_index-ordered"
    geo = pq.read_table(f"{GP}/geodata_enriched.parquet",
                        columns=["global_index", "elevation_m", "building_density_100m",
                                 "nearest_building_year"])
    assert np.array_equal(geo.column("global_index").to_numpy(zero_copy_only=False),
                          np.arange(len(g)))
    lab = pq.read_table(f"{GP}/labes/labes_enriched.parquet", columns=["global_index", NDVI])
    assert np.array_equal(lab.column("global_index").to_numpy(zero_copy_only=False),
                          np.arange(len(g)))
    out = {
        "E": man.column("lv95_easting").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
        "N": man.column("lv95_northing").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
        "elevation_m": geo.column("elevation_m").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
        "building_density_100m": geo.column("building_density_100m").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
        "nearest_building_year": geo.column("nearest_building_year").to_numpy(zero_copy_only=False)[gi].astype(np.float64),
        "_ndvi": lab.column(NDVI).to_numpy(zero_copy_only=False)[gi].astype(np.float64),
    }
    return out


def fit_projector(Z, D, n_pca=128, n_comp=16):
    """PLS/CCA subspace of Z that tracks D (both whitened). Returns:
      corr  — canonical correlation spectrum (len n_pca),
      proj  — callable z(orig 4096) -> top-n_comp canonical coords,
      basis — (4096, n_comp) orthonormal basis of the subspace in ORIGINAL z-space.
    """
    from sklearn.decomposition import PCA

    pz = PCA(n_components=n_pca, whiten=True, svd_solver="randomized",
             random_state=0).fit(Z)
    pd_ = PCA(n_components=n_pca, whiten=True, svd_solver="randomized",
              random_state=0).fit(D)
    Zr, Dr = pz.transform(Z), pd_.transform(D)
    C = (Zr.T @ Dr) / len(Z)                       # whitened cross-cov = canonical corrs
    U, s, _ = np.linalg.svd(C)                      # U: (n_pca, n_pca), s = canonical corrs
    Uk = U[:, :n_comp]
    zmean = pz.mean_

    def proj(z):
        return (pz.transform(z))[:, :] @ Uk        # (m, n_comp)

    basis = pz.components_.T @ Uk                   # (4096, n_comp) directions in orig space
    basis, _ = np.linalg.qr(basis)                  # orthonormalize the span
    return s, proj, basis, zmean


def _cv_r2(feat, y, coords, block_km=20, buffer_km=5, folds=5):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    ok = np.isfinite(y)
    if ok.sum() < 500:
        return float("nan")
    fold = make_folds(block_id(coords[:, 0], coords[:, 1], block_km * 1000), folds, 0)
    yt, yp = [], []
    for f in range(folds):
        test = (fold == f) & ok
        tr = train_mask(coords, test, (fold != f) & ok, buffer_km * 1000)
        if test.sum() < 30 or tr.sum() < 100:
            continue
        m = Ridge(alpha=10.0).fit(feat[tr], y[tr])
        yt.append(y[test]); yp.append(m.predict(feat[test]))
    if not yt:
        return float("nan")
    return float(r2_score(np.concatenate(yt), np.concatenate(yp)))


def _principal_angles_deg(A, B):
    from scipy.linalg import subspace_angles
    return np.degrees(subspace_angles(A, B))


def run(args):
    t0 = time.time()
    mm = _data.open_embedding_memmap()
    result = {"config": vars(args), "channels": {}}
    subspaces = {}

    for name, cfg in CHANNELS.items():
        gi = np.load(cfg["gi"]).astype(np.int64)
        if args.n and len(gi) > args.n:
            sel = np.random.default_rng(0).choice(len(gi), args.n, replace=False)
            sel.sort(); gi = gi[sel]; keep_rows = sel
        else:
            keep_rows = np.arange(len(gi))
        crop = _l2(np.load(cfg["crop"], mmap_mode="r")[keep_rows].astype(np.float32))
        ctrl = _l2(np.load(cfg["ctrl"], mmap_mode="r")[keep_rows].astype(np.float32))
        delta = crop - ctrl                                    # channel-specific signal
        Z = _l2(_gather_embeddings(mm, gi))                    # z_img at those frames
        side = _sidecars(gi)
        coords = np.stack([side["E"], side["N"]], axis=1)
        print(f"[{name}] n={len(gi):,} loaded ({time.time()-t0:.0f}s)", flush=True)

        s, proj, basis, _ = fit_projector(Z, delta, args.n_pca, args.n_comp)
        subspaces[name] = basis
        Zp = proj(Z)                                           # global projection

        # 2. semantic validation
        sem = {tgt: _cv_r2(Zp, side[tgt], coords) for tgt in cfg["targets"]}
        # baseline: full z_img (PCA-128) predicting the same target, for context
        from sklearn.decomposition import PCA
        z128 = PCA(128, svd_solver="randomized", random_state=0).fit_transform(Z)
        sem_full = {tgt: _cv_r2(z128, side[tgt], coords) for tgt in cfg["targets"]}

        # 4. consistency across elevation bands: per-band subspace vs global
        bands = [(200, 600), (600, 1000), (1000, 1500), (1500, 3000)]
        band_rows = []
        for lo, hi in bands:
            m = (side["elevation_m"] >= lo) & (side["elevation_m"] < hi)
            if m.sum() < max(2000, args.n_pca * 4):
                continue
            s_b, proj_b, basis_b, _ = fit_projector(Z[m], delta[m], args.n_pca, args.n_comp)
            ang = _principal_angles_deg(basis, basis_b)
            # does the GLOBAL projection's semantic R^2 hold in this band vs a band-local fit?
            tgt0 = cfg["targets"][0]
            r2_global = _cv_r2(Zp[m], side[tgt0][m], coords[m])
            r2_local = _cv_r2(proj_b(Z[m]), side[tgt0][m], coords[m])
            band_rows.append(dict(
                band=f"{lo}-{hi}m", n=int(m.sum()),
                principal_angle_median_deg=round(float(np.median(ang)), 1),
                principal_angle_max_deg=round(float(ang.max()), 1),
                r2_global_proj=round(r2_global, 3), r2_bandlocal_proj=round(r2_local, 3),
                rotation_cost_r2=round(r2_local - r2_global, 3),
            ))

        result["channels"][name] = dict(
            n=int(len(gi)),
            canonical_corr_top8=[round(float(x), 3) for x in s[:8]],
            subspace_dim_corr_ge_0p3=int((s >= 0.3).sum()),
            semantic_r2_subspace=sem,
            semantic_r2_full_z_pca128=sem_full,
            consistency_across_bands=band_rows,
        )
        print(f"[{name}] corr top5 {[round(float(x),2) for x in s[:5]]} | "
              f"sem {sem} | bands {len(band_rows)}", flush=True)

    # 3. veg vs arch overlap (both bases in original 4096-D z-space)
    if "veg" in subspaces and "arch" in subspaces:
        ang = _principal_angles_deg(subspaces["veg"], subspaces["arch"])
        result["veg_arch_overlap"] = dict(
            principal_angles_deg=[round(float(a), 1) for a in ang],
            n_shared_dirs_angle_lt_30deg=int((ang < 30).sum()),
            median_angle_deg=round(float(np.median(ang)), 1),
        )

    result["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)
    _write_md(result)
    print(f"[subspace] wrote {OUT_MD} ({result['elapsed_s']}s)", flush=True)
    return result


def _write_md(r):
    L = ["# Semantic-subspace diagnostic (veg/arch subspaces WITHIN z_img)\n",
         f"_delta-vs-control targets · PLS-SVD whitened · spatial-block CV · CPU · "
         f"{time.strftime('%Y-%m-%d %H:%M')}_\n"]
    for name, c in r["channels"].items():
        L.append(f"\n## {name}  (n={c['n']:,})")
        L.append(f"- canonical corr (top 8): {c['canonical_corr_top8']}")
        L.append(f"- subspace dim (corr>=0.3): **{c['subspace_dim_corr_ge_0p3']}**")
        L.append(f"- semantic R² (subspace vs full-z PCA128):")
        for tgt in c["semantic_r2_subspace"]:
            L.append(f"    - {tgt}: **{c['semantic_r2_subspace'][tgt]:.3f}** "
                     f"(full z {c['semantic_r2_full_z_pca128'][tgt]:.3f})")
        L.append(f"- CONSISTENCY across elevation bands (principal angle to global subspace; "
                 f"rotation_cost = band-local R² − global-proj R²):")
        L.append("\n| band | n | angle med° | angle max° | R² global | R² band-local | rot cost |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for b in c["consistency_across_bands"]:
            L.append(f"| {b['band']} | {b['n']:,} | {b['principal_angle_median_deg']} | "
                     f"{b['principal_angle_max_deg']} | {b['r2_global_proj']} | "
                     f"{b['r2_bandlocal_proj']} | {b['rotation_cost_r2']:+.3f} |")
    if "veg_arch_overlap" in r:
        o = r["veg_arch_overlap"]
        L.append(f"\n## veg ∩ arch overlap")
        L.append(f"- median principal angle: **{o['median_angle_deg']}°** "
                 f"({o['n_shared_dirs_angle_lt_30deg']} shared dirs < 30°)")
    L.append("\n> Read: high canonical corr + subspace R² near full-z R² ⇒ a low-dim subspace "
             "carries the channel. Small principal angles across bands + rotation_cost ≈ 0 ⇒ the "
             "subspace is CONSISTENT (a global reduction-tag is adequate, Option 1). Large angles "
             "+ positive rotation_cost ⇒ it ROTATES with context and a global projector is lossy "
             "(pushes toward a per-image adaptive projector, Option 2/3).")
    with open(OUT_MD, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000, help="max frames per channel (subsample)")
    ap.add_argument("--n-pca", type=int, default=128)
    ap.add_argument("--n-comp", type=int, default=16, help="subspace dimensionality")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
