"""
Step 23 — spatial-autocorrelation / effective sample size audit (standalone).
================================================================================
Street-level frames along a road are near-replicates: the EFFECTIVE number of
independent observations is far below the corpus n (7.2M in v1; ~13.8M at v2
M3), and any image-level permutation p-value in the battery is
anti-conservative to the degree this is true. This step measures the problem
instead of assuming it away:

  - Moran's I (row-standardised kNN weights) for each of the top c_G global-
    frame components (the s18 "ruler" — the components WS1/WS2 interpret) on a
    registered subsample, with a permutation p.
  - Empirical semivariogram per component (subsampled pairs, no N x N) ->
    range estimate.
  - TWO registered effective-n definitions, both reported, none promoted:
      neff_ar1    = n (1 - I) / (1 + I)
      neff_blocks = occupied variogram-range-sized LV95 cells over ALL rows
  - The s15 localizability field is audited too when present.

Pre-registration: config/stats_extension_preregistration.yaml (neff_audit
block, echoed verbatim into the report). NOT in run_pipeline.STEPS — invoke
explicitly (launcher: _run_stats_extension.sh). Checkpoint-driven: skips if the
report exists (--force overrides). CPU-only.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor

logger = config.setup_logging("s23_neff_audit")

PREREG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "config", "stats_extension_preregistration.yaml")


def _load_prereg():
    import yaml
    with open(PREREG_PATH) as f:
        full = yaml.safe_load(f)
    return full["neff_audit"], full.get("seed", 42)


def _project_components(tag, idx, n_comp):
    """(len(idx), n_comp) scores of the s18 global-frame components, chunked."""
    npz_path = os.path.join(config.OUTPUT_DIR, f"ws1_global_frame_{tag}.npz")
    if not os.path.exists(npz_path):
        raise SystemExit(
            f"missing s18 global frame: {npz_path} — s23 is gated on the WS1 "
            f"chain (run s17 -> s18 for variant {config.VARIANT} / tag {tag} "
            f"first; the v2 stats driver orders this explicitly).")
    z = np.load(npz_path)
    mean = z["mean"].astype(np.float32)
    comp = z["components"][:n_comp].astype(np.float32)        # (c_G, D)
    from s07l_geometry_concordance import _load_rows
    out = np.empty((len(idx), comp.shape[0]), dtype=np.float32)
    chunk = 100_000
    for s in range(0, len(idx), chunk):
        rows = idx[s:s + chunk]
        X = _load_rows(config.VARIANT, tag, rows)             # float32, unit-normed
        out[s:s + len(rows)] = (X - mean) @ comp.T
    return out


def _localizability_field(idx):
    """Optional: the s15 per-image localizability field at the subsample."""
    p = os.path.join(config.OUTPUT_DIR, "localizability_per_image.parquet")
    if not os.path.exists(p):
        return None, None
    import pyarrow.parquet as pq
    names = pq.read_schema(p).names
    for cand in ("z", "z_score", "loc_z", "frac_sig", "localizability", "score"):
        if cand in names:
            col = pq.read_table(p, columns=[cand]).column(0).to_numpy(zero_copy_only=False)
            v = np.asarray(col, dtype=np.float64)
            if len(v) >= idx.max() + 1:
                return cand, v[idx]
    return None, None


def run(args):
    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "stats_ext")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"neff_audit_{tag}.json")
    if os.path.exists(out_json) and not args.force:
        logger.info(f"checkpoint present, skipping: {out_json}")
        return 0

    prereg, seed = _load_prereg()
    rng = np.random.default_rng(seed)

    import pandas as pd
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"])
    coords_all = man.to_numpy(dtype=np.float64)
    n_all = len(coords_all)
    ns = min(int(args.subsample or prereg["subsample"]), n_all)
    idx = np.sort(rng.choice(n_all, size=ns, replace=False))
    coords = coords_all[idx]
    logger.info(f"variant={config.VARIANT} tag={tag} n_all={n_all:,} subsample={ns:,}")

    from scipy.spatial import cKDTree
    k = int(prereg["moran_k"])
    logger.info(f"building cKDTree + querying k={k} spatial neighbors ...")
    nbr = cKDTree(coords).query(coords, k=k + 1)[1][:, 1:]

    fields = {}
    comp_scores = _project_components(tag, idx, int(prereg["components"]))
    for c in range(comp_scores.shape[1]):
        fields[f"global_frame_c{c}"] = comp_scores[:, c].astype(np.float64)
    loc_name, loc_v = _localizability_field(idx)
    if loc_name is not None:
        fields[f"localizability_{loc_name}"] = loc_v
        logger.info(f"including s15 field column '{loc_name}'")

    n_perm = int(args.perms if args.perms is not None else prereg["moran_permutations"])
    results = {}
    for name, v in fields.items():
        logger.info(f"[{name}] Moran's I (n_perm={n_perm}) ...")
        mi = rigor.morans_i(v, nbr, n_perm=n_perm, rng=rng.integers(2**31))
        vg = rigor.empirical_variogram(
            coords, v, n_pairs=int(prereg["variogram_pairs"]),
            n_lags=int(prereg["variogram_lags"]), min_m=float(prereg["variogram_min_m"]),
            max_m=float(prereg["variogram_max_m"]),
            sill_fraction=float(prereg["sill_fraction"]), rng=rng.integers(2**31))
        nb = rigor.neff_blocks(coords_all, vg["range_m"])
        # scale the AR(1) definition from the subsample I to the full corpus
        neff_ar1_full = float(np.clip(n_all * (1 - mi["I"]) / (1 + mi["I"]), 1, n_all)) \
            if abs(mi["I"]) < 1 else 1.0
        results[name] = {
            "morans_I": mi["I"], "moran_p": mi["p"], "moran_k": k,
            "neff_ar1_subsample": mi["neff_ar1"],
            "neff_ar1_full_extrapolated": neff_ar1_full,
            "variogram_range_m": vg["range_m"], "variogram_sill": vg["sill"],
            "neff_blocks_full": nb,
            "shrinkage_ar1": neff_ar1_full / n_all,
            "shrinkage_blocks": nb / n_all,
        }
        logger.info(f"[{name}] I={mi['I']:.4f} p={mi['p']} range={vg['range_m']:.0f} m "
                    f"neff_ar1={neff_ar1_full:,.0f} neff_blocks={nb:,}")

    report = {
        "step": "s23_neff_audit", "variant": config.VARIANT, "tag": tag,
        "n_all": int(n_all), "subsample": int(ns),
        "prereg": prereg, "seed": int(seed),
        "fields": results,
        "reading": ("n_eff is how many ~independent observations the corpus "
                    "carries for each field; image-level permutation p-values "
                    "are honest only to the degree n_eff ~ n. Both registered "
                    "definitions are reported; neither is promoted."),
    }
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)

    md = [f"# s23 effective-n audit — {config.VARIANT} / {tag}", "",
          f"n = {n_all:,}; subsample = {ns:,}; k = {k}; perms = {n_perm}", "",
          "| field | Moran I | p | range (m) | n_eff AR(1) | n_eff blocks | shrink |",
          "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        rg = r["variogram_range_m"]
        md.append(f"| {name} | {r['morans_I']:.4f} | {r['moran_p']} | "
                  f"{'' if rg != rg else f'{rg:,.0f}'} | "
                  f"{r['neff_ar1_full_extrapolated']:,.0f} | {r['neff_blocks_full']:,} | "
                  f"{min(r['shrinkage_ar1'], r['shrinkage_blocks']):.2e} |")
    with open(out_json.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    logger.info(f"wrote {out_json}")
    return 0


def selftest():
    """Known-answer: smooth field reads autocorrelated, shuffled reads independent."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    side = 70
    xs, ys = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    coords = np.column_stack([xs.ravel(), ys.ravel()]) * 100.0     # 100 m grid
    v = np.sin(coords[:, 0] / 800.0) + np.cos(coords[:, 1] / 800.0)
    v += 0.05 * rng.standard_normal(len(v))
    nbr = cKDTree(coords).query(coords, k=9)[1][:, 1:]
    smooth = rigor.morans_i(v, nbr, n_perm=49, rng=0)
    vs = v.copy(); rng.shuffle(vs)
    shuf = rigor.morans_i(vs, nbr, n_perm=49, rng=0)
    assert smooth["I"] > 0.6 and smooth["p"] <= 0.05, smooth
    assert abs(shuf["I"]) < 0.1, shuf
    vg = rigor.empirical_variogram(coords, v, n_pairs=400_000, n_lags=30,
                                   min_m=50, max_m=7000, rng=0)
    assert np.isfinite(vg["range_m"]) and 400 < vg["range_m"] < 6000, vg["range_m"]
    nb = rigor.neff_blocks(coords, vg["range_m"])
    assert 1 < nb < len(coords)
    assert smooth["neff_ar1"] < 0.3 * len(v) < shuf["neff_ar1"]
    print(f"s23 SELFTEST PASS  (I_smooth={smooth['I']:.3f}, I_shuf={shuf['I']:.3f}, "
          f"range={vg['range_m']:.0f} m, neff_blocks={nb})")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--perms", type=int, default=None)
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else run(a))
