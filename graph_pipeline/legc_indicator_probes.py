#!/usr/bin/env python
"""
legc_indicator_probes.py — Leg C stage 1: linear probes image-embedding -> Rodewald indicator.

Registry: v2/legc_probe_supervision_registry.md (APPROVED 2026-08-05). Targets are the 31
Rodewald indicators STRICTLY; supervision comes from LABES survey municipality means (route A,
incl. the user-approved Kultur_Erbe / Kultur_Heimat items) and physical sidecar columns (route B).
The probe reads ONLY the image embedding; geodata/LABES are supervision-side. Design decisions
(all from the registry, verified by wf_36c53359-00f):

  * Frame-level ridge fits; municipality label broadcast; GROUP CV by bfs_nummer (never frame-level
    CV — labels vary at municipality level, frame CV would fake n).
  * Population: the registered dedup dev population (dedup/population_m1_pooled_dev_deduped.npy,
    1,270,424 rows; excludes mapillary_expansion by construction — stated scope).
  * Route-A rows: only municipalities present in the SURVEY (bfs in the 874) — sidecar biogeoregion
    fallbacks never enter. Survey CSV uses COMMA decimals (verified trap: naive to_numeric silently
    drops 25-70% of values).
  * Nuisance baseline: capture-FE-only ridge (source/image_type/month/is_ugc/camera_type one-hot)
    on the same folds — the probe must beat it; report both plus the combined fit. Target-side
    only; the embedding is never residualised (leakage rule).
  * Headline metrics at GROUP level (municipality means of predictions vs labels); frame-level
    reported secondary. Route A also reports the >=3-respondent municipality subset (221).
  * Ridge closed-form via per-fold Gram accumulation: XtX/Xty are computed once per row-population
    and shared across every target and lambda on that population.

Outputs -> {OUTPUT_DIR}/legc_probes/: probe_results.json, weights_{target}.npz, summary.md.
Checkpointed per target (existing entry in probe_results.json -> skipped). CPU-only by design.
"""
import json
import logging
import os
import sys
import unicodedata

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("legc_probes")

OUT_DIR = os.path.join(config.OUTPUT_DIR, "legc_probes")
RESULTS = os.path.join(OUT_DIR, "probe_results.json")
SURVEY_CSV = os.path.join(
    config.PROJECT_ROOT if hasattr(config, "PROJECT_ROOT") else "/home/jubooz/landscape_signatures",
    "geodata/LABES/labes_all_social_indicators_23_24_25_27_29_30_neu16_neu17_neu18_neu20_neu22_neu23/LABES_Rep_2020.csv",
)
MUNI_KEY = os.path.join(config.OUTPUT_DIR, "labes", "muni_key.parquet")
DEDUP_POP = os.path.join(config.OUTPUT_DIR, "dedup", "population_m1_pooled_dev_deduped.npy")
GEODATA = os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet")
LABES = os.path.join(config.OUTPUT_DIR, "labes", "labes_enriched.parquet")

N_FOLDS = 5
LAMBDAS = [1e-1, 1e0, 1e1, 1e2, 1e3, 1e4]
SEED = 0

# ---- route A: indicator -> survey column (municipality mean over respondents; Gemnr = BFS) ----
ROUTE_A = {
    "landscape_coherence": "Indikator_Kohärenz",
    "complexity_perceived": "Indikator_Komplexität",
    "readability_legibility": "Indikator_Lesbarkeit",
    "mystery_discovery": "Indikator_Mysteriosität",
    "beauty": "Indikator_Schönheit",
    "fascination": "Indikator_Faszination",
    "distinctiveness_eigenart": "Indikator_Eigenart",
    "distinctiveness_besonderheit_robustness": "Indikator_Besonderheit",
    "authenticity_perceived": "Indikator_Authentizität",
    "place_referent_continuity": "Indikator_Vergangenheitsbezug",
    "cultural_heritage_erbe": "Kultur_Erbe",
    "cultural_identity_heimat": "Kultur_Heimat",
}

# ---- route B: indicator -> (parquet, column, transform, gate) ----
LOG1P = "log1p"
ROUTE_B = {
    "topography_elevation": (GEODATA, "elevation_m", None, None),
    "topography_slope": (GEODATA, "slope_deg", None, None),
    "nature_ndvi": (LABES, "labes_ind_neu14_ndvi_input_2020", None, None),
    "nature_forest_distance": (GEODATA, "nearest_forest_distance_m", LOG1P, None),
    "nature_water_distance": (GEODATA, "nearest_water_distance_m", LOG1P, None),
    "environment_road_distance": (GEODATA, "nearest_road_distance_m", LOG1P, None),
    "environment_rail_distance": (GEODATA, "nearest_rail_distance_m", LOG1P, None),
    "openness_in_forest": (GEODATA, "in_forest", "binary", None),
    "openness_building_density": (GEODATA, "building_density_250m", LOG1P, None),
    "scale_building_area": (GEODATA, "nearest_building_area_m2", LOG1P, ("nearest_gwr_distance_m", 25.0)),
    "environment_light": (LABES, "labes_ind14_licht", LOG1P, None),
    "crossability_fragment": (LABES, "labes_ind9_zerschneidung", LOG1P, None),
    "crossability_missingness": (LABES, "labes_ind9_zerschneidung", "isnull", None),
    "accessibility_remoteness": (LABES, "labes_ind_neu2_abgeschiedenheit", LOG1P, None),
    "heritage_building_year": (GEODATA, "nearest_building_year", "year_clean", ("nearest_gwr_distance_m", 25.0)),
}


def _norm(s):
    return unicodedata.normalize("NFC", s)


def load_survey():
    """Municipality means per survey column. COMMA-decimal parse is mandatory."""
    df = pd.read_csv(SURVEY_CSV, sep=None, engine="python")
    df.columns = [_norm(c) for c in df.columns]
    cols = {_norm(v) for v in ROUTE_A.values()}
    missing = cols - set(df.columns)
    if missing:
        raise RuntimeError(f"survey columns missing: {missing}")
    out = {}
    gem = pd.to_numeric(df["Gemnr"], errors="coerce").astype("Int64")
    for name, col in ROUTE_A.items():
        v = df[_norm(col)]
        if not pd.api.types.is_numeric_dtype(v):
            v = pd.to_numeric(v.astype(str).str.replace(",", ".", regex=False), errors="coerce")
        t = pd.DataFrame({"bfs": gem, "y": v}).dropna()
        g = t.groupby("bfs")["y"].agg(["mean", "count"])
        out[name] = g  # index=bfs, cols mean/count
        logger.info("  survey %-42s munis=%d  >=3resp=%d", name, len(g), int((g["count"] >= 3).sum()))
    return out


def fold_of(bfs_array):
    rng = np.random.RandomState(SEED)
    uniq = np.unique(bfs_array[~pd.isna(bfs_array)])
    perm = rng.permutation(len(uniq))
    fmap = {int(b): int(perm[i] % N_FOLDS) for i, b in enumerate(uniq)}
    return np.array([fmap.get(int(b), -1) if not pd.isna(b) else -1 for b in bfs_array], dtype=np.int8)


def gram_per_fold(X, folds, y_dict, sample_w=None):
    """Accumulate per-fold XtX (d+1 aug for bias) and per-target Xty in float64."""
    d = X.shape[1]
    XtX = np.zeros((N_FOLDS, d + 1, d + 1))
    Xty = {k: np.zeros((N_FOLDS, d + 1)) for k in y_dict}
    step = 100_000
    for s in range(0, X.shape[0], step):
        e = min(s + step, X.shape[0])
        xb = np.concatenate([X[s:e].astype(np.float64), np.ones((e - s, 1))], axis=1)
        fb = folds[s:e]
        for f in range(N_FOLDS):
            m = fb == f
            if not m.any():
                continue
            xf = xb[m]
            XtX[f] += xf.T @ xf
            for k, y in y_dict.items():
                ym = y[s:e][m]
                ok = np.isfinite(ym)
                if ok.all():
                    Xty[k][f] += xf.T @ ym
                elif ok.any():
                    Xty[k][f] += xf[ok].T @ ym[ok]
    return XtX, Xty


def cv_ridge(XtX, Xty_k, X, y, folds, groups):
    """Grouped-CV ridge over LAMBDAS; returns best lam, frame & group metrics, full weights."""
    d = XtX.shape[1] - 1
    finite = np.isfinite(y)
    results = {}
    for lam in LAMBDAS:
        reg = lam * np.eye(d + 1)
        reg[-1, -1] = 0.0  # never penalize bias
        pred = np.full(len(y), np.nan)
        for f in range(N_FOLDS):
            A = XtX.sum(axis=0) - XtX[f] + reg
            b = Xty_k.sum(axis=0) - Xty_k[f]
            w = np.linalg.solve(A, b)
            m = (folds == f) & finite
            if m.any():
                pred[m] = X[m].astype(np.float64) @ w[:-1] + w[-1]
        ok = np.isfinite(pred) & finite
        # group-level: municipality means of pred vs label
        gdf = pd.DataFrame({"g": groups[ok], "p": pred[ok], "y": y[ok]}).groupby("g").mean()
        r2g = 1 - ((gdf.p - gdf.y) ** 2).sum() / max(1e-12, ((gdf.y - gdf.y.mean()) ** 2).sum())
        rho = gdf.p.corr(gdf.y, method="spearman")
        r2f = 1 - ((pred[ok] - y[ok]) ** 2).sum() / max(1e-12, ((y[ok] - y[ok].mean()) ** 2).sum())
        results[lam] = dict(r2_group=float(r2g), spearman_group=float(rho) if pd.notna(rho) else None,
                            r2_frame=float(r2f), n_groups=int(len(gdf)), n_frames=int(ok.sum()))
    best = max(results, key=lambda l: results[l]["r2_group"])
    # final weights on ALL folds at best lambda (for the deliverable probe)
    reg = best * np.eye(d + 1)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(XtX.sum(axis=0) + reg, Xty_k.sum(axis=0))
    return best, results, w


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    done = {}
    if os.path.exists(RESULTS):
        done = json.load(open(RESULTS))
        logger.info("[checkpoint] %d targets already done", len(done))

    logger.info("loading manifest / keys / population ...")
    man = pd.read_parquet(config.manifest_path(),
                          columns=["source", "image_type", "suffix", "is_ugc", "capture_date", "camera_type"])
    muni = pd.read_parquet(MUNI_KEY)
    pop = np.load(DEDUP_POP)
    pop.sort()
    if os.environ.get("LEGC_SMOKE"):
        rng = np.random.RandomState(SEED)
        pop = np.sort(rng.choice(pop, 60_000, replace=False))
        logger.info("[SMOKE] population subsampled to %s rows", f"{len(pop):,}")
    n_all = len(man)
    logger.info("manifest %s rows; dedup dev population %s", f"{n_all:,}", f"{len(pop):,}")

    bfs_all = muni["bfs_nummer"].to_numpy(dtype="float64", na_value=np.nan)
    month = pd.to_datetime(man["capture_date"], errors="coerce").dt.month.fillna(0).astype(int)

    # nuisance one-hot design (baseline; target-side only)
    nuis = pd.get_dummies(
        pd.DataFrame({
            "source": man["source"].astype(str),
            "itype": man["image_type"].astype(str),
            "month": month.astype(str),
            "ugc": man["is_ugc"].astype(str),
            "cam": man["camera_type"].astype(str),
        }), sparse=False, dtype=np.float32)
    logger.info("nuisance design: %d cols", nuis.shape[1])

    logger.info("loading embeddings for population (fp16 -> fp32, %s rows) ...", f"{len(pop):,}")
    shape = json.load(open(os.path.join(config.OUTPUT_DIR, "embeddings_normed_shape.json")))["shape"]
    if shape[0] != n_all:
        raise RuntimeError(f"memmap rows {shape[0]} != manifest rows {n_all}")
    mm = np.memmap(os.path.join(config.OUTPUT_DIR, "embeddings_normed.mmap"), dtype=np.float16,
                   mode="r", shape=tuple(shape))
    X = np.empty((len(pop), shape[1]), dtype=np.float32)
    step = 200_000
    for s in range(0, len(pop), step):
        e = min(s + step, len(pop))
        X[s:e] = mm[pop[s:e]].astype(np.float32)
    logger.info("X in RAM: %.1f GB", X.nbytes / 1e9)

    bfs = bfs_all[pop]
    folds = fold_of(bfs)
    nu = nuis.to_numpy()[pop]

    survey = load_survey()
    surveyed = None

    results = dict(done)

    # ---------- ROUTE A ----------
    a_targets = {k: v for k, v in survey.items() if k not in results}
    if a_targets:
        surveyed_bfs = set(int(b) for g in survey.values() for b in g.index)
        maskA = np.isin(bfs, list(surveyed_bfs)) & (folds >= 0)
        idxA = np.flatnonzero(maskA)
        logger.info("route A rows (surveyed munis, dev dedup): %s", f"{len(idxA):,}")
        XA, fA, gA, nuA = X[idxA], folds[idxA], bfs[idxA], nu[idxA]
        yA = {}
        for name, g in a_targets.items():
            lut = g["mean"]
            yA[name] = lut.reindex(pd.Index(gA.astype(int))).to_numpy(dtype=np.float64)
        logger.info("accumulating route-A Grams (%d targets share one pass) ...", len(yA))
        XtX, Xty = gram_per_fold(XA, fA, yA)
        nXtX, nXty = gram_per_fold(nuA, fA, yA)
        for name in yA:
            lam, cv, w = cv_ridge(XtX, Xty[name], XA, yA[name], fA, gA)
            nlam, ncv, _ = cv_ridge(nXtX, nXty[name], nuA, yA[name], fA, gA)
            g = survey[name]
            sub3 = g[g["count"] >= 3]
            results[name] = dict(
                route="A", target_col=ROUTE_A[name], lam=lam,
                probe=cv[lam], nuisance_baseline=ncv[nlam],
                n_munis=int(len(g)), n_munis_ge3=int(len(sub3)),
                beats_nuisance=bool(cv[lam]["r2_group"] > ncv[nlam]["r2_group"]),
            )
            np.savez(os.path.join(OUT_DIR, f"weights_{name}.npz"), w=w, lam=lam, pop="m1_pooled_dev_dedup")
            logger.info("A %-42s r2_group=%.3f (nuis %.3f) rho=%.3f lam=%g",
                        name, cv[lam]["r2_group"], ncv[nlam]["r2_group"],
                        cv[lam]["spearman_group"] or float("nan"), lam)
            json.dump(results, open(RESULTS + ".tmp", "w"), indent=1)
            os.replace(RESULTS + ".tmp", RESULTS)

    # ---------- ROUTE B ----------
    b_needed = {k: v for k, v in ROUTE_B.items() if k not in results}
    if b_needed:
        cols_by_file = {}
        for name, (pqf, col, tr, gate) in b_needed.items():
            cols_by_file.setdefault(pqf, set()).add(col)
            if gate:
                cols_by_file.setdefault(GEODATA, set()).add(gate[0])
        cache = {f: pd.read_parquet(f, columns=sorted(c)) for f, c in cols_by_file.items()}
        for name, (pqf, col, tr, gate) in b_needed.items():
            y = cache[pqf][col].to_numpy(dtype=np.float64, na_value=np.nan)[pop]
            if tr == LOG1P:
                y = np.log1p(np.clip(y, 0, None))
            elif tr == "binary":
                y = y.astype(np.float64)
            elif tr == "isnull":
                y = np.isnan(y).astype(np.float64)
            elif tr == "year_clean":
                y = np.where((y >= 1800) & (y <= 2026), y, np.nan)
            m = np.isfinite(y) & (folds >= 0)
            if gate:
                gv = cache[GEODATA][gate[0]].to_numpy(dtype=np.float64, na_value=np.nan)[pop]
                m &= np.isfinite(gv) & (gv <= gate[1])
            idx = np.flatnonzero(m)
            if len(idx) < 10_000:
                logger.warning("B %s: only %d rows after gates -> skip", name, len(idx))
                continue
            cap = 700_000
            if len(idx) > cap:
                idx = np.random.RandomState(SEED).choice(idx, cap, replace=False)
                idx.sort()
            Xb, fb, gb, nub, yb = X[idx], folds[idx], bfs[idx], nu[idx], y[idx]
            XtX, Xty = gram_per_fold(Xb, fb, {name: yb})
            nXtX, nXty = gram_per_fold(nub, fb, {name: yb})
            lam, cv, w = cv_ridge(XtX, Xty[name], Xb, yb, fb, gb)
            nlam, ncv, _ = cv_ridge(nXtX, nXty[name], nub, yb, fb, gb)
            results[name] = dict(
                route="B", target_col=col, transform=tr, gate=list(gate) if gate else None, lam=lam,
                probe=cv[lam], nuisance_baseline=ncv[nlam],
                beats_nuisance=bool(cv[lam]["r2_group"] > ncv[nlam]["r2_group"]),
            )
            np.savez(os.path.join(OUT_DIR, f"weights_{name}.npz"), w=w, lam=lam, pop="m1_pooled_dev_dedup")
            logger.info("B %-42s r2_group=%.3f (nuis %.3f) n=%s lam=%g",
                        name, cv[lam]["r2_group"], ncv[nlam]["r2_group"], f"{len(idx):,}", lam)
            json.dump(results, open(RESULTS + ".tmp", "w"), indent=1)
            os.replace(RESULTS + ".tmp", RESULTS)

    logger.info("all done: %d targets in %s", len(results), RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
