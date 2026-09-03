#!/usr/bin/env python3
"""Floristic-field sidecar — the location-derived flora ASSEMBLAGE target.

Builds an effort-aware floristic-composition field from the GBIF plant occurrences:
records -> ~1 km cells -> site x species (Hellinger transform) -> PCA ordination axes.
This is the LOCATION-DERIVED TARGET for the flora recoverability gate (and, if it passes,
the flora validation target). It is NOT the flora-appearance image teacher (that stays
gated until the gate passes). Per the leakage contract this field is a TARGET only —
never an input to image->location.

CPU-only, checkpoint-driven, resumable, skippable. NOT in run_pipeline.STEPS.
Outputs to outputs/floristic/. Per-cell field is backbone-independent; the per-image
enrich joins a manifest's coords (default = the 7b master).

GBIF column-scramble: occurrence.txt DATA order != header / meta.xml. Parse by
content-verified 0-based indices (re-verified 2026-06-19 for download
0061789-260519110011954); a content sanity-check aborts if the permutation drifted.
"""
import os, sys, csv, argparse, itertools
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
import numpy as np, pandas as pd

GBIF = "/home/jubooz/Downloads/0061789-260519110011954/occurrence.txt"
BASE = "/home/jubooz/landscape_signatures/graph_pipeline/outputs"
OUT = os.path.join(BASE, "floristic")
MASTER = os.path.join(BASE, "landscape_embedding_analysis_master.parquet")
GEO = os.path.join(BASE, "geodata_enriched.parquet")

# content-verified 0-based DATA indices (NOT header positions)
IDX = dict(gbifID=0, year=9, basisOfRecord=105, taxonRank=116, kingdom=121,
           countryCode=123, species=140, lon=195, uncertainty=202, lat=209)
CH = dict(lat0=45.7, lat1=47.9, lon0=5.8, lon1=10.6)


def parse_gbif(min_year, max_unc):
    names = [k for k, _ in sorted(IDX.items(), key=lambda kv: kv[1])]
    cols = [IDX[n] for n in names]
    print(f"[parse] {GBIF}  (cols {cols} -> {names})")
    df = pd.read_csv(GBIF, sep="\t", header=None, skiprows=1, usecols=cols,
                     names=names, dtype=str, quoting=csv.QUOTE_NONE,
                     on_bad_lines="skip", engine="c", encoding="utf-8")
    for c in ("year", "lon", "lat", "uncertainty"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n0 = len(df)
    # --- content sanity-check (column-scramble guard) ---
    s = df.dropna(subset=["lat", "lon"]).sample(min(2000, n0), random_state=0)
    frac_ch = ((s.lat.between(45, 48)) & (s.lon.between(5, 11))).mean()
    frac_binom = s.species.fillna("").str.match(r"^[A-Z][a-z]+ [a-z]").mean()
    print(f"[sanity] in-CH-coords={frac_ch:.2%}  binomial-species={frac_binom:.2%}  "
          f"kingdom top={df.kingdom.value_counts().head(1).to_dict()}")
    if frac_ch < 0.9 or frac_binom < 0.8:
        sys.exit("[ABORT] column-scramble drift — re-verify IDX against this download")

    m = (df.kingdom.eq("Plantae") & df.countryCode.eq("CH")
         & df.species.notna() & df.species.str.len().gt(0)
         & df.lat.between(CH["lat0"], CH["lat1"]) & df.lon.between(CH["lon0"], CH["lon1"])
         & df.year.ge(min_year) & df.uncertainty.notna() & df.uncertainty.le(max_unc))
    df = df[m].reset_index(drop=True)
    print(f"[parse] kept {len(df):,}/{n0:,}  (year>={min_year}, unc<={max_unc} m)  "
          f"species={df.species.nunique():,}  basisOfRecord={df.basisOfRecord.value_counts().to_dict()}")
    return df


def build_field(df, grid_m, min_records, min_species, k_axes):
    from pyproj import Transformer
    from scipy import sparse
    from sklearn.decomposition import PCA
    to_lv = Transformer.from_crs(4326, 2056, always_xy=True)
    e, n = to_lv.transform(df.lon.values, df.lat.values)
    cx = np.floor(e / grid_m).astype(np.int64)
    cy = np.floor(n / grid_m).astype(np.int64)
    df = df.assign(cell_id=cx * 100000 + cy, cx=cx, cy=cy)

    # cell + species effort filter
    cell_n = df.groupby("cell_id").agg(n_records=("gbifID", "size"),
                                       n_species=("species", "nunique"))
    keep_cells = cell_n[(cell_n.n_records >= min_records)
                        & (cell_n.n_species >= min_species)].index
    df = df[df.cell_id.isin(keep_cells)].copy()
    print(f"[field] cells: {len(cell_n):,} total -> {len(keep_cells):,} with "
          f">={min_records} rec & >={min_species} sp  ({len(df):,} records)")

    cell_ids = np.sort(df.cell_id.unique())
    species = np.sort(df.species.unique())
    crow = {c: i for i, c in enumerate(cell_ids)}
    scol = {s: j for j, s in enumerate(species)}
    ri = df.cell_id.map(crow).values
    ci = df.species.map(scol).values
    counts = sparse.coo_matrix((np.ones(len(df)), (ri, ci)),
                               shape=(len(cell_ids), len(species))).tocsr()
    # row-normalise to composition, Hellinger = sqrt(proportion)
    rs = np.asarray(counts.sum(1)).ravel()
    hel = counts.multiply(1.0 / rs[:, None]).tocsr()
    hel.data = np.sqrt(hel.data)

    dense_cost = len(cell_ids) * len(species)
    if dense_cost < 5e8:
        X = hel.toarray().astype(np.float32)
        pca = PCA(n_components=k_axes, svd_solver="randomized", random_state=0)
        scores = pca.fit_transform(X)
        comps, evr = pca.components_, pca.explained_variance_ratio_
        print(f"[field] dense tb-PCA ({X.shape})")
    else:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=k_axes, random_state=0)
        scores = svd.fit_transform(hel)
        comps, evr = svd.components_, svd.explained_variance_ratio_
        print(f"[field] sparse TruncatedSVD (uncentered) {hel.shape}")

    # deterministic sign: dominant-magnitude loading positive
    for a in range(k_axes):
        if comps[a][np.argmax(np.abs(comps[a]))] < 0:
            comps[a] *= -1; scores[:, a] *= -1

    cxv = (cell_ids // 100000); cyv = (cell_ids % 100000)
    field = pd.DataFrame({"cell_id": cell_ids,
                          "cell_e": cxv * grid_m + grid_m // 2,
                          "cell_n": cyv * grid_m + grid_m // 2,
                          "n_records": cell_n.loc[cell_ids, "n_records"].values,
                          "n_species": cell_n.loc[cell_ids, "n_species"].values})
    for a in range(k_axes):
        field[f"axis_{a+1}"] = scores[:, a]
    return field, comps, evr, species, cxv, cyv


def morans_i(field, axis="axis_1"):
    # queen adjacency on the integer cell grid (cheap)
    cx = (field.cell_id.values // 100000); cy = (field.cell_id.values % 100000)
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(cx, cy))}
    x = field[axis].values.astype(float); xb = x.mean(); z = x - xb
    num = 0.0; W = 0
    for i, (a, b) in enumerate(zip(cx, cy)):
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                if da == 0 and db == 0:
                    continue
                j = pos.get((int(a) + da, int(b) + db))
                if j is not None:
                    num += z[i] * z[j]; W += 1
    den = (z ** 2).sum()
    return (len(x) / W) * (num / den) if W and den else float("nan")


def enrich(field, k_axes, grid_m, master, geo, outp):
    m = pd.read_parquet(master, columns=["global_index", "lv95_easting", "lv95_northing"])
    cx = np.floor(m.lv95_easting.values / grid_m).astype(np.int64)
    cy = np.floor(m.lv95_northing.values / grid_m).astype(np.int64)
    m["cell_id"] = cx * 100000 + cy
    axis_cols = [f"axis_{a+1}" for a in range(k_axes)]
    e = m.merge(field[["cell_id", "n_records"] + axis_cols], on="cell_id", how="left")
    cov = e["axis_1"].notna().mean()
    # elevation sanity-check
    g = pd.read_parquet(geo, columns=["global_index", "elevation_m"])
    e = e.merge(g, on="global_index", how="left")
    sub = e.dropna(subset=["axis_1", "elevation_m"])
    corr = np.corrcoef(sub.axis_1, sub.elevation_m)[0, 1] if len(sub) else float("nan")
    out = e[["global_index", "cell_id", "n_records"] + axis_cols].rename(
        columns={"n_records": "floristic_effort"})
    out.to_parquet(outp, index=False)
    print(f"[enrich] {outp}  frames-with-assemblage={cov:.1%}  corr(axis_1,elevation)={corr:+.3f}")
    return cov, corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-m", type=int, default=1000)
    ap.add_argument("--min-records", type=int, default=5)
    ap.add_argument("--min-species", type=int, default=3)
    ap.add_argument("--max-uncertainty-m", type=float, default=1000)
    ap.add_argument("--min-year", type=int, default=2010)
    ap.add_argument("--k-axes", type=int, default=6)
    ap.add_argument("--no-enrich", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    fieldp = os.path.join(OUT, "floristic_field.parquet")
    if os.path.exists(fieldp) and not args.force:
        print(f"[skip] {fieldp} exists (use --force)"); return

    df = parse_gbif(args.min_year, args.max_uncertainty_m)
    field, comps, evr, species, cxv, cyv = build_field(
        df, args.grid_m, args.min_records, args.min_species, args.k_axes)
    field.to_parquet(fieldp, index=False)

    # QC
    print("\n=== QC ===")
    print("explained variance ratio:", np.round(evr, 4).tolist(),
          f"(cum {evr.sum():.3f})")
    for a in range(min(3, args.k_axes)):
        order = np.argsort(comps[a])
        pos = ", ".join(species[order[-6:]][::-1])
        neg = ", ".join(species[order[:6]])
        print(f"axis_{a+1}  (+) {pos}")
        print(f"axis_{a+1}  (-) {neg}")
    print(f"Moran's I (axis_1): {morans_i(field):.3f}  [>0 ⇒ spatially structured]")
    qc = os.path.join(OUT, "field_qc.txt")
    with open(qc, "w") as f:
        f.write(f"cells={len(field)} species={len(species)} "
                f"evr={np.round(evr,4).tolist()} cum={evr.sum():.3f}\n"
                f"morans_I_axis1={morans_i(field):.3f}\n")

    if not args.no_enrich:
        enrich(field, args.k_axes, args.grid_m, MASTER, GEO,
               os.path.join(OUT, "floristic_enriched.parquet"))
    print(f"\n[done] field -> {fieldp}")


if __name__ == "__main__":
    main()
