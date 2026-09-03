"""
Step 11c: Frame- vs Location-Weighted Robustness Report  (standalone)
======================================================================
The dataset keeps co-located near-duplicate frames on purpose (different image_ids,
~89% within 1 m, often identical DINOv3 embeddings — sequence frames / pano crops of
one spot). That is a legitimate choice, but it means a location captured with many
frames counts many times: cluster SIZES and SPATIAL COHERENCE are frame-weighted, and
a spot with 30 identical frames looks artificially coherent (30 points at one coord).

This step reports, per reference cluster, BOTH weightings so conclusions can be shown
not to hinge on capture density — WITHOUT discarding any data:

  - frame_count vs location_count (+ redundancy = frames / locations)
  - spatial_coherence_frame vs _location (median pairwise distance, one representative
    per location for the location version)
  - typology_purity_frame vs _location and enrichment vs the matching (frame- or
    location-weighted) STL marginal, if the s12 STL point join exists.

"Location" = the bidirectional model's burst unit: pano_id for tiled-pano sources, a
``config.LOC_GRID_M`` (50 m) LV95 grid cell for street sequences. O(n^2) coherence is
sampled to <=1000 points per cluster (same as s11), everything else is O(N), full.

NOT in run_pipeline.STEPS; run after the reference Leiden + s12:
    conda run -n baukultur_vpr python -m s11c_location_weighted
Output: cluster_location_weighted.parquet (+ location_weighted_report.md).
"""

from __future__ import annotations

import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.spatial import distance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor
from config import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED

COHERENCE_SAMPLE = 1000   # matches s11's O(n^2) cap


def location_ids(pano_id, source, easting, northing, grid_m, street_sources):
    """One int64 location id per image: pano_id for pano sources, a grid_m cell for
    street sources. Pano ids map to NEGATIVE codes, grid cells to NON-NEGATIVE, so
    the two namespaces never collide (matches bidirectional_model burst keys).

    DEFENSIVE (WSF_READINESS B14): a row with a MISSING/EMPTY pano_id falls back to
    its grid cell REGARDLESS of source. The old behavior sent every NaN-pano row of
    a non-street source through fillna("")+factorize, collapsing them ALL into ONE
    "location" (at v2 scale ~6.6M expansion rows -> one id), destroying
    location_count / redundancy / coherence."""
    src = source.astype(str).to_numpy()
    is_street = np.isin(src, np.asarray(street_sources, dtype=object))
    pano_str = pano_id.astype("string")
    has_pano = (pano_str.notna()
                & (pano_str.str.strip().str.len() > 0)).to_numpy(bool)
    use_grid = is_street | ~has_pano
    ex = np.round(easting.to_numpy() / grid_m).astype(np.int64)
    ny = np.round(northing.to_numpy() / grid_m).astype(np.int64)
    grid_id = ex * 100003 + ny                       # >= 0 (LV95 coords are positive)
    pano_code = pd.factorize(pano_str.fillna("").astype(str))[0].astype(np.int64)
    return np.where(use_grid, grid_id, -(pano_code + 1))


def _median_pairwise(coords, rng):
    if len(coords) > COHERENCE_SAMPLE:
        coords = coords[rng.choice(len(coords), COHERENCE_SAMPLE, replace=False)]
    if len(coords) < 2:
        return 0.0
    return float(np.median(distance.pdist(coords, "euclidean")))


def _first_per_location(loc, member_idx):
    """Indices of one representative member per distinct location (first seen)."""
    _, first = np.unique(loc[member_idx], return_index=True)
    return member_idx[first]


def run(seed=None):
    seed = config.RANDOM_STATE if seed is None else seed
    rng = np.random.default_rng(seed)
    lab_path = config.leiden_labels_path_tag(config.active_reduction_tag(), REF_K, REF_GRAPH, REF_RES, REF_SEED)
    if not os.path.exists(lab_path):
        print(f"[s11c] reference labels not found: {lab_path}"); return None
    labels = np.load(lab_path)

    is_v2 = config.VARIANT.endswith("_v2")
    man_cols = ["global_index", "image_id", "pano_id", "source",
                "lv95_easting", "lv95_northing"]
    if is_v2:
        man_cols.append("image_uid")     # missing column -> pyarrow raises (loud)
    man = pd.read_parquet(config.manifest_path(), columns=man_cols)
    if len(labels) != len(man):
        raise ValueError(f"[s11c] reference labels ({len(labels):,}) != manifest "
                         f"({len(man):,}) rows — stale labels; rebuild first.")
    loc = location_ids(man["pano_id"], man["source"],
                       man["lv95_easting"], man["lv95_northing"],
                       config.LOC_GRID_M, config.LOC_STREET_SOURCES)
    coords = man[["lv95_easting", "lv95_northing"]].to_numpy()
    n = len(man)
    uniq_loc, loc_counts = np.unique(loc, return_counts=True)
    n_loc_global = int(uniq_loc.size)
    print(f"[s11c] {n:,} frames -> {n_loc_global:,} locations "
          f"({(1 - n_loc_global / n) * 100:.1f}% are co-located redundant frames)")
    # B14 integrity guard: no legitimate "location" (one pano / one 50 m cell)
    # can hold a macroscopic share of the corpus — a giant location id means a
    # degenerate collapse (e.g. a whole source funneled into one bucket), which
    # silently destroys every location-weighted metric below.
    max_share = float(loc_counts.max()) / max(n, 1)
    if max_share > 0.01:
        big = int(uniq_loc[int(np.argmax(loc_counts))])
        msg = (f"[s11c] degenerate location unit: location id {big} holds "
               f"{loc_counts.max():,} rows = {max_share*100:.2f}% of the corpus "
               f"(> 1%). Check pano_id coverage / config.LOC_STREET_SOURCES "
               f"(the v2 expansion source must be listed there).")
        if is_v2:
            raise ValueError(msg)
        print("WARNING " + msg)

    # Optional STL point labels for frame- vs location-weighted purity.
    stl_by_gi = None
    stl_pt = os.path.join(config.OUTPUT_DIR, "stl_point_validation.parquet")
    if os.path.exists(stl_pt):
        # v2: the sidecar is image_uid-keyed (image_id collides across providers
        # — WSF_READINESS B20); v1 keeps the image_id key. validate="1:1" makes
        # any key fan-out raise instead of silently repeating rows.
        key = "image_uid" if is_v2 else "image_id"
        import pyarrow.parquet as _pq
        if key not in set(_pq.ParquetFile(stl_pt).schema.names):
            raise ValueError(
                f"[s11c] {stl_pt} lacks the {key!r} column required for the "
                f"{'v2' if is_v2 else 'v1'} join — the sidecar is stale for this "
                f"generation; delete it and re-run s12.")
        stl = pd.read_parquet(stl_pt, columns=[key, "TYP_NR"])
        merged = man[["global_index", key]].merge(stl, on=key, how="left",
                                                  validate="1:1")
        assert len(merged) == len(man), \
            f"[s11c] STL join changed row count {len(man):,}->{len(merged):,}"
        stl_by_gi = merged.sort_values("global_index")["TYP_NR"].fillna(-1).to_numpy()
        frame_marg = rigor.marginal_distribution(stl_by_gi[stl_by_gi != -1])
        loc_reps_global = _first_per_location(loc, np.arange(n))
        lt = stl_by_gi[loc_reps_global]
        loc_marg = rigor.marginal_distribution(lt[lt != -1])

    rows = []
    cl = labels
    for c in np.unique(cl):
        members = np.nonzero(cl == c)[0]
        loc_reps = _first_per_location(loc, members)
        rec = {
            "cluster_id": int(c),
            "frame_count": int(members.size),
            "location_count": int(loc_reps.size),
            "redundancy_ratio": float(members.size / max(loc_reps.size, 1)),
            "spatial_coherence_frame": _median_pairwise(coords[members], rng),
            "spatial_coherence_location": _median_pairwise(coords[loc_reps], rng),
        }
        if stl_by_gi is not None:
            mt = stl_by_gi[members]; mt = mt[mt != -1]
            lt = stl_by_gi[loc_reps]; lt = lt[lt != -1]
            if mt.size:
                ef = rigor.categorical_enrichment(mt, frame_marg)
                rec["typology_purity_frame"] = ef["purity"]
                rec["log2_enrichment_frame"] = ef["log2_enrichment"]
            if lt.size:
                el = rigor.categorical_enrichment(lt, loc_marg)
                rec["typology_purity_location"] = el["purity"]
                rec["log2_enrichment_location"] = el["log2_enrichment"]
        rows.append(rec)

    df = pd.DataFrame(rows)
    out = config.location_weighted_path()
    df.to_parquet(out, index=False)
    print(f"[s11c] wrote {out}")

    # --- robustness report ---------------------------------------------------
    med_redund = float(df["redundancy_ratio"].median())
    coh_inflation = float(np.median(
        (df["spatial_coherence_location"] + 1.0) / (df["spatial_coherence_frame"] + 1.0)))
    md = [
        "# Frame- vs Location-Weighted Robustness Report", "",
        f"Reference clustering: {config.active_reduction_tag()}/k{REF_K}/{REF_GRAPH}/res{REF_RES}/seed{REF_SEED}",
        f"({len(df)} clusters). Co-located near-duplicate frames are KEPT; this report "
        "shows the metrics under both weightings.", "",
        f"- **{n:,} frames collapse to {n_loc_global:,} locations** "
        f"({(1 - n_loc_global / n) * 100:.1f}% redundant), location = pano_id / "
        f"{config.LOC_GRID_M:.0f} m grid cell.",
        f"- median per-cluster redundancy (frames/locations): **{med_redund:.2f}x**",
        f"- median ratio of location- to frame-weighted spatial-coherence DISTANCE "
        f"(smaller distance = more coherent): **{coh_inflation:.2f}**. ~1.0 means "
        f"coherence is robust to capture density; >1 means co-located frames had made "
        f"the cluster look MORE coherent (overstated) and dedup widened the distance; "
        f"<1 means redundancy had understated coherence.", "",
        "## Per-cluster (sorted by redundancy)", "",
        "| cluster | frames | locations | redund | coh_frame(m) | coh_loc(m) |"
        + (" purity_frame | purity_loc |" if stl_by_gi is not None else ""),
        "|--:|--:|--:|--:|--:|--:|" + ("--:|--:|" if stl_by_gi is not None else ""),
    ]
    top = df.sort_values("redundancy_ratio", ascending=False).head(20)
    for _, r in top.iterrows():
        line = (f"| {int(r['cluster_id'])} | {int(r['frame_count'])} | "
                f"{int(r['location_count'])} | {r['redundancy_ratio']:.1f}x | "
                f"{r['spatial_coherence_frame']:.0f} | {r['spatial_coherence_location']:.0f} |")
        if stl_by_gi is not None:
            line += (f" {r.get('typology_purity_frame', float('nan')):.2f} | "
                     f"{r.get('typology_purity_location', float('nan')):.2f} |")
        md.append(line)
    md += ["", "> Interpretation: if a cluster's location-weighted size and coherence "
           "(and STL purity) stay in the same regime as the frame-weighted ones, its "
           "signature is not an artifact of capture density. Clusters with very high "
           "redundancy whose coherence collapses under location-weighting should be "
           "reported as capture-density-driven."]
    with open(os.path.join(config.OUTPUT_DIR, "location_weighted_report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[s11c] redundancy median {med_redund:.2f}x; "
          f"location/frame coherence ratio {coh_inflation:.2f}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run(seed=args.seed)
