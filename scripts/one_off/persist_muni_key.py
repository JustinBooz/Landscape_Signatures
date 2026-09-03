#!/usr/bin/env python
"""
persist_muni_key.py — persist the per-row municipality key (bfs_nummer) + biogeoregion
(biogreg_c6) as a sidecar parquet, positionally aligned to the v2 manifest.

Why (Leg C probes, 2026-08-05): the LABES survey targets (LABES_Rep_2020.csv, keyed by Gemnr =
BFS number, 2,090 respondents / 874 municipalities) can only be joined to frames through a
BFS number — and no sidecar carries one. `geodata_enriched.municipality_name` is provably NOT the
LABES unit (2,109 distinct names vs 2,222 BFS municipalities; a (canton, name) key blends a median
of 2 distinct survey values). The enrichment already computes exactly the right lookups inside
`labes_joins.build_context` (sjoin vs Zersiedlung_2018_Gemeinde/bfs_nummer and biogeoregio_2018)
but never persists them — this script reuses those verbatim helpers and writes the result.

The biogeoregion column doubles as the FALLBACK DETECTOR for the LABES social columns: a sidecar
row whose bfs_nummer is not among the surveyed municipalities carries the biogeoregion mean, not a
municipality measurement — those rows must be excluded from probe training.

Output: graph_pipeline/outputs_v2_7b/labes/muni_key.parquet
    global_index (int64) | bfs_nummer (Int64) | biogreg_c6 (Int64)
CPU-only, threads capped by caller. ~16.6M point-in-polygon via geopandas STRtree sjoin.
"""
import os
import sys
import logging

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "graph_pipeline"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("muni_key")

import labes_joins  # noqa: E402  (graph_pipeline path injected above)
import config  # noqa: E402

OUT = os.path.join(config.OUTPUT_DIR, "labes", "muni_key.parquet")


def main() -> int:
    if os.path.exists(OUT):
        n = pd.read_parquet(OUT, columns=["global_index"]).shape[0]
        logger.info("[checkpoint] %s exists (%s rows) -> skip", OUT, f"{n:,}")
        return 0
    manifest = pd.read_parquet(
        config.manifest_path(), columns=["global_index", "lv95_easting", "lv95_northing"]
    )
    logger.info("manifest: %s rows", f"{len(manifest):,}")

    # Reuse the enrichment's own context builder so the polygons, CRS handling and sjoin
    # semantics are byte-identical to what produced the LABES sidecar.
    ctx = labes_joins.build_context(manifest, spec={})

    out = manifest[["global_index"]].copy()
    out["bfs_nummer"] = ctx.municipality_bfs_per_point.reindex(out["global_index"].values).values
    out["biogreg_c6"] = ctx.biogeoregion_per_point.reindex(out["global_index"].values).values
    out["bfs_nummer"] = out["bfs_nummer"].astype("Int64")
    out["biogreg_c6"] = out["biogreg_c6"].astype("Int64")

    n_muni = int(out["bfs_nummer"].notna().sum())
    n_bg = int(out["biogreg_c6"].notna().sum())
    logger.info("bfs_nummer non-null: %s (%.2f%%), distinct %s",
                f"{n_muni:,}", 100.0 * n_muni / len(out), out["bfs_nummer"].nunique())
    logger.info("biogreg_c6 non-null: %s (%.2f%%)", f"{n_bg:,}", 100.0 * n_bg / len(out))
    if len(out) != 16_576_564:
        logger.error("row count %s != frozen corpus 16,576,564 — refusing to write", f"{len(out):,}")
        return 1

    tmp = OUT + ".tmp"
    out.to_parquet(tmp, index=False)
    os.replace(tmp, OUT)
    logger.info("wrote %s", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
