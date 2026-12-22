"""Fast sensitivity and source-preserving null for the v2 localizability pilot."""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

from v2_localizability_pilot_20260929 import (
    OUT, geographic_blocks, one_score, prior_representatives,
)


def score_subset(query: np.ndarray, coord: np.ndarray, nn: np.ndarray, weights: np.ndarray,
                 prior: np.ndarray, near_m: float, k: int = 256) -> np.ndarray:
    result = np.full(len(query), np.nan, np.float32)
    for t, i in enumerate(query):
        cand = nn[i]
        cand = cand[cand != i]
        result[t] = one_score(coord[i], coord[cand], coord[prior], weights[cand], near_m, (k,))[0][0]
    return result


def main() -> None:
    z = np.load(OUT / "scores.npz")
    coord = z["coords"]
    dom = z["source"]
    nn = np.load(OUT / "neighbors.npy", mmap_mode="r")
    block, counts, _ = geographic_blocks(coord, 1000)
    weight = 1.0 / counts[block]
    rng = np.random.default_rng(1846)
    order = np.lexsort((rng.random(len(coord)), block))
    first = np.unique(block[order], return_index=True)[1]
    queries = rng.choice(order[first], min(2048, len(first)), replace=False)
    prior = prior_representatives(coord, 1000, 19)
    observed = score_subset(queries, coord, nn, weight, prior, 1000)
    source_null = []
    source_null_grouped = {int(s): [] for s in np.unique(dom[queries])}
    def cross_score(loc: np.ndarray, loc_weight: np.ndarray) -> np.ndarray:
        result = np.full(len(queries), np.nan, np.float32)
        for t, i in enumerate(queries):
            cand = nn[i]
            cand = cand[(cand != i) & (dom[cand] != dom[i])]
            if len(cand):
                result[t] = one_score(loc[i], loc[cand], loc[prior], loc_weight[cand], 1000, (128,))[0][0]
        return result
    cross_observed = cross_score(coord, weight)
    cross_null = []
    for p in range(24):
        perm = np.arange(len(coord))
        for source in np.unique(dom):
            members = np.flatnonzero(dom == source)
            perm[members] = rng.permutation(members)
        perm_coord = coord[perm]
        perm_weight = weight[perm]
        null = score_subset(queries, perm_coord, nn, perm_weight, prior, 1000)
        source_null.append(float(np.nanmean(null)))
        for source in source_null_grouped:
            source_null_grouped[source].append(float(np.nanmean(null[dom[queries] == source])))
        cross_null.append(float(np.nanmean(cross_score(perm_coord, perm_weight))))
        print(f"Source-preserving null {p + 1}/24: {source_null[-1]:.4f}", flush=True)
    source_null = np.asarray(source_null)
    near = {}
    for r in (2000, 5000):
        v = score_subset(queries, coord, nn, weight, prior, r)
        near[str(r)] = {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v)),
                        "rho_vs_1km": float(spearmanr(observed, v, nan_policy="omit").statistic),
                        "finite": int(np.isfinite(v).sum())}
    baselines = {}
    for block_size in (500, 2000):
        b, bc, _ = geographic_blocks(coord, block_size)
        w = 1.0 / bc[b]
        pr = prior_representatives(coord, block_size, 19)
        v = score_subset(queries, coord, nn, w, pr, 1000)
        baselines[str(block_size)] = {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v)),
                                    "rho_vs_1km": float(spearmanr(observed, v, nan_policy="omit").statistic)}
    cell_prior = rng.choice(len(coord), 4096, replace=False)
    cell_score = score_subset(queries, coord, nn, np.ones(len(coord)), cell_prior, 1000)
    # Spatial uncertainty: each occupied 10-km block contributes one unit of mass.
    geo10, _, _ = geographic_blocks(coord[queries], 10000)
    block_means = np.array([observed[geo10 == g].mean() for g in np.unique(geo10)])
    bootstrap = np.mean(rng.choice(block_means, (1000, len(block_means)), replace=True), axis=1)
    report = {
        "n_query_blocks": int(len(queries)), "k": 256,
        "observed_mean": float(np.nanmean(observed)), "observed_median": float(np.nanmedian(observed)),
        "null_source_preserving_mean": float(source_null.mean()),
        "null_source_preserving_range": [float(source_null.min()), float(source_null.max())],
        "null_replicates": 24,
        "observed_minus_null_mean": float(np.nanmean(observed) - source_null.mean()),
        "null_exceedances_of_observed": int(np.sum(source_null >= np.nanmean(observed))),
        "source_groups": {str(s): {"n": int(np.sum(dom[queries] == s)),
            "observed_mean": float(np.nanmean(observed[dom[queries] == s])),
            "null_mean": float(np.mean(source_null_grouped[s]))}
            for s in source_null_grouped},
        "cross_source_128": {"eligible_queries": int(np.isfinite(cross_observed).sum()),
            "observed_mean": float(np.nanmean(cross_observed)),
            "source_preserving_null_mean": float(np.mean(cross_null)),
            "null_range": [float(np.min(cross_null)), float(np.max(cross_null))]},
        "near_exclusion_sensitivity": near,
        "spatial_prior_block_m_sensitivity": baselines,
        "unbalanced_cell_prior": {
            "mean": float(np.nanmean(cell_score)), "median": float(np.nanmedian(cell_score)),
            "rho_vs_balanced": float(spearmanr(observed, cell_score, nan_policy="omit").statistic),
        },
        "balanced_10km_block_mean": float(block_means.mean()),
        "balanced_10km_block_bootstrap_95pct": np.quantile(bootstrap, [.025, .975]).tolist(),
    }
    (OUT / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
