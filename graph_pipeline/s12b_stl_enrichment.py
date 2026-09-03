"""
Step 12b: STL Enrichment & Chance-Corrected Alignment  (standalone)
====================================================================
Adds the missing baseline to the external (Swiss Landschaftstypologie) validation.
Raw `typology_purity` (s12) is not evidence on its own: STL types cover unequal
area, so a *random* cluster inherits the coverage-weighted STL marginal — a type
that is 40% of coverage yields ~40% purity for free. This step compares each
cluster's dominant-type concentration to that marginal and tests it:

  - enrichment      = observed purity / expected purity under the STL marginal
  - log2_enrichment = log2 of the above (0 == no signal)
  - binom_p         = P(Binomial(size, p_expected) >= observed count): the chance
                      a random size-n draw is at least this concentrated
  - binom_q         = Benjamini-Hochberg FDR across all clusters (audit item 4)
  - entropy_gap_bits= global STL entropy - cluster STL entropy (purity relative
                      to the coverage baseline)
  - plus a global AMI(cluster, STL) — chance-corrected mutual information between
    the whole clustering and the STL labels.

Reads the point-level STL join that s12 already wrote (no expensive re-sjoin).
NOT wired into STEPS — run after s12:
    conda run -n baukultur_vpr python -m s12b_stl_enrichment
Output: stl_enrichment_summary.parquet
"""

from __future__ import annotations

import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor
from config import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED


def run(ami_sample=1_000_000, seed=None):
    seed = config.RANDOM_STATE if seed is None else seed
    out_path = config.stl_enrichment_path()

    stl_pt = os.path.join(config.OUTPUT_DIR, "stl_point_validation.parquet")
    if not os.path.exists(stl_pt):
        print(f"[s12b] {stl_pt} not found — run s12 first."); return None
    lab_path = config.leiden_labels_path_tag(config.active_reduction_tag(), REF_K, REF_GRAPH, REF_RES, REF_SEED)
    if not os.path.exists(lab_path):
        print(f"[s12b] reference labels {lab_path} not found."); return None

    labels = np.load(lab_path)
    is_v2 = config.VARIANT.endswith("_v2")
    key = "image_uid" if is_v2 else "image_id"
    manifest = pd.read_parquet(config.manifest_path(), columns=["global_index", key])
    # Positional-join contract (WSF_READINESS): labels index by global_index.
    if len(labels) != len(manifest):
        raise ValueError(f"[s12b] reference labels ({len(labels):,}) != manifest "
                         f"({len(manifest):,}) rows — stale labels; rebuild first.")
    gi = manifest["global_index"].to_numpy()
    if not np.array_equal(gi, np.arange(len(manifest), dtype=gi.dtype)):
        raise ValueError("[s12b] manifest global_index != arange(N) — row order corrupted.")
    manifest["cluster_id"] = labels[gi]
    # Join key: image_uid under *_v2 (image_id collides across providers — B20);
    # validate='1:1' turns any key fan-out into a raise instead of silently
    # inflating coverage/purity with repeated rows.
    import pyarrow.parquet as _pq
    if key not in set(_pq.ParquetFile(stl_pt).schema.names):
        raise ValueError(f"[s12b] {stl_pt} lacks the {key!r} join key for this "
                         f"generation — stale sidecar; delete it and re-run s12.")
    stl = pd.read_parquet(stl_pt, columns=[key, "TYP_NR"])
    df = manifest.merge(stl, on=key, how="inner", validate="1:1")
    df = df[df["TYP_NR"] != -1]  # drop points outside any STL polygon
    print(f"[s12b] {len(df):,} points with an STL type across "
          f"{df['cluster_id'].nunique()} clusters")

    marginal = rigor.marginal_distribution(df["TYP_NR"].values)
    global_typ = df["TYP_NR"].values

    # Global entropy is CONSTANT across clusters — hoist it (same defect
    # class fixed in s11b: recomputing a full-corpus entropy inside a
    # per-cluster loop is ~175k redundant passes over 15M rows here).
    global_entropy = rigor.shannon_entropy_bits(global_typ)

    rows = []
    for cid, g in df.groupby("cluster_id", sort=False):
        e = rigor.categorical_enrichment(g["TYP_NR"].values, marginal)
        rows.append({
            "cluster_id": int(cid), "cluster_size": int(len(g)),
            "dominant_typology_id": int(e["dominant"]),
            "typology_purity": e["purity"],
            "expected_purity": e["expected_purity"],
            "enrichment": e["enrichment"],
            "log2_enrichment": e["log2_enrichment"],
            "binom_p": e["binom_p"],
            "entropy_gap_bits": (
                global_entropy
                - rigor.shannon_entropy_bits(g["TYP_NR"].values)),
        })
    res = pd.DataFrame(rows)
    res["binom_q"] = rigor.benjamini_hochberg(res["binom_p"].values)

    # Global chance-corrected alignment of the whole clustering vs STL.
    from sklearn.metrics import adjusted_mutual_info_score
    rng = np.random.default_rng(seed)
    if len(df) > ami_sample:
        s = rng.choice(len(df), ami_sample, replace=False)
        ami = adjusted_mutual_info_score(df["cluster_id"].values[s], global_typ[s])
    else:
        ami = adjusted_mutual_info_score(df["cluster_id"].values, global_typ)
    res.attrs["ami_cluster_vs_stl"] = float(ami)
    res["ami_cluster_vs_stl"] = float(ami)

    res = res.sort_values("log2_enrichment", ascending=False)
    res.to_parquet(out_path, index=False)
    n_sig = int((res["binom_q"] <= 0.05).sum())
    print(f"[s12b] wrote {out_path}")
    print(f"[s12b] AMI(cluster, STL) = {ami:.4f} | "
          f"clusters enriched (q<=0.05): {n_sig}/{len(res)} | "
          f"median enrichment = {res['enrichment'].median():.2f}x")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ami-sample", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run(ami_sample=args.ami_sample, seed=args.seed)
