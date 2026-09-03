#!/usr/bin/env python3
"""F-1 step 4: compare an architecture-fused Leiden typology against the canonical
native4096 typology. Does amplifying the architecture subspace reorganize the
communities toward regionally-coherent building-style groups?

Pre-registered read-outs (no cherry-picking): AMI(fused, canonical); and the
per-community CANTON coherence distribution (max-canton share) fused vs canonical
— arch-forward communities should be MORE regionally coherent if architectural
style is a load-bearing typology axis. STL enrichment too when available.

Read-only; writes outputs/subspaces/fused_typology_compare.{md,json}. CPU-only.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import data as _data

GP = _data.gp_config.OUTPUT_DIR
SUB = f"{GP}/subspaces"


def _leiden_path(tag):
    return _data.gp_config.leiden_labels_path_tag(
        tag, _data.gp_config.REF_K, _data.gp_config.REF_GRAPH,
        _data.gp_config.REF_RES, _data.gp_config.REF_SEED)


def _canton():
    import pyarrow.parquet as pq
    g = pq.read_table(f"{GP}/geodata_enriched.parquet", columns=["global_index", "canton"])
    assert np.array_equal(g.column("global_index").to_numpy(zero_copy_only=False),
                          np.arange(g.num_rows))
    return np.asarray(g.column("canton").to_pandas().astype(str))


def _community_coherence(labels, canton, min_size=200):
    """Per-community max-canton share (regional coherence), size-weighted mean."""
    df = pd.DataFrame({"c": labels, "canton": canton})
    df = df[df["canton"] != "nan"]
    rows = []
    for cid, g in df.groupby("c"):
        if len(g) < min_size:
            continue
        share = g["canton"].value_counts(normalize=True).iloc[0]
        rows.append((cid, len(g), share, g["canton"].value_counts().index[0]))
    r = pd.DataFrame(rows, columns=["cid", "n", "max_canton_share", "top_canton"])
    w = r["n"] / r["n"].sum()
    return r, float((r["max_canton_share"] * w).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fused-tag", required=True)
    ap.add_argument("--canonical-tag", default="native4096")
    args = ap.parse_args()
    from sklearn.metrics import adjusted_mutual_info_score

    fused = np.load(_leiden_path(args.fused_tag), mmap_mode="r")
    canon = np.load(_leiden_path(args.canonical_tag), mmap_mode="r")
    canton = _canton()
    assert len(fused) == len(canon) == len(canton)

    # subsample for AMI (7.2M exact AMI is fine but slow; 1M sample is plenty)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(fused), min(1_000_000, len(fused)), replace=False)
    ami = float(adjusted_mutual_info_score(np.asarray(canon)[idx], np.asarray(fused)[idx]))

    rc, coh_c = _community_coherence(np.asarray(canon), canton)
    rf, coh_f = _community_coherence(np.asarray(fused), canton)
    result = dict(
        fused_tag=args.fused_tag, canonical_tag=args.canonical_tag,
        ami_fused_vs_canonical=round(ami, 4),
        n_communities_canonical=int(len(rc)), n_communities_fused=int(len(rf)),
        canton_coherence_canonical=round(coh_c, 4),
        canton_coherence_fused=round(coh_f, 4),
        coherence_delta=round(coh_f - coh_c, 4),
        top_fused_communities=[
            dict(cid=int(r.cid), n=int(r.n), top_canton=r.top_canton,
                 max_canton_share=round(float(r.max_canton_share), 3))
            for r in rf.sort_values("max_canton_share", ascending=False).head(15).itertuples()
        ],
    )
    with open(f"{SUB}/fused_typology_compare.json", "w") as f:
        json.dump(result, f, indent=2)
    L = [f"# Architecture-fused typology vs canonical ({args.fused_tag} vs {args.canonical_tag})\n",
         f"- AMI(fused, canonical): **{result['ami_fused_vs_canonical']}** "
         f"(1=identical partition; lower = more reorganization)",
         f"- communities: canonical {result['n_communities_canonical']} / "
         f"fused {result['n_communities_fused']}",
         f"- **canton coherence (size-weighted max-canton share): canonical "
         f"{result['canton_coherence_canonical']} → fused {result['canton_coherence_fused']} "
         f"(Δ {result['coherence_delta']:+.4f})**",
         "\n> Δ > 0 ⇒ arch-forward communities are more regionally coherent — architectural "
         "style became a load-bearing typology axis. Δ ≈ 0 ⇒ amplification did not reorganize "
         "the field regionally.\n",
         "\n## Most canton-coherent fused communities",
         "| cid | n | top canton | max share |", "| --- | --- | --- | --- |"]
    for c in result["top_fused_communities"]:
        L.append(f"| {c['cid']} | {c['n']:,} | {c['top_canton']} | {c['max_canton_share']} |")
    with open(f"{SUB}/fused_typology_compare.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"[compare] AMI {ami:.3f} | canton coherence {coh_c:.3f} -> {coh_f:.3f} "
          f"(Δ{coh_f-coh_c:+.3f}) -> {SUB}/fused_typology_compare.md", flush=True)


if __name__ == "__main__":
    main()
