"""
Step 07f: Configuration Benchmark Scoreboard  (standalone)
===========================================================
Ranks every (backbone x DR-kind x scale) reference-config clustering to answer
"which configuration is best?" — replacing the previous setup where only mutual
ARI (agreement, not quality) was computed. Agreement tells you two configs
disagree; it cannot tell you which is better. This scores each config on the
three stated pillars and ranks by their rank-averaged composite:

  1. Topological fidelity  : kNN recall@50 of the reduced space vs the original
     embedding (from s03/s03b preservation CSVs). Higher = better preserves the
     manifold the clusters live on.
  2. Geographic alignment  : size-weighted STL enrichment (s12b) if available,
     else size-weighted raw STL purity (weaker). Higher = clusters track real
     Swiss landscape typology beyond the coverage baseline.
  3. Reproducibility        : mean ARI across the seed grid at the reference
     config (subsampled). Higher = the clustering is not seed-luck.
  Plus structural sanity: modularity, n_clusters, % in top-10 (giant-cluster
  domination is penalized), singleton fraction.

Cross-variant: reads each variant's own output dir. Configs whose inputs aren't
computed yet (e.g. the smaller backbone mid-extraction) appear with NaN and are
ranked among whatever is available. B7 (2026-07-16): all POSITIONAL comparisons
(mean_ari_to_others, nuisance/geo AMI) are restricted to same-variant configs —
row orders are scrambled across backbones (F8), and the v2 trio shares one N so
a length check cannot catch it; cross-variant agreement is s07e's job, through
the verified rowmap.

NOT wired into run_pipeline STEPS — run explicitly:
    conda run -n baukultur_vpr python -m s07f_config_benchmark
Output: config_benchmark_scoreboard.csv
"""

from __future__ import annotations

import os
import re
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def _res_str(res):
    return f"{res:.2f}".replace(".", "")


def _read_meta(path):
    mp = path.replace(".npy", ".meta.json")
    if os.path.exists(mp):
        try:
            return json.load(open(mp))
        except Exception:
            return {}
    return {}


def _topological_recall(variant_dir, tag, k=50):
    """recall@k of `tag` vs the original space, from the preservation CSVs."""
    if tag.startswith("pca"):
        p = os.path.join(variant_dir, "pca_neighbor_preservation.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            dim = config_dim_from_tag(tag)
            row = d[(d["pca_dim"] == dim) & (d["k"] == k)]
            if len(row):
                return float(row["mean_overlap"].iloc[0])
    p = os.path.join(variant_dir, "dr_neighbor_preservation.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        row = d[(d["reduction"] == tag) & (d["k"] == k)]
        if len(row):
            return float(row["mean_recall"].iloc[0])
    return np.nan


def config_dim_from_tag(tag):
    m = re.search(r"(\d+)", tag)
    return int(m.group(1)) if m else 0


def _seed_stability(variant_dir, tag, max_sample=500_000, seed=0):
    """Mean ARI of seed!=0 reference clusterings vs seed0 (subsampled)."""
    from sklearn.metrics import adjusted_rand_score
    rs = _res_str(config.REF_RES)
    base = os.path.join(
        variant_dir,
        f"leiden_{tag}_k{config.REF_K}_{config.REF_GRAPH}_res{rs}_seed{config.REF_SEED}.npy")
    if not os.path.exists(base):
        return np.nan
    l0 = np.load(base)
    rng = np.random.default_rng(seed)
    idx = (rng.choice(l0.shape[0], max_sample, replace=False)
           if l0.shape[0] > max_sample else slice(None))
    l0s = l0[idx]
    aris = []
    for s in (1, 2, 3, 4):
        p = os.path.join(
            variant_dir,
            f"leiden_{tag}_k{config.REF_K}_{config.REF_GRAPH}_res{rs}_seed{s}.npy")
        if os.path.exists(p):
            aris.append(adjusted_rand_score(l0s, np.load(p)[idx]))
    return float(np.mean(aris)) if aris else np.nan


def discover_configs():
    rs = _res_str(config.REF_RES)
    pat = re.compile(
        rf"^leiden_(?P<tag>.+)_k{config.REF_K}_{config.REF_GRAPH}_res{rs}_seed{config.REF_SEED}\.npy$")
    out = []
    for variant, d in config.all_variant_output_dirs().items():
        for p in glob.glob(os.path.join(d, "leiden_*.npy")):
            m = pat.match(os.path.basename(p))
            if m:
                out.append((variant, d, m.group("tag"), p))
    return sorted(out)


def _rank_norm(s):
    """Rank-normalize a column to [0,1] (NaNs stay NaN), higher = better."""
    r = s.rank(method="average")
    return (r - 1) / (r.count() - 1) if r.count() > 1 else r * 0 + 0.5


def run(seed=None):
    seed = config.RANDOM_STATE if seed is None else seed
    configs = discover_configs()
    if not configs:
        print("[s07f] no reference-config clusterings found.")
        return None

    rows = []
    for variant, vdir, tag, path in configs:
        meta = _read_meta(path)
        recall50 = _topological_recall(vdir, tag, k=50)
        is_nonlinear = tag.startswith(("umap", "pacmap"))
        # Verify the non-linearity actually helps: compare to LINEAR PCA at the
        # same output dimension (audit / goal 2026-05-31). gain > 0 => the method
        # preserves manifold neighbors better than a linear projection of equal
        # size, i.e. the non-linearity is doing real work; gain ~0 => it is not.
        nl_gain = np.nan
        if is_nonlinear:
            dim = config_dim_from_tag(tag)
            pca_same = _topological_recall(vdir, f"pca{dim}", k=50)
            if not (np.isnan(recall50) or np.isnan(pca_same)):
                nl_gain = recall50 - pca_same
        rows.append({
            "variant": variant, "tag": tag, "is_nonlinear": is_nonlinear,
            "n_clusters": meta.get("num_clusters", np.nan),
            "modularity": meta.get("modularity", np.nan),
            "pct_in_top10": meta.get("percent_in_top10_clusters", np.nan),
            "singleton_count": meta.get("singleton_count", np.nan),
            "topological_recall_at50": recall50,
            "nonlinear_gain_vs_pca_at_dim": nl_gain,
            "seed_stability_ari": _seed_stability(vdir, tag, seed=seed),
        })
    df = pd.DataFrame(rows)

    # --- Cross-config descriptive centrality + nuisance coupling -------------
    # Load each config's labels on ONE shared subsample to compute (a) mean ARI
    # to the other configs OF THE SAME VARIANT = centrality/representativeness
    # [REPORTED ONLY — deliberately NOT in the composite, to avoid the circular
    # "selected for agreeing, then reported as agreeing" trap], and (b) the
    # nuisance coupling = mean AMI(cluster, nuisance), which IS a quality pillar
    # (a config whose clusters track camera/source/UGC is worse).
    #
    # B7 (F8-repeat fix, 2026-07-16): mean_ari_to_others is restricted to
    # SAME-VARIANT pairs. Positional row indices are only aligned WITHIN one
    # variant; across backbones the row orders are scrambled (F8), and in v2 all
    # three manifests share the same N, so the old length-mismatch skip would
    # have silently fed a full-coverage scrambled cross-backbone ARI into the
    # scoreboard. Cross-variant agreement belongs to s07e via the verified
    # rowmap (CROSS_VARIANT_ALIGNMENT) — never computed here.
    from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
    rng = np.random.default_rng(seed)
    # The shared positional `idx` is valid within any variant whose label array
    # has the anchor length (within-variant arrays are global_index-aligned).
    labels_sub, ref_len = {}, None
    for variant, vdir, tag, path in configs:
        lab = np.load(path, mmap_mode="r")
        if ref_len is None:
            ref_len = lab.shape[0]
            idx = (rng.choice(ref_len, 300_000, replace=False)
                   if ref_len > 300_000 else np.arange(ref_len))
        if lab.shape[0] == ref_len:
            labels_sub[(variant, tag)] = np.asarray(lab[idx])
        else:
            print(f"[s07f] skip {variant}/{tag}: length {lab.shape[0]} != anchor {ref_len}")

    # nuisance columns on the shared subsample (manifest is global_index-aligned).
    # Bulletproof string coercion + factorize: .astype(str) can leave NaN for some
    # pandas extension dtypes (this crashed s11b), and sklearn AMI rejects NaN.
    # The manifest read here belongs to the ACTIVE variant, so nuisance/geo AMI is
    # only defined for the active variant's configs (same B7 class: applying the
    # active manifest's columns to another variant's labels positionally would be
    # a scrambled join at same N).
    nuis_sub = {}
    try:
        # VERIFY-2 (b)2: fov_binned is a DERIVED column (config.NUISANCE_FIELDS
        # under v2) — request the raw parquet columns, then derive. A blanket
        # columns= read of a non-existent column throws and silently killed the
        # WHOLE pillar; under *_v2 a missing registered nuisance is now a hard fail.
        import pyarrow.parquet as _pq
        have = set(_pq.read_schema(config.manifest_path()).names)
        want = list(config.NUISANCE_FIELDS)
        raw = [c for c in want if c in have]
        if "fov_binned" in want and "fov_binned" not in have and "fov" in have:
            raw.append("fov")
        man = pd.read_parquet(config.manifest_path(), columns=sorted(set(raw)))
        if "fov_binned" in want and "fov_binned" not in man.columns and "fov" in man.columns:
            man["fov_binned"] = pd.cut(pd.to_numeric(man["fov"], errors="coerce"),
                                       bins=[0, 45, 60, 75, 90, 180],
                                       labels=["<=45", "45-60", "60-75", "75-90", ">90"])
        missing = [c for c in want if c not in man.columns]
        if missing and config.VARIANT.endswith("_v2"):
            raise RuntimeError(
                f"registered nuisance column(s) {missing} missing from the v2 "
                f"manifest — the nuisance pillar may not silently shrink under "
                f"*_v2 (VERIFY-2 (b)2 / B17).")
        for c in want:
            if c in man.columns:
                clean = man[c].astype("string").fillna("NA").to_numpy()
                nuis_sub[c] = pd.factorize(clean)[0][idx]   # int codes, no NaN
    except Exception as e:
        if config.VARIANT.endswith("_v2"):
            raise
        print(f"[s07f] nuisance load skipped: {e}")

    keys = list(labels_sub)
    n_cross_pairs_refused = 0
    cent, nuis_ami = {}, {}
    for ka in keys:
        # SAME-VARIANT pairs only (B7) — cross-variant positional ARI is forbidden.
        others = [adjusted_rand_score(labels_sub[ka], labels_sub[kb])
                  for kb in keys if kb != ka and kb[0] == ka[0]]
        n_cross_pairs_refused += sum(1 for kb in keys
                                     if kb != ka and kb[0] != ka[0])
        cent[ka] = float(np.mean(others)) if others else np.nan
        if nuis_sub and ka[0] == config.VARIANT:
            nuis_ami[ka] = float(np.mean([
                adjusted_mutual_info_score(labels_sub[ka], v) for v in nuis_sub.values()]))
        else:
            nuis_ami[ka] = np.nan
    if n_cross_pairs_refused:
        print(f"[s07f] {n_cross_pairs_refused} cross-variant pair(s) REFUSED for "
              f"mean_ari_to_others (positional joins across backbones are the F8 "
              f"class — cross-variant agreement lives in s07e via the rowmap).")
    df["mean_ari_to_others"] = [cent.get((r.variant, r.tag), np.nan) for r in df.itertuples()]
    df["nuisance_coupling_ami"] = [nuis_ami.get((r.variant, r.tag), np.nan) for r in df.itertuples()]

    # Per-config geographic alignment: AMI(config clustering, STL point labels) on
    # the shared subsample. This REPLACES the previous geo column, which read the
    # reference clustering's STL file for every config and was therefore constant
    # (non-discriminating). AMI is chance-corrected and comparable across configs.
    geo_ami = {}
    try:
        stl_pt = os.path.join(config.OUTPUT_DIR, "stl_point_validation.parquet")
        if os.path.exists(stl_pt):
            # VERIFY-2 (b)1 / B20 class: image_id is non-unique across providers
            # under v2, so an image_id merge fans out m:m and silently scrambles
            # the STL labels. Join on image_uid when both sides carry it
            # (validate 1:1 + length assert); the image_id path survives only for
            # v1 variants, now with validate + a length assert.
            import pyarrow.parquet as _pq
            stl_cols = set(_pq.read_schema(stl_pt).names)
            man_cols = set(_pq.read_schema(config.manifest_path()).names)
            if "image_uid" in stl_cols and "image_uid" in man_cols:
                key = "image_uid"
            elif config.VARIANT.endswith("_v2"):
                raise RuntimeError(
                    f"v2 requires image_uid on BOTH the manifest and "
                    f"{stl_pt} for the geo pillar (stale v1-keyed sidecar?) — "
                    f"an image_id merge would fan out (VERIFY-2 (b)1).")
            else:
                key = "image_id"
            man_ids = pd.read_parquet(config.manifest_path(),
                                      columns=["global_index", key])
            stl = pd.read_parquet(stl_pt, columns=[key, "TYP_NR"])
            if stl[key].duplicated().any():
                stl = stl.drop_duplicates(key, keep="first")
            n_before = len(man_ids)
            merged = man_ids.merge(stl, on=key, how="left", validate="m:1")
            assert len(merged) == n_before, \
                f"[s07f] STL merge changed row count {n_before}->{len(merged)}"
            merged = merged.sort_values("global_index")
            stl_by_gi = merged["TYP_NR"].fillna(-1).to_numpy()
            stl_sub = stl_by_gi[idx]
            for ka in keys:
                if ka[0] != config.VARIANT:
                    continue    # B7: the STL sidecar is the ACTIVE variant's row order
                geo_ami[ka] = float(adjusted_mutual_info_score(labels_sub[ka], stl_sub))
    except Exception as e:
        print(f"[s07f] per-config geo AMI skipped: {e}")
    df["geo_alignment_ami_stl"] = [geo_ami.get((r.variant, r.tag), np.nan) for r in df.itertuples()]

    # Composite = mean of rank-normalized QUALITY pillars (higher better).
    # MODULARITY IS DELIBERATELY EXCLUDED: it is not comparable across DR methods
    # (UMAP/PaCMAP yield artificially separated blobs with inflated modularity that
    # does NOT mean better landscape structure). Centrality is excluded to avoid
    # circularity. pct_in_top10 and nuisance coupling are inverted (less is better).
    df["_topo"] = _rank_norm(df["topological_recall_at50"])
    df["_geo"] = _rank_norm(df["geo_alignment_ami_stl"])
    df["_repro"] = _rank_norm(df["seed_stability_ari"])
    df["_balance"] = _rank_norm(-df["pct_in_top10"])
    df["_nuis"] = _rank_norm(-df["nuisance_coupling_ami"])
    pillar_cols = ["_topo", "_geo", "_repro", "_balance", "_nuis"]
    df["composite_score"] = df[pillar_cols].mean(axis=1, skipna=True)
    df = df.sort_values("composite_score", ascending=False).drop(columns=pillar_cols)

    # Canonical reference = SUPPORT RESULT, but only among ELIGIBLE configs:
    #   (a) reproducibility evidence exists (seed_stability_ari not NaN) — you
    #       cannot canonize a config you have not shown is seed-stable; and
    #   (b) a non-linear method must not LOSE topological fidelity vs linear PCA at
    #       the same dim (nonlinear_gain >= 0) — otherwise its "non-linearity" is
    #       hurting, not helping, and it is unfit to be the reference manifold.
    # This prevents the degenerate outcome where a high-modularity-but-low-fidelity
    # nonlinear tag (e.g. pacmap128 with negative nonlinear gain) is canonized.
    eligible = df["seed_stability_ari"].notna() & (
        (~df["is_nonlinear"]) | (df["nonlinear_gain_vs_pca_at_dim"].fillna(-1) >= 0))
    df["canonical_eligible"] = eligible
    df["recommended_canonical"] = False
    df["canonical_provisional"] = False
    pool = df[eligible].sort_values("composite_score", ascending=False)
    canonical_meta = None
    if pool["composite_score"].notna().any():
        top = pool.index[0]
        df.loc[top, "recommended_canonical"] = True
        rec = df.loc[top]
        # Honesty guards (the benchmark must not over-claim a winner):
        #  - thin margin: top-2 composites within MARGIN -> provisional;
        #  - few configs: rank-normalization over <6 configs is coarse/binary;
        #  - pillar conflict: the runner-up beats the winner on the most
        #    fundamental axis (topological fidelity) -> genuine trade-off.
        MARGIN = 0.15
        n_eligible = int(eligible.sum())
        provisional, reasons = False, []
        runner = None
        if len(pool) >= 2:
            runner = df.loc[pool.index[1]]
            if abs(rec["composite_score"] - runner["composite_score"]) < MARGIN:
                provisional = True; reasons.append(
                    f"thin margin (<{MARGIN}) over runner-up {runner['tag']}")
            if (pd.notna(runner["topological_recall_at50"]) and pd.notna(rec["topological_recall_at50"])
                    and runner["topological_recall_at50"] > rec["topological_recall_at50"]):
                provisional = True; reasons.append(
                    f"runner-up {runner['tag']} has HIGHER topological fidelity "
                    f"({runner['topological_recall_at50']:.3f} > {rec['topological_recall_at50']:.3f})")
        if n_eligible < 6:
            provisional = True; reasons.append(
                f"only {n_eligible} eligible configs — coarse ranking; defer to the "
                f"cross-BACKBONE comparison (re-run with vith16plus) for a real verdict")
        df.loc[top, "canonical_provisional"] = provisional
        tag_word = "PROVISIONAL canonical (NOT decisive)" if provisional else "canonical"
        print(f"[s07f] {tag_word} (support result, among {n_eligible} eligible): "
              f"variant={rec['variant']} tag={rec['tag']} composite={rec['composite_score']:.3f}")
        if provisional:
            print(f"[s07f]   why provisional: {'; '.join(reasons)}")
            print(f"[s07f]   => use as a WORKING reference only; finalize the canonical from "
                  f"the cross-backbone benchmark + s07e consensus, not this thin within-backbone score.")
        canonical_meta = {"runner_up": (None if runner is None else str(runner["tag"])),
                          "provisional": provisional, "reasons": reasons,
                          "n_eligible": n_eligible}
    else:
        print("[s07f] WARNING: no config is canonical-eligible (need seed stability + "
              "non-negative non-linear gain). Run seed grids / inspect the scoreboard.")

    out = config.config_benchmark_path()
    df.to_csv(out, index=False)
    print(f"[s07f] wrote {out}")

    # Persist the canonical choice as a support result (downstream provenance, e.g.
    # s14, verifies config.REF_* against this rather than an a-priori pick).
    if df["recommended_canonical"].any():
        import json
        rec = df[df["recommended_canonical"]].iloc[0]
        m = re.match(r"pca(\d+)", str(rec["tag"]))
        canon = {
            "variant": str(rec["variant"]),
            "tag": str(rec["tag"]),
            "pca_dim": int(m.group(1)) if m else None,
            "composite_score": float(rec["composite_score"]),
            "mean_ari_to_others": float(rec.get("mean_ari_to_others", float("nan"))),
            "nuisance_coupling_ami": float(rec.get("nuisance_coupling_ami", float("nan"))),
            "selection": "max pre-registered quality composite (topo+geo+repro+"
                         "balance+nuisance; modularity & centrality excluded)",
            "provisional": bool(canonical_meta["provisional"]) if canonical_meta else True,
            "provisional_reasons": canonical_meta["reasons"] if canonical_meta else [],
            "runner_up": canonical_meta["runner_up"] if canonical_meta else None,
            "n_eligible": canonical_meta["n_eligible"] if canonical_meta else 0,
            "note": "Provisional WORKING reference; finalize canonical from the "
                    "cross-backbone benchmark + s07e consensus once both backbones exist.",
            "k": config.REF_K, "graph": config.REF_GRAPH,
            "resolution": config.REF_RES, "seed": config.REF_SEED,
        }
        with open(config.canonical_config_path(), "w") as f:
            json.dump(canon, f, indent=2)
        print(f"[s07f] wrote canonical support result -> {config.canonical_config_path()}")

    with pd.option_context("display.width", 220, "display.max_columns", 25):
        print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run(seed=args.seed)
