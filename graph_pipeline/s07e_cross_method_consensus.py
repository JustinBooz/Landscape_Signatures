"""
Step 07e: Cross-Method / Cross-Backbone / Cross-Paradigm Consensus  (standalone)
================================================================================
Answers the central question: *which communities persist across ALL the
representations AND clustering paradigms*. The agreement set spans both DINOv3
backbones (a comparison axis, NOT separate pipelines), every DR kind and scale
(diagnostic baselines, never promoted), the seed grid, AND — co-equally — the
non-graph clustering paradigms: HDBSCAN (density, s09) and the soft-mixture argmax
(probabilistic, s09c). Clusters whose members stay together across these distinct
latent spaces and paradigms are the strong candidate landscape signatures; ones
that appear in only one configuration or one paradigm are artifacts. Disagreement
between paradigms is informative, not noise (a graph-connected but not
density-coherent, or modally diffuse, community is a fragile gradient slice).

Method (defensible, chance-aware, no dense N^2 over 7.2M):
  * Discover every reference-config Leiden labeling across all variant output
    dirs and DR tags (optionally all seeds), plus the co-equal paradigm labelings.
    Each is realigned to the ANCHOR's image_id order before comparison, so the two
    DINOv3 backbones (DIFFERENT global_index spaces / image sets — 7,215,142 vs
    7,215,436) are compared on their SHARED image_ids, never positionally. Frames
    absent from a labeling become distinct singletons (they never co-cluster).
  * Pick an ANCHOR clustering (default: active variant + pca{REF_PCA} + seed0).
  * For each anchor cluster, sample <= ``per_cluster`` members and measure the
    CONSENSUS (co-association): the mean fraction of the OTHER labelings in which
    those members still co-cluster. 1.0 == always travel together across every
    backbone/DR; low == artifact of one configuration.
  * Chance-aware reporting (audit F5): raw co-association is NOT chance-corrected, and
    pooling it over labelings of wildly different granularity (HDBSCAN EOM = 2-5
    mega-clusters with chance co-association ~0.5; leaf = 94-98% noise singletons with
    chance ~0) makes one blended scalar uninterpretable and the ">=0.8" bar structurally
    unreachable. So we (a) flag degenerate, non-comparable-granularity labelings and
    EXCLUDE them from the primary pooled number (``consensus_co_association`` is now the
    comparable-granularity subset; the old pooled value survives as
    ``consensus_overall_all_methods``), (b) report co-association PER AXIS
    (Leiden×DR same-backbone, cross-backbone Leiden, density, soft), and (c) report a
    chance-corrected AMI(anchor, method) per axis in a ``*_methods.parquet`` sidecar.
  * Also report, per anchor cluster, the mean best-match Jaccard and the
    bidirectional (split+merge-penalizing) stability against each method, so you
    can see *which* methods agree.

NOT wired into run_pipeline STEPS — run explicitly:
    conda run -n baukultur_vpr python -m s07e_cross_method_consensus
    python s07e_cross_method_consensus.py --per-cluster 1000 --include-seeds

Output: cross_method_consensus.parquet  (one row per anchor cluster).
"""

from __future__ import annotations

import os
import re
import sys
import glob
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor


def _res_str(res):
    return f"{res:.2f}".replace(".", "")


def discover_labelings(include_seeds: bool):
    """Find reference-config Leiden labelings across all variants and DR tags.

    Returns list of dicts {variant, tag, seed, key, path}. Uses the reference
    k/graph/resolution so we compare the SAME clustering question across methods;
    DR tag and backbone are what vary.
    """
    rs = _res_str(config.REF_RES)
    seed_glob = "*" if include_seeds else str(config.REF_SEED)
    pat = re.compile(
        rf"^leiden_(?P<tag>.+)_k{config.REF_K}_{config.REF_GRAPH}_res{rs}_seed(?P<seed>\d+)\.npy$")
    found = []
    for variant, d in config.all_variant_output_dirs().items():
        for p in glob.glob(os.path.join(d, "leiden_*.npy")):
            m = pat.match(os.path.basename(p))
            if not m:
                continue
            seed = int(m.group("seed"))
            if not include_seeds and seed != config.REF_SEED:
                continue
            tag = m.group("tag")
            found.append({"variant": variant, "tag": tag, "seed": seed,
                          "key": f"{variant}:{tag}:s{seed}", "path": p})
    return sorted(found, key=lambda r: r["key"])


def _noise_to_singletons(labels):
    """Map HDBSCAN noise (-1) to DISTINCT negative ids so two noise points never
    'co-cluster' (noise is not a cluster). Real labels (>= 0) pass through."""
    labels = np.asarray(labels)
    noise = labels < 0
    if not noise.any():
        return labels
    out = labels.astype(np.int64).copy()
    out[noise] = -1 - np.arange(int(noise.sum()), dtype=np.int64)
    return out


_IID_CACHE = {}
_ALIGNMENT_CACHE = {"df": None, "path": None}


def _alignment_df():
    """The cross-variant row-alignment map (2026-06-05 fix), or None.

    Positional image_ids are SCRAMBLED across variants (the per-variant extractors
    wrote different within-shard row orders: 7b unified shards are batch-blocked-48,
    vith is pair-interleaved), so the raw image_id join compared DIFFERENT physical
    images across backbones. scripts/one_off/build_cross_variant_rowmap.py emits a
    verified map (exact-coords criterion); set env CROSS_VARIANT_ALIGNMENT to its
    parquet to translate every variant's ids into the hub (vith16plus) id space.
    UNSET = legacy positional behavior, byte-identical to before the fix."""
    p = os.environ.get("CROSS_VARIANT_ALIGNMENT")
    if not p:
        return None
    if _ALIGNMENT_CACHE["path"] != p:
        _ALIGNMENT_CACHE["df"] = pd.read_parquet(p)
        _ALIGNMENT_CACHE["path"] = p
        n = len(_ALIGNMENT_CACHE["df"])
        nc = int(_ALIGNMENT_CACHE["df"]["confident"].sum())
        print(f"[s07e] cross-variant alignment ACTIVE: {p} "
              f"({n:,} hub rows, {nc:,} confident)")
    return _ALIGNMENT_CACHE["df"]


def _apply_alignment(variant, iids):
    """Translate a variant's positional image_ids into the hub id space.

    Rows without a confident mapping become DISTINCT placeholders (prefixed by the
    variant so they can never match a row of another backbone — the correspondence
    is unknown, so they must not co-cluster cross-variant; within one variant the
    placeholder is deterministic, so same-variant labelings still align exactly)."""
    amap = _alignment_df()
    if amap is None:
        return iids
    hub = "image_id_vith16plus"
    if variant == "vith16plus":
        return np.asarray(iids)             # the hub IS vith16plus — ids already in hub space
    col = f"image_id_{variant}"
    if col not in amap.columns:
        print(f"[s07e] WARNING: {col} not in alignment map — ALL {variant} rows "
              f"treated as unaligned (never silently positional).")
        return np.array([f"__unaligned__{variant}__{i}" for i in range(len(iids))])
    sub = amap.loc[amap["confident"] & amap[col].notna(), [col, hub]]
    s = pd.Series(sub[hub].to_numpy(), index=sub[col].to_numpy())
    s = s[~s.index.duplicated(keep="first")]
    vals = s.reindex(iids).to_numpy()
    miss = pd.isna(vals)
    if miss.any():
        idx = np.nonzero(miss)[0]
        vals = vals.astype(object)
        vals[idx] = [f"__unaligned__{variant}__{i}" for i in idx]
    return vals.astype(str)


def _variant_image_ids(variant):
    """image_id array in a variant's manifest (positional) order — the key used to
    realign every labeling of that variant to the anchor across backbones. When
    CROSS_VARIANT_ALIGNMENT is set, ids are translated into the hub id space first
    (see _apply_alignment); unset keeps the legacy positional ids."""
    if variant not in _IID_CACHE:
        d = config.all_variant_output_dirs()[variant]
        iids = pd.read_parquet(
            os.path.join(d, "manifest.parquet"), columns=["image_id"])["image_id"].to_numpy()
        _IID_CACHE[variant] = _apply_alignment(variant, iids)
    return _IID_CACHE[variant]


def _align_to(anchor_iids, src_iids, src_labels):
    """Reindex a labeling onto the anchor's image_id order. image_ids absent from the
    source become DISTINCT singletons (a far-negative range that cannot collide with
    HDBSCAN noise singletons) so a frame the other backbone never saw never appears to
    'co-cluster' with anything."""
    s = pd.Series(np.asarray(src_labels), index=np.asarray(src_iids))
    s = s[~s.index.duplicated(keep="first")]            # image_id is unique; guard anyway
    vals = s.reindex(anchor_iids).to_numpy()
    miss = pd.isna(vals)
    out = np.empty(len(vals), dtype=np.int64)
    out[~miss] = vals[~miss].astype(np.int64)
    if miss.any():
        out[miss] = -(1 << 40) - np.arange(int(miss.sum()), dtype=np.int64)
    return out


def discover_paradigm_labelings():
    """Co-equal NON-Leiden clustering paradigms as labelings: HDBSCAN (density, s09)
    and the soft-mixture argmax (probabilistic, s09c), across every variant. These make
    the consensus measure agreement ACROSS PARADIGMS, not just Leiden x DR x seed — the
    cross-paradigm robustness the whole program is about. Each carries its image_id so
    it realigns to the anchor (the parquets store image_id per row).
    """
    out = []
    for variant, ddir in config.all_variant_output_dirs().items():
        hp = os.path.join(ddir, "hdbscan_pointwise_labels.parquet")
        if os.path.exists(hp):
            hdb = pd.read_parquet(hp)
            # parquet-borne image_ids are positional too -> same hub translation
            iid = (_apply_alignment(variant, hdb["image_id"].to_numpy())
                   if "image_id" in hdb.columns else _variant_image_ids(variant))
            for col in [c for c in hdb.columns if c.startswith("hdbscan_")]:
                out.append({"key": f"{variant}:density:{col}", "iids": iid,
                            "labels": _noise_to_singletons(hdb[col].to_numpy())})
        for sp in glob.glob(os.path.join(ddir, "softmix_pointwise_*.parquet")):
            sm = pd.read_parquet(sp)
            iid = (_apply_alignment(variant, sm["image_id"].to_numpy())
                   if "image_id" in sm.columns else _variant_image_ids(variant))
            for col in [c for c in sm.columns if c.endswith("_label")]:
                out.append({"key": f"{variant}:softmix:{col[:-6]}", "iids": iid,
                            "labels": sm[col].to_numpy()})
    return out


def _classify_method(key, anchor_variant):
    """(paradigm, axis) for a labeling key (audit F5: report consensus PER AXIS, not as
    one pooled scalar that blends incomparable granularities)."""
    parts = key.split(":")
    variant = parts[0]
    kind = parts[1] if len(parts) > 1 else ""
    if kind == "density":
        return "density", "density"
    if kind == "softmix":
        return "softmix", "softmix"
    # leiden labeling key = "{variant}:{tag}:s{seed}"
    if variant != anchor_variant:
        return "leiden", "leiden_cross_backbone"
    rep = "native" if kind.startswith("native") else "dr"
    return "leiden", f"leiden_same_backbone_{rep}"


def _granularity(labels_s):
    """(n_real_clusters, singleton_frac) over the sample. real cluster = a label with
    >= 2 members; singletons = noise / missing-frame placeholders. Used to flag the
    degenerate HDBSCAN labelings (EOM 2-5 mega-clusters → n_real tiny; leaf 94-98% noise
    → singleton_frac ~ 1) that pollute the pooled co-association (audit F5)."""
    _, counts = np.unique(np.asarray(labels_s), return_counts=True)
    n_total = int(np.asarray(labels_s).size)
    return int(np.sum(counts >= 2)), float(np.sum(counts == 1) / max(n_total, 1))


def _subset_consensus(labelings_s, anchor_s, ident):
    """Co-association of the anchor clusters over a SUBSET of labelings (empty -> {})."""
    return rigor.co_association_stability(labelings_s, anchor_s, ident) if labelings_s else {}


def run(anchor_variant=None, anchor_tag=None, per_cluster=None,
        include_seeds=False, include_paradigms=True, seed=None):
    # per_cluster=None => use ALL members of each anchor cluster. Co-association is
    # computed per labeling via group sizes (O(m), the sum of C(size,2) over the
    # labeling's groups), NOT an O(m^2) pair matrix — so full membership is cheap and
    # there is no need to subsample. Set a number only to cap pathological cases.
    seed = config.RANDOM_STATE if seed is None else seed
    labelings = discover_labelings(include_seeds)
    if not labelings:
        print("[s07e] no reference-config Leiden labelings found; nothing to do.")
        return None

    anchor_variant = anchor_variant or config.VARIANT
    anchor_tag = anchor_tag or config.active_reduction_tag()
    anchor_key = f"{anchor_variant}:{anchor_tag}:s{config.REF_SEED}"
    by_key = {r["key"]: r for r in labelings}
    if anchor_key not in by_key:
        anchor_key = labelings[0]["key"]
        print(f"[s07e] requested anchor not found; using {anchor_key}")
    print(f"[s07e] anchor = {anchor_key}")
    print(f"[s07e] {len(labelings)} labelings: {[r['key'] for r in labelings]}")

    anchor_rec = by_key[anchor_key]
    anchor = np.load(anchor_rec["path"])
    n = anchor.shape[0]
    anchor_iids = _variant_image_ids(anchor_rec["variant"])
    if anchor_iids.shape[0] != n:
        print(f"[s07e] anchor manifest length {anchor_iids.shape[0]} != labels {n}; abort.")
        return None

    # Realign every other labeling onto the ANCHOR's image_id order. This is what makes
    # the comparison CROSS-BACKBONE: the two backbones have different global_index spaces
    # / image sets, so positional comparison is wrong — image_id is the stable key.
    usable = []
    for r in labelings:
        if r["key"] == anchor_key:
            continue
        lab = np.load(r["path"])
        src_iids = _variant_image_ids(r["variant"])
        if src_iids.shape[0] != lab.shape[0]:
            print(f"[s07e] skip {r['key']}: manifest {src_iids.shape[0]} != labels {lab.shape[0]}")
            continue
        usable.append((r, _align_to(anchor_iids, src_iids, lab)))

    # Co-equal paradigms (HDBSCAN density, soft-mixture), realigned by image_id too.
    if include_paradigms:
        para = []
        for pr in discover_paradigm_labelings():
            if np.asarray(pr["iids"]).shape[0] != np.asarray(pr["labels"]).shape[0]:
                print(f"[s07e] skip paradigm {pr['key']}: iid/label length mismatch")
                continue
            usable.append((pr, _align_to(anchor_iids, pr["iids"], pr["labels"])))
            para.append(pr["key"])
        if para:
            print(f"[s07e] + {len(para)} cross-paradigm methods: {para}")

    if not usable:
        print("[s07e] no other methods to compare to the anchor; nothing to do.")
        return None
    n_cross = sum(1 for r, _ in usable if r["key"].split(":")[0] != anchor_rec["variant"])
    print(f"[s07e] {len(usable)} methods aligned to anchor by image_id "
          f"({n_cross} from the OTHER backbone)")

    # Use ALL members per anchor cluster (per_cluster=None); cap only if requested.
    rng = np.random.default_rng(seed)
    parts = []
    for cid in np.unique(anchor):
        members = np.nonzero(anchor == cid)[0]
        if per_cluster is not None and members.size > per_cluster:
            members = rng.choice(members, per_cluster, replace=False)
        parts.append(members)
    sample_idx = np.sort(np.concatenate(parts))
    anchor_s = anchor[sample_idx]
    other_labelings_s = [lab[sample_idx] for _, lab in usable]
    ident = np.arange(sample_idx.size)
    anchor_K = int(np.unique(anchor_s).size)

    # --- per-method metadata + chance-corrected AMI (audit F5) ---------------
    # Pooling raw co-association over labelings whose chance co-association ranges from
    # ~0.5 (2-cluster EOM) to ~0 (95%-noise leaf) compares quantities on different
    # scales, so the pooled 0.306 / ">=0.8 = 0" is partly baked in by method
    # composition. We (a) flag degenerate (non-comparable-granularity) labelings, (b)
    # report a chance-corrected AMI per method, and (c) report co-association PER AXIS
    # and over the COMPARABLE subset, not one blended scalar.
    from sklearn.metrics import adjusted_mutual_info_score
    meta = []
    for (r, _), lab_s in zip(usable, other_labelings_s):
        paradigm, axis = _classify_method(r["key"], anchor_rec["variant"])
        n_real, singleton_frac = _granularity(lab_s)
        comparable = (anchor_K / 2.0 <= n_real <= anchor_K * 2.0) and (singleton_frac <= 0.5)
        meta.append({
            "key": r["key"], "paradigm": paradigm, "axis": axis,
            "n_real_clusters": n_real, "singleton_frac": round(singleton_frac, 4),
            "comparable_granularity": bool(comparable),
            "ami_vs_anchor": float(adjusted_mutual_info_score(anchor_s, lab_s)),
        })
    n_comparable = sum(m["comparable_granularity"] for m in meta)
    n_degenerate = len(meta) - n_comparable
    print(f"[s07e] {n_comparable}/{len(meta)} methods are comparable-granularity "
          f"([{anchor_K//2},{anchor_K*2}] real clusters, <=50% singletons); "
          f"{n_degenerate} degenerate (EOM mega-cluster / leaf-noise) dropped from the "
          f"comparable pool.")

    # --- per-axis + comparable-subset co-association --------------------------
    def _grp(pred):
        return [ls for ls, m in zip(other_labelings_s, meta) if pred(m)]
    axis_groups = {
        "comparable":            _grp(lambda m: m["comparable_granularity"]),
        "leiden_same_backbone":  _grp(lambda m: m["axis"].startswith("leiden_same_backbone")),
        "leiden_cross_backbone": _grp(lambda m: m["axis"] == "leiden_cross_backbone"),
        "density":               _grp(lambda m: m["paradigm"] == "density"),
        "softmix":               _grp(lambda m: m["paradigm"] == "softmix"),
    }
    consensus_overall = rigor.co_association_stability(other_labelings_s, anchor_s, ident)
    consensus_by_axis = {g: _subset_consensus(ls, anchor_s, ident) for g, ls in axis_groups.items()}
    # back-compat primary column = the COMPARABLE consensus (falls back to overall only
    # if no comparable methods exist); the old degenerate-polluted pooled value is kept
    # transparently as consensus_overall_all_methods.
    primary = consensus_by_axis["comparable"] or consensus_overall

    # Per-method best-match Jaccard + bidirectional stability (on the sample).
    per_method_jac = {}
    per_method_bidir = {}
    for (r, _), lab_s in zip(usable, other_labelings_s):
        per_method_jac[r["key"]] = rigor.best_match_jaccard(anchor_s, lab_s)
        bd = rigor.bidirectional_stability(anchor_s, lab_s)
        per_method_bidir[r["key"]] = {c: v["stability"] for c, v in bd.items()}

    def _g(d, cid):
        v = d.get(cid)
        return float(v) if v is not None else float("nan")

    rows = []
    for cid in np.unique(anchor):
        jacs = [per_method_jac[k].get(cid, 0.0) for k in per_method_jac]
        bidirs = [per_method_bidir[k].get(cid, 0.0) for k in per_method_bidir]
        rows.append({
            "anchor_cluster_id": int(cid),
            "anchor_size": int(np.count_nonzero(anchor == cid)),
            "n_methods_compared": len(usable),
            "n_methods_comparable": n_comparable,
            # F5: primary consensus is now the chance-comparable subset (not the
            # degenerate-polluted pool). per-axis columns let you see WHERE agreement is.
            "consensus_co_association": _g(primary, cid),
            "consensus_comparable": _g(consensus_by_axis["comparable"], cid),
            "consensus_overall_all_methods": _g(consensus_overall, cid),
            "consensus_leiden_same_backbone": _g(consensus_by_axis["leiden_same_backbone"], cid),
            "consensus_leiden_cross_backbone": _g(consensus_by_axis["leiden_cross_backbone"], cid),
            "consensus_density": _g(consensus_by_axis["density"], cid),
            "consensus_softmix": _g(consensus_by_axis["softmix"], cid),
            "mean_best_jaccard": float(np.mean(jacs)) if jacs else 0.0,
            "min_best_jaccard": float(np.min(jacs)) if jacs else 0.0,
            "mean_bidirectional_stability": float(np.mean(bidirs)) if bidirs else 0.0,
        })
    df = pd.DataFrame(rows).sort_values("consensus_co_association", ascending=False)
    df["anchor_key"] = anchor_key
    df["methods"] = ", ".join(k for k in per_method_jac)

    out = config.cross_method_consensus_path()
    df.to_parquet(out, index=False)
    # per-method metadata sidecar (axis, granularity, comparability, chance-corrected AMI)
    meta_out = out.replace(".parquet", "_methods.parquet")
    meta_df = pd.DataFrame(meta)
    meta_df.to_parquet(meta_out, index=False)

    print(f"[s07e] wrote {out}")
    print(f"[s07e] wrote per-method metadata (axis/granularity/AMI) -> {meta_out}")
    # chance-corrected AMI per axis (the headline cross-method number that IS comparable)
    for ax in ["leiden_same_backbone_native", "leiden_same_backbone_dr",
               "leiden_cross_backbone", "density", "softmix"]:
        amis = [m["ami_vs_anchor"] for m in meta if m["axis"] == ax]
        if amis:
            print(f"[s07e]   AMI(anchor, {ax}): mean={np.mean(amis):.3f} (n={len(amis)})")
    comp = df["consensus_comparable"].dropna()
    print(f"[s07e] COMPARABLE consensus: mean={comp.mean():.3f} | "
          f">=0.5: {(comp >= 0.5).sum()} | >=0.8: {(comp >= 0.8).sum()}  "
          f"(overall-all-methods mean={df['consensus_overall_all_methods'].mean():.3f} — "
          f"degenerate-polluted, do NOT headline)")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-variant", default=None)
    ap.add_argument("--anchor-tag", default=None, help="e.g. pca512, pacmap128")
    ap.add_argument("--per-cluster", type=int, default=None,
                    help="cap members per anchor cluster (default: ALL — co-association "
                         "is O(m) per labeling, so no subsampling is needed)")
    ap.add_argument("--include-seeds", action="store_true",
                    help="also include all seeds at the reference config as methods")
    ap.add_argument("--no-paradigms", action="store_true",
                    help="exclude the HDBSCAN/soft-mixture paradigms (Leiden x DR x seed only)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run(anchor_variant=args.anchor_variant, anchor_tag=args.anchor_tag,
        per_cluster=args.per_cluster, include_seeds=args.include_seeds,
        include_paradigms=not args.no_paradigms, seed=args.seed)
