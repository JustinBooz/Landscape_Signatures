#!/usr/bin/env python
"""Attach frozen STL visual-feature scores to the fixed 7B community map.

This is a descriptive, checkpointed join.  It does not fit a model, change the
frozen STL evidence, gate a feature, or promote a 7B community to a landscape
signature.  Community concentration is reported separately on the six explicit
spatial/strict masks carried by the frozen pool.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "graph_pipeline/outputs_v2_7b/stl_visual_features_20260923"
OUT = REPO / "graph_pipeline/outputs_v2_7b/stl_visual_features_community_attachment_20260923"
LABELS = REPO / "graph_pipeline/outputs_v2_7b/leiden_native4096_k100_snn_jaccard_res100_seed0.npy"
CLUSTERS = REPO / "graph_pipeline/outputs_v2_7b/cluster_map_7b/clusters.parquet"
CELLS = REPO / "graph_pipeline/outputs_v2_7b/cluster_map_7b/cells.parquet"
PROFILES = REPO / "graph_pipeline/outputs_v2_7b/graded_concordance_profiles.parquet"

SPLITS = (
    "spatial_discovery", "spatial_validation", "spatial_test",
    "strict_discovery", "strict_validation", "strict_test",
)

CLUSTER_COLUMNS = [
    "cluster_id", "cluster_size", "row_fraction", "seed_stability",
    "graph_stability", "resolution_stability", "hdbscan_best_jaccard",
    "nuisance_confounded", "nuisance_worst_field", "vjepa2_source_cross",
    "vjepa2_source_gap", "vjepa2_camera_type_cross", "vjepa2_camera_type_gap",
    "vjepa2_fov_binned_cross", "vjepa2_fov_binned_gap",
    "vjepa2_partition_coassociation",
]

PROFILE_COLUMNS = [
    "cluster_id", "consensus_comparable", "spatial_coherence_score",
    "geodata_purity_score", "negative_control_qvalue",
]

CELL_COLUMNS = [
    "cell_id", "community_entropy_normalized", "top1_cluster_id", "top1_share",
    "vjepa2_source_cross_cell", "vjepa2_source_gap_cell",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(8 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def identity(path: Path) -> dict:
    st = path.stat()
    return {"path": str(path.resolve()), "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns, "sha256": sha256(path)}


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return float("nan")
    v, w = values[ok], weights[ok]
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    return float(v[np.searchsorted(np.cumsum(w), q * w.sum(), side="left")])


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return float("nan"), 0.0
    return float(np.average(values[ok], weights=weights[ok])), float(weights[ok].sum())


def known_answer() -> None:
    v = np.array([0.0, 1.0, 2.0, 3.0])
    w = np.ones(4)
    assert weighted_quantile(v, w, 0.5) == 1.0
    mean, coverage = weighted_mean(np.array([1.0, np.nan, 3.0]), np.array([1.0, 7.0, 1.0]))
    assert mean == 2.0 and coverage == 2.0


def role(family: str) -> str:
    return {
        "F3": "shared-frame to 7B community; descriptive",
        "FD": "within-DINO frame to 7B community; descriptive",
        "D64": "native-7B axis to same-representation community; descriptive",
        "scene_atom": "native-7B scene atom to same-representation community; descriptive",
        "region_atom": "ViT-L region atom to 7B community; within-family descriptive",
    }[family]


def summarize_profile(
    score: np.ndarray,
    raw_value: np.ndarray,
    mask: np.ndarray,
    effective_cluster: np.ndarray,
    weight: np.ndarray,
    family: str,
    cluster_qual: pd.DataFrame,
) -> tuple[dict, list[dict]]:
    use = mask & np.isfinite(score) & np.isfinite(weight) & (weight > 0)
    eff = use & (effective_cluster >= 0)
    frag = use & (effective_cluster < 0)
    used_weight = float(weight[use].sum())
    fragment_weight = float(weight[frag].sum())

    if family in ("scene_atom", "region_atom"):
        pole = use & (raw_value > 0)
        threshold = 0.0
        pole_rule = "activation > 0"
    else:
        threshold = weighted_quantile(score[use], weight[use], 0.9)
        pole = use & (score >= threshold)
        pole_rule = "oriented score >= split weighted q90"

    pole_weight = float(weight[pole].sum())
    pole_frag_weight = float(weight[pole & (effective_cluster < 0)].sum())
    pole_eff = pole & (effective_cluster >= 0)

    ids = effective_cluster[eff]
    unique, inv = np.unique(ids, return_inverse=True)
    group_weight = np.bincount(inv, weights=weight[eff], minlength=len(unique))
    group_score = np.bincount(inv, weights=weight[eff] * score[eff], minlength=len(unique))
    group_mean = np.divide(group_score, group_weight, out=np.full(len(unique), np.nan), where=group_weight > 0)
    grand = float(np.average(score[eff], weights=weight[eff])) if eff.any() else float("nan")
    total_ss = float(np.sum(weight[eff] * (score[eff] - grand) ** 2)) if eff.any() else 0.0
    between_ss = float(np.sum(group_weight * (group_mean - grand) ** 2)) if eff.any() else 0.0
    eta2 = between_ss / total_ss if total_ss > 0 else float("nan")

    pids = effective_cluster[pole_eff]
    if len(pids):
        pu, pinv = np.unique(pids, return_inverse=True)
        pweight = np.bincount(pinv, weights=weight[pole_eff], minlength=len(pu))
    else:
        pu, pweight = np.empty(0, np.int64), np.empty(0, float)
    pole_eff_weight = float(pweight.sum())
    pshare = pweight / pole_eff_weight if pole_eff_weight > 0 else pweight
    base_lookup = pd.Series(group_weight / group_weight.sum(), index=unique) if group_weight.sum() else pd.Series(dtype=float)
    base_share = base_lookup.reindex(pu).fillna(0).to_numpy(float)
    lift = np.divide(pshare, base_share, out=np.full(len(pshare), np.nan), where=base_share > 0)
    entropy = float(-np.sum(pshare * np.log(pshare)) / math.log(len(pshare))) if len(pshare) > 1 else (0.0 if len(pshare) == 1 else float("nan"))
    hhi = float(np.sum(pshare ** 2)) if len(pshare) else float("nan")

    q = cluster_qual.reindex(pu)
    support_cross, support_coverage = weighted_mean(q["vjepa2_source_cross"].to_numpy(float), pweight)
    support_gap, gap_coverage = weighted_mean(q["vjepa2_source_gap"].to_numpy(float), pweight)
    nuisance = q["nuisance_confounded"].fillna(False).to_numpy(bool)
    nuisance_share = float(pweight[nuisance].sum() / pole_eff_weight) if pole_eff_weight > 0 else float("nan")

    order = np.lexsort((pu, -pweight)) if len(pu) else np.empty(0, int)
    top_rows = []
    for rank, j in enumerate(order[:10], 1):
        cid = int(pu[j])
        qr = cluster_qual.loc[cid]
        top_rows.append({
            "rank": rank, "cluster_id": cid, "pole_weight": float(pweight[j]),
            "pole_share_effective": float(pshare[j]), "split_baseline_share": float(base_share[j]),
            "lift_vs_split_baseline": float(lift[j]),
            "mean_oriented_score": float(group_mean[np.searchsorted(unique, cid)]),
            "cluster_row_fraction_full_corpus": float(qr.row_fraction),
            "seed_stability": float(qr.seed_stability), "graph_stability": float(qr.graph_stability),
            "resolution_stability": float(qr.resolution_stability),
            "hdbscan_best_jaccard": float(qr.hdbscan_best_jaccard),
            "nuisance_confounded": bool(qr.nuisance_confounded),
            "nuisance_worst_field": qr.nuisance_worst_field,
            "vjepa2_source_cross": float(qr.vjepa2_source_cross) if pd.notna(qr.vjepa2_source_cross) else np.nan,
            "vjepa2_source_gap": float(qr.vjepa2_source_gap) if pd.notna(qr.vjepa2_source_gap) else np.nan,
        })

    summary = {
        "n_rows": int(use.sum()), "row_weight": used_weight,
        "n_fragment_rows": int(frag.sum()),
        "fragment_weight_share": fragment_weight / used_weight if used_weight else np.nan,
        "n_effective_clusters": int(len(unique)), "between_cluster_eta2": eta2,
        "pole_rule": pole_rule, "pole_threshold": threshold,
        "pole_n_rows": int(pole.sum()), "pole_weight": pole_weight,
        "pole_fragment_weight_share": pole_frag_weight / pole_weight if pole_weight else np.nan,
        "pole_n_effective_clusters": int(len(pu)), "pole_entropy_normalized": entropy,
        "pole_hhi": hhi, "pole_top1_share_effective": float(pshare[order[0]]) if len(order) else np.nan,
        "pole_vjepa2_source_cross": support_cross,
        "pole_vjepa2_source_cross_coverage": support_coverage / pole_eff_weight if pole_eff_weight else 0.0,
        "pole_vjepa2_source_gap": support_gap,
        "pole_vjepa2_source_gap_coverage": gap_coverage / pole_eff_weight if pole_eff_weight else 0.0,
        "pole_nuisance_confounded_share": nuisance_share,
    }
    for n in range(3):
        summary[f"top{n + 1}_cluster_id"] = int(pu[order[n]]) if len(order) > n else -1
        summary[f"top{n + 1}_cluster_share"] = float(pshare[order[n]]) if len(order) > n else np.nan
        summary[f"top{n + 1}_cluster_lift"] = float(lift[order[n]]) if len(order) > n else np.nan
    return summary, top_rows


def main() -> None:
    known_answer()
    inputs = [
        SOURCE / "pool.parquet", SOURCE / "evidence.parquet", SOURCE / "selected_features.npz",
        SOURCE / "features.json", SOURCE / "prepare.done.json", SOURCE / "score.done.json",
        SOURCE / "analyze.done.json", LABELS, CLUSTERS, CELLS, PROFILES, Path(__file__),
    ]
    fingerprints = {str(p.relative_to(REPO)): identity(p) for p in inputs}
    key = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    summary_path = OUT / "summary.json"
    if summary_path.exists():
        old = json.loads(summary_path.read_text())
        expected = [OUT / n for n in ("rows.parquet", "feature_split_community.parquet",
                                      "feature_top_communities.parquet", "evidence_community.parquet",
                                      "report.md")]
        if old.get("key") == key and all(p.exists() for p in expected):
            print(f"[community-attachment] checkpoint current; skip -> {OUT}")
            return

    OUT.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(SOURCE / "pool.parquet")
    evidence = pd.read_parquet(SOURCE / "evidence.parquet")
    with np.load(SOURCE / "selected_features.npz", allow_pickle=False) as z:
        values = z["features"].astype(np.float64)
        feature_indices = z["feature_indices"].astype(np.int64)
        scales = z["scale"].astype(np.float64)
    if values.shape != (len(pool), len(feature_indices)) or len(set(feature_indices.tolist())) != len(feature_indices):
        raise RuntimeError("selected feature matrix identity/shape failure")
    pos = {int(v): i for i, v in enumerate(feature_indices)}
    if not evidence.feature.isin(pos).all():
        raise RuntimeError("evidence refers to an absent selected feature")

    clusters = pd.read_parquet(CLUSTERS, columns=CLUSTER_COLUMNS)
    profiles = pd.read_parquet(PROFILES, columns=PROFILE_COLUMNS)
    if clusters.cluster_id.duplicated().any() or profiles.cluster_id.duplicated().any():
        raise RuntimeError("duplicate community qualification row")
    cluster_qual = clusters.merge(profiles, on="cluster_id", how="left", validate="one_to_one").set_index("cluster_id")
    raw_labels = np.load(LABELS, mmap_mode="r")[pool.native_7b_row.to_numpy(np.int64)].astype(np.int64)
    effective = np.isin(raw_labels, cluster_qual.index.to_numpy(np.int64))
    effective_cluster = np.where(effective, raw_labels, -1)

    rows = pool.copy()
    rows["raw_7b_cluster_id"] = raw_labels
    rows["cluster_id"] = effective_cluster
    rows["cluster_fragment"] = ~effective
    prefixed = cluster_qual.add_prefix("cluster_").reset_index()
    rows = rows.merge(prefixed, on="cluster_id", how="left", validate="many_to_one")
    cell = pd.read_parquet(CELLS, columns=CELL_COLUMNS).rename(columns={
        "cell_id": "adaptive_cell", "community_entropy_normalized": "cell_community_entropy_normalized",
        "top1_cluster_id": "cell_top1_cluster_id", "top1_share": "cell_top1_cluster_share",
        "vjepa2_source_cross_cell": "cell_vjepa2_source_cross",
        "vjepa2_source_gap_cell": "cell_vjepa2_source_gap",
    })
    rows = rows.merge(cell, on="adaptive_cell", how="left", validate="many_to_one")
    if rows.cell_community_entropy_normalized.isna().any():
        raise RuntimeError("pool row absent from registered adaptive-cell attachment")

    weight = pool.scene_weight.to_numpy(float)
    feature_meta = evidence[["feature", "feature_id", "family", "axis_or_atom_index"]].drop_duplicates()
    if feature_meta.feature.duplicated().any():
        raise RuntimeError("feature id/family metadata conflict")
    meta_by_feature = feature_meta.set_index("feature")
    pairs = evidence[["feature", "discovery_sign"]].drop_duplicates().sort_values(["feature", "discovery_sign"])
    summary_rows, top_rows = [], []
    for pair in pairs.itertuples(index=False):
        feature, sign = int(pair.feature), int(pair.discovery_sign)
        j = pos[feature]
        family = str(meta_by_feature.loc[feature, "family"])
        raw = values[:, j]
        scale = float(scales[j])
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError(f"invalid frozen discovery scale for feature {feature}")
        oriented = sign * raw / scale
        base = {
            "feature": feature, "feature_id": str(meta_by_feature.loc[feature, "feature_id"]),
            "family": family, "axis_or_atom_index": int(meta_by_feature.loc[feature, "axis_or_atom_index"]),
            "discovery_sign": sign, "discovery_scale": scale,
            "community_association_role": role(family),
        }
        for split in SPLITS:
            mask = pool[split].to_numpy(bool)
            stats, leaders = summarize_profile(oriented, raw, mask, effective_cluster, weight,
                                                family, cluster_qual)
            summary_rows.append({**base, "split": split, **stats})
            top_rows.extend({**base, "split": split, **leader} for leader in leaders)

    split_table = pd.DataFrame(summary_rows)
    top_table = pd.DataFrame(top_rows)
    if len(split_table) != len(pairs) * len(SPLITS):
        raise RuntimeError("feature/split cross-product incomplete")

    attach = evidence.copy()
    keep = [
        "feature", "discovery_sign", "between_cluster_eta2", "fragment_weight_share",
        "pole_n_rows", "pole_weight", "pole_fragment_weight_share", "pole_n_effective_clusters",
        "pole_entropy_normalized", "pole_hhi", "pole_top1_share_effective",
        "pole_vjepa2_source_cross", "pole_vjepa2_source_cross_coverage",
        "pole_vjepa2_source_gap", "pole_vjepa2_source_gap_coverage",
        "pole_nuisance_confounded_share", "top1_cluster_id", "top1_cluster_share",
        "top1_cluster_lift", "top2_cluster_id", "top2_cluster_share", "top2_cluster_lift",
        "top3_cluster_id", "top3_cluster_share", "top3_cluster_lift",
    ]
    for split in ("spatial_test", "strict_test"):
        part = split_table[split_table.split == split][keep].copy()
        part = part.rename(columns={c: f"community_{split}_{c}" for c in keep if c not in ("feature", "discovery_sign")})
        attach = attach.merge(part, on=["feature", "discovery_sign"], how="left", validate="many_to_one")
    if attach.filter(like="community_spatial_test_").isna().all(axis=1).any():
        raise RuntimeError("evidence row missing community attachment")

    atomic_parquet(OUT / "rows.parquet", rows)
    atomic_parquet(OUT / "feature_split_community.parquet", split_table)
    atomic_parquet(OUT / "feature_top_communities.parquet", top_table)
    atomic_parquet(OUT / "evidence_community.parquet", attach)

    family_stats = []
    for split in ("spatial_test", "strict_test"):
        sub = split_table[split_table.split == split]
        for family, g in sub.groupby("family", sort=True):
            family_stats.append({
                "split": split, "family": family, "n_feature_poles": int(len(g)),
                "eta2_median": float(g.between_cluster_eta2.median()),
                "eta2_q10": float(g.between_cluster_eta2.quantile(0.1)),
                "eta2_q90": float(g.between_cluster_eta2.quantile(0.9)),
                "pole_top1_share_median": float(g.pole_top1_share_effective.median()),
                "pole_effective_clusters_median": float(g.pole_n_effective_clusters.median()),
                "pole_fragment_share_median": float(g.pole_fragment_weight_share.median()),
                "pole_vjepa2_cross_median": float(g.pole_vjepa2_source_cross.median()),
                "pole_vjepa2_gap_median": float(g.pole_vjepa2_source_gap.median()),
            })
    result = {
        "status": "COMPLETE", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "key": key, "scope": "bounded descriptive join; no fitting, gating, significance or naming claim",
        "source_generation": str(SOURCE.resolve()), "n_rows": int(len(rows)),
        "n_effective_rows": int(effective.sum()), "n_fragment_rows": int((~effective).sum()),
        "n_effective_clusters_represented": int(pd.Series(effective_cluster[effective]).nunique()),
        "n_evidence_rows": int(len(evidence)), "n_unique_features": int(evidence.feature.nunique()),
        "n_feature_poles": int(len(pairs)), "n_splits": len(SPLITS),
        "family_stats": family_stats, "inputs": fingerprints,
        "outputs": {n: str((OUT / n).resolve()) for n in (
            "rows.parquet", "feature_split_community.parquet",
            "feature_top_communities.parquet", "evidence_community.parquet", "report.md")},
        "interpretation_boundary": [
            "7B axes/scene atoms and 7B communities share the same representation; association is descriptive",
            "ViT-L region atoms are a within-DINO-family comparison",
            "F3 is the shared-frame comparison; V-JEPA2 fields qualify rather than gate community concentration",
            "explicit spatial/strict masks are used; the legacy fold field is never treated as an independent group",
            "sub-floor community rows remain explicit fragments",
        ],
    }

    stats_frame = pd.DataFrame(family_stats)
    lines = [
        "# STL visual features × 7B communities", "",
        "This companion attaches the frozen STL visual-feature evidence to the fixed 7B community map.",
        "It is descriptive: no model is fitted, no feature or community is gated, and the frozen source receipts are unchanged.", "",
        f"Rows: **{len(rows):,}**; effective-community rows: **{int(effective.sum()):,}**; explicit fragments: **{int((~effective).sum()):,}**.",
        f"Evidence: **{len(evidence):,} associations**, **{evidence.feature.nunique():,} unique features**, **{len(pairs):,} signed feature poles** over the six frozen masks.", "",
        "## Test-mask descriptive medians", "",
        "| mask | family | signed poles | between-community eta² | top-pole largest-community share | top-pole effective communities | V-JEPA2 cross-source | V-JEPA2 source gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in stats_frame.itertuples(index=False):
        lines.append(f"| {r.split} | {r.family} | {r.n_feature_poles} | {r.eta2_median:.3f} | "
                     f"{r.pole_top1_share_median:.3f} | {r.pole_effective_clusters_median:.0f} | "
                     f"{r.pole_vjepa2_cross_median:.3f} | {r.pole_vjepa2_gap_median:.3f} |")
    lines += [
        "", "For axes, a pole is the sign-oriented weighted top decile within that explicit mask. For nonnegative atoms,",
        "the pole is activation greater than zero. Community shares use scene weights; lift is relative to the same mask's",
        "effective-community composition. V-JEPA2 annotations are pole-mass-weighted over the implicated 7B communities.", "",
        "The community association does not validate a landscape name or prove a discrete type. Native 7B features share",
        "the clustering representation; ViT-L region atoms are within-family evidence. The independent-family fields remain",
        "graded qualifications, and fragments are retained rather than reassigned.", "",
    ]
    (OUT / "report.md").write_text("\n".join(lines))
    atomic_json(summary_path, result)
    print(f"[community-attachment] COMPLETE -> {OUT}")


if __name__ == "__main__":
    main()
