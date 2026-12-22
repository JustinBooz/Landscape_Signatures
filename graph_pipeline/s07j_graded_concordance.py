#!/usr/bin/env python3
"""s07j: graded clustering concordance and source-stratified replication.

This is a characterization instrument. It does not alter any gate or emit a
candidate-signature count. See v2/graded_clustering_concordance_prereg.md.

Production requires a current known-answer certification marker. The full-data
calculation uses contingency counts only; it never forms a pair matrix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import config  # noqa: E402
import rigor  # noqa: E402


SPEC_PATH = REPO / "v2" / "graded_clustering_concordance_prereg.md"
CERT_DIR = REPO / "v2" / "graded_concordance_battery"
CERT_PATH = CERT_DIR / "CERTIFIED.marker"
SOURCE_FIELDS = ("source", "camera_type", "crop_version", "fov_binned")
THRESHOLDS = np.round(np.linspace(0.0, 1.0, 21), 2)
ONE_DIRECTIONAL_VARIANTS = {"aim_v2"}


def _sha256(path: os.PathLike | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _choose2_sum(counts: np.ndarray) -> int:
    c = np.asarray(counts, dtype=np.int64)
    return int(np.sum(c * (c - 1) // 2, dtype=np.int64))


def stratified_pair_coassociation(strata, comparison) -> dict:
    """Exact within/cross-stratum co-association from contingency counts."""
    s = np.asarray(strata)
    lab = np.asarray(comparison)
    if s.ndim != 1 or lab.ndim != 1 or len(s) != len(lab):
        raise ValueError("strata and comparison must be equal-length 1D arrays")
    n = len(s)
    if n < 2:
        return {
            "within_coassociation": math.nan,
            "cross_coassociation": math.nan,
            "capture_separation_gap": math.nan,
            "within_numerator": 0,
            "within_denominator": 0,
            "cross_numerator": 0,
            "cross_denominator": 0,
            "cross_pair_fraction": math.nan,
            "n_strata": int(n),
            "n_comparison_labels": int(n),
        }

    _, s_inv, s_counts = np.unique(s, return_inverse=True, return_counts=True)
    _, l_inv, l_counts = np.unique(lab, return_inverse=True, return_counts=True)
    n_lab = len(l_counts)
    pair_codes = s_inv.astype(np.int64) * n_lab + l_inv.astype(np.int64)
    _, pair_counts = np.unique(pair_codes, return_counts=True)

    within_num = _choose2_sum(pair_counts)
    within_den = _choose2_sum(s_counts)
    total_same = _choose2_sum(l_counts)
    total_pairs = n * (n - 1) // 2
    cross_num = total_same - within_num
    cross_den = total_pairs - within_den
    within = within_num / within_den if within_den else math.nan
    cross = cross_num / cross_den if cross_den else math.nan
    gap = within - cross if np.isfinite(within) and np.isfinite(cross) else math.nan
    return {
        "within_coassociation": float(within),
        "cross_coassociation": float(cross),
        "capture_separation_gap": float(gap),
        "within_numerator": int(within_num),
        "within_denominator": int(within_den),
        "cross_numerator": int(cross_num),
        "cross_denominator": int(cross_den),
        "cross_pair_fraction": float(cross_den / total_pairs) if total_pairs else math.nan,
        "n_strata": int(len(s_counts)),
        "n_comparison_labels": int(n_lab),
    }


def _explicit_pair_coassociation(strata, comparison) -> dict:
    """Slow reference used only by the certification battery."""
    s = np.asarray(strata)
    lab = np.asarray(comparison)
    wn = wd = cn = cd = 0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            same_s = s[i] == s[j]
            same_l = lab[i] == lab[j]
            if same_s:
                wd += 1
                wn += int(same_l)
            else:
                cd += 1
                cn += int(same_l)
    w = wn / wd if wd else math.nan
    c = cn / cd if cd else math.nan
    return {
        "within_coassociation": w,
        "cross_coassociation": c,
        "capture_separation_gap": w - c if np.isfinite(w) and np.isfinite(c) else math.nan,
        "within_numerator": wn,
        "within_denominator": wd,
        "cross_numerator": cn,
        "cross_denominator": cd,
    }


def threshold_curves(profile: pd.DataFrame, directions: dict[str, str]) -> pd.DataFrame:
    """Threshold coverage with separate community and row denominators."""
    rows = []
    weights = pd.to_numeric(profile["cluster_size"], errors="coerce").to_numpy(float)
    for metric, direction in directions.items():
        if metric not in profile.columns:
            continue
        values = pd.to_numeric(profile[metric], errors="coerce").to_numpy(float)
        valid = np.isfinite(values) & np.isfinite(weights) & (weights >= 0)
        n_valid = int(valid.sum())
        row_den = float(weights[valid].sum())
        for threshold in THRESHOLDS:
            passed = valid & ((values <= threshold) if direction == "le" else (values >= threshold))
            n_pass = int(passed.sum())
            row_pass = float(weights[passed].sum())
            rows.append({
                "metric": metric,
                "direction": direction,
                "threshold": float(threshold),
                "n_communities_valid": n_valid,
                "n_communities_missing": int(len(profile) - n_valid),
                "n_communities_pass": n_pass,
                "community_share": float(n_pass / n_valid) if n_valid else math.nan,
                "n_rows_valid": int(row_den),
                "n_rows_pass": int(row_pass),
                "row_share": float(row_pass / row_den) if row_den else math.nan,
            })
    return pd.DataFrame(rows)


def _assert_close_or_nan(a, b, name="value"):
    if np.isnan(a) and np.isnan(b):
        return
    if not np.isclose(a, b, atol=1e-12, rtol=0):
        raise AssertionError(f"{name}: {a!r} != {b!r}")


def certify() -> None:
    tests = []

    got = stratified_pair_coassociation([0, 0, 1, 1], [7, 7, 7, 7])
    _assert_close_or_nan(got["within_coassociation"], 1.0, "shared/within")
    _assert_close_or_nan(got["cross_coassociation"], 1.0, "shared/cross")
    tests.append("shared labeling across strata")

    got = stratified_pair_coassociation([0, 0, 1, 1], [0, 0, 1, 1])
    _assert_close_or_nan(got["within_coassociation"], 1.0, "source/within")
    _assert_close_or_nan(got["cross_coassociation"], 0.0, "source/cross")
    tests.append("labeling equal to source")

    s = np.array([0, 1, 0, 1, 0, 1])
    lab = np.array([0, 0, 1, 1, 0, 1])
    fast = stratified_pair_coassociation(s, lab)
    slow = _explicit_pair_coassociation(s, lab)
    for key in slow:
        _assert_close_or_nan(fast[key], slow[key], f"alternating/{key}")
    tests.append("independently alternating exact enumeration")

    got = stratified_pair_coassociation([0, 0, 0, 0], [0, 0, 1, 1])
    if not np.isfinite(got["within_coassociation"]) or not np.isnan(got["cross_coassociation"]):
        raise AssertionError("one-stratum NaN contract failed")
    tests.append("one-stratum NaN contract")

    rng = np.random.default_rng(20260922)
    for trial in range(200):
        n = int(rng.integers(2, 22))
        s = rng.integers(0, int(rng.integers(1, 6)), size=n)
        lab = rng.integers(-2, int(rng.integers(1, 8)), size=n)
        fast = stratified_pair_coassociation(s, lab)
        slow = _explicit_pair_coassociation(s, lab)
        for key in slow:
            _assert_close_or_nan(fast[key], slow[key], f"random-{trial}/{key}")
    tests.append("200 randomized exact enumerations")

    planted = pd.DataFrame({"cluster_size": [1, 3, 6], "m": [0.1, 0.5, np.nan]})
    curve = threshold_curves(planted, {"m": "ge"})
    row = curve.loc[np.isclose(curve["threshold"], 0.5)].iloc[0]
    if (int(row.n_communities_valid), int(row.n_communities_pass), int(row.n_rows_valid),
            int(row.n_rows_pass)) != (2, 1, 4, 3):
        raise AssertionError(f"threshold curve planted counts failed: {row.to_dict()}")
    _assert_close_or_nan(float(row.community_share), 0.5, "curve/community")
    _assert_close_or_nan(float(row.row_share), 0.75, "curve/row")
    tests.append("planted threshold curve")

    CERT_DIR.mkdir(parents=True, exist_ok=True)
    marker = {
        "status": "CERTIFIED",
        "certified_utc": datetime.now(timezone.utc).isoformat(),
        "module": str(Path(__file__).resolve()),
        "module_sha256": _sha256(__file__),
        "registration": str(SPEC_PATH.resolve()),
        "registration_sha256": _sha256(SPEC_PATH),
        "tests": tests,
    }
    CERT_PATH.write_text(json.dumps(marker, indent=2) + "\n")
    print(f"[s07j] CERTIFIED {len(tests)} known-answer groups -> {CERT_PATH}")


def _verify_certification() -> dict:
    if not CERT_PATH.exists():
        raise RuntimeError(f"missing certification marker {CERT_PATH}; run --certify first")
    marker = json.loads(CERT_PATH.read_text())
    if marker.get("status") != "CERTIFIED":
        raise RuntimeError(f"invalid certification status in {CERT_PATH}")
    expected = {"module_sha256": _sha256(__file__), "registration_sha256": _sha256(SPEC_PATH)}
    for key, value in expected.items():
        if marker.get(key) != value:
            raise RuntimeError(f"stale certification marker: {key} changed; run --certify again")
    return marker


def _require(path: os.PathLike | str, label: str | None = None) -> str:
    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing required {label or 'input'}: {path}")
    return path


def _file_fingerprint(path: os.PathLike | str) -> dict:
    path = os.path.abspath(path)
    st = os.stat(path)
    out = {"path": path, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    if st.st_size <= 16 * 1024 * 1024:
        out["sha256"] = _sha256(path)
    return out


def _fingerprints_current(fingerprints: dict) -> bool:
    if not fingerprints:
        return False
    for fp in fingerprints.values():
        path = fp.get("path")
        if not path or not os.path.exists(path):
            return False
        st = os.stat(path)
        if int(st.st_size) != fp.get("size") or int(st.st_mtime_ns) != fp.get("mtime_ns"):
            return False
        if fp.get("sha256") and _sha256(path) != fp["sha256"]:
            return False
    return True


def _reference_labelings() -> dict[str, dict]:
    rs = f"{config.REF_RES:.2f}".replace(".", "")
    pat = re.compile(
        rf"^leiden_(native\d+)_k{config.REF_K}_{config.REF_GRAPH}_res{rs}_seed{config.REF_SEED}\.npy$")
    out = {}
    for variant, directory in config.all_variant_output_dirs().items():
        hits = []
        for path in Path(directory).glob("leiden_native*_k100_snn_jaccard_res100_seed0.npy"):
            m = pat.match(path.name)
            if m:
                hits.append((m.group(1), str(path)))
        if len(hits) != 1:
            raise RuntimeError(f"expected one native reference labeling for {variant}, found {hits}")
        tag, path = hits[0]
        out[variant] = {"variant": variant, "tag": tag,
                        "key": f"{variant}:{tag}:s{config.REF_SEED}", "path": path}
    return out


def _load_rowmap(path: str, variants: list[str], n: int) -> tuple[dict[str, np.ndarray], dict]:
    pf = pq.ParquetFile(path)
    meta = {k.decode(): v.decode() for k, v in (pf.metadata.metadata or {}).items()}
    active_ms = config.V2_MILESTONE or "M1"
    if meta.get("rowmap_milestone") != active_ms:
        raise RuntimeError(
            f"rowmap milestone {meta.get('rowmap_milestone')!r} != active {active_ms!r}: {path}")
    if int(meta.get("rowmap_n_rows", -1)) != n:
        raise RuntimeError(f"rowmap metadata N != anchor N ({meta.get('rowmap_n_rows')} != {n})")
    cols = [f"global_index_{v}" for v in variants]
    names = pf.schema_arrow.names
    missing = [c for c in cols + ["confident"] if c not in names]
    if missing:
        raise RuntimeError(f"rowmap lacks required columns {missing}")
    table = pq.read_table(path, columns=cols + ["confident"])
    confident = table["confident"].combine_chunks().to_numpy(zero_copy_only=False)
    if len(confident) != n or not bool(np.all(confident)):
        raise RuntimeError("rowmap must have full confident coverage")
    mappings = {}
    for variant, col in zip(variants, cols):
        pos = table[col].combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if len(pos) != n or int(pos.min()) != 0 or int(pos.max()) != n - 1:
            raise RuntimeError(f"rowmap positional range invalid for {variant}")
        seen = np.zeros(n, dtype=bool)
        seen[pos] = True
        if int(seen.sum()) != n:
            raise RuntimeError(f"rowmap positions are not a permutation for {variant}")
        mappings[variant] = pos
    return mappings, meta


def _manifest_codes(path: str, n: int) -> tuple[dict[str, np.ndarray], dict]:
    names = pq.ParquetFile(path).schema_arrow.names
    required = ["source", "camera_type", "crop_version", "fov"]
    missing = [c for c in required if c not in names]
    if missing:
        raise RuntimeError(f"manifest lacks registered nuisance fields {missing}")
    df = pd.read_parquet(path, columns=required)
    if len(df) != n:
        raise RuntimeError(f"manifest N {len(df)} != labels N {n}")
    df["fov_binned"] = config.bin_fov(pd.to_numeric(df["fov"], errors="coerce").to_numpy())
    codes = {}
    levels = {}
    for field in SOURCE_FIELDS:
        values = df[field].astype("string").fillna("missing")
        code, unique = pd.factorize(values, sort=True, use_na_sentinel=False)
        codes[field] = code.astype(np.int32, copy=False)
        levels[field] = [str(x) for x in unique.tolist()]
    return codes, levels


def _validate_effective_family(labels: np.ndarray, summary: pd.DataFrame, min_size: int):
    keep, ids, inv, dropped = rigor.effective_partition(labels, min_size=min_size)
    counts = np.bincount(inv, minlength=len(ids)).astype(np.int64)
    s = summary.sort_values("cluster_id")
    if not np.array_equal(ids.astype(np.int64), s["cluster_id"].to_numpy(np.int64)):
        raise RuntimeError("effective community ids do not match cluster_signatures_summary")
    if not np.array_equal(counts, s["cluster_size"].to_numpy(np.int64)):
        raise RuntimeError("effective community sizes do not match cluster_signatures_summary")
    return keep, ids, inv, counts, dropped


def _merge_profiles(summary: pd.DataFrame, cross: pd.DataFrame,
                    paradigm: pd.DataFrame, nuisance: pd.DataFrame) -> pd.DataFrame:
    profile = summary.copy()
    sources = [
        cross.rename(columns={"anchor_cluster_id": "cluster_id", "anchor_size": "cross_anchor_size"}),
        paradigm,
        nuisance,
    ]
    for frame in sources:
        add = [c for c in frame.columns if c == "cluster_id" or c not in profile.columns]
        profile = profile.merge(frame[add], on="cluster_id", how="left", validate="one_to_one")
    return profile.sort_values("cluster_id").reset_index(drop=True)


def _curve_directions(profile: pd.DataFrame) -> dict[str, str]:
    ge = {
        "seed_stability", "k_stability", "graph_stability", "resolution_stability",
        "seed_stability_bidir", "k_stability_bidir", "graph_stability_bidir",
        "resolution_stability_bidir", "overall_cluster_confidence",
        "overall_cluster_confidence_bidir",
        "geodata_purity_score", "typology_purity", "consensus_co_association",
        "consensus_comparable", "consensus_leiden_cross_backbone", "consensus_density",
        "consensus_softmix", "mean_best_jaccard", "min_best_jaccard",
        "mean_bidirectional_stability", "mean_top_responsibility",
        "mean_self_responsibility", "hdbscan_best_jaccard",
    }
    le = {"hdbscan_noise_frac", "negative_control_pvalue", "negative_control_qvalue",
          "negative_control_qvalue_rawfamily"}
    directions = {c: "ge" for c in ge if c in profile.columns}
    directions.update({c: "le" for c in le if c in profile.columns})
    for c in profile.columns:
        if c.endswith(("_within_coassociation", "_cross_coassociation")):
            directions[c] = "ge"
        elif c.endswith("_binom_q"):
            directions[c] = "le"
    return dict(sorted(directions.items()))


def _atomic_parquet(df: pd.DataFrame, path: str) -> None:
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_json(obj: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=True)
        f.write("\n")
    os.replace(tmp, path)


def _weighted_mean(values, weights) -> float:
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights >= 0)
    return float(np.average(values[ok], weights=weights[ok])) if ok.any() and weights[ok].sum() else math.nan


def _metric_summary(profile: pd.DataFrame, metrics: list[str]) -> list[dict]:
    out = []
    w = profile["cluster_size"].to_numpy(float)
    for metric in metrics:
        if metric not in profile:
            continue
        v = pd.to_numeric(profile[metric], errors="coerce").to_numpy(float)
        ok = np.isfinite(v)
        if not ok.any():
            continue
        out.append({
            "metric": metric,
            "n_valid": int(ok.sum()),
            "community_mean": float(np.mean(v[ok])),
            "community_median": float(np.median(v[ok])),
            "community_p10": float(np.quantile(v[ok], 0.1)),
            "community_p90": float(np.quantile(v[ok], 0.9)),
            "row_weighted_mean": _weighted_mean(v, w),
        })
    return out


def _source_summary(profile: pd.DataFrame, axes: list[str]) -> list[dict]:
    rows = []
    w = profile["cluster_size"].to_numpy(float)
    for axis in axes:
        for field in SOURCE_FIELDS:
            prefix = f"{field}_{axis}"
            wc, cc, gap = (f"{prefix}_{x}" for x in
                           ("within_coassociation", "cross_coassociation", "capture_separation_gap"))
            if cc not in profile:
                continue
            cross = pd.to_numeric(profile[cc], errors="coerce").to_numpy(float)
            within = pd.to_numeric(profile[wc], errors="coerce").to_numpy(float)
            gaps = pd.to_numeric(profile[gap], errors="coerce").to_numpy(float)
            valid = np.isfinite(cross)
            rows.append({
                "axis": axis,
                "field": field,
                "n_communities_valid_cross": int(valid.sum()),
                "community_mean_within": float(np.nanmean(within)),
                "community_mean_cross": float(np.nanmean(cross)),
                "community_median_cross": float(np.nanmedian(cross)),
                "community_mean_gap": float(np.nanmean(gaps)),
                "row_weighted_mean_within": _weighted_mean(within, w),
                "row_weighted_mean_cross": _weighted_mean(cross, w),
                "row_weighted_mean_gap": _weighted_mean(gaps, w),
                "community_share_cross_ge_0_5": float(np.mean(cross[valid] >= 0.5)) if valid.any() else math.nan,
                "row_share_cross_ge_0_5": _weighted_mean((cross >= 0.5).astype(float),
                                                           np.where(valid, w, 0.0)),
            })
    return rows


def _source_method_summary(source: pd.DataFrame) -> list[dict]:
    rows = []
    for (axis, method, field), group in source.groupby(
            ["axis", "method_key", "nuisance_field"], sort=True):
        cross = group["cross_coassociation"].to_numpy(float)
        within = group["within_coassociation"].to_numpy(float)
        gap = group["capture_separation_gap"].to_numpy(float)
        weights = group["n_members"].to_numpy(float)
        valid = np.isfinite(cross)
        rows.append({
            "axis": axis,
            "method_key": method,
            "field": field,
            "n_communities_valid_cross": int(valid.sum()),
            "community_median_cross": float(np.nanmedian(cross)),
            "row_weighted_mean_within": _weighted_mean(within, weights),
            "row_weighted_mean_cross": _weighted_mean(cross, weights),
            "row_weighted_mean_gap": _weighted_mean(gap, weights),
            "row_share_cross_ge_0_5": _weighted_mean(
                (cross >= 0.5).astype(float), np.where(valid, weights, 0.0)),
        })
    return rows


def _selected_thresholds(curves: pd.DataFrame) -> list[dict]:
    metrics = [
        "seed_stability", "k_stability", "graph_stability", "resolution_stability",
        "hdbscan_best_jaccard", "hdbscan_noise_frac", "consensus_comparable",
        "consensus_leiden_cross_backbone", "mean_top_responsibility",
    ]
    rows = []
    for metric in metrics:
        hit = curves.loc[(curves["metric"] == metric) & np.isclose(curves["threshold"], 0.5)]
        if len(hit) and int(hit.iloc[0]["n_communities_valid"]) > 0:
            r = hit.iloc[0]
            rows.append({
                "metric": metric,
                "direction": r["direction"],
                "threshold": 0.5,
                "n_communities_valid": int(r["n_communities_valid"]),
                "n_communities_pass": int(r["n_communities_pass"]),
                "community_share": float(r["community_share"]),
                "row_share": float(r["row_share"]),
            })
    return rows


def _report_markdown(summary: dict) -> str:
    lines = [
        f"# Graded clustering concordance: {summary['variant']}", "",
        f"Generated {summary['generated_utc']}. Effective family: "
        f"**{summary['effective_family']['n_communities']:,} communities / "
        f"{summary['effective_family']['n_rows']:,} rows** at the registered "
        f"minimum size {summary['effective_family']['min_size']}. "
        "This is characterization, not a replacement signature gate.", "",
        "## Comparison methods", "",
        "| axis | method | reported AMI | metadata source |", "|---|---|---:|---|",
    ]
    for m in summary["methods"]:
        ami = "NA" if m.get("ami_vs_anchor") is None else f"{m['ami_vs_anchor']:.3f}"
        lines.append(f"| {m['axis']} | `{m['key']}` | {ami} | {m.get('ami_source', 'none')} |")
    lines += ["", "## Source-stratified recovery", "",
              "Cross is the fraction of pairs from different nuisance strata that stay together in the comparison labeling. "
              "Gap is within minus cross; positive values indicate capture-stratified recovery.", "",
              "| axis | field | valid K | median cross | row-weighted cross | row-weighted gap | row share cross ≥ 0.5 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in summary["source_stratified"]:
        lines.append(
            f"| {r['axis']} | {r['field']} | {r['n_communities_valid_cross']} | "
            f"{r['community_median_cross']:.3f} | {r['row_weighted_mean_cross']:.3f} | "
            f"{r['row_weighted_mean_gap']:.3f} | {r['row_share_cross_ge_0_5']:.1%} |")
    lines += ["", "### Peer and mixture breakdown for source", "",
              "| axis | comparison | valid K | median cross | row-weighted cross | row-weighted gap | row share cross ≥ 0.5 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in summary["source_method_summary"]:
        if r["field"] != "source":
            continue
        lines.append(
            f"| {r['axis']} | `{r['method_key']}` | {r['n_communities_valid_cross']} | "
            f"{r['community_median_cross']:.3f} | {r['row_weighted_mean_cross']:.3f} | "
            f"{r['row_weighted_mean_gap']:.3f} | {r['row_share_cross_ge_0_5']:.1%} |")
    lines += ["", "## Continuous components", "",
              "| metric | valid K | community median | community p10–p90 | row-weighted mean |",
              "|---|---:|---:|---:|---:|"]
    for r in summary["component_summary"]:
        lines.append(
            f"| `{r['metric']}` | {r['n_valid']} | {r['community_median']:.3f} | "
            f"{r['community_p10']:.3f}–{r['community_p90']:.3f} | {r['row_weighted_mean']:.3f} |")
    lines += ["", "### Coverage at 0.5", "",
              "| metric | rule | valid K | passing K | community share | row share |",
              "|---|---|---:|---:|---:|---:|"]
    for r in summary["selected_thresholds"]:
        rule = "≤" if r["direction"] == "le" else "≥"
        lines.append(
            f"| `{r['metric']}` | {rule} 0.5 | {r['n_communities_valid']} | "
            f"{r['n_communities_pass']} | {r['community_share']:.1%} | {r['row_share']:.1%} |")
    sens = summary.get("operating_point_sensitivity", {})
    if sens:
        op = sens.get("operating_point", {})
        lines += ["", "## Existing operating-point sensitivity", "",
                  f"The existing s07h operating point is ρ={op.get('rho')}, τ={op.get('tau')}, "
                  f"ν={op.get('nu')}, temperature={op.get('temperature')}; it yields "
                  f"{op.get('n_pass_at_operating_point')} strict cross-paradigm passers. "
                  "The complete free-threshold and temperature sweeps are preserved in the JSON summary."]
    lines += ["", "## Interpretation boundary", "",
              "These are fixed full-corpus partitions. Cross-source recovery shows whether a mode survives across capture strata; "
              "it is not leave-one-source-out reclustering. No values here change s07h, s14, or the recorded terminal count.", ""]
    return "\n".join(lines)


def _method_ami(method_key: str, active_methods: pd.DataFrame,
                reference: dict[str, dict]) -> tuple[float | None, str]:
    hit = active_methods.loc[active_methods["key"] == method_key, "ami_vs_anchor"]
    if len(hit):
        return float(hit.iloc[0]), "active s07e sidecar"
    partner = method_key.split(":", 1)[0]
    reverse_path = Path(config.all_variant_output_dirs()[partner]) / "cross_method_consensus_methods.parquet"
    if reverse_path.exists():
        rev = pd.read_parquet(reverse_path)
        anchor_key = reference[config.VARIANT]["key"]
        hit = rev.loc[rev["key"] == anchor_key, "ami_vs_anchor"]
        if len(hit):
            return float(hit.iloc[0]), "reverse-anchor s07e sidecar"
    return None, "unavailable"


def run(rowmap_path: str, min_size: int = 100, force: bool = False) -> dict:
    cert = _verify_certification()
    outputs = [config.graded_concordance_profiles_path(), config.graded_concordance_curves_path(),
               config.graded_concordance_source_methods_path(), config.graded_concordance_summary_path(),
               config.graded_concordance_report_path()]
    if not force and all(os.path.exists(p) for p in outputs):
        existing = json.load(open(config.graded_concordance_summary_path()))
        if (existing.get("module_sha256") == _sha256(__file__)
                and existing.get("registration_sha256") == _sha256(SPEC_PATH)
                and _fingerprints_current(existing.get("input_fingerprints", {}))):
            print(f"[s07j] checkpoint current for {config.VARIANT}; skip")
            return existing

    tag = config.active_reduction_tag()
    references = _reference_labelings()
    if config.VARIANT not in references or references[config.VARIANT]["tag"] != tag:
        raise RuntimeError(f"active reference mismatch: variant={config.VARIANT}, tag={tag}, refs={references}")

    in_paths = {
        "summary": _require(config.cluster_signatures_summary_path()),
        "cross_method": _require(config.cross_method_consensus_path()),
        "cross_methods": _require(str(Path(config.cross_method_consensus_path()).with_name(
            "cross_method_consensus_methods.parquet"))),
        "cross_paradigm": _require(config.cross_paradigm_path()),
        "nuisance": _require(config.nuisance_control_path()),
        "sensitivity": _require(config.cross_paradigm_path().replace(".parquet", "_sensitivity.json")),
        "manifest": _require(config.manifest_path()),
        "anchor_labels": _require(references[config.VARIANT]["path"]),
        "rowmap": _require(rowmap_path),
        "config": _require(HERE / "config.py"),
        "rigor": _require(HERE / "rigor.py"),
    }
    summary_df = pd.read_parquet(in_paths["summary"])
    # s14 preserves one row for every raw Leiden label so the rejected fragment
    # dust remains auditable; the registered profile is the >=100-row effective
    # family only. Filter before merging, then verify ids and sizes against the
    # pointwise array below.
    summary_df = summary_df.loc[
        pd.to_numeric(summary_df["cluster_size"], errors="coerce") >= min_size
    ].copy()
    cross_df = pd.read_parquet(in_paths["cross_method"])
    paradigm_df = pd.read_parquet(in_paths["cross_paradigm"])
    nuisance_df = pd.read_parquet(in_paths["nuisance"])
    active_methods = pd.read_parquet(in_paths["cross_methods"])
    profile = _merge_profiles(summary_df, cross_df, paradigm_df, nuisance_df)

    anchor = np.load(in_paths["anchor_labels"], mmap_mode="r")
    n = len(anchor)
    keep, ids, inv, counts, dropped = _validate_effective_family(anchor, profile, min_size)
    rowmap, rowmap_meta = _load_rowmap(rowmap_path, list(references), n)
    nuisance_codes, nuisance_levels = _manifest_codes(in_paths["manifest"], n)

    kept_pos = np.flatnonzero(keep)
    order = np.argsort(inv, kind="stable")
    sorted_pos = kept_pos[order]
    boundaries = np.concatenate(([0], np.cumsum(counts)))
    sorted_nuisance = {field: codes[sorted_pos] for field, codes in nuisance_codes.items()}
    del nuisance_codes, kept_pos, order, keep, inv

    method_specs = []
    for variant, rec in sorted(references.items()):
        if variant == config.VARIANT or variant in ONE_DIRECTIONAL_VARIANTS:
            continue
        ami, ami_source = _method_ami(rec["key"], active_methods, references)
        method_specs.append({**rec, "axis": "peer_leiden", "ami_vs_anchor": ami,
                             "ami_source": ami_source})

    soft_path = _require(config.softmix_pointwise_path(tag), "anchor soft-mixture pointwise labels")
    soft_names = pq.ParquetFile(soft_path).schema_arrow.names
    k_eff = len(ids)
    soft_cols = [f"vmf_K{k_eff}_label", f"gmm_K{k_eff}_label"]
    if any(c not in soft_names for c in soft_cols):
        raise RuntimeError(f"matched-K soft-mixture columns absent: need {soft_cols}, have {soft_names}")
    for col in soft_cols:
        key = f"{config.VARIANT}:softmix:{col[:-6]}"
        hit = active_methods.loc[active_methods["key"] == key, "ami_vs_anchor"]
        method_specs.append({"variant": config.VARIANT, "tag": tag, "key": key,
                             "path": soft_path, "column": col, "axis": "matched_softmix",
                             "ami_vs_anchor": float(hit.iloc[0]) if len(hit) else None,
                             "ami_source": "active s07e sidecar" if len(hit) else "unavailable"})

    source_rows = []
    anchor_pos = rowmap[config.VARIANT]
    for mi, method in enumerate(method_specs, start=1):
        print(f"[s07j] {config.VARIANT} method {mi}/{len(method_specs)}: {method['key']}", flush=True)
        if method["axis"] == "matched_softmix":
            table = pq.read_table(method["path"], columns=[method["column"]])
            aligned = table[method["column"]].combine_chunks().to_numpy(zero_copy_only=False)
            if len(aligned) != n:
                raise RuntimeError(f"softmix N mismatch for {method['key']}")
        else:
            partner = np.load(method["path"], mmap_mode="r")
            if len(partner) != n:
                raise RuntimeError(f"partner N mismatch for {method['key']}")
            aligned = np.empty(n, dtype=partner.dtype)
            aligned[anchor_pos] = partner[rowmap[method["variant"]]]
            del partner
        method_sorted = np.asarray(aligned[sorted_pos])
        del aligned
        for i, cid in enumerate(ids):
            lo, hi = int(boundaries[i]), int(boundaries[i + 1])
            labels_c = method_sorted[lo:hi]
            for field in SOURCE_FIELDS:
                stats = stratified_pair_coassociation(sorted_nuisance[field][lo:hi], labels_c)
                source_rows.append({
                    "anchor_variant": config.VARIANT,
                    "cluster_id": int(cid),
                    "n_members": int(hi - lo),
                    "axis": method["axis"],
                    "method_key": method["key"],
                    "method_variant": method["variant"],
                    "nuisance_field": field,
                    **stats,
                })
        del method_sorted

    source = pd.DataFrame(source_rows)
    axes = sorted(source["axis"].unique())
    for (axis, field), group in source.groupby(["axis", "nuisance_field"], sort=True):
        agg = group.groupby("cluster_id").agg(
            within_coassociation=("within_coassociation", "mean"),
            cross_coassociation=("cross_coassociation", "mean"),
            capture_separation_gap=("capture_separation_gap", "mean"),
            cross_pair_fraction=("cross_pair_fraction", "mean"),
            n_methods=("method_key", "nunique"),
        ).reset_index()
        prefix = f"{field}_{axis}"
        agg = agg.rename(columns={c: f"{prefix}_{c}" for c in agg.columns if c != "cluster_id"})
        profile = profile.merge(agg, on="cluster_id", how="left", validate="one_to_one")

    profile.insert(0, "anchor_variant", config.VARIANT)
    profile.insert(1, "anchor_tag", tag)
    profile["row_fraction"] = profile["cluster_size"] / profile["cluster_size"].sum()
    curves = threshold_curves(profile, _curve_directions(profile))
    curves.insert(0, "anchor_variant", config.VARIANT)

    component_metrics = [
        "seed_stability", "k_stability", "graph_stability", "resolution_stability",
        "hdbscan_best_jaccard", "hdbscan_noise_frac", "mean_top_responsibility",
        "consensus_comparable", "consensus_leiden_cross_backbone", "consensus_density",
        "consensus_softmix", "mean_best_jaccard", "mean_bidirectional_stability",
        "spatial_coherence_score", "geodata_purity_score", "negative_control_qvalue",
        "typology_purity",
    ]
    sensitivity = json.load(open(in_paths["sensitivity"]))
    method_report = [{k: m.get(k) for k in ("axis", "key", "variant", "ami_vs_anchor", "ami_source")}
                     for m in method_specs]
    fingerprint_paths = set(in_paths.values())
    fingerprint_paths.update(rec["path"] for rec in references.values())
    fingerprint_paths.update(m["path"] for m in method_specs)
    for directory in config.all_variant_output_dirs().values():
        sidecar = os.path.join(directory, "cross_method_consensus_methods.parquet")
        if os.path.exists(sidecar):
            fingerprint_paths.add(sidecar)
    input_fingerprints = {
        os.path.relpath(path, REPO): _file_fingerprint(path)
        for path in sorted(fingerprint_paths)
    }
    result = {
        "instrument": "s07j_graded_concordance",
        "status": "COMPLETE",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "variant": config.VARIANT,
        "anchor_tag": tag,
        "anchor_one_directional_control": config.VARIANT in ONE_DIRECTIONAL_VARIANTS,
        "characterization_only": True,
        "changes_candidate_gate": False,
        "module_sha256": _sha256(__file__),
        "registration_sha256": _sha256(SPEC_PATH),
        "certification": cert,
        "effective_family": {"min_size": min_size, "n_communities": int(len(ids)),
                             "n_rows": int(counts.sum()), "n_rows_sub_floor": int(dropped),
                             "n_rows_total": int(n)},
        "rowmap": {"path": os.path.abspath(rowmap_path),
                   "rowmap_milestone": rowmap_meta.get("rowmap_milestone"),
                   "rowmap_n_rows": int(rowmap_meta["rowmap_n_rows"])},
        "nuisance_levels": nuisance_levels,
        "methods": method_report,
        "component_summary": _metric_summary(profile, component_metrics),
        "source_stratified": _source_summary(profile, axes),
        "source_method_summary": _source_method_summary(source),
        "selected_thresholds": _selected_thresholds(curves),
        "operating_point_sensitivity": sensitivity,
        "input_paths": {k: os.path.abspath(v) for k, v in in_paths.items()},
        "input_fingerprints": input_fingerprints,
        "outputs": {"profiles": os.path.abspath(config.graded_concordance_profiles_path()),
                    "curves": os.path.abspath(config.graded_concordance_curves_path()),
                    "source_methods": os.path.abspath(config.graded_concordance_source_methods_path()),
                    "summary": os.path.abspath(config.graded_concordance_summary_path()),
                    "report": os.path.abspath(config.graded_concordance_report_path())},
    }

    _atomic_parquet(profile, config.graded_concordance_profiles_path())
    _atomic_parquet(curves, config.graded_concordance_curves_path())
    _atomic_parquet(source, config.graded_concordance_source_methods_path())
    _atomic_json(result, config.graded_concordance_summary_path())
    tmp = config.graded_concordance_report_path() + ".tmp"
    Path(tmp).write_text(_report_markdown(result))
    os.replace(tmp, config.graded_concordance_report_path())
    print(f"[s07j] COMPLETE {config.VARIANT}: {len(profile)} communities, "
          f"{len(method_specs)} comparison methods, {len(curves)} curve rows")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--certify", action="store_true", help="run known-answer battery and write marker")
    ap.add_argument("--rowmap", default=str(HERE / "outputs_v2_vitl" / "cross_variant_alignment_4v.parquet"))
    ap.add_argument("--cluster-min-size", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.certify:
        certify()
        return
    if args.cluster_min_size != 100:
        raise RuntimeError("this registered milestone requires --cluster-min-size 100")
    run(args.rowmap, min_size=args.cluster_min_size, force=args.force)


if __name__ == "__main__":
    main()
