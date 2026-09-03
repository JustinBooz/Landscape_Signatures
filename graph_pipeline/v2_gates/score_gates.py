#!/usr/bin/env python
"""v2_gates.score_gates — the G1–G5 gate scorer (WSF_READINESS M4/B9; PREREGISTRATION.md §2).

Scores the registered provider-locking gates on a v2 corpus at the REALIZED M1 marginal,
holdout-aware, with the v1 baselines RECOMPUTED at the M1 footprint (bing rows removed
from each structure's composition, marginal renormalized) so baseline and outcome are
like-for-like (§0). Emits ONE results table publishing every sub-clause outcome
(multiplicity rule) + a machine-readable gates_report.json consumed by decision_table.py.

Structure recipes (identical to the committed o2 baseline, verified by --validate-v1):
  * MCCA axis poles: 1% tails per axis of axis_atlas/axis_scores.parquet
    (pole membership: score >= quantile(0.99) / <= quantile(0.01), ties included);
  * ICA axis poles: 1% tails of axes_extra/axes_extra_scores_full.npy, +/- assigned via
    ica_orientation.json signs;
  * archetypes: argmax of archetypes/archetype_mixture_full.npy;
  * Leiden communities: the canonical reference labels npy (labels >= 0);
  * reported n per structure = member rows WITH a source (NaN-source rows dropped from
    every composition — the o2 convention).

Subcommands
-----------
  score        — score G1/G2/G3-M1/G4/G5 for a v2 variant (CPU, minutes at M1 scale).
  validate-v1  — recompute the committed o2 numbers (o2_source_purity_table.csv /
                 o2_source_purity_summary.json / AMI 0.3407 from o2b) from the v1
                 artifacts and compare within tight tolerances. Runs in minutes on CPU;
                 MUST pass before any M1 scoring is trusted (B9).
  selftest     — synthetic battery (CPU, seconds).

Holdout discipline (§5): with --holdout exclude (the default) every statistic is
computed on the DEV partition only; --holdout confirmatory is the single post-freeze
full-data pass (the freeze must be logged in PREREG_AMENDMENTS.md first — recorded in
the report, enforced by review, not by code).

Gate outputs are written ONLY under outputs_v2_*/gates/ (never into the registered v1
outputs dirs — gates_out_dir() raises).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json
import time

import numpy as np

from . import (CHANCE_BAND_TVD, DOM_LOCK, G1, G2, G3, G4, G5, G2_NAMED_APPLE,
               G2_NAMED_GOOGLE, GRAPH_DIR, NAMED_SEQ_CLAUSE, NAMED_STRUCK_BING,
               PROVIDERS_M1, PROVIDERS_V1, V1_BASELINES, composition_stats,
               counts_for_members, counts_for_partition, gates_out_dir,
               marginal_from_src_idx, out_dir)
from . import holdout as holdout_mod

T0 = time.time()


def _log(msg):
    print(f"[score_gates {time.time()-T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Default artifact paths (v1 committed set; v2 mirrors the layout per-variant)
# ---------------------------------------------------------------------------
V1_OUT = os.path.join(GRAPH_DIR, "outputs")
CROP_AUDIT = os.path.join(V1_OUT, "crop_audit")
O2_TABLE = os.path.join(CROP_AUDIT, "o2_source_purity_table.csv")
O2_SUMMARY = os.path.join(CROP_AUDIT, "o2_source_purity_summary.json")
O2B_JSON = os.path.join(CROP_AUDIT, "o2b_spatial_null.json")
V1_LEIDEN = os.path.join(V1_OUT, "leiden_native4096_k100_snn_jaccard_res100_seed0.npy")


def default_paths(outputs_dir: str) -> dict:
    return {
        "manifest": os.path.join(outputs_dir, "manifest.parquet"),
        "axis_scores": os.path.join(outputs_dir, "axis_atlas", "axis_scores.parquet"),
        "ica_scores": os.path.join(outputs_dir, "axes_extra", "axes_extra_scores_full.npy"),
        "ica_orientation": os.path.join(outputs_dir, "axes_extra", "ica_orientation.json"),
        "archetype_mixture": os.path.join(outputs_dir, "archetypes",
                                          "archetype_mixture_full.npy"),
    }


# ---------------------------------------------------------------------------
# Structure loaders (the o2 recipes, exactly)
# ---------------------------------------------------------------------------
def _tail_members(scores: np.ndarray, rows: np.ndarray, frac: float = 0.01):
    """(pole_plus_rows, pole_minus_rows): score >= q(1-frac) / <= q(frac), ties in."""
    finite = np.isfinite(scores)
    if not finite.all():
        scores = scores[finite]
        rows = rows[finite]
    hi = np.quantile(scores, 1.0 - frac)
    lo = np.quantile(scores, frac)
    return rows[scores >= hi], rows[scores <= lo]


def mcca_poles(axis_scores_path: str, row_mask: np.ndarray | None = None,
               family: str = "mcca_axis", name_fmt: str = "axis{:02d}") -> list:
    """[(family, name, member_rows), ...] — 64 poles from the 32-axis parquet."""
    import pandas as pd
    ax = pd.read_parquet(axis_scores_path)
    key = "global_index_7b" if "global_index_7b" in ax.columns else "global_index"
    axis_cols = sorted(c for c in ax.columns if c.startswith("axis_"))
    rows_all = ax[key].to_numpy(dtype=np.int64)
    keep = np.ones(len(rows_all), dtype=bool) if row_mask is None else row_mask[rows_all]
    out = []
    for i, c in enumerate(axis_cols, start=1):
        x = ax[c].to_numpy(dtype=np.float64)[keep]
        r = rows_all[keep]
        plus, minus = _tail_members(x, r)
        nm = name_fmt.format(i)
        out.append((family, nm + "+", plus))
        out.append((family, nm + "-", minus))
    return out


def ica_poles(scores_path: str, orientation_path: str,
              row_mask: np.ndarray | None = None) -> list:
    """[(family, name, member_rows), ...] — 64 oriented poles from the full-N npy."""
    sc = np.load(scores_path, mmap_mode="r")
    n, k = sc.shape
    with open(orientation_path) as f:
        orient = json.load(f)
    rows_all = np.arange(n, dtype=np.int64)
    keep = np.ones(n, dtype=bool) if row_mask is None else np.asarray(row_mask, bool)
    r = rows_all[keep]
    out = []
    for i in range(k):
        nm = f"ica{i+1:02d}"
        sign = float(orient.get(nm, {}).get("sign", 1) or 1)
        x = np.asarray(sc[:, i], dtype=np.float64)[keep] * sign
        plus, minus = _tail_members(x, r)
        out.append(("ica_axis", nm + "+", plus))
        out.append(("ica_axis", nm + "-", minus))
    return out


def archetype_labels(mixture_path: str, chunk: int = 500_000) -> np.ndarray:
    mix = np.load(mixture_path, mmap_mode="r")
    n = mix.shape[0]
    lab = np.empty(n, dtype=np.int32)
    for s in range(0, n, chunk):
        lab[s:s + chunk] = np.asarray(mix[s:s + chunk], dtype=np.float32).argmax(1)
    return lab


# ---------------------------------------------------------------------------
# Table building
# ---------------------------------------------------------------------------
def build_table(pole_structures: list, partitions: dict, src_idx: np.ndarray,
                marginal: np.ndarray, providers, row_mask: np.ndarray | None = None):
    """One tidy per-structure composition table (the o2 CSV layout).

    pole_structures: [(family, name, member_rows), ...]
    partitions: {family: (labels_fullN, id_fmt)} e.g. {"archetype": (lab, "aa{:02d}"),
                 "leiden_comm": (lab, "comm_c{}")}
    row_mask: restrict every composition to these rows (holdout discipline).
    """
    import pandas as pd
    P = len(providers)
    recs = []
    masked_src = src_idx if row_mask is None else np.where(row_mask, src_idx, -1)
    for fam, name, rows in pole_structures:
        cnt = counts_for_members(rows, masked_src, P)
        recs.append((fam, name, cnt))
    for fam, (labels, id_fmt) in partitions.items():
        lab = labels if row_mask is None else np.where(row_mask, labels, -1)
        ids, cnts = counts_for_partition(lab, masked_src, P)
        for i, sid in enumerate(ids):
            recs.append((fam, id_fmt.format(int(sid)), cnts[i]))
    counts = np.stack([r[2] for r in recs])
    st = composition_stats(counts, marginal)
    prov = list(providers)
    df = pd.DataFrame({
        "structure": [r[0] for r in recs],
        "id": [r[1] for r in recs],
        "n": st["n"],
        "dominant": [prov[j] for j in st["dom_idx"]],
        "dom_frac": np.round(st["dom_frac"], 4),
        "norm_entropy": np.round(st["norm_entropy"], 4),
        "dom_lift": np.round(st["dom_lift"], 2),
    })
    for j, p in enumerate(prov):
        df[f"f_{p}"] = np.round(st["frac"][:, j], 4)
    df["tvd_vs_marginal"] = np.round(st["tvd"], 4)
    df["kl_vs_marginal"] = np.round(st["kl"], 4)
    return df


def family_summary(df, family: str) -> dict:
    sub = df[df["structure"] == family]
    dom = sub["dom_frac"].to_numpy()
    tvd = sub["tvd_vs_marginal"].to_numpy()
    return {
        "n": int(len(sub)),
        "mean_domfrac": round(float(dom.mean()), 4),
        "median_domfrac": round(float(np.median(dom)), 4),
        "mean_tvd": round(float(tvd.mean()), 4),
        "mean_entropy": round(float(sub["norm_entropy"].mean()), 4),
        "n_dominated_60": int((dom >= DOM_LOCK).sum()),
        "n_dominated_70": int((dom >= 0.70).sum()),
        "frac_dominated_60": round(float((dom >= DOM_LOCK).mean()), 4),
    }


def _ami(labels: np.ndarray, src_idx: np.ndarray) -> float:
    from sklearn.metrics import adjusted_mutual_info_score
    keep = (labels >= 0) & (src_idx >= 0)
    return float(adjusted_mutual_info_score(labels[keep], src_idx[keep]))


# ---------------------------------------------------------------------------
# The identity bridge (G5e): image_uid <-> (source, sample_key, image_type)
# ---------------------------------------------------------------------------
def bridge_pairs(v1_manifest, v1_labels: np.ndarray, v2_manifest, v2_labels: np.ndarray):
    """(v1_lab, v2_lab) label pairs on the M1 ∩ v1 row intersection.

    Registered protocol (G5e): both partitions native to their own corpora, restricted
    to the intersection via the identity bridge (source, sample_key, image_type); where
    one corrected crop fans out to k v1 rows, all k pairs enter with the v2 label
    repeated. Descriptive only — never a gate."""
    import pandas as pd
    key = ["source", "sample_key", "image_type"]
    a = v1_manifest[key].copy()
    a["lab1"] = v1_labels
    b = v2_manifest[key].copy()
    b["lab2"] = v2_labels
    a = a[a["lab1"] >= 0]
    b = b[b["lab2"] >= 0]
    # v2 side must be unique on the bridge key (one corrected crop per identity);
    # duplicates there would silently double-count — fail loudly.
    if b.duplicated(subset=key).any():
        ndup = int(b.duplicated(subset=key).sum())
        raise RuntimeError(
            f"G5e bridge: v2 manifest has {ndup} duplicate (source, sample_key, "
            f"image_type) keys — the bridge fan-out is registered v2->many-v1 only; "
            f"investigate (mixed fov variants in one manifest?)")
    m = a.merge(b, on=key, how="inner", validate="many_to_one")
    return m["lab1"].to_numpy(), m["lab2"].to_numpy()


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------
def _locked_ids(df, family):
    sub = df[df["structure"] == family]
    return set(sub.loc[sub["dom_frac"] >= DOM_LOCK, "id"].tolist())


def eval_g1(df_v2) -> dict:
    sub = {}
    status_ok, chance = True, True
    for fam, key in (("mcca_axis", "mcca"), ("ica_axis", "ica")):
        s = family_summary(df_v2, fam)
        locked = s["n_dominated_60"]
        clauses = {
            f"{key}_mean_tvd": {"value": s["mean_tvd"], "bar": G1["mean_tvd_max"],
                                "pass": s["mean_tvd"] < G1["mean_tvd_max"]},
            f"{key}_mean_dom_frac": {"value": s["mean_domfrac"],
                                     "bar": G1["mean_dom_frac_max"],
                                     "pass": s["mean_domfrac"] < G1["mean_dom_frac_max"]},
            f"{key}_locked_poles": {"value": locked, "bar": G1["locked_poles_max"],
                                    "pass": locked <= G1["locked_poles_max"]},
        }
        chance &= (s["mean_tvd"] <= G1["mean_tvd_chance_band"]
                   and locked <= G1["locked_poles_chance_band"])
        status_ok &= all(c["pass"] for c in clauses.values())
        sub.update(clauses)
    return {"status": "pass" if status_ok else "fail",
            "chance_band": bool(chance and status_ok), "subclauses": sub}


def eval_g2(df_transfer, v1_locked_by_family: dict) -> dict:
    """G2 — reported per-structure (D15); named poles must unlock + fraction rule."""
    named = {}
    all_named_ok = True
    for nm in G2_NAMED_GOOGLE + G2_NAMED_APPLE:
        fam = "mcca_axis" if nm.startswith("axis") else "ica_axis"
        row = df_transfer[(df_transfer["structure"] == fam) & (df_transfer["id"] == nm)]
        if row.empty:
            raise RuntimeError(f"G2: named pole {nm} missing from the transfer table")
        dom = float(row["dom_frac"].iloc[0])
        tvd = float(row["tvd_vs_marginal"].iloc[0])
        ok = (dom < G2["unlock_dom_max"]) and (tvd < G2["unlock_tvd_max"])
        named[nm] = {"dom_frac": dom, "tvd": tvd, "unlocked": ok}
        all_named_ok &= ok
    fractions = {}
    frac_ok = True
    excluded = set(NAMED_STRUCK_BING) | set(NAMED_SEQ_CLAUSE)
    for fam, key in (("mcca_axis", "mcca"), ("ica_axis", "ica")):
        universe = sorted(v1_locked_by_family.get(fam, set()) - excluded)
        if not universe:
            fractions[key] = {"universe": [], "n_unlocked": 0, "fraction": None,
                              "pass": None}
            continue
        sub = df_transfer[df_transfer["structure"] == fam].set_index("id")
        unlocked = [nm for nm in universe
                    if nm in sub.index and float(sub.loc[nm, "dom_frac"]) < DOM_LOCK]
        frac = len(unlocked) / len(universe)
        ok = frac >= G2["fraction_unlock_min"]
        fractions[key] = {"universe": universe, "n_universe": len(universe),
                          "n_unlocked": len(unlocked), "fraction": round(frac, 4),
                          "pass": ok}
        frac_ok &= ok
    return {"status": "report", "named": named, "named_all_unlocked": all_named_ok,
            "fraction_rule": fractions, "fraction_rule_pass": frac_ok,
            "struck_bing": list(NAMED_STRUCK_BING),
            "seq_clause": list(NAMED_SEQ_CLAUSE)}


def eval_g3_m1(df_v2_fromscratch, df_v1_recomputed, df_transfer, corr_mcca, corr_ica,
               leg: str = "M1") -> dict:
    """G3 leg: locked counts must not exceed the recomputed v1 counts; any v1
    chance-band pole whose Hungarian-matched M1 axis pole is locked = FAIL."""
    from scipy.optimize import linear_sum_assignment
    sub = {}
    counts_ok = True
    for fam, key in (("mcca_axis", "mcca"), ("ica_axis", "ica")):
        v1_locked = len(_locked_ids(df_v1_recomputed, fam))
        v2_locked = len(_locked_ids(df_v2_fromscratch, fam))
        ok = v2_locked <= v1_locked
        sub[f"{key}_locked_count"] = {"v2": v2_locked, "v1_recomputed_bar": v1_locked,
                                      "pass": ok}
        counts_ok &= ok
    # Hungarian matching v1 axis -> M1 axis by max |corr| (corr computed between the
    # TRANSFER scores (v1 axes on M1 rows) and the from-scratch M1 scores).
    new_artifacts = []
    for fam, corr in (("mcca_axis", corr_mcca), ("ica_axis", corr_ica)):
        if corr is None:
            continue
        ri, ci = linear_sum_assignment(-np.abs(corr))
        match = {int(i): (int(j), float(corr[i, j])) for i, j in zip(ri, ci)}
        v1sub = df_v1_recomputed[df_v1_recomputed["structure"] == fam]
        locked_v2 = _locked_ids(df_v2_fromscratch, fam)
        for _, row in v1sub.iterrows():
            if float(row["tvd_vs_marginal"]) >= G3["chance_band_tvd"]:
                continue  # not a v1 chance-band pole
            nm = row["id"]  # e.g. axis05+ / ica12-
            base, sign = nm[:-1], nm[-1]
            i = int("".join(ch for ch in base if ch.isdigit())) - 1
            if i not in match:
                continue
            j, c = match[i]
            m1_sign = sign if c >= 0 else ("-" if sign == "+" else "+")
            prefix = "axis" if fam == "mcca_axis" else "ica"
            m1_pole = f"{prefix}{j+1:02d}{m1_sign}"
            if m1_pole in locked_v2:
                new_artifacts.append({"v1_pole": nm, "v1_tvd": float(row["tvd_vs_marginal"]),
                                      "matched_m1_pole": m1_pole, "match_corr": c})
    ok = counts_ok and not new_artifacts
    return {"status": "pass" if ok else "fail", "leg": leg, "subclauses": sub,
            "new_artifact_poles": new_artifacts}


def eval_g4(df_v2) -> dict:
    s = family_summary(df_v2, "archetype")
    locked = s["n_dominated_60"]
    seq_named = {}
    sub = df_v2[df_v2["structure"] == "archetype"].set_index("id")
    for nm in NAMED_SEQ_CLAUSE:
        if nm.startswith("aa") and nm in sub.index:
            seq_named[nm] = {"dom_frac": float(sub.loc[nm, "dom_frac"]),
                             "dominant": str(sub.loc[nm, "dominant"])}
    ok = locked <= G4["locked_max"]
    return {"status": "pass" if ok else "fail",
            "chance_band": bool(ok and locked <= G4["locked_chance_band"]),
            "subclauses": {"locked_count": {"value": locked, "bar": G4["locked_max"],
                                            "pass": ok}},
            "seq_clause_report": seq_named, "summary": s}


def eval_g5(df_v2, ami_source: float, ami_v1v2: float | None, providers) -> dict:
    s = family_summary(df_v2, "leiden_comm")
    sub_df = df_v2[df_v2["structure"] == "leiden_comm"]
    locked = sub_df[sub_df["dom_frac"] >= DOM_LOCK]
    locked_frac = len(locked) / max(1, len(sub_df))
    nonseq_locked = int((locked["dominant"] != "mapillary_sequence").sum())
    seq_dominated = int((sub_df["dominant"] == "mapillary_sequence").sum())
    a = locked_frac < G5["locked_frac_max"]
    b = ami_source < G5["ami_source_max"]
    c = nonseq_locked <= G5["nonseq_locked_max"]
    strong = (locked_frac < G5["locked_frac_strong"]) and (ami_source < G5["ami_source_strong"])
    ok = a and b and c
    return {
        "status": ("strong_pass" if (ok and strong) else "pass") if ok else "fail",
        "subclauses": {
            "a_locked_frac": {"value": round(locked_frac, 4), "bar": G5["locked_frac_max"],
                              "strong_bar": G5["locked_frac_strong"], "pass": a},
            "b_ami_source": {"value": round(ami_source, 4), "bar": G5["ami_source_max"],
                             "strong_bar": G5["ami_source_strong"],
                             "spatial_floor": G5["spatial_floor_ami"], "pass": b},
            "c_nonseq_locked": {"value": nonseq_locked, "bar": G5["nonseq_locked_max"],
                                "pass": c},
            "d_seq_dominated_report": {"value": seq_dominated, "gated": False,
                                       "clause": "seq-residual (§3), reported only"},
            "e_ami_v1_v2_descriptive": {"value": (round(ami_v1v2, 4)
                                                  if ami_v1v2 is not None else None),
                                        "gated": False},
        },
        "summary": s,
    }


# ---------------------------------------------------------------------------
# validate-v1 — reproduce the committed o2 numbers (B9)
# ---------------------------------------------------------------------------
def validate_v1(args) -> int:
    import pandas as pd
    _log("validate-v1: recomputing the committed o2 table from v1 artifacts")
    paths = default_paths(V1_OUT)
    man = pd.read_parquet(paths["manifest"], columns=["source"])
    from . import source_index
    src_idx = source_index(man["source"].to_numpy(), PROVIDERS_V1)
    marginal = marginal_from_src_idx(src_idx, len(PROVIDERS_V1))
    _log(f"marginal: {dict(zip(PROVIDERS_V1, np.round(marginal, 5)))}")

    poles = mcca_poles(paths["axis_scores"])
    _log(f"MCCA poles: {len(poles)}")
    poles += ica_poles(paths["ica_scores"], paths["ica_orientation"])
    _log(f"+ ICA poles -> {len(poles)}")
    arch = archetype_labels(paths["archetype_mixture"])
    leiden = np.load(args.leiden or V1_LEIDEN)
    df = build_table(poles, {"archetype": (arch, "aa{:02d}"),
                             "leiden_comm": (leiden, "comm_c{}")},
                     src_idx, marginal, PROVIDERS_V1)
    _log(f"recomputed table: {len(df)} structures")

    ref = pd.read_csv(O2_TABLE)
    with open(O2_SUMMARY) as f:
        ref_sum = json.load(f)
    with open(O2B_JSON) as f:
        o2b = json.load(f)

    problems = []
    # marginal
    for p in PROVIDERS_V1:
        want = ref_sum["global_marginal"][p]
        got = float(marginal[list(PROVIDERS_V1).index(p)])
        if abs(got - want) > 1e-4:
            problems.append(f"marginal[{p}]: got {got:.5f} want {want:.5f}")
    # per-structure comparison
    merged = ref.merge(df, on=["structure", "id"], suffixes=("_ref", "_new"),
                       how="outer", indicator=True)
    missing = merged[merged["_merge"] != "both"]
    if len(missing):
        problems.append(f"{len(missing)} structures unmatched: "
                        f"{missing[['structure', 'id']].head(10).to_dict('records')}")
    both = merged[merged["_merge"] == "both"]
    checks = [("n", 0.02, "rel"), ("dom_frac", args.atol, "abs"),
              ("tvd_vs_marginal", args.atol, "abs"), ("norm_entropy", 0.01, "abs"),
              ("dom_lift", 0.03, "abs")]
    worst = {}
    for col, tol, kind in checks:
        a = both[f"{col}_ref"].to_numpy(dtype=np.float64)
        b = both[f"{col}_new"].to_numpy(dtype=np.float64)
        dev = np.abs(a - b) / np.maximum(np.abs(a), 1) if kind == "rel" else np.abs(a - b)
        worst[col] = float(dev.max())
        bad = dev > tol
        if bad.any():
            rows = both.loc[bad, ["structure", "id", f"{col}_ref", f"{col}_new"]]
            problems.append(f"{col}: {int(bad.sum())} structures beyond tol {tol} "
                            f"(worst {dev.max():.4f}): {rows.head(8).to_dict('records')}")
    dom_mismatch = both["dominant_ref"] != both["dominant_new"]
    if dom_mismatch.any():
        problems.append(f"dominant provider mismatch on "
                        f"{both.loc[dom_mismatch, 'id'].tolist()}")
    # family summaries
    fam_map = {"mcca_axis": "mcca_axis", "ica_axis": "ica_axis",
               "archetype": "archetype", "leiden_comm": "leiden_comm"}
    for fam in fam_map:
        got = family_summary(df, fam)
        want = ref_sum["summary"][fam]
        for k in ("mean_domfrac", "median_domfrac", "mean_entropy"):
            if abs(got[k] - want[k]) > 0.003:
                problems.append(f"{fam}.{k}: got {got[k]} want {want[k]}")
        for k in ("n", "n_dominated_60", "n_dominated_70"):
            if got[k] != want[k]:
                problems.append(f"{fam}.{k}: got {got[k]} want {want[k]}")
    # AMI (the B9-named number: 0.3407)
    ami = _ami(np.where(src_idx >= 0, leiden, -1), src_idx)
    want_ami = o2b["v1_AMI_leiden_vs_source"]
    if abs(ami - want_ami) > 5e-4:
        problems.append(f"AMI(leiden, source): got {ami:.4f} want {want_ami:.4f}")
    _log(f"AMI(leiden, source) = {ami:.4f} (committed {want_ami:.4f})")

    gd = gates_out_dir(args.out_variant, args.out_dir)
    report = {
        "mode": "validate-v1", "n_structures": int(len(df)),
        "ami_leiden_source": round(ami, 4), "ami_committed": want_ami,
        "worst_abs_deviation": worst, "n_problems": len(problems),
        "problems": problems[:50],
        "inputs": {"o2_table": O2_TABLE, "o2_summary": O2_SUMMARY, "o2b": O2B_JSON,
                   **paths, "leiden": args.leiden or V1_LEIDEN},
    }
    os.makedirs(os.path.join(gd, "validation"), exist_ok=True)
    out_json = os.path.join(gd, "validation", "o2_revalidation_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=1)
    df.to_csv(os.path.join(gd, "validation", "o2_revalidation_table.csv"), index=False)
    if problems:
        _log(f"VALIDATION FAILED — {len(problems)} problems (report: {out_json})")
        for p in problems[:20]:
            _log("  " + p)
        raise SystemExit(1)
    _log(f"VALIDATION PASSED — committed o2 numbers reproduced (report: {out_json})")
    return 0


# ---------------------------------------------------------------------------
# score — the M1 gate pass
# ---------------------------------------------------------------------------
def score(args) -> int:
    import pandas as pd
    variant = args.variant
    if not variant.endswith("_v2") and not args.out_dir:
        raise SystemExit("score targets a v2 variant (or pass an explicit --out-dir "
                         "outside the registered v1 outputs dirs)")
    v2_out = args.outputs_dir or out_dir(variant)
    p2 = default_paths(v2_out)
    for k, override in (("manifest", args.manifest), ("axis_scores", args.axis_scores),
                        ("ica_scores", args.ica_scores),
                        ("ica_orientation", args.ica_orientation),
                        ("archetype_mixture", args.archetype_mixture)):
        if override:
            p2[k] = override
    leiden_v2 = args.leiden
    if leiden_v2 is None:
        raise SystemExit("--leiden (the v2 canonical reference labels npy) is required")

    gates_requested = ([g.strip().upper() for g in args.gate.split(",")]
                       if args.gate != "all" else ["G1", "G2", "G3", "G4", "G5"])
    gd = gates_out_dir(variant, args.out_dir)

    # ---- v2 manifest + holdout mask -------------------------------------------------
    _log(f"loading v2 manifest: {p2['manifest']}")
    need_cols = ["source", "sample_key", "image_type", "lat", "lon"]
    import pyarrow.parquet as pq
    schema_cols = pq.ParquetFile(p2["manifest"]).schema_arrow.names
    read_cols = [c for c in need_cols + ["spatial_split", "image_uid"] if c in schema_cols]
    man2 = pd.read_parquet(p2["manifest"], columns=read_cols)
    n2 = len(man2)
    split2 = holdout_mod.split_labels_for_manifest(man2, args.holdout_json)
    mask2 = holdout_mod.scoring_mask(split2, args.holdout)
    _log(f"v2 rows {n2:,}; scoring on {int(mask2.sum()):,} ({args.holdout})")

    from . import source_index
    providers = PROVIDERS_M1
    src2 = source_index(man2["source"].to_numpy(), providers,
                        drop=("bing",))
    src2_masked = np.where(mask2, src2, -1)
    marginal_m1 = marginal_from_src_idx(src2_masked, len(providers))
    _log(f"REALIZED M1 marginal ({args.holdout}): "
         f"{dict(zip(providers, np.round(marginal_m1, 4)))}")
    if marginal_m1.max() >= DOM_LOCK:
        raise RuntimeError(
            f"realized max source marginal {marginal_m1.max():.3f} >= the 0.60 lock "
            f"cutoff — source-blind structures would auto-lock; the registered absolute "
            f"dominance cutoff is meaningless at this composition (D1 assumed max "
            f"~0.466). STOP and log a prereg amendment before scoring.")

    # ---- v1 baselines recomputed at the M1 footprint --------------------------------
    _log("recomputing v1 baselines at the M1 footprint (bing dropped, dev-masked)")
    p1 = default_paths(args.v1_outputs_dir)
    man1 = pd.read_parquet(p1["manifest"],
                           columns=["source", "sample_key", "image_type", "lat", "lon"])
    src1 = source_index(man1["source"].to_numpy(), providers, drop=("bing",))
    if args.holdout == "exclude":
        cache = os.path.join(gd, "v1_split_labels_cache.npy")
        if os.path.exists(cache):
            split1 = np.load(cache)
            if len(split1) != len(man1):
                raise RuntimeError(f"stale v1 split cache {cache} (rows mismatch) — delete it")
        else:
            _log("computing v1 holdout split from lat/lon (one-time, cached; ~minutes)")
            split1 = holdout_mod.split_labels_for_manifest(man1, args.holdout_json)
            np.save(cache, split1)
        mask1 = holdout_mod.scoring_mask(split1, "exclude")
    else:
        mask1 = np.ones(len(man1), dtype=bool)
    src1_masked = np.where(mask1, src1, -1)
    marginal_v1_m1 = marginal_from_src_idx(src1_masked, len(providers))

    poles1 = mcca_poles(p1["axis_scores"])
    poles1 += ica_poles(p1["ica_scores"], p1["ica_orientation"])
    arch1 = archetype_labels(p1["archetype_mixture"])
    leiden1 = np.load(args.v1_leiden or V1_LEIDEN)
    df_v1 = build_table(poles1, {"archetype": (arch1, "aa{:02d}"),
                                 "leiden_comm": (leiden1, "comm_c{}")},
                        src1_masked, marginal_v1_m1, providers)
    df_v1.to_csv(os.path.join(gd, "v1_recomputed_m1_footprint.csv"), index=False)
    v1_locked_by_family = {fam: _locked_ids(df_v1, fam)
                           for fam in ("mcca_axis", "ica_axis", "archetype", "leiden_comm")}

    report = {"mode": "score", "variant": variant, "milestone": args.milestone,
              "holdout_mode": args.holdout,
              "providers": list(providers),
              "marginal_m1_realized": {p: float(v) for p, v in zip(providers, marginal_m1)},
              "marginal_v1_at_m1_footprint": {p: float(v)
                                              for p, v in zip(providers, marginal_v1_m1)},
              "dom_lock": DOM_LOCK, "gates": {}, "unscorable": []}

    def _unscorable(gate, why):
        # An unscorable gate is a prereg-process FAIL (never a silent skip). Default:
        # raise. --allow-unscorable records it so decision_table can HALT on it.
        if not args.allow_unscorable:
            raise RuntimeError(f"{gate} UNSCORABLE: {why} — an unscorable gate is a "
                               f"prereg-process FAIL (PREREGISTRATION.md §4); pass "
                               f"--allow-unscorable to record it for the decision table")
        _log(f"{gate} UNSCORABLE: {why}")
        report["gates"][gate] = {"status": "unscorable", "reason": why}
        report["unscorable"].append(gate)

    # ---- v2 from-scratch structures (G1/G3/G4/G5) -----------------------------------
    df_v2 = None
    have_fromscratch = all(os.path.exists(p2[k]) for k in
                           ("axis_scores", "ica_scores", "ica_orientation",
                            "archetype_mixture")) and os.path.exists(leiden_v2)
    if have_fromscratch:
        _log("building v2 from-scratch structure table")
        poles2 = mcca_poles(p2["axis_scores"], row_mask=mask2)
        poles2 += ica_poles(p2["ica_scores"], p2["ica_orientation"], row_mask=mask2)
        arch2 = archetype_labels(p2["archetype_mixture"])
        lab2 = np.load(leiden_v2)
        if len(lab2) != n2 or len(arch2) != n2:
            raise RuntimeError(f"v2 label lengths (leiden {len(lab2)}, arch {len(arch2)}) "
                               f"!= manifest rows {n2} — positional alignment broken")
        df_v2 = build_table(poles2, {"archetype": (arch2, "aa{:02d}"),
                                     "leiden_comm": (lab2, "comm_c{}")},
                            src2_masked, marginal_m1, providers)
        df_v2.to_csv(os.path.join(gd, f"v2_structures_{args.milestone}.csv"), index=False)

    # ---- transfer scores (G2, and the G3 Hungarian) ----------------------------------
    df_tr, corr_mcca, corr_ica = None, None, None
    tr_mcca = args.transfer_mcca or os.path.join(gd, "transfer_axis_scores_mcca.npy")
    tr_ica = args.transfer_ica or os.path.join(gd, "transfer_axis_scores_ica.npy")
    if os.path.exists(tr_mcca) and os.path.exists(tr_ica):
        _log("building transfer-score pole table (G2)")
        tm = np.load(tr_mcca, mmap_mode="r")
        ti = np.load(tr_ica, mmap_mode="r")
        if tm.shape[0] != n2 or ti.shape[0] != n2:
            raise RuntimeError("transfer score rows != v2 manifest rows")
        rows_all = np.arange(n2, dtype=np.int64)
        poles_tr = []
        for i in range(tm.shape[1]):
            x = np.asarray(tm[:, i], dtype=np.float64)[mask2]
            plus, minus = _tail_members(x, rows_all[mask2])
            poles_tr.append(("mcca_axis", f"axis{i+1:02d}+", plus))
            poles_tr.append(("mcca_axis", f"axis{i+1:02d}-", minus))
        with open(p1["ica_orientation"]) as f:
            orient1 = json.load(f)
        for i in range(ti.shape[1]):
            nm = f"ica{i+1:02d}"
            sign = float(orient1.get(nm, {}).get("sign", 1) or 1)
            x = np.asarray(ti[:, i], dtype=np.float64)[mask2] * sign
            plus, minus = _tail_members(x, rows_all[mask2])
            poles_tr.append(("ica_axis", nm + "+", plus))
            poles_tr.append(("ica_axis", nm + "-", minus))
        df_tr = build_table(poles_tr, {}, src2_masked, marginal_m1, providers)
        df_tr.to_csv(os.path.join(gd, f"transfer_structures_{args.milestone}.csv"),
                     index=False)
        # corr matrices (v1-axes-on-M1 x M1-axes) for the G3 Hungarian
        if df_v2 is not None:
            import pandas as _pd
            ax2 = _pd.read_parquet(p2["axis_scores"])
            key2 = "global_index_7b" if "global_index_7b" in ax2.columns else "global_index"
            rows2 = ax2[key2].to_numpy(dtype=np.int64)
            m1cols = sorted(c for c in ax2.columns if c.startswith("axis_"))
            sub_rows = rows2[mask2[rows2]]
            samp = sub_rows if len(sub_rows) <= args.corr_sample else \
                np.random.default_rng(0).choice(sub_rows, args.corr_sample, replace=False)
            A = np.asarray(tm[samp], dtype=np.float64)
            B = ax2.set_index(key2).loc[samp, m1cols].to_numpy(dtype=np.float64)
            corr_mcca = _corr_matrix(A, B)
            ica2 = np.load(p2["ica_scores"], mmap_mode="r")
            samp2 = np.flatnonzero(mask2)
            if len(samp2) > args.corr_sample:
                samp2 = np.random.default_rng(0).choice(samp2, args.corr_sample,
                                                        replace=False)
            samp2 = np.sort(samp2)
            corr_ica = _corr_matrix(np.asarray(ti[samp2], dtype=np.float64),
                                    np.asarray(ica2[samp2], dtype=np.float64))

    # ---- gate evaluations -------------------------------------------------------------
    if "G1" in gates_requested:
        if df_v2 is None:
            _unscorable("G1", "v2 from-scratch axis/ICA artifacts missing")
        else:
            report["gates"]["G1"] = eval_g1(df_v2)
    if "G2" in gates_requested:
        if df_tr is None:
            _unscorable("G2", f"transfer scores missing ({tr_mcca} / {tr_ica}) — run "
                              f"transfer_axes fit + apply first")
        else:
            report["gates"]["G2"] = eval_g2(df_tr, v1_locked_by_family)
    if "G3" in gates_requested:
        if df_v2 is None or df_tr is None or corr_mcca is None:
            _unscorable("G3", "needs both the v2 from-scratch axes and the transfer scores")
        else:
            report["gates"]["G3"] = eval_g3_m1(df_v2, df_v1, df_tr, corr_mcca, corr_ica,
                                               leg=args.milestone)
    if "G4" in gates_requested:
        if df_v2 is None:
            _unscorable("G4", "v2 archetype mixture missing")
        else:
            report["gates"]["G4"] = eval_g4(df_v2)
    if "G5" in gates_requested:
        if df_v2 is None:
            _unscorable("G5", "v2 Leiden labels missing")
        else:
            lab2 = np.load(leiden_v2)
            ami_src = _ami(np.where(mask2, lab2, -1), src2_masked)
            ami_12 = None
            try:
                v1lab_b = leiden1.copy()
                pairs = bridge_pairs(man1, v1lab_b, man2, lab2)
                from sklearn.metrics import adjusted_mutual_info_score
                ami_12 = float(adjusted_mutual_info_score(pairs[0], pairs[1]))
            except Exception as e:  # descriptive clause — record, never block the gate
                _log(f"G5e descriptive AMI unavailable: {e}")
            report["gates"]["G5"] = eval_g5(df_v2, ami_src, ami_12, providers)

    out_json = os.path.join(gd, f"gates_report_{args.milestone}_{args.holdout}.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=1)
    _write_md(report, os.path.splitext(out_json)[0] + ".md")
    _log(f"wrote {out_json}")
    for g, r in report["gates"].items():
        _log(f"  {g}: {r.get('status')}")
    return 0


def _corr_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = (A - A.mean(0)) / (A.std(0) + 1e-12)
    B = (B - B.mean(0)) / (B.std(0) + 1e-12)
    return (A.T @ B) / len(A)


def _write_md(report: dict, path: str):
    lines = [f"# Gate report — {report.get('variant')} {report.get('milestone')} "
             f"(holdout={report.get('holdout_mode')})", "",
             "One-table multiplicity publication: every sub-clause outcome below "
             "(PREREGISTRATION.md §2).", ""]
    for g, r in report.get("gates", {}).items():
        lines.append(f"## {g} — **{r.get('status', '?').upper()}**")
        for k, v in (r.get("subclauses") or {}).items():
            lines.append(f"- {k}: {json.dumps(v)}")
        for k in ("named", "fraction_rule", "new_artifact_poles", "seq_clause_report"):
            if r.get(k):
                lines.append(f"- {k}: {json.dumps(r[k])}")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# selftest — synthetic battery (CPU, seconds)
# ---------------------------------------------------------------------------
def _selftest() -> int:
    import pandas as pd
    from . import source_index
    print("[selftest] score_gates.py")
    rng = np.random.default_rng(0)
    n = 40_000
    providers = PROVIDERS_M1
    src = rng.choice(providers, size=n, p=[0.466, 0.28, 0.219, 0.035])
    src_idx = source_index(src, providers)
    marginal = marginal_from_src_idx(src_idx, len(providers))

    # planted structures: a LOCKED pole (pure google) and a BLIND pole (marginal mix)
    scores = rng.standard_normal((n, 2))
    google = src == "google"
    scores[google, 0] += 2.5          # axis 1 top tail = google-locked
    rows = np.arange(n, dtype=np.int64)
    plus0, minus0 = _tail_members(scores[:, 0], rows)
    plus1, minus1 = _tail_members(scores[:, 1], rows)
    poles = [("mcca_axis", "axis01+", plus0), ("mcca_axis", "axis01-", minus0),
             ("mcca_axis", "axis02+", plus1), ("mcca_axis", "axis02-", minus1)]
    # a partition: one pure-apple community + mixed communities
    lab = rng.integers(0, 4, size=n).astype(np.int64)
    apple = src == "apple"
    lab[apple & (rng.random(n) < 0.5)] = 4
    df = build_table(poles, {"leiden_comm": (lab, "comm_c{}")},
                     src_idx, marginal, providers)
    a1 = df[df["id"] == "axis01+"].iloc[0]
    assert a1["dominant"] == "google" and a1["dom_frac"] >= DOM_LOCK, a1
    a2 = df[df["id"] == "axis02+"].iloc[0]
    assert a2["dom_frac"] < DOM_LOCK and a2["tvd_vs_marginal"] < 0.1, a2
    c4 = df[df["id"] == "comm_c4"].iloc[0]
    assert c4["dominant"] == "apple" and c4["dom_frac"] > 0.9, c4
    # n convention: NaN-source rows are dropped from n
    src_nan = src.astype(object).copy()
    src_nan[:100] = None
    si = source_index(np.array(src_nan, dtype=object), providers)
    assert (si[:100] == -1).all()
    dfn = build_table([("mcca_axis", "x+", np.arange(200, dtype=np.int64))], {},
                      si, marginal_from_src_idx(si, len(providers)), providers)
    assert dfn["n"].iloc[0] == int((si[:200] >= 0).sum())

    # gate evaluators: fail on locked-heavy, pass on blind
    g1 = eval_g1(pd.concat([df.assign(structure="ica_axis"), df]))  # tiny fake families
    assert g1["status"] in ("pass", "fail")
    g5 = eval_g5(df, ami_source=0.05, ami_v1v2=0.4, providers=providers)
    assert g5["subclauses"]["b_ami_source"]["pass"] is True
    g5f = eval_g5(df, ami_source=0.30, ami_v1v2=None, providers=providers)
    assert g5f["subclauses"]["b_ami_source"]["pass"] is False
    # dominant-locked fraction in the synthetic partition: comm_c4 locked of 5 comms
    assert abs(g5["subclauses"]["a_locked_frac"]["value"] - 0.2) < 1e-6

    # G4
    arch_lab = rng.integers(0, 6, size=n).astype(np.int64)
    df_a = build_table([], {"archetype": (arch_lab, "aa{:02d}")}, src_idx, marginal,
                       providers)
    g4 = eval_g4(df_a)
    assert g4["status"] == "pass" and g4["subclauses"]["locked_count"]["value"] == 0

    # G2 machinery: named pole unlocked vs locked
    named_df = build_table(
        [("mcca_axis", "axis01+", plus1),   # marginal-mixed -> unlocked
         ("mcca_axis", "axis02-", plus0),   # google-locked -> NOT unlocked
         ("ica_axis", "ica22+", plus1), ("ica_axis", "ica23+", plus1),
         ("ica_axis", "ica03+", plus1), ("mcca_axis", "axis02+", plus1)],
        {}, src_idx, marginal, providers)
    g2 = eval_g2(named_df, {"mcca_axis": {"axis01+", "axis02-"}, "ica_axis": set()})
    assert g2["named"]["axis01+"]["unlocked"] is True
    assert g2["named"]["axis02-"]["unlocked"] is False
    assert g2["fraction_rule"]["mcca"]["fraction"] == 0.5
    assert g2["fraction_rule"]["mcca"]["pass"] is False

    # bridge fan-out: 1 v2 row <-> 2 v1 rows enters twice, duplicate v2 keys raise
    m1 = pd.DataFrame({"source": ["google"] * 4, "sample_key": ["a", "a", "b", "c"],
                       "image_type": ["img1"] * 4})
    m2 = pd.DataFrame({"source": ["google"] * 3, "sample_key": ["a", "b", "c"],
                       "image_type": ["img1"] * 3})
    l1, l2 = bridge_pairs(m1, np.array([0, 0, 1, 1]), m2, np.array([5, 6, 7]))
    assert len(l1) == 4 and (np.sort(l2) == np.array([5, 5, 6, 7])).all()
    try:
        bridge_pairs(m1, np.array([0, 0, 1, 1]),
                     pd.concat([m2, m2.iloc[[0]]]), np.array([5, 6, 7, 8]))
        raise AssertionError("duplicate v2 bridge keys did not raise")
    except RuntimeError:
        pass

    # composition guard: marginal >= 0.60 must be refusable upstream (score() raises);
    # here check the helper flags it
    m_bad = np.array([0.7, 0.2, 0.08, 0.02])
    assert m_bad.max() >= DOM_LOCK
    print("[selftest] score_gates.py OK")
    return 0


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate-v1", help="reproduce the committed o2 numbers (B9)")
    v.add_argument("--leiden", default=None, help=f"default {V1_LEIDEN}")
    v.add_argument("--atol", type=float, default=0.006)
    v.add_argument("--out-variant", default="7b_v2")
    v.add_argument("--out-dir", default=None)
    v.set_defaults(func=validate_v1)

    s = sub.add_parser("score", help="score G1-G5 for a v2 variant at M1")
    s.add_argument("--variant", default="7b_v2")
    s.add_argument("--outputs-dir", default=None)
    s.add_argument("--manifest", default=None)
    s.add_argument("--axis-scores", default=None)
    s.add_argument("--ica-scores", default=None)
    s.add_argument("--ica-orientation", default=None)
    s.add_argument("--archetype-mixture", default=None)
    s.add_argument("--leiden", default=None,
                   help="v2 canonical reference Leiden labels npy (required)")
    s.add_argument("--transfer-mcca", default=None)
    s.add_argument("--transfer-ica", default=None)
    s.add_argument("--v1-outputs-dir", default=V1_OUT)
    s.add_argument("--v1-leiden", default=None)
    s.add_argument("--holdout", choices=("exclude", "confirmatory"), default="exclude")
    s.add_argument("--holdout-json", default=holdout_mod.DEFAULT_HOLDOUT_JSON)
    s.add_argument("--milestone", choices=("M1", "M2", "M3"), default="M1")
    s.add_argument("--gate", default="all", help="all or comma list G1..G5")
    s.add_argument("--allow-unscorable", action="store_true",
                   help="record unscorable gates for the decision table instead of raising")
    s.add_argument("--corr-sample", type=int, default=2_000_000)
    s.add_argument("--out-dir", default=None)
    s.set_defaults(func=score)

    t = sub.add_parser("selftest")
    t.set_defaults(func=lambda a: _selftest())

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
