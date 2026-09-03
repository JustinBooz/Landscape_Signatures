"""
Step 24 — PERMANOVA variance decomposition: landscape vs capture nuisance.
================================================================================
The single global complement to s11b's per-cluster nuisance flags: how much of
the RAW-embedding distance structure is explained by GEOGRAPHY versus by
capture nuisances (source, image_type, is_ugc, season)? One-way PERMANOVA
(Anderson 2001 pseudo-F) per factor on cosine (squared-chord) distances over a
stratified sample, with permutation p-values, replicated over independent
seeds, plus RESTRICTED permutations (geography within source strata and vice
versa) as the confound control.

Registered verdict (config/stats_extension_preregistration.yaml, permanova
block): "landscape-driven" iff in EVERY replicate R2(geo) > max R2(nuisance)
AND p(geo) <= p_threshold, including the restricted-permutation geography p.

Honors the no-N x N rule: distances only on the registered ~8k sample per
replicate. RAW native embeddings only (never DR). NOT in run_pipeline.STEPS;
checkpoint-driven; CPU-only.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor

logger = config.setup_logging("s24_permanova")

PREREG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "config", "stats_extension_preregistration.yaml")
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def _load_prereg():
    """Registered PERMANOVA block. Under *_v2 the REGISTERED factor list must be
    the v2 amendment block (``permanova_v2`` — factors gain the v2 nuisances:
    camera_type, crop_version, license, fov_binned; drafted in
    v2/PREREG_AMENDMENTS_DRAFTS.md). Running v2 stats on the v1 factor list
    would silently narrow the registered battery, so its absence is a HARD
    ERROR, not a fallback (WSF_READINESS: "v2 amendment block required BEFORE
    the first v2 stats run")."""
    import yaml
    with open(PREREG_PATH) as f:
        full = yaml.safe_load(f)
    if config.VARIANT.endswith("_v2"):
        if "permanova_v2" not in full:
            raise SystemExit(
                f"[s24] {PREREG_PATH} has no `permanova_v2` block — the dated v2 "
                f"amendment (factors incl. camera_type/crop_version/license/"
                f"fov_binned, scope at N2) must be logged in "
                f"PREREG_AMENDMENTS.md and added to the yaml BEFORE the first v2 "
                f"stats run (draft: v2/PREREG_AMENDMENTS_DRAFTS.md). Refusing to "
                f"run the v1 factor list on a v2 corpus.")
        return full["permanova_v2"], full.get("seed", 42)
    return full["permanova"], full.get("seed", 42)


def _factor_frame(prereg):
    """Manifest-only factor table (leakage-safe: no location-derived sidecars),
    built GENERICALLY from the registered ``factors`` list:
      geo_cell50   — from lv95 coords (always built; the geography factor)
      season       — DJF/MAM/JJA/SON from capture_date (optional column, same
                     convention as s11b: absent -> degenerate "missing")
      fov_binned   — config.bin_fov over the continuous `fov` column (the
                     pinned recipe; B17)
      <anything else> — a manifest column as categorical
    Under *_v2 a missing required manifest column is a HARD ERROR (schema pin,
    B1); under v1 it degrades to "missing" with a warning (degenerate factors
    are then dropped + disclosed by run()).
    """
    import pandas as pd
    import pyarrow.parquet as pq
    is_v2 = config.VARIANT.endswith("_v2")
    cell_m = float(prereg["cell_km"]) * 1000.0
    factors = [str(x) for x in prereg["factors"]]
    special = {"geo_cell50", "season", "fov_binned"}
    plain = [f_ for f_ in factors if f_ not in special]
    # `source` is always needed (restricted-permutation strata) even if a
    # custom factor list were to omit it.
    plain_needed = list(dict.fromkeys(plain + ["source"]))
    want = ["lv95_easting", "lv95_northing"] + plain_needed
    if "season" in factors:
        want.append("capture_date")
    if "fov_binned" in factors:
        want.append("fov")
    have = set(pq.read_schema(config.manifest_path()).names)
    # capture_date stays optional in BOTH generations (registered convention).
    required = [c for c in want if c != "capture_date"]
    missing = [c for c in required if c not in have]
    if missing:
        msg = (f"[s24] manifest {config.manifest_path()} lacks columns {missing} "
               f"needed by the registered factor list {factors}.")
        if is_v2:
            raise SystemExit(msg + " Under *_v2 this is a schema-pin violation "
                             "(B1) — rebuild the manifest; never silently narrow "
                             "the registered battery.")
        logger.warning(msg + " — those factors degrade to 'missing' (degenerate, "
                       "dropped + disclosed).")
    man = pd.read_parquet(config.manifest_path(),
                          columns=[c for c in dict.fromkeys(want) if c in have])
    f = pd.DataFrame(index=man.index)
    f["geo_cell50"] = ((man["lv95_easting"] // cell_m).astype(np.int64) * 100_000
                       + (man["lv95_northing"] // cell_m).astype(np.int64))
    for c in plain_needed:
        f[c] = (man[c].astype(str).fillna("missing")
                if c in man.columns else "missing")
    if "season" in factors:
        if "capture_date" in man.columns:
            month = pd.to_datetime(man["capture_date"], errors="coerce").dt.month
            f["season"] = month.map(SEASON).fillna("missing")
        else:
            logger.warning("manifest has no capture_date — season factor degenerate")
            f["season"] = "missing"
    if "fov_binned" in factors and "fov" in man.columns:
        f["fov_binned"] = config.bin_fov(
            pd.to_numeric(man["fov"], errors="coerce").to_numpy(np.float64))
    elif "fov_binned" in factors:
        f["fov_binned"] = "missing"
    return f


def _stratified_sample(cells, n_sample, rng):
    """~n_sample rows spread over the occupied geo cells (cap per cell)."""
    order = np.argsort(cells, kind="stable")
    sc = cells[order]
    uniq, starts = np.unique(sc, return_index=True)
    bounds = np.append(starts, len(sc))
    cap = max(2, int(np.ceil(1.5 * n_sample / len(uniq))))
    take = []
    for i in range(len(uniq)):
        members = order[bounds[i]:bounds[i + 1]]
        if len(members) > cap:
            members = rng.choice(members, size=cap, replace=False)
        take.append(members)
    take = np.concatenate(take)
    if len(take) > n_sample:
        take = rng.choice(take, size=n_sample, replace=False)
    return np.sort(take)


def _cosine_d2(X):
    s = np.clip(X @ X.T, -1.0, 1.0)
    d2 = (2.0 - 2.0 * s).astype(np.float32)
    np.fill_diagonal(d2, 0.0)
    return d2


def _one_replicate(tag, factors, prereg, seed):
    rng = np.random.default_rng(seed)
    cells = factors["geo_cell50"].to_numpy()
    idx = _stratified_sample(cells, int(prereg["n_sample"]), rng)
    from s07l_geometry_concordance import _load_rows
    X = _load_rows(config.VARIANT, tag, idx)           # float32, unit-normed
    d2 = _cosine_d2(X)
    sub = factors.iloc[idx]
    n_perm = int(prereg["n_perm"])
    out = {"seed": int(seed), "n": int(len(idx)),
           "n_cells": int(np.unique(sub["geo_cell50"]).size), "factors": {}}
    for fac in prereg["factors"]:
        res = rigor.permanova(d2, sub[fac].to_numpy(), n_perm=n_perm,
                              rng=rng.integers(2**31))
        out["factors"][fac] = res
        logger.info(f"  seed={seed} {fac:<11} R2={res['R2']:.4f} F={res['F']:.1f} "
                    f"p={res['p']:.4g} (a={res['a']}, {res['method']})")
    # restricted permutations (confound control)
    out["restricted"] = {
        "geo_within_source": rigor.permanova(
            d2, sub["geo_cell50"].to_numpy(), n_perm=n_perm,
            strata=sub["source"].to_numpy(), rng=rng.integers(2**31)),
        "source_within_geo": rigor.permanova(
            d2, sub["source"].to_numpy(), n_perm=n_perm,
            strata=sub["geo_cell50"].to_numpy(), rng=rng.integers(2**31)),
    }
    for k, v in out["restricted"].items():
        logger.info(f"  seed={seed} {k:<18} R2={v['R2']:.4f} p={v['p']:.4g}")
    return out


def run(args):
    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "stats_ext")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"permanova_{tag}.json")
    if os.path.exists(out_json) and not args.force:
        logger.info(f"checkpoint present, skipping: {out_json}")
        return 0

    prereg, seed0 = _load_prereg()
    factors = _factor_frame(prereg)
    # Drop degenerate factors (<2 levels, e.g. season when capture_date is
    # absent) — a single-level factor has no between-group SS and would make
    # the PERMANOVA vacuous. Skips are disclosed in the report.
    skipped = [fac for fac in prereg["factors"]
               if factors[fac].nunique() < 2]
    if skipped:
        logger.warning(f"degenerate factors skipped (single level): {skipped}")
        prereg = dict(prereg)
        prereg["factors"] = [fac for fac in prereg["factors"]
                             if fac not in skipped]
    logger.info(f"variant={config.VARIANT} tag={tag} replicates={prereg['replicates']} "
                f"n_sample={prereg['n_sample']} n_perm={prereg['n_perm']}")

    reps = [_one_replicate(tag, factors, prereg, seed0 + r)
            for r in range(int(prereg["replicates"]))]

    # registered verdict
    pthr = float(prereg["p_threshold"])
    nuis = [f for f in prereg["factors"] if f != "geo_cell50"]
    ok_each = []
    for rep in reps:
        g = rep["factors"]["geo_cell50"]
        cond = (g["p"] <= pthr
                and all(g["R2"] > rep["factors"][f]["R2"] for f in nuis)
                and rep["restricted"]["geo_within_source"]["p"] <= pthr)
        ok_each.append(bool(cond))
    verdict = "landscape-driven" if all(ok_each) else "NOT confirmed landscape-driven"

    def _agg(path):
        vals = []
        for rep in reps:
            node = rep
            for k in path:
                node = node[k]
            vals.append(node)
        return {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                "max": float(np.max(vals))}

    summary = {f: {"R2": _agg(["factors", f, "R2"]), "p_max": max(r["factors"][f]["p"] for r in reps)}
               for f in prereg["factors"]}
    summary["geo_within_source"] = {"R2": _agg(["restricted", "geo_within_source", "R2"]),
                                    "p_max": max(r["restricted"]["geo_within_source"]["p"] for r in reps)}

    report = {"step": "s24_permanova", "variant": config.VARIANT, "tag": tag,
              "prereg": prereg, "factors_skipped": skipped,
              "replicates": reps, "summary": summary,
              "verdict": verdict, "verdict_per_replicate": ok_each,
              "verdict_rule": ("landscape-driven iff EVERY replicate: R2(geo) > "
                               "max R2(nuisance) AND p(geo) <= p_threshold AND "
                               "restricted geo-within-source p <= p_threshold")}
    if config.VARIANT.startswith("aim"):
        report["aim_caveat"] = (
            "aim_v2 is a deliberately-weaker ONE-DIRECTIONAL robustness control "
            "(PREREG_AMENDMENTS #4); disambiguate as aim_v2/native4096 vs "
            "7b_v2/native4096 in any cross-backbone table — same tag string, "
            "unrelated spaces.")
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)

    md = [f"# s24 PERMANOVA — {config.VARIANT} / {tag}", "",
          f"**Verdict: {verdict}** ({sum(ok_each)}/{len(ok_each)} replicates pass)", "",
          "| factor | R2 mean [min,max] | max p |", "|---|---|---|"]
    for f_, s in summary.items():
        md.append(f"| {f_} | {s['R2']['mean']:.4f} [{s['R2']['min']:.4f},"
                  f"{s['R2']['max']:.4f}] | {s['p_max']:.4g} |")
    with open(out_json.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    logger.info(f"verdict: {verdict}; wrote {out_json}")
    return 0


def selftest():
    """Planted geography effect + independent nuisance through the real paths."""
    rng = np.random.default_rng(0)
    n, d = 400, 24
    geo = rng.integers(0, 5, size=n)
    centers = rng.standard_normal((5, d)) * 1.5
    X = centers[geo] + rng.standard_normal((n, d))
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    nui = rng.integers(0, 3, size=n)
    d2 = _cosine_d2(X)
    g = rigor.permanova(d2, geo, n_perm=199, rng=0)
    u = rigor.permanova(d2, nui, n_perm=199, rng=0)
    gr = rigor.permanova(d2, geo, n_perm=199, strata=nui, rng=0)
    assert g["p"] <= 0.01 and g["R2"] > u["R2"] and u["p"] > 0.05, (g, u)
    assert gr["p"] <= 0.01 and gr["restricted"], gr
    # stratified sampler: respects cap + total
    cells = rng.integers(0, 40, size=20_000)
    idx = _stratified_sample(cells, 2000, rng)
    assert len(idx) == 2000 and len(np.unique(idx)) == 2000
    print(f"s24 SELFTEST PASS  (R2_geo={g['R2']:.3f} p={g['p']:.4g} | "
          f"R2_nui={u['R2']:.3f} p={u['p']:.3g} | restricted p={gr['p']:.4g})")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else run(a))
