"""
Step 07m — bias-robust intrinsic-dimension cross-check (DANCo + FisherS + PH-dim).
================================================================================
s07j reports Levina-Bickel MLE + TwoNN — neighbour-MLE estimators with a
documented DOWNWARD bias at high true-ID (and TwoNN runs HOT on curved
supports), both ultimately bounded by the Eckmann-Ruelle sample-size ceiling
~2*log10(n). This step adds three estimators from DIFFERENT families so the
shape of their (dis)agreement is the signal, not a single biased point:

  - DANCo   (Ceruti 2014)      — nearest-neighbour NORM + pairwise ANGLE
                                 concentration, calibrated against matched-n
                                 synthetic d-ball references; the calibration
                                 INVERTS the high-d MLE bias (battery: recovers
                                 d=20 at n=8k where LB reads ~8).
  - FisherS (Albergante 2019)  — linear-separability / concentration-of-measure;
                                 immune to the neighbour-MLE bias.
  - PH-dim  (Birdal 2021)      — topological MST-persistence power-law scaling.

All three (+ the Eckmann-Ruelle ceiling helper) are tested primitives in
rigor.py. RAW native embeddings only (never DR). No N x N: every estimator runs
on a sampled pool of <= a few thousand points per draw. NOT in
run_pipeline.STEPS; checkpoint-driven; CPU-only.

Run:  REDUCTION_TAG=native4096 LANDSCAPE_VARIANT=7b \
        conda run -n baukultur_vpr python s07m_id_extra.py
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor

logger = config.setup_logging("s07m_id_extra")

SEED = 42
POOL = int(os.environ.get("S07M_POOL", "20000"))   # rows loaded once; estimators subsample
SEEDS = [0, 1, 2]                                   # independent draws -> spread


def _out_json(tag):
    return os.path.join(config.OUTPUT_DIR, f"id_extra_{tag}.json")


def _input_fingerprint(tag):
    """Stat fingerprint of this step's inputs (B3/D16 checkpoint rule): the
    normed memmap + shape sidecar + manifest. The bare-existence checkpoint at
    the same filename would silently skip after an M-ladder embedding swap."""
    paths = [config.reduced_embeddings_path(tag), config.reduced_shape_path(tag),
             config.manifest_path()]
    paths = [p for p in paths if os.path.exists(p)]
    return config.pt_set_fingerprint(paths) if paths else None


def _manifest_n():
    import pyarrow.parquet as pq
    return pq.ParquetFile(config.manifest_path()).metadata.num_rows


def _s07j_headline(tag):
    """Pull the full-data LB / TwoNN dedup headline from s07j, if present."""
    p = os.path.join(config.OUTPUT_DIR, f"intrinsic_dim_crosscheck_{tag}.json")
    if not os.path.exists(p):
        return None
    h = json.load(open(p)).get("headline", {})
    return {"lb_k20_dedup": h.get("lb_k20_dedup_collapsed"),
            "twonn_dedup": h.get("twonn_dedup_collapsed"),
            "twonn_prefix": h.get("twonn_prefix_masked")}


def _agg(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(v)), "min": float(np.min(v)),
            "max": float(np.max(v)), "n": len(v)}


def _fmt(v):
    return f"{v:.1f}" if (isinstance(v, (int, float)) and v is not None and np.isfinite(v)) else "—"


def _recover_tol(est, truth, tol=0.25):
    return est is not None and np.isfinite(est) and abs(est - truth) <= tol * truth


def _ball(n, d, rng):
    g = rng.standard_normal((n, d)); g /= np.linalg.norm(g, axis=1, keepdims=True)
    return (g * (rng.random(n) ** (1.0 / d))[:, None]).astype(np.float64)


def _battery(D, n_sample, n_pairs, rng, d_trues=(8, 14, 20, 27, 40)):
    """Matched-n KNOWN-ANSWER battery: simulate uniform d-balls at the SAME n the
    headline estimate uses, and see which d_true each estimator still recovers
    vs where it saturates. Non-circular for FisherS/PH-dim (different families);
    for DANCo the identifiability range is the honest signal (flat objective =
    unresolved). The largest recovered d_true is the estimator's RESOLVING
    CEILING at this n — the real-data estimate is only credible at/below it."""
    rows = []
    for d in d_trues:
        if d >= D:
            continue
        X = _ball(n_sample, d, rng)
        dc = rigor.danco(X, k=10, n_sample=n_sample, n_ref=1500, n_pairs=n_pairs,
                         rng=rng.integers(2 ** 31))
        fs = rigor.fisher_separability(X, n_sample=n_sample, n_repeats=3,
                                       rng=rng.integers(2 ** 31))["d"]
        ph = rigor.ph_dimension(X, n_repeats=3, max_size=min(2000, n_sample),
                                rng=rng.integers(2 ** 31))["d"]
        rows.append({"d_true": int(d), "danco": dc["d"],
                     "danco_ident": dc["d_identifiable_range"], "fisher": fs,
                     "ph_dim": ph, "danco_ok": _recover_tol(dc["d"], d),
                     "fisher_ok": _recover_tol(fs, d), "ph_ok": _recover_tol(ph, d)})
        logger.info(f"  battery d_true={d}: DANCo={dc['d']} (ident {dc['d_identifiable_range']}) "
                    f"FisherS={fs} PH={ph}")

    def ceiling(key):
        ok = [r["d_true"] for r in rows if r[key]]
        return int(max(ok)) if ok else None
    return {"rows": rows, "n_sample": int(n_sample), "tol": 0.25,
            "resolving_ceiling": {"danco": ceiling("danco_ok"),
                                  "fisher": ceiling("fisher_ok"),
                                  "ph_dim": ceiling("ph_ok")}}


def _nsweep(X, rng, n_grid=(2000, 6000, 20000), k=10):
    """Estimate-vs-n: does the estimate plateau (real geometry) or keep climbing
    (small-sample artifact)? Raises the per-sample ceiling 6.6 -> ~8.9."""
    rows, n = [], len(X)
    for ns in n_grid:
        if ns > n:
            continue
        dc = [rigor.danco(X, k=k, n_sample=ns, n_ref=1500, rng=rng.integers(2 ** 31))
              for _ in range(2)]
        d_dc = float(np.median([d["d"] for d in dc if d["d"]]))
        fs = rigor.fisher_separability(X, n_sample=ns, n_repeats=2, rng=rng.integers(2 ** 31))["d"]
        ph = rigor.ph_dimension(X, n_repeats=3, max_size=min(2000, ns), rng=rng.integers(2 ** 31))["d"]
        cap = rigor.eckmann_ruelle_ceiling(ns)
        rows.append({"n": int(ns), "ceiling": cap, "danco": d_dc, "fisher": fs, "ph_dim": ph})
        logger.info(f"  nsweep n={ns}: DANCo={d_dc:.1f} FisherS={fs} PH={ph} (ceiling {cap:.1f})")
    plateau = None
    if len(rows) >= 2 and rows[-2]["danco"] and rows[-1]["danco"]:
        a, b = rows[-2]["danco"], rows[-1]["danco"]
        plateau = bool(abs(b - a) / max(a, b) < 0.12)
    return {"rows": rows, "danco_converged": plateau,
            "note": ("DANCo stable across n -> not a small-sample artifact" if plateau
                     else "DANCo still moving with n -> treat the value as a lower bound")}


def _defensible(panel, battery, nsweep, er_full):
    """Synthesize the one defensible statement from floor + robust consensus +
    battery resolving ceiling + n-sweep convergence."""
    dc = panel["danco"]["median"]; ph = panel["ph_dimension"]["median"]
    fs = panel["fisher_separability"]["median"]
    cons = float(np.median([v for v in (dc, ph) if v is not None])) if (dc or ph) else None
    dceil = (battery or {}).get("resolving_ceiling", {}).get("danco")
    credible = bool(dc is not None and dceil is not None and dc <= dceil)
    converged = (nsweep or {}).get("danco_converged")
    if cons is None:
        stmt = "insufficient estimates"
    elif credible:
        stmt = (f"Defensible best estimate ~{cons:.0f} (DANCo+PH-dim consensus); "
                f"within the matched-n battery's DANCo resolving ceiling "
                f"({dceil}), so the value is credible, not instrument over-reach. "
                f"Floor (neighbour-MLE pinned at the Eckmann-Ruelle ceiling) "
                f">= {er_full:.0f}; FisherS {fs:.0f} as a loose upper bound."
                + ("" if converged is None else
                   f" n-sweep {'CONVERGED' if converged else 'still climbing'}."))
    else:
        stmt = (f"Robust consensus ~{cons:.0f} EXCEEDS the matched-n battery's "
                f"DANCo resolving ceiling ({dceil}) at this n — report ~{cons:.0f} "
                f"as an UPPER INDICATION only; the DEFENSIBLE claim is ID >= "
                f"{max(er_full, dceil or 0):.0f} (above the neighbour-MLE floor, "
                f"below where the instrument is certified to resolve at n).")
    return {"robust_consensus_danco_ph": (round(cons, 1) if cons else None),
            "floor_eckmann_ruelle": round(er_full, 1),
            "upper_indication_fisher": fs,
            "danco_battery_resolving_ceiling": dceil,
            "consensus_within_resolving_ceiling": credible,
            "nsweep_converged": converged, "statement": stmt}


def run(args):
    tag = config.active_reduction_tag()
    out = _out_json(tag)
    input_fp = _input_fingerprint(tag)
    if os.path.exists(out) and not args.force:
        if input_fp is not None:
            recorded = (json.load(open(out)) or {}).get("input_fingerprint", "")
            config.check_input_fingerprint(
                recorded, input_fp, f"s07m report {out}", log=logger,
                rebuild_hint=f"rm {out} (or --force)")
        logger.info(f"checkpoint present, skipping: {out}")
        return 0

    t0 = time.time()
    n_full = _manifest_n()
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(n_full, min(POOL, n_full), replace=False))
    from s07l_geometry_concordance import _load_rows
    X = _load_rows(config.VARIANT, tag, rows)          # float32, unit-normed
    logger.info(f"variant={config.VARIANT} tag={tag} pool={len(X):,}/{n_full:,} "
                f"D={X.shape[1]} loaded in {time.time()-t0:.1f}s")

    danco = [rigor.danco(X, k=10, n_sample=2000, n_ref=1500, rng=s) for s in SEEDS]
    logger.info("danco: " + ", ".join(f"d={d['d']}(biased {d['d_norm_biased']:.1f})"
                                      for d in danco))
    fisher = [rigor.fisher_separability(X, n_sample=2000, n_repeats=5, rng=s) for s in SEEDS]
    logger.info("fisherS: " + ", ".join(f"d={f['d']}" for f in fisher))
    phdim = [rigor.ph_dimension(X, n_repeats=5, max_size=2000, rng=s) for s in SEEDS]
    logger.info("ph-dim: " + ", ".join(f"d={p['d']}(r2={p['fit_r2']:.2f})" for p in phdim))

    er_full = rigor.eckmann_ruelle_ceiling(n_full)
    er_sample = rigor.eckmann_ruelle_ceiling(2000)
    panel = {
        "danco": _agg([d["d"] for d in danco]),
        "danco_norm_biased": _agg([d["d_norm_biased"] for d in danco]),
        "fisher_separability": _agg([f["d"] for f in fisher]),
        "ph_dimension": _agg([p["d"] for p in phdim]),
    }
    s07j = _s07j_headline(tag)

    battery = None if args.no_battery else _battery(
        X.shape[1], 2000, 40000, np.random.default_rng(SEED + 7))
    if battery:
        logger.info(f"battery resolving ceiling: {battery['resolving_ceiling']}")
    nsweep = None if args.no_nsweep else _nsweep(X, np.random.default_rng(SEED + 13))
    defensible = _defensible(panel, battery, nsweep, er_full)
    logger.info("DEFENSIBLE: " + defensible["statement"])

    report = {
        "step": "s07m_id_extra", "variant": config.VARIANT, "tag": tag,
        "input_fingerprint": input_fp,   # B3/D16: verified on checkpoint skip
        "n_full": int(n_full), "pool": int(len(X)), "D": int(X.shape[1]),
        "seed": SEED, "draw_seeds": SEEDS,
        "eckmann_ruelle_ceiling": {"full_data": er_full, "per_2000_sample": er_sample},
        "panel": panel,
        "defensible_estimate": defensible,
        "matched_n_battery": battery, "n_sweep": nsweep,
        "s07j_fulldata_headline": s07j,
        "raw_runs": {"danco": danco, "fisher": fisher, "ph": phdim},
        "interpretation": (
            "DANCo and FisherS are constructed to be robust to the high-d "
            "neighbour-MLE underestimation; PH-dim is a topological-scaling "
            "complement. DANCo's d_norm_biased is the uncalibrated norm-MLE (LB-"
            "like) — the gap d minus d_norm_biased is the bias DANCo's matched-n "
            "calibration removes. Estimates near/above the Eckmann-Ruelle ceiling "
            f"(full-data {er_full:.1f}) are sample-limited for the neighbour "
            "methods; DANCo/FisherS exceed it by calibration/concentration, not "
            "by raw resolution. Agreement across these independent families is the "
            "evidence; a large spread means the ID is genuinely unresolved, which "
            "we report as such rather than averaging.")
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out + ".tmp", out)

    md = [f"# s07m bias-robust ID cross-check — {config.VARIANT} / {tag}", "",
          f"- pool {len(X):,} raw {X.shape[1]}-D rows of {n_full:,}; "
          f"estimators subsample <= a few thousand per draw (no N x N)",
          f"- Eckmann-Ruelle ceiling: full-data **{er_full:.1f}**, "
          f"per-2000-sample {er_sample:.1f}", "",
          "| estimator | family | d (median [min,max]) |", "|---|---|---|",
          f"| DANCo | norm+angle, calibrated | {panel['danco']['median']} "
          f"[{panel['danco']['min']},{panel['danco']['max']}] |",
          f"| &nbsp;&nbsp;↳ norm-MLE (uncalibrated, LB-like) | neighbour-MLE | "
          f"{panel['danco_norm_biased']['median']} |",
          f"| FisherS | separability | {panel['fisher_separability']['median']} "
          f"[{panel['fisher_separability']['min']},{panel['fisher_separability']['max']}] |",
          f"| PH-dim | topological scaling | {panel['ph_dimension']['median']} "
          f"[{panel['ph_dimension']['min']},{panel['ph_dimension']['max']}] |"]
    if s07j:
        md += ["", "Full-data s07j (neighbour-MLE, all 7.2M rows):",
               f"- Levina-Bickel k20 (dedup): {s07j['lb_k20_dedup']}",
               f"- TwoNN (dedup): {s07j['twonn_dedup']}"]
    md += ["", "## Defensible estimate", "", "**" + defensible["statement"] + "**", ""]
    if battery:
        rc = battery["resolving_ceiling"]
        md += [f"## Matched-n known-answer battery (recover d_true at n={battery['n_sample']})",
               "", "| d_true | DANCo (ident range) | FisherS | PH-dim |", "|---|---|---|---|"]
        for r in battery["rows"]:
            md.append(f"| {r['d_true']} | {_fmt(r['danco'])} {r['danco_ident']} | "
                      f"{_fmt(r['fisher'])} | {_fmt(r['ph_dim'])} |")
        md += ["", f"- resolving ceiling @ n={battery['n_sample']} (largest d_true "
               f"recovered within {battery['tol']:.0%}): DANCo **{rc['danco']}**, "
               f"FisherS {rc['fisher']}, PH-dim {rc['ph_dim']}", ""]
    if nsweep:
        md += ["## Estimate-vs-n sweep", "",
               "| n | E-R ceiling | DANCo | FisherS | PH-dim |", "|---|---|---|---|---|"]
        for r in nsweep["rows"]:
            md.append(f"| {r['n']} | {r['ceiling']:.1f} | {_fmt(r['danco'])} | "
                      f"{_fmt(r['fisher'])} | {_fmt(r['ph_dim'])} |")
        md += ["", f"- DANCo converged: **{nsweep['danco_converged']}** — {nsweep['note']}", ""]
    md += ["", report["interpretation"], ""]
    with open(out.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md))
    logger.info(f"wrote {out} in {time.time()-t0:.1f}s")
    return 0


def selftest():
    """Estimators on a known 12-ball (n=6000): DANCo/FisherS recover ~12 and
    beat the uncalibrated norm-MLE; PH-dim is in range; ceiling is sane."""
    rng = np.random.default_rng(0)
    g = rng.standard_normal((6000, 12)); g /= np.linalg.norm(g, axis=1, keepdims=True)
    X = (g * (rng.random(6000) ** (1 / 12))[:, None]).astype(np.float32)
    dc = rigor.danco(X, k=10, n_sample=2000, n_ref=1200, rng=1)
    fs = rigor.fisher_separability(X, n_sample=1500, n_repeats=3, rng=1)["d"]
    ph = rigor.ph_dimension(X, n_repeats=3, max_size=1500, rng=1)["d"]
    assert dc["d"] is not None and abs(dc["d"] - 12) <= 3, dc
    assert dc["d"] > dc["d_norm_biased"], dc
    assert fs is not None and abs(fs - 12) / 12 < 0.30, fs
    assert ph is not None and ph > 0, ph
    assert rigor.eckmann_ruelle_ceiling(7_215_142) > rigor.eckmann_ruelle_ceiling(2000)
    print(f"s07m SELFTEST PASS  (DANCo={dc['d']:.1f} vs norm-MLE={dc['d_norm_biased']:.1f}, "
          f"FisherS={fs:.1f}, PH-dim={ph:.1f})")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-battery", action="store_true", help="skip the matched-n known-answer battery")
    ap.add_argument("--no-nsweep", action="store_true", help="skip the estimate-vs-n sweep")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else run(a))
