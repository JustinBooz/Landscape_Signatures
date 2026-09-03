"""
calibrate_criteria_v2.py — activate the two TBD s14 gates from the v2 s13 null
===============================================================================
B3 backlog item ("calibrate the two inactive s14 gates", v2/DEFERRED_BACKLOG.md
§B3 + §2.2; WSF_READINESS s14:39 fix; registered obligation in the WP4 draft
amendment, v2/PREREG_AMENDMENTS_DRAFTS.md).

WHAT IT DOES
  Reads the size-binned permutation-null score distributions that s13 persists
  (negative_control_null_distributions.parquet — the B3 calibration hook), and
  derives the two perpetually-TBD candidate-signature thresholds from their
  pre-registered percentiles:

    spatial_coherence_min = P{coh_pct}  of the pooled null spatial-coherence
                            distribution (median pairwise distance, metres —
                            SMALLER is more coherent, so the gate in s14 is
                            score <= threshold and the calibrated value is a
                            LOW percentile, default p1);
    geodata_purity_min    = P{pur_pct}  of the pooled null geodata-purity
                            distribution (LARGER is purer, gate is
                            score >= threshold, default p99).

  It then rewrites config/candidate_signature_criteria_v2.yaml IN PLACE by
  targeted text substitution (the file's registered comments are preserved —
  a yaml round-trip would destroy them): the two TBD values become numbers,
  calibration_status is updated, and a marker-delimited `calibration:`
  provenance block (source parquet + sha256, variant/tag/milestone, percentile
  rules, per-size-bin percentiles, previous values) is appended/replaced.
  s14_final_assembly consumes the file unchanged — its _num() parser reads the
  numeric values and the two gates flip from INACTIVE to ACTIVE on the next
  s14 run.

WHERE IT RUNS IN THE v2 CAMPAIGN
  Between the phase-1 core pipeline (s13 runs inside run_pipeline --start 7
  --end 14) and the phase-3 terminal `s14 --require-gates` re-run of
  _run_wsf_v2.sh, once per milestone, scored on the gate-carrying variant:

    env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
        python calibrate_criteria_v2.py

  NOTE the driver does not invoke this yet (one-line addition owed to
  _run_wsf_v2.sh phase 3, before p3.7b_v2.s14_terminal). The recalibration
  must also be logged as a dated entry in v2/PREREG_AMENDMENTS.md (this script
  prints the draft text) BEFORE any v2 candidate list is quoted.

SELFTEST (CPU-only, no pipeline outputs needed):
    python calibrate_criteria_v2.py --selftest
"""

import argparse
import datetime
import hashlib
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_COHERENCE_PERCENTILE = 1.0   # left tail: more compact than 99% of null
DEFAULT_PURITY_PERCENTILE = 99.0     # right tail: purer than 99% of null
MIN_NULL_N_DEFAULT = 1000            # refuse to calibrate on a thin null

BLOCK_BEGIN = "# --- BEGIN calibration provenance (calibrate_criteria_v2.py; machine-managed) ---"
BLOCK_END = "# --- END calibration provenance ---"

METRIC_SPECS = {
    # metric name in the s13 null parquet -> (yaml key, percentile kwarg, tail, round digits)
    "spatial_coherence": ("spatial_coherence_min", "coherence_percentile", "left", 1),
    "geodata_purity": ("geodata_purity_min", "purity_percentile", "right", 4),
}


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def derive_thresholds(null_df, coherence_percentile, purity_percentile,
                      min_null_n=MIN_NULL_N_DEFAULT):
    """Derive the two gate thresholds from the s13 null-distribution parquet.

    Returns dict: yaml_key -> {'value', 'raw_value', 'percentile', 'tail',
    'n_null', 'per_size_bin': [{size_bin, bin_lo, bin_hi, n, percentile_value}]}.
    Pooled across size bins (the s14 gate is a single scalar applied to every
    cluster; the size-matched test is already carried per-cluster by the s13
    p-values — this scalar gate is the registered coarse constraint on top).
    """
    for col in ("metric", "size_bin", "bin_lo", "bin_hi", "value"):
        if col not in null_df.columns:
            raise ValueError(f"null-distributions parquet lacks column {col!r} "
                             f"(have {list(null_df.columns)}) — not an s13 "
                             f"negative_control_null_distributions.parquet?")
    pcts = {"coherence_percentile": float(coherence_percentile),
            "purity_percentile": float(purity_percentile)}
    for name, pct in (("coherence", pcts["coherence_percentile"]),
                      ("purity", pcts["purity_percentile"])):
        if not (0.0 < pct < 100.0):
            raise ValueError(f"{name} percentile must be in (0, 100), got {pct}")

    out = {}
    for metric, (key, pct_name, tail, nd) in METRIC_SPECS.items():
        sub = null_df[null_df["metric"] == metric]
        n = len(sub)
        if n == 0:
            raise ValueError(f"null-distributions parquet has NO draws for "
                             f"metric {metric!r} — s13 output incomplete.")
        if n < min_null_n:
            raise ValueError(
                f"only {n} null draws for {metric!r} (< {min_null_n} floor) — "
                f"refusing to calibrate a registered gate on a thin null; "
                f"re-run s13 or pass --min-null-n for a dev run.")
        pct = pcts[pct_name]
        vals = sub["value"].to_numpy(dtype=np.float64)
        raw = float(np.percentile(vals, pct))
        per_bin = []
        for b, bsub in sub.groupby("size_bin"):
            per_bin.append({
                "size_bin": int(b),
                "bin_lo": float(bsub["bin_lo"].iloc[0]),
                "bin_hi": float(bsub["bin_hi"].iloc[0]),
                "n": int(len(bsub)),
                "percentile_value": float(np.percentile(
                    bsub["value"].to_numpy(dtype=np.float64), pct)),
            })
        out[key] = {
            "value": round(raw, nd),
            "raw_value": raw,
            "percentile": pct,
            "tail": tail,
            "n_null": n,
            "per_size_bin": sorted(per_bin, key=lambda d: d["size_bin"]),
        }
    return out


def _sub_threshold_line(text, key, value, stamp):
    """Replace the value of `  <key>: <anything>` (TBD or a previous number)
    with the calibrated number + a trailing stamp comment. Exactly-one-match
    contract — fail loudly on 0 or >1."""
    pat = re.compile(rf"(?m)^(\s*{re.escape(key)}:)[^\n]*$")
    hits = pat.findall(text)
    if len(hits) != 1:
        raise ValueError(f"expected exactly one `{key}:` line in the criteria "
                         f"yaml, found {len(hits)} — refusing to edit.")
    return pat.sub(rf"\g<1> {value}   # CALIBRATED {stamp}", text)


def _sub_status_line(text, new_status):
    pat = re.compile(r"(?m)^calibration_status:[^\n]*$")
    hits = pat.findall(text)
    if len(hits) != 1:
        raise ValueError(f"expected exactly one top-level calibration_status "
                         f"line, found {len(hits)} — refusing to edit.")
    return pat.sub(f"calibration_status: {new_status}", text)


def _strip_provenance_block(text):
    """Remove an existing marker-delimited provenance block (recalibration).
    MUST run before the threshold-line substitution — the block itself nests
    `spatial_coherence_min:` keys that would break the exactly-one-match
    contract."""
    if BLOCK_BEGIN not in text:
        return text
    pat = re.compile(re.escape(BLOCK_BEGIN) + r".*?" + re.escape(BLOCK_END) + r"\n?",
                     re.DOTALL)
    if len(pat.findall(text)) != 1:
        raise ValueError("malformed provenance block markers in criteria "
                         "yaml — repair by hand before recalibrating.")
    return pat.sub("", text).rstrip("\n") + "\n"


def _append_provenance_block(text, block_yaml_text):
    block = f"{BLOCK_BEGIN}\n{block_yaml_text.rstrip()}\n{BLOCK_END}\n"
    if not text.endswith("\n"):
        text += "\n"
    return text + "\n" + block


def calibrate(null_dists_path, criteria_path, out_path, coherence_percentile,
              purity_percentile, min_null_n=MIN_NULL_N_DEFAULT,
              expect_variant=None, expect_tag=None, milestone="M1",
              dry_run=False, logger=None):
    """Full calibration flow. Returns (thresholds dict, new yaml text)."""
    def log(msg):
        (logger.info if logger else print)(msg)

    if not os.path.exists(null_dists_path):
        raise FileNotFoundError(
            f"s13 null-distributions parquet missing: {null_dists_path} — run "
            f"s13_negative_controls first (a pre-patch s13 output lacks it; "
            f"delete negative_control_pvalues.parquet and re-run s13).")
    null_df = pd.read_parquet(null_dists_path)

    # Provenance cross-checks against the parquet's own stamps (when present).
    for col, expect in (("variant", expect_variant), ("reduction_tag", expect_tag)):
        if expect is not None and col in null_df.columns:
            got = set(null_df[col].unique())
            if got != {expect}:
                raise ValueError(f"null-distributions parquet {col}={got} but the "
                                 f"active configuration expects {expect!r} — "
                                 f"wrong variant's s13 output.")

    thresholds = derive_thresholds(null_df, coherence_percentile,
                                   purity_percentile, min_null_n=min_null_n)

    with open(criteria_path) as f:
        text = f.read()
    text = _strip_provenance_block(text)
    parsed_before = yaml.safe_load(text)
    if "candidate_signature_thresholds" not in (parsed_before or {}):
        raise ValueError(f"{criteria_path} has no candidate_signature_thresholds "
                         f"— not a criteria yaml.")
    prev = {k: parsed_before["candidate_signature_thresholds"].get(k)
            for k in ("spatial_coherence_min", "geodata_purity_min")}

    now = datetime.datetime.now().strftime("%Y-%m-%d")
    stamp = f"{now} from s13 null (see calibration block)"
    for key, t in thresholds.items():
        text = _sub_threshold_line(text, key, t["value"], stamp)
    status = f"CALIBRATED_FROM_V2_{milestone}_S13_NULL_{now}"
    text = _sub_status_line(text, status)

    prov = {
        "calibration": {
            "calibrated_date": now,
            "script": "graph_pipeline/calibrate_criteria_v2.py",
            "milestone": milestone,
            "variant": expect_variant,
            "reduction_tag": expect_tag,
            "null_dists_parquet": os.path.abspath(null_dists_path),
            "null_dists_sha256": _sha256(null_dists_path),
            "n_permutations": (int(null_df["n_permutations"].iloc[0])
                               if "n_permutations" in null_df.columns else None),
            "n_clusters": (int(null_df["n_clusters"].iloc[0])
                           if "n_clusters" in null_df.columns else None),
            "rule": {
                "spatial_coherence_min":
                    f"P{coherence_percentile:g} of the pooled s13 permutation-"
                    f"null spatial-coherence distribution (median pairwise "
                    f"distance, m; left tail — s14 gate passes when "
                    f"score <= threshold)",
                "geodata_purity_min":
                    f"P{purity_percentile:g} of the pooled s13 permutation-"
                    f"null geodata-purity distribution (right tail — s14 gate "
                    f"passes when score >= threshold)",
            },
            "thresholds": {
                k: {kk: t[kk] for kk in
                    ("value", "raw_value", "percentile", "tail", "n_null",
                     "per_size_bin")}
                for k, t in thresholds.items()
            },
            "previous_values": prev,
            "registered_obligation":
                "Log this recalibration as a dated entry in "
                "v2/PREREG_AMENDMENTS.md before quoting any v2 candidate list "
                "(WP4 draft amendment; B3 backlog).",
        }
    }
    block_yaml = yaml.safe_dump(prov, default_flow_style=False, sort_keys=False)
    text = _append_provenance_block(text, block_yaml)

    # Validate the result end-to-end the way s14 will consume it.
    parsed = yaml.safe_load(text)
    th = parsed["candidate_signature_thresholds"]
    for key, t in thresholds.items():
        got = float(th[key])                      # s14 _num() semantics
        if abs(got - t["value"]) > 1e-9:
            raise AssertionError(f"round-trip mismatch for {key}: yaml has "
                                 f"{got}, derived {t['value']}")
    if parsed.get("calibration_status") != status:
        raise AssertionError("calibration_status did not update")
    if parsed.get("calibration", {}).get("null_dists_sha256") != \
            prov["calibration"]["null_dists_sha256"]:
        raise AssertionError("provenance block did not round-trip")

    for key, t in thresholds.items():
        log(f"  {key} = {t['value']}  (P{t['percentile']:g}, {t['tail']} tail, "
            f"n_null={t['n_null']:,}; was {prev[key]!r})")
    if dry_run:
        log(f"  [dry-run] NOT writing {out_path}")
    else:
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, out_path)
        log(f"  calibrated criteria written: {out_path}")
        log(f"  calibration_status: {status}")

    return thresholds, text


def amendment_draft(thresholds, milestone, variant, tag, null_dists_path):
    now = datetime.datetime.now().strftime("%Y-%m-%d")
    t_coh = thresholds["spatial_coherence_min"]
    t_pur = thresholds["geodata_purity_min"]
    return (
        f"- **DRAFT ({now}) — candidate-signature criteria v2 recalibration "
        f"(B3 gate activation; {milestone}, {variant}/{tag}).** The two "
        f"perpetually-TBD gates are ACTIVATED from the v2 {milestone} s13 "
        f"permutation null ({os.path.basename(null_dists_path)}): "
        f"`spatial_coherence_min: {t_coh['value']}` m (P{t_coh['percentile']:g} "
        f"of the pooled null, left tail, n={t_coh['n_null']:,}) and "
        f"`geodata_purity_min: {t_pur['value']}` (P{t_pur['percentile']:g}, "
        f"right tail, n={t_pur['n_null']:,}); calibration_status updated; full "
        f"provenance (sha256, per-size-bin percentiles) in the yaml's "
        f"calibration block. Derived by calibrate_criteria_v2.py before any "
        f"v2 candidate list was quoted (pre-outcome for the gate values: "
        f"thresholds are functions of the null only, never of the observed "
        f"cluster scores)."
    )


# ---------------------------------------------------------------------------
# selftest — synthetic null distributions, temp criteria clone, full flow
# ---------------------------------------------------------------------------
def selftest():
    print("[selftest] calibrate_criteria_v2 ...")
    rng = np.random.default_rng(0)
    tmpdir = tempfile.mkdtemp(prefix="calib_criteria_selftest_")

    # Synthetic s13-shaped null parquet: two size bins per metric, known values.
    coh = rng.uniform(5_000.0, 60_000.0, size=4_000)     # metres, like v1 nulls
    pur = rng.beta(2.0, 8.0, size=4_000)                  # purity in (0, 1)
    rows = []
    for metric, vals in (("spatial_coherence", coh), ("geodata_purity", pur)):
        half = len(vals) // 2
        for b, chunk in ((3, vals[:half]), (5, vals[half:])):
            rows.append(pd.DataFrame({
                "metric": metric, "size_bin": b,
                "bin_lo": float(b * 100), "bin_hi": float((b + 1) * 100),
                "value": chunk}))
    null_df = pd.concat(rows, ignore_index=True)
    null_df["variant"] = "7b_v2"
    null_df["reduction_tag"] = "native4096"
    null_df["n_clusters"] = 116
    null_df["n_permutations"] = 100
    null_path = os.path.join(tmpdir, "negative_control_null_distributions.parquet")
    null_df.to_parquet(null_path, index=False)

    # Criteria clone: the REAL v2 edition text (so the substitution patterns
    # are tested against the registered file's exact shape).
    real = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                        "config", "candidate_signature_criteria_v2.yaml")
    with open(real) as f:
        crit_text = f.read()
    crit_path = os.path.join(tmpdir, "criteria.yaml")
    with open(crit_path, "w") as f:
        f.write(crit_text)

    out_path = os.path.join(tmpdir, "criteria_calibrated.yaml")
    thresholds, _ = calibrate(
        null_path, crit_path, out_path,
        coherence_percentile=1.0, purity_percentile=99.0, min_null_n=100,
        expect_variant="7b_v2", expect_tag="native4096", milestone="M1")

    # 1) derived values equal np.percentile of the synthetic pools
    assert abs(thresholds["spatial_coherence_min"]["raw_value"]
               - np.percentile(coh, 1.0)) < 1e-9
    assert abs(thresholds["geodata_purity_min"]["raw_value"]
               - np.percentile(pur, 99.0)) < 1e-9
    # sanity: tails on the correct side
    assert thresholds["spatial_coherence_min"]["value"] < np.median(coh)
    assert thresholds["geodata_purity_min"]["value"] > np.median(pur)

    # 2) output parses; TBD gone; s14 _num() semantics succeed; gates ACTIVE
    parsed = yaml.safe_load(open(out_path))
    th = parsed["candidate_signature_thresholds"]
    for key in ("spatial_coherence_min", "geodata_purity_min"):
        v = float(th[key])                                # what s14._num does
        assert np.isfinite(v), key
    assert "TBD" not in str(th["spatial_coherence_min"])
    assert parsed["calibration_status"].startswith("CALIBRATED_FROM_V2_M1_S13_NULL")
    assert parsed["calibration"]["null_dists_sha256"] == _sha256(null_path)
    assert len(parsed["calibration"]["thresholds"]
               ["spatial_coherence_min"]["per_size_bin"]) == 2
    # untouched registered fields survive verbatim
    assert parsed["generation"] == "v2"
    assert parsed["reference_configuration"]["tag_by_variant"]["7b_v2"] == "native4096"
    assert th["seed_stability_min"] == 0.70
    assert th["stl_log2_enrichment_min"] == "TBD"          # NOT this script's gate
    out_text = open(out_path).read()
    assert "# PROVENANCE:" in out_text, "header comments must be preserved"

    # 3) recalibration is idempotent: run again ON the calibrated file —
    #    values replaced (not duplicated), exactly one provenance block
    thresholds2, text2 = calibrate(
        null_path, out_path, out_path,
        coherence_percentile=1.0, purity_percentile=99.0, min_null_n=100,
        expect_variant="7b_v2", expect_tag="native4096", milestone="M1")
    assert text2.count(BLOCK_BEGIN) == 1 and text2.count(BLOCK_END) == 1
    # exactly ONE threshold line outside the (machine-managed) provenance block
    assert len(re.findall(r"(?m)^\s*spatial_coherence_min:",
                          _strip_provenance_block(text2))) == 1
    parsed2 = yaml.safe_load(text2)
    assert float(parsed2["candidate_signature_thresholds"]
                 ["spatial_coherence_min"]) == thresholds2["spatial_coherence_min"]["value"]

    # 4) guards fire: thin null / wrong variant / missing metric
    for bad_call, exc in (
        (lambda: calibrate(null_path, crit_path, out_path, 1.0, 99.0,
                           min_null_n=10**6), ValueError),
        (lambda: calibrate(null_path, crit_path, out_path, 1.0, 99.0,
                           min_null_n=100, expect_variant="vjepa2_v2"), ValueError),
    ):
        try:
            bad_call()
        except exc:
            pass
        else:
            raise AssertionError(f"guard did not fire: {bad_call}")
    thin = null_df[null_df["metric"] == "spatial_coherence"]
    thin_path = os.path.join(tmpdir, "thin.parquet")
    thin.to_parquet(thin_path, index=False)
    try:
        calibrate(thin_path, crit_path, out_path, 1.0, 99.0, min_null_n=100)
    except ValueError:
        pass
    else:
        raise AssertionError("missing-metric guard did not fire")

    # 5) dry-run writes nothing
    probe = os.path.join(tmpdir, "never_written.yaml")
    calibrate(null_path, crit_path, probe, 1.0, 99.0, min_null_n=100,
              dry_run=True)
    assert not os.path.exists(probe)

    # 6) amendment draft renders
    txt = amendment_draft(thresholds, "M1", "7b_v2", "native4096", null_path)
    assert "spatial_coherence_min" in txt and "P99" in txt

    print(f"[selftest] PASS (workdir {tmpdir})")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--null-dists", default=None,
                    help="s13 negative_control_null_distributions.parquet "
                         "(default: the active variant's, from config)")
    ap.add_argument("--criteria", default=None,
                    help="criteria yaml to calibrate (default: "
                         "config/candidate_signature_criteria_v2.yaml)")
    ap.add_argument("--out", default=None,
                    help="output path (default: rewrite --criteria in place)")
    ap.add_argument("--coherence-percentile", type=float,
                    default=DEFAULT_COHERENCE_PERCENTILE,
                    help="left-tail percentile for spatial_coherence_min "
                         "(default %(default)s — matches the s13 diagnostic coh_p1)")
    ap.add_argument("--purity-percentile", type=float,
                    default=DEFAULT_PURITY_PERCENTILE,
                    help="right-tail percentile for geodata_purity_min "
                         "(default %(default)s — matches the s13 diagnostic pur_p99)")
    ap.add_argument("--min-null-n", type=int, default=MIN_NULL_N_DEFAULT,
                    help="minimum null draws per metric (default %(default)s)")
    ap.add_argument("--dry-run", action="store_true",
                    help="derive + print thresholds, write nothing")
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic-null selftest and exit")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())

    import config  # deferred: --selftest must not require a v2 environment
    logger = config.setup_logging("calibrate_criteria_v2")

    if not config.VARIANT.endswith("_v2"):
        raise SystemExit(
            f"calibrate_criteria_v2 writes the v2 criteria edition and must run "
            f"under a *_v2 variant (LANDSCAPE_VARIANT={config.VARIANT!r}). The "
            f"v1 file is registered and stays byte-identical.")

    from s13_negative_controls import negative_control_null_dists_path
    null_path = args.null_dists or negative_control_null_dists_path()
    criteria = args.criteria or os.path.join(
        config.BASE_DIR, "..", "config", "candidate_signature_criteria_v2.yaml")
    out = args.out or criteria
    milestone = config.V2_MILESTONE or "M1"

    logger.info("=" * 60)
    logger.info("CALIBRATE v2 CRITERIA — activate the two TBD s14 gates (B3)")
    logger.info("=" * 60)
    logger.info(f"  variant={config.VARIANT} tag={config.active_reduction_tag()} "
                f"milestone={milestone}")
    logger.info(f"  null dists: {null_path}")
    logger.info(f"  criteria:   {os.path.normpath(criteria)} -> "
                f"{os.path.normpath(out)}")

    thresholds, _ = calibrate(
        null_path, criteria, out,
        coherence_percentile=args.coherence_percentile,
        purity_percentile=args.purity_percentile,
        min_null_n=args.min_null_n,
        expect_variant=config.VARIANT,
        expect_tag=config.active_reduction_tag(),
        milestone=milestone,
        dry_run=args.dry_run,
        logger=logger)

    logger.info("-" * 60)
    logger.info("PREREG_AMENDMENTS.md draft entry (log it, dated, before "
                "quoting any v2 candidate list):")
    logger.info(amendment_draft(thresholds, milestone, config.VARIANT,
                                config.active_reduction_tag(), null_path))
    logger.info("Next: re-run `s14_final_assembly.py --require-gates` so the "
                "two gates actually constrain the candidate list.")


if __name__ == "__main__":
    main()
