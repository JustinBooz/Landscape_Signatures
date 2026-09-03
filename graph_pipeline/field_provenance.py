"""field_provenance — THE SIDECAR CONTRACT between a field PRODUCER and a field CONSUMER.

===============================================================================
WHY THIS FILE EXISTS
===============================================================================
v2/GEOMETRY_COMPLETION_PLAN.md, "D3 RESOLVED" (2026-08-10):

    The gate is a MEASUREMENT, not an attestation: a field may only be consumed
    by region discovery or caption sizing if its OWN emitted diagnostic shows
    the capture correlation below the registered bar — a provenance boolean is
    insufficient (a field can carry capture_stratified: true while its
    diagnostic reads rho ~ 0.34).

So the sidecar is not a badge. It is the channel through which a producer hands
its consumer the NUMBERS the consumer gates on. This module is the single
source of truth for the file name, the schema and the validator, so the
producer and the consumer cannot drift apart:

    PRODUCER  graph_pipeline/s19c_capture_stratified.py   -> write_provenance()
    CONSUMER  graph_pipeline/s21_region_discovery.py      -> read_provenance()
                                                             + capture_confound_for()

===============================================================================
THE FILE
===============================================================================
Name:      <field_parquet_path> + ".provenance.json"     (sidecar_path())
Encoding:  UTF-8 JSON object, written atomically (tmp + os.replace).

Schema `field_provenance/1` — every key below marked REQUIRED must be present
for a consumer's measurement gate to consider the field at all; a missing key
is a REFUSAL, never a default:

{
  "schema":       "field_provenance/1",            REQUIRED
  "producer":     "s19c_capture_stratified",       REQUIRED  module that wrote the field
  "producer_cmd": "<free text: the exact command>",          optional
  "written_utc":  "2026-08-10T22:40:00Z",          REQUIRED
  "field_path":   "/abs/path/to/field.parquet",    REQUIRED  (the file this describes)
  "level":        "h3_r6",                                   optional, free text
  "value_cols":   ["rank90_n1000"],                REQUIRED  columns this sidecar attests

  "sampling": {                                    REQUIRED
     "mode":              "matched_stratum_count", REQUIRED  see SAMPLING_MODES
     "stratum_kind":      "site",                  REQUIRED  site|scene|capture|frame
     "n_strata_matched":  250,                     REQUIRED for mode matched_stratum_count
                                                   (the FIXED number of distinct strata
                                                    drawn per unit — the D3 fix itself)
     "rows_per_stratum":  4,                                 optional
     "n_match":           1000,                               optional (rows per draw)
     "reps":              2                                   optional
  },

  "qualification": {                               REQUIRED
     "n_units_total":     4909,                    REQUIRED
     "n_units_qualified": 3333,                    REQUIRED
     "frac_qualified":    0.679,                   REQUIRED  reported by the consumer,
                                                             never hidden
     "exclusion_rule":    "...",                   REQUIRED  prose: what was excluded
     "excluded_units_artifact": "/abs/path..."               optional pointer
  },

  "capture_confound": {                            REQUIRED  the MEASUREMENT
     "<value_col>": {                              REQUIRED  one entry per attested column
        "spearman_vs_n_captures": 0.07,            REQUIRED  |rho| is what the gate reads
        "spearman_vs_n_frames":   0.09,                      optional but expected
        "n_units":                3333,            REQUIRED
        "measured_on":            "qualified units; matched-stratum-count draws"
     }
  }
}

A FLAT single-column form is also accepted and is normalized on read:
  "capture_confound": {"value_col": "rank90_n1000",
                       "spearman_vs_n_captures": 0.07, "n_units": 3333,
                       "measured_on": "..."}

NOTES THAT MATTER
  * Spearman is rank-based, so rho vs `n_captures` and rho vs `log n_captures`
    are the SAME number. Either name is accepted (`spearman_vs_log_n_captures`
    is read as an alias) and the key is stored unlogged.
  * `capture_stratified: true` may still be written for backwards
    compatibility. It is IGNORED by the gate. It is recorded and reported as an
    ATTESTATION ONLY, and by itself can never license a consumption.
  * A producer that cannot measure its own confound must NOT write a sidecar
    with the key missing and hope; write the file without `capture_confound`
    and the consumer will refuse loudly, which is the intended outcome.

===============================================================================
"""

from __future__ import annotations

import json
import math
import os
import time

SCHEMA = "field_provenance/1"
SUFFIX = ".provenance.json"

# A second dialect exists on disk: `s16b_gradient_scene_weighted.py` writes
# schema "landscape.field_provenance" with different key spellings for the same
# quantities. It is ADAPTED on read (see `_adapt_landscape_dialect`) rather than
# rejected — the contract is about the numbers being present, not about who
# spelled them first — and the adaptation is recorded in `_adapted_from`.
ALT_SCHEMA = "landscape.field_provenance"

# Registered sampling-mode vocabulary. The gate does NOT select on the mode —
# it gates on the measurement — but the mode is recorded, and the modes known
# to be inert are warned about by name so a producer cannot quietly re-ship one.
SAMPLING_MODES = {
    "matched_stratum_count":
        "the D3 fix: a FIXED number of distinct strata (captures) per unit; "
        "units with too few qualifying strata are EXCLUDED, never padded",
    "capture_stratified_matched":
        "the same fix under the gradient lane's name (a matched number of "
        "captures per cell, cells below it excluded)",
    "scene_weighted":
        "one weight per scene rather than per frame — a partial compensation",
    "capture_weighted":
        "one weight per capture rather than per frame — a partial compensation",
    "one_per_capture":
        "MEASURED INERT on real data (2026-08-10): rho(dimension, capture count) "
        "moved 0.336 -> 0.344 and the stratified/uniform fields correlated 0.993 "
        "— the number of distinct captures IS the coverage variable",
    "uniform_frames":
        "no compensation: frames sampled uniformly inside a unit",
    "residualized":
        "the field was regressed on log capture count — a weaker fix",
    "synthetic":
        "a test / self-test field",
}

INERT_MODES = ("one_per_capture", "uniform_frames", "frame_uniform")

# modes that promise a FIXED number of strata per unit, and therefore must carry
# the count they fixed it to
MATCHED_MODES = ("matched_stratum_count", "capture_stratified_matched")

_REQUIRED_TOP = ("schema", "producer", "written_utc", "field_path",
                 "value_cols", "sampling", "qualification", "capture_confound")
_REQUIRED_SAMPLING = ("mode", "stratum_kind")
_REQUIRED_QUALIFICATION = ("n_units_total", "n_units_qualified",
                           "frac_qualified", "exclusion_rule")
_REQUIRED_CONFOUND = ("spearman_vs_n_captures", "n_units")

_RHO_ALIASES = {"spearman_vs_log_n_captures": "spearman_vs_n_captures",
                "spearman_vs_log_n_frames": "spearman_vs_n_frames",
                "spearman_vs_log_n_scenes": "spearman_vs_n_scenes",
                "n_cells": "n_units"}


class ProvenanceError(ValueError):
    """Raised when a sidecar is present but does not satisfy the contract.

    NEVER caught-and-defaulted by a consumer: an unreadable or incomplete
    sidecar is a refusal, not a missing optional.
    """


def sidecar_path(field_path):
    """THE file name. `<field parquet>` + `.provenance.json`."""
    return str(field_path) + SUFFIX


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _adapt_landscape_dialect(p):
    """Map `landscape.field_provenance` onto `field_provenance/1`.

    Same quantities, different spellings. Everything the gate reads is carried
    across; anything unmapped is left in place, so nothing is lost.
        produced_by            -> producer
        produced_utc           -> written_utc
        sampling.sampling_mode -> sampling.mode
        sampling.n_match       -> sampling.n_strata_matched  (when absent)
        qualification.qualifying_fraction -> qualification.frac_qualified
        qualification.rule                -> qualification.exclusion_rule
        confound_diagnostic    -> capture_confound   (n_cells -> n_units,
                                  spearman_vs_log_* -> spearman_vs_*)
    """
    p["_adapted_from"] = p.get("schema")
    p["schema"] = SCHEMA
    p.setdefault("producer", p.get("produced_by", "unknown"))
    p.setdefault("written_utc", p.get("produced_utc", ""))
    s = dict(p.get("sampling") or {})
    if "mode" not in s and "sampling_mode" in s:
        s["mode"] = s["sampling_mode"]
    if s.get("mode") in MATCHED_MODES and not s.get("n_strata_matched"):
        if s.get("n_match"):
            s["n_strata_matched"] = s["n_match"]
            s["n_strata_matched_source"] = "sampling.n_match"
    p["sampling"] = s
    q = dict(p.get("qualification") or {})
    if "frac_qualified" not in q and "qualifying_fraction" in q:
        q["frac_qualified"] = q["qualifying_fraction"]
    if "exclusion_rule" not in q and "rule" in q:
        q["exclusion_rule"] = q["rule"]
    p["qualification"] = q
    if "capture_confound" not in p and "confound_diagnostic" in p:
        p["capture_confound"] = p["confound_diagnostic"]
    return p


def normalize(prov):
    """Return a copy with alias keys resolved and the confound block keyed by column."""
    p = json.loads(json.dumps(prov))          # deep copy, json-clean
    if str(p.get("schema", "")) == ALT_SCHEMA:
        p = _adapt_landscape_dialect(p)
    cc = p.get("capture_confound")
    if isinstance(cc, dict):
        # flat single-column form -> keyed form
        if "value_col" in cc and not any(isinstance(v, dict) for v in cc.values()):
            col = str(cc.pop("value_col"))
            p["capture_confound"] = {col: cc}
        for col, block in list(p.get("capture_confound", {}).items()):
            if not isinstance(block, dict):
                continue
            for alias, canon in _RHO_ALIASES.items():
                if alias in block and canon not in block:
                    block[canon] = block.pop(alias)
    return p


def validate(prov, value_col=None, path=None):
    """Contract check. Returns the normalized dict; raises ProvenanceError.

    `value_col` — when given, the sidecar must attest THAT column: a
    measurement of a different column does not describe what is consumed.
    """
    where = f" ({path})" if path else ""
    if not isinstance(prov, dict):
        raise ProvenanceError(f"provenance sidecar is not a JSON object{where}")
    p = normalize(prov)
    schema = str(p.get("schema", ""))
    if not schema.startswith("field_provenance/"):
        raise ProvenanceError(
            f"provenance sidecar{where} has schema {schema!r}; this consumer "
            f"understands {SCHEMA!r} — see graph_pipeline/field_provenance.py")
    missing = [k for k in _REQUIRED_TOP if k not in p]
    if missing:
        raise ProvenanceError(f"provenance sidecar{where} is missing required "
                              f"keys {missing}")
    s = p["sampling"]
    ms = [k for k in _REQUIRED_SAMPLING if k not in s]
    if ms:
        raise ProvenanceError(f"provenance sidecar{where}: sampling is missing {ms}")
    if s["mode"] not in SAMPLING_MODES:
        raise ProvenanceError(
            f"provenance sidecar{where}: sampling.mode {s['mode']!r} is not in the "
            f"registered vocabulary {sorted(SAMPLING_MODES)}")
    if s["mode"] in MATCHED_MODES:
        v = s.get("n_strata_matched")
        if not (isinstance(v, (int, float)) and _finite(v) and int(v) > 0):
            raise ProvenanceError(
                f"provenance sidecar{where}: mode {s['mode']!r} promises a FIXED "
                f"number of distinct strata per unit and must carry it as "
                f"sampling.n_strata_matched (or sampling.n_match); got {v!r}")
    q = p["qualification"]
    mq = [k for k in _REQUIRED_QUALIFICATION if k not in q]
    if mq:
        raise ProvenanceError(f"provenance sidecar{where}: qualification is missing {mq}")
    if not (_finite(q["frac_qualified"]) and 0.0 <= float(q["frac_qualified"]) <= 1.0):
        raise ProvenanceError(f"provenance sidecar{where}: qualification.frac_qualified "
                              f"= {q['frac_qualified']!r} is not a fraction")
    cc = p["capture_confound"]
    if not isinstance(cc, dict) or not cc:
        raise ProvenanceError(f"provenance sidecar{where}: capture_confound is empty — "
                              f"the gate is a MEASUREMENT and there is nothing to read")
    cols = list(cc)
    if value_col is not None:
        if value_col not in cc:
            raise ProvenanceError(
                f"provenance sidecar{where}: capture_confound has no entry for the "
                f"consumed column {value_col!r} (it attests {cols}). A measurement of "
                f"another column does not describe what is being consumed.")
        cols = [value_col]
    for col in cols:
        block = cc[col]
        if not isinstance(block, dict):
            raise ProvenanceError(f"provenance sidecar{where}: capture_confound[{col!r}] "
                                  f"is not an object")
        mm = [k for k in _REQUIRED_CONFOUND if k not in block]
        if mm:
            raise ProvenanceError(f"provenance sidecar{where}: "
                                  f"capture_confound[{col!r}] is missing {mm}")
        if not _finite(block["spearman_vs_n_captures"]):
            raise ProvenanceError(
                f"provenance sidecar{where}: capture_confound[{col!r}]"
                f".spearman_vs_n_captures = "
                f"{block['spearman_vs_n_captures']!r} is not finite")
    return p


def read_provenance(field_path, value_col=None, required=True):
    """Read + validate the sidecar of `field_path`.

    required=True  : a missing / unreadable / non-conforming sidecar RAISES.
    required=False : a MISSING file returns None (the caller decides); a present
                     but broken file still RAISES — a sidecar that exists and
                     lies is worse than none.
    """
    p = sidecar_path(field_path)
    if not os.path.exists(p):
        if required:
            raise ProvenanceError(
                f"no provenance sidecar at {p}. The consumer gate is a MEASUREMENT: "
                f"it needs the producer's own capture-confound numbers. Contract: "
                f"graph_pipeline/field_provenance.py")
        return None
    try:
        with open(p) as f:
            raw = json.load(f)
    except Exception as e:
        raise ProvenanceError(f"provenance sidecar unreadable ({p}): {e}")
    return validate(raw, value_col=value_col, path=p)


def capture_confound_for(prov, value_col):
    """The measurement block for `value_col` (normalized dict), or None."""
    if not prov:
        return None
    return normalize(prov).get("capture_confound", {}).get(value_col)


def write_provenance(field_path, producer, value_cols, sampling, qualification,
                     capture_confound, level=None, producer_cmd=None,
                     extra=None):
    """Write (and validate before writing) the sidecar for `field_path`.

    PRODUCERS CALL THIS — do not hand-roll the JSON, or the consumer's gate and
    the producer's numbers will drift.

    sampling         : dict, see SAMPLING_MODES + the module docstring
    qualification    : dict with n_units_total / n_units_qualified /
                       frac_qualified / exclusion_rule
    capture_confound : {value_col: {"spearman_vs_n_captures": r, "n_units": n,
                                    "measured_on": "..."}}
    """
    prov = {
        "schema": SCHEMA,
        "producer": str(producer),
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "field_path": os.path.abspath(str(field_path)),
        "value_cols": [str(c) for c in value_cols],
        "sampling": dict(sampling),
        "qualification": dict(qualification),
        "capture_confound": {str(k): dict(v) for k, v in capture_confound.items()},
    }
    if level is not None:
        prov["level"] = str(level)
    if producer_cmd is not None:
        prov["producer_cmd"] = str(producer_cmd)
    if extra:
        for k, v in extra.items():
            if k not in prov:
                prov[k] = v
    validate(prov, path=sidecar_path(field_path))     # never write an invalid sidecar
    p = sidecar_path(field_path)
    os.makedirs(os.path.dirname(os.path.abspath(p)) or ".", exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(prov, f, indent=1)
    os.replace(p + ".tmp", p)
    return p


def selftest():
    """Contract battery (CPU, instant). Run: python field_provenance.py"""
    import tempfile
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    good = dict(
        producer="unit_test", value_cols=["rank90_n1000"], level="h3_r6",
        sampling={"mode": "matched_stratum_count", "stratum_kind": "site",
                  "n_strata_matched": 250, "rows_per_stratum": 4, "n_match": 1000},
        qualification={"n_units_total": 4909, "n_units_qualified": 3333,
                       "frac_qualified": 0.679,
                       "exclusion_rule": "fewer than n_strata_matched distinct strata "
                                         "-> EXCLUDED, never padded"},
        capture_confound={"rank90_n1000": {"spearman_vs_n_captures": 0.07,
                                           "spearman_vs_n_frames": 0.09,
                                           "n_units": 3333,
                                           "measured_on": "qualified units"}})
    tmp = tempfile.mkdtemp(prefix="fieldprov_")
    fp = os.path.join(tmp, "field.parquet")
    p = write_provenance(fp, **good)
    check("sidecar path is <field>.provenance.json", p == fp + SUFFIX, p)
    r = read_provenance(fp, value_col="rank90_n1000")
    check("round-trips", r["sampling"]["n_strata_matched"] == 250)
    check("capture_confound_for returns the block",
          abs(capture_confound_for(r, "rank90_n1000")["spearman_vs_n_captures"] - 0.07) < 1e-12)
    check("missing sidecar raises when required",
          _raises(lambda: read_provenance(os.path.join(tmp, "nope.parquet"))))
    check("missing sidecar returns None when not required",
          read_provenance(os.path.join(tmp, "nope.parquet"), required=False) is None)
    # wrong column
    check("a measurement of ANOTHER column is refused",
          _raises(lambda: read_provenance(fp, value_col="rank90_n500")))
    # missing measurement
    bad = json.loads(json.dumps(good))
    bad["capture_confound"] = {}
    check("empty capture_confound is refused",
          _raises(lambda: validate(_mk(bad))))
    # attestation boolean alone is NOT enough
    bad2 = json.loads(json.dumps(good))
    bad2.pop("capture_confound")
    bad2["capture_stratified"] = True
    check("capture_stratified:true WITHOUT a measurement is refused",
          _raises(lambda: validate(_mk(bad2))))
    # matched_stratum_count without the matched count
    bad3 = json.loads(json.dumps(good))
    bad3["sampling"].pop("n_strata_matched")
    check("matched_stratum_count without n_strata_matched is refused",
          _raises(lambda: validate(_mk(bad3))))
    # flat form + log alias
    flat = json.loads(json.dumps(good))
    flat["capture_confound"] = {"value_col": "rank90_n1000",
                                "spearman_vs_log_n_captures": 0.05, "n_units": 10,
                                "measured_on": "x"}
    v = validate(_mk(flat), value_col="rank90_n1000")
    check("flat form + log alias normalize",
          abs(capture_confound_for(v, "rank90_n1000")["spearman_vs_n_captures"] - 0.05) < 1e-12)
    check("write refuses to emit an invalid sidecar",
          _raises(lambda: write_provenance(
              os.path.join(tmp, "bad.parquet"), producer="t", value_cols=["a"],
              sampling={"mode": "nope", "stratum_kind": "site"},
              qualification=good["qualification"],
              capture_confound=good["capture_confound"])))
    print("ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


def _mk(d):
    """Build a raw sidecar dict (as it would sit on disk) from selftest kwargs."""
    out = {"schema": SCHEMA, "producer": d.get("producer", "t"),
           "written_utc": "2026-01-01T00:00:00Z", "field_path": "/x/f.parquet",
           "value_cols": d.get("value_cols", ["v"]),
           "sampling": d.get("sampling", {}), "qualification": d.get("qualification", {})}
    if "capture_confound" in d:
        out["capture_confound"] = d["capture_confound"]
    if "capture_stratified" in d:
        out["capture_stratified"] = d["capture_stratified"]
    return out


def _raises(fn):
    try:
        fn()
    except ProvenanceError:
        return True
    except Exception:
        return False
    return False


if __name__ == "__main__":
    import sys
    sys.exit(selftest())
