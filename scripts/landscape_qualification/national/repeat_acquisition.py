"""Pure, generated-qualified R2 date/acquisition semantics; no actual I/O entry.

Parsing a recorded date is not certification of the acquisition it describes.
Intervals express the digits retained by a source, not instrument-error bounds.
UTC and unspecified-local calendar coordinates are never silently interchanged.
The frozen inventory parser is called separately to reproduce its intentionally
calendar-only diagnostics, including cases this stricter interpretation leaves
unresolved. No minimum time gap or independent-visit decision is implemented.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
import re

VERSION = "repeat_acquisition_semantics_v1"
SOURCES = ("google", "mapillary_pano", "mapillary_pano_ch", "apple", "commons", "flickr",
           "mapillary_sequence", "mapillary_expansion")
MAPILLARY = {1, 2, 6, 7}
MIN_MS, MAX_MS = 946_684_800_000, 1_790_985_599_999  # original inventory bounds, not a repeat gap
MAX_TEXT_BYTES = 154  # accepted complete selected-source sizing; exceedance stops, never truncates
MAX_CAPTURE_EXPORTS = 32767  # exact int16 producer field, not a storage-fit assertion
EPOCH = date(1970, 1, 1)
MONTHS = ("January February March April May June July August September October November December").split()
ISO = re.compile(r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})[T ](?P<h>\d{2}):(?P<n>\d{2})"
                 r"(?::(?P<s>\d{2})(?P<f>\.[0-9]+)?)?(?P<z>Z|[+-][0-9]{2}:?[0-9]{2})?$", re.ASCII)
WIKI = re.compile(r"^(?:Taken on[ \u00a0])?(?P<d>[0-9]{1,2})[ \u00a0](?P<mon>" +
                  "|".join(MONTHS) + r")[ \u00a0](?P<y>[0-9]{4})"
                  r"(?:,?[ \u00a0](?P<h>[0-9]{2}):(?P<n>[0-9]{2})(?::(?P<s>[0-9]{2}))?)?"
                  r"(?P<rest>.*)$")
ORIGINS = {
    "google": "inherited_manifest_date_unqualified",
    "apple": "inherited_manifest_date_unqualified",
    "mapillary_pano": "inherited_manifest_date_unqualified",
    "mapillary_pano_ch": "census_time_rendered_as_epoch_ms",
    "mapillary_expansion": "census_row_time_rendered_as_utc",
    "mapillary_sequence": "sample_shared_date_not_frame_specific",
    "flickr": "provider_datetaken_assertion",
    "commons": "provider_DateTimeOriginal_assertion",
}


def require(value, message):
    if not value:
        raise ValueError(message)


@dataclass(frozen=True)
class DateEvidence:
    status: str
    reason: str
    format: str = "unknown"
    frame: str | None = None
    precision: str | None = None
    lower: Fraction | None = None
    upper: Fraction | None = None
    written_year: int | None = None
    written_month: int | None = None
    written_day: int | None = None

    @property
    def interpreted(self):
        return self.status == "parsed"


def _seconds(y, m, d):
    return (date(y, m, d) - EPOCH).days * 86400


def parse_recorded_date(raw):
    """Finite explicit syntax only; exact integer/rational arithmetic, no float.

    No whitespace/HTML/annotation removal, no timezone assignment, no upload-date
    fallback, no truncation of fraction digits, and no out-of-range epoch repair.
    Minute/second/fraction bins are lexical precision, not a physical error model.
    The negative-zero offset is conservatively left unresolved by this contract.
    """
    require(raw is None or type(raw) is str, "date must be exact text or null")
    require(raw is None or len(raw.encode("utf-8")) <= MAX_TEXT_BYTES, "selected text-width bound exceeded")
    if raw is None or not raw.strip():
        return DateEvidence("missing", "null_or_whitespace")
    if re.fullmatch(r"[0-9]{12,13}", raw):
        value = int(raw)
        if not MIN_MS <= value <= MAX_MS:
            return DateEvidence("untrusted", "outside_frozen_epoch_plausibility", "epoch_ms")
        lower = Fraction(value, 1000)
        day = date.fromordinal(EPOCH.toordinal() + value // 86400000)
        return DateEvidence("parsed", "recorded_value_only", "epoch_ms", "UTC", "ms",
                            lower, lower + Fraction(1, 1000), day.year, day.month, day.day)
    match = ISO.fullmatch(raw)
    fmt = "iso"
    if match is None:
        match = WIKI.fullmatch(raw)
        fmt = "wiki_dmy"
    if match is not None:
        values = match.groupdict()
        if fmt == "wiki_dmy" and values["rest"]:
            return DateEvidence("untrusted", "annotation_or_upload_not_interpreted", fmt)
        y = int(values["y"]); m = int(values["m"]) if fmt == "iso" else MONTHS.index(values["mon"]) + 1
        d = int(values["d"])
        if not 1800 <= y <= 2100:
            return DateEvidence("untrusted", "outside_frozen_calendar_plausibility", fmt)
        try:
            lower = Fraction(_seconds(y, m, d))
        except ValueError:
            return DateEvidence("invalid", "invalid_calendar_date", fmt)
        h, n, s = (values.get(k) for k in ("h", "n", "s"))
        if s == "60":
            return DateEvidence("unresolved", "leap_second_requires_separate_semantics", fmt)
        if any(v is not None and not 0 <= int(v) < limit for v, limit in ((h, 24), (n, 60), (s, 60))):
            return DateEvidence("invalid", "invalid_clock", fmt)
        fraction = values.get("f") or ""
        unit = Fraction(1, 10 ** (len(fraction) - 1)) if fraction else Fraction(1 if s is not None else 60 if h is not None else 86400)
        lower += int(h or 0) * 3600 + int(n or 0) * 60 + int(s or 0)
        if fraction:
            lower += Fraction(int(fraction[1:]), 10 ** (len(fraction) - 1))
        precision = f"decimal_{len(fraction)-1}" if fraction else "s" if s is not None else "min" if h is not None else "day"
        zone = values.get("z")
        frame = "local_calendar_unspecified_zone"
        if zone in ("-00:00", "-0000"):
            return DateEvidence("unresolved", "negative_zero_offset_not_assigned", fmt)
        if zone:
            frame = "UTC"
            if zone != "Z":
                hhmm = zone[1:].replace(":", "")
                hh, mm = int(hhmm[:2]), int(hhmm[2:])
                if hh >= 24 or mm >= 60:
                    return DateEvidence("invalid", "invalid_numeric_offset", fmt)
                lower -= (1 if zone[0] == "+" else -1) * (hh * 3600 + mm * 60)
        return DateEvidence("parsed", "recorded_value_only", fmt, frame, precision, lower, lower + unit, y, m, d)
    for fmt, pattern in (("ymd", r"([0-9]{4})-([0-9]{2})-([0-9]{2})"),
                         ("ym", r"([0-9]{4})-([0-9]{2})"), ("y", r"([0-9]{4})"),
                         ("dmy_dot", r"([0-9]{1,2})\.([0-9]{1,2})\.([0-9]{4})")):
        match = re.fullmatch(pattern, raw)
        if match is None:
            continue
        parts = list(map(int, match.groups()))
        if fmt == "dmy_dot": parts.reverse()
        y = parts[0]; m = parts[1] if len(parts) > 1 else 1; d = parts[2] if len(parts) > 2 else 1
        if not 1800 <= y <= 2100:
            return DateEvidence("untrusted", "outside_frozen_calendar_plausibility", fmt)
        try:
            lower = Fraction(_seconds(y, m, d))
            upper = Fraction(_seconds(y + 1, 1, 1) if fmt == "y" else
                             _seconds(y + (m == 12), m % 12 + 1, 1) if fmt == "ym" else lower + 86400)
        except ValueError:
            return DateEvidence("invalid", "invalid_calendar_date", fmt)
        return DateEvidence("parsed", "recorded_value_only", fmt, "local_calendar_unspecified_zone",
                            "year" if fmt == "y" else "month" if fmt == "ym" else "day", lower, upper,
                            y, None if fmt == "y" else m, d if fmt in ("ymd", "dmy_dot") else None)
    return DateEvidence("unparsed", "unrecognized_exact_syntax")


def relation(a, b):
    """An evidence comparison, never a visit/physical-conflict classifier."""
    if not a.interpreted or not b.interpreted:
        return "unresolved_evidence"
    if a.frame != b.frame:
        return "incomparable_time_coordinates"
    prefix = "UTC" if a.frame == "UTC" else "written_calendar"
    if (a.lower, a.upper) == (b.lower, b.upper):
        return prefix + "_equivalent_interval"
    if a.lower == b.lower:
        return prefix + "_same_value_different_precision"
    if max(a.lower, b.lower) < min(a.upper, b.upper):
        return prefix + "_overlap_only"
    return prefix + "_disjoint_recorded_intervals"


def variant_class(evidence):
    """Linear-memory/sorted-key reduction, no pairwise matrix or hidden winner."""
    if not evidence: return "no_nonempty_raw_variant"
    if any(not d.interpreted for d in evidence): return "unresolved_evidence_present"
    if len({d.frame for d in evidence}) > 1: return "incomparable_time_coordinates"
    intervals = {(d.lower, d.upper) for d in evidence}
    if len(intervals) == 1: return "equivalent_recorded_intervals"
    if len({d.lower for d in evidence}) == 1: return "same_value_different_precision"
    if max(d.lower for d in evidence) < min(d.upper for d in evidence): return "common_interval_only"
    return "no_common_recorded_interval"


def producer_diagnostics(raw_values):
    """Batch-reproduce the original inventory calendar code on supplied values.

    Source imports only. No producer stage, source file opener or inference runs.
    The prospective worker batches these first-export values; do not price one
    pyarrow parser setup per capture as a single batch setup.
    """
    require(type(raw_values) is list and 0 < len(raw_values) <= 1024, "finite diagnostic batch required")
    for raw in raw_values:
        parse_recorded_date(raw)  # type/width refusal before the original parser allocates
    from graph_pipeline.explanatory_axes.multilevel import identity as I, schema as S
    d = I.parse_dates(raw_values)
    seasons = S.season_of_month(d["month"])
    return [dict(year=int(d["year"][i]), season=int(seasons[i]), date_resolution=int(d["res"][i]))
            for i in range(len(raw_values))]


def audit_capture(capture, exports, manifests):
    """Audit exact producer-shaped, complete supplied rows; no DB/file access.

    Outputs contain aggregate categories only, no raw dates or identifiers.
    """
    return _audit_capture(capture, exports, manifests)


def capture_from_sqlite(record):
    """Only the producer's bool-to-SQLite INTEGER transport is decoded.

    No date, sequence, identifier or numeric text coercion is allowed. Full
    producer validation still occurs in audit_capture/audit_batch.
    """
    from scripts.landscape_qualification.national import repeat_metadata as R
    require(type(record) is dict and set(record) == set(R.CAPTURE_COLUMNS), "exact SQLite capture columns required")
    require(type(record["census_matched"]) is int and record["census_matched"] in (0, 1),
            "SQLite boolean must be exact integer zero or one")
    return {**record, "census_matched": bool(record["census_matched"])}


def _audit_capture(capture, exports, manifests, first_diagnostic=None):
    from scripts.landscape_qualification.national import repeat_metadata as R
    require(set(capture) == set(R.CAPTURE_COLUMNS), "exact capture producer schema required")
    R.checked_row("capture_metadata", capture)
    for key in ("source_code", "capture_track", "date_resolution", "date_basis", "season"):
        require(type(capture[key]) is int, "exact integer producer code required")
    require(capture["sequence_id"] is None or type(capture["sequence_id"]) is str, "sequence must remain text or null")
    require(-(1 << 15) <= capture["year"] < (1 << 15) and
            all(-(1 << 63) <= capture[k] < (1 << 63) for k in ("creator_id", "census_captured_at")),
            "producer integer width exceeded")
    require(all(not isinstance(v, str) or len(v.encode("utf-8")) <= MAX_TEXT_BYTES for v in capture.values()),
            "selected text-width bound exceeded")
    require(1 <= capture["n_rows"] <= MAX_CAPTURE_EXPORTS, "int16 capture export domain exceeded")
    require(len(exports) == len(manifests) == capture["n_rows"], "complete capture export denominator required")
    em, mm = {}, {}
    for row in exports:
        require(set(row) == set(R.ROW_COLUMNS), "exact native row producer schema required")
        R.checked_row("capture_exports", row)
        require(type(row["source_code"]) is int and type(row["row_role"]) is int and row["row_role"] in (0, 1),
                "exact export producer codes required")
        require(row["capture_id"] == capture["capture_id"] and row["global_index"] not in em, "export key closure differs")
        em[row["global_index"]] = row
    for row in manifests:
        require(set(row) == set(R.MANIFEST_COLUMNS), "exact manifest producer schema required")
        R.checked_row("manifest_dates", row)
        require(row["global_index"] not in mm, "duplicate manifest row")
        require(all(not isinstance(v, str) or len(v.encode("utf-8")) <= MAX_TEXT_BYTES for v in row.values()),
                "selected text-width bound exceeded")
        require(R.J.capture_key(row) == capture["capture_key"], "provider capture key differs")
        mm[row["global_index"]] = row
    require(set(em) == set(mm), "manifest/export key closure differs")
    require(len({r["image_uid"] for r in manifests}) == len(manifests), "duplicate image UID")
    for key, row in em.items():
        require(SOURCES[row["source_code"]] == mm[key]["source"], "provider code differs")
        canonical = em.get(row["canonical_row"])
        require(canonical is not None and canonical["row_role"] == 0 and
                canonical["global_index"] == canonical["canonical_row"] and
                canonical["view_slot"] == row["view_slot"] and
                (row["row_role"] != 0 or row["canonical_row"] == key), "canonical export closure differs")
    first = min(em)
    require(capture["source_code"] == em[first]["source_code"], "capture source must be first export's source")
    require(capture["census_matched"] is False or capture["source_code"] in MAPILLARY,
            "census match outside Mapillary source namespace")
    require(capture["creator_id"] == -1 or capture["creator_id"] > 0, "producer normalizes nonpositive creator to -1")
    require(capture["sequence_id"] is None or bool(capture["sequence_id"].strip()), "producer nulls blank sequence")
    require(capture["census_matched"] or (capture["sequence_id"] is None and capture["creator_id"] == -1 and
                                         capture["census_captured_at"] == -1), "unmatched census fields differ")
    plausible = capture["census_matched"] and MIN_MS <= capture["census_captured_at"] <= MAX_MS
    require(capture["date_basis"] == int(plausible), "inventory date-basis precedence differs")
    if plausible:
        cdate = parse_recorded_date(str(capture["census_captured_at"]))
        season = ((cdate.written_month % 12) // 3)
        expected = dict(year=cdate.written_year, season=season, date_resolution=0)
    else:
        cdate = None
        expected = first_diagnostic if first_diagnostic is not None else producer_diagnostics([mm[first]["capture_date"]])[0]
        require(set(expected) == {"year", "season", "date_resolution"} and all(type(v) is int for v in expected.values()),
                "exact first-export producer diagnostic required")
    require(all(capture[k] == v for k, v in expected.items()), "saved calendar diagnostics differ from producer rule")
    # Match the accepted SQLite report's trim semantics exactly: ASCII spaces,
    # not Python/Arrow's wider whitespace predicate. This preserves all 465 cases.
    variants = {r["capture_date"] for r in manifests if r["capture_date"] is not None and r["capture_date"].strip(" ")}
    parsed = {raw: parse_recorded_date(raw) for raw in variants}
    status, origins, census_compare, precisions, frames = Counter(), Counter(), Counter(), Counter(), Counter()
    for r in manifests:
        d = parsed.get(r["capture_date"]) or parse_recorded_date(r["capture_date"])
        status[d.status + ":" + d.reason] += 1
        origins[ORIGINS[r["source"]]] += 1
        precisions[d.precision or "unresolved"] += 1; frames[d.frame or "unresolved"] += 1
        if cdate is not None: census_compare[relation(d, cdate)] += 1
    return dict(version=VERSION, captures=1, exports=len(exports), raw_nonempty_variants=len(variants),
                multiple_raw_spellings=len(variants) > 1, variant_class=variant_class(list(parsed.values())),
                date_status=dict(sorted(status.items())), recorded_precision=dict(sorted(precisions.items())),
                time_coordinates=dict(sorted(frames.items())), provider_origins=dict(sorted(origins.items())),
                census_comparison=dict(sorted(census_compare.items())), plausible_matched_census=bool(plausible),
                census_status="matched_plausible" if plausible else "matched_implausible" if capture["census_matched"] else "unmatched",
                saved_calendar_diagnostics_reproduced=True,
                recorded_sequence_present=capture["sequence_id"] is not None and bool(capture["sequence_id"].strip()),
                recorded_positive_creator=capture["creator_id"] > 0,
                native_dependence_component_present=True, acquisition_truth_certified=False,
                independent_visits_qualified=False, common_place_qualified=False, viewing_azimuth_qualified=False,
                feature_access_authorized=False)


def audit_batch(groups):
    """Generated-qualified finite batching of first-export calendar reproduction.

    Each group is (capture_metadata, complete capture_exports, complete
    manifest_dates), with exact producer column sets. The caller holds ownership
    of these in-memory values. This function does not open an actual source.
    """
    require(type(groups) is list and 0 < len(groups) <= 1024, "finite nonempty capture batch required")
    require(all(isinstance(g, (list, tuple)) and len(g) == 3 and type(g[0]) is dict and
                type(g[1]) is list and type(g[2]) is list for g in groups), "exact capture group structure required")
    require(sum(len(g[1]) + len(g[2]) for g in groups) <= 131072, "batch record allocation bound exceeded")
    first = []
    for cap, exports, manifests in groups:
        require(manifests and all(type(r.get("global_index")) is int for r in manifests), "exact manifest keys required")
        first.append(min(manifests, key=lambda r: r["global_index"])["capture_date"])
    diagnostics = producer_diagnostics(first)
    return [_audit_capture(c, e, m, d) for (c, e, m), d in zip(groups, diagnostics)]


def run_actual(*args, **kwargs):
    """No file/stat/query operation is performed by this closed entry."""
    raise PermissionError("actual acquisition audit absent; requires separate source-bound adapter and admission")
