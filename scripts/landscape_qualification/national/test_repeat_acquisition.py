"""Generated data only: actual attachment column shapes, original calendar oracle."""
from copy import deepcopy
from fractions import Fraction
from datetime import datetime, timezone, timedelta
import random
import sqlite3

import pytest

from scripts.landscape_qualification.national import repeat_acquisition as A, repeat_metadata as R


def fixture(dates, source="mapillary_expansion", *, census=None, start=100, capture_id=7):
    """Producer-shaped records; no convenience/synthetic columns added to inputs."""
    code = A.SOURCES.index(source)
    provider = "mapillary" if source.startswith("mapillary_") else source
    provider_id = "18446744073709551615" if provider == "mapillary" else "42"
    manifest, exports = [], []
    for i, value in enumerate(dates):
        single = source in ("mapillary_expansion", "commons", "flickr")
        seq = source == "mapillary_sequence"
        key = ("unified_18446744073709551615_15_seq" if seq else
               "image42" if single else "unified_42_0_180")
        # Sequence first frame/panorama first face; duplicate exports, one slot.
        typ = "img" if single else "img1"
        manifest.append(dict(global_index=start+i, image_uid=f"generated_{start+i}", embedding_file="generated.pt",
                             row_index_in_file=i, sample_key=key, image_type=typ, source=source,
                             pano_id=("18446744073709551615_15" if seq else provider_id),
                             mapillary_image_id=provider_id if provider == "mapillary" else None, capture_date=value))
        exports.append(dict(global_index=start+i, capture_id=capture_id, canonical_row=start, row_role=int(i != 0),
                            source_code=code, view_slot="frame" if seq else "img" if single else "0_180|img1"))
    d = A.producer_diagnostics([str(census) if census is not None and A.MIN_MS <= census <= A.MAX_MS else dates[0]])[0]
    cap = dict(capture_id=capture_id, capture_key=provider+":"+provider_id, group_id=4, source_code=code,
               sequence_id="000seq" if census is not None else None, creator_id=(2**60+1 if census is not None else -1),
               capture_track=3, date_resolution=d["date_resolution"], date_basis=int(census is not None and A.MIN_MS <= census <= A.MAX_MS),
               season=d["season"], year=d["year"], census_captured_at=-1 if census is None else census,
               census_matched=census is not None, n_rows=len(dates))
    assert set(cap) == set(R.CAPTURE_COLUMNS)
    assert all(set(r) == set(R.ROW_COLUMNS) for r in exports)
    assert all(set(r) == set(R.MANIFEST_COLUMNS) for r in manifest)
    return cap, exports, manifest


@pytest.mark.parametrize("raw,precision,frame", [
    ("1600000000000", "ms", "UTC"),
    ("2020-09-13T12:26:40.000Z", "decimal_3", "UTC"),
    ("2020-09-13T14:26:40+02:00", "s", "UTC"),
    ("2020-09-13 12:26", "min", "local_calendar_unspecified_zone"),
    ("2020-09-13", "day", "local_calendar_unspecified_zone"),
    ("13.9.2020", "day", "local_calendar_unspecified_zone"),
    ("2020-09", "month", "local_calendar_unspecified_zone"),
    ("2020", "year", "local_calendar_unspecified_zone"),
    ("Taken on 13 September 2020, 12:26:40", "s", "local_calendar_unspecified_zone"),
    ("13\u00a0September\u00a02020", "day", "local_calendar_unspecified_zone"),
])
def test_explicit_formats(raw, precision, frame):
    d = A.parse_recorded_date(raw)
    assert d.interpreted and d.precision == precision and d.frame == frame
    assert type(d.lower) is Fraction and type(d.upper) is Fraction and d.upper > d.lower


@pytest.mark.parametrize("raw,status", [
    (None,"missing"),("", "missing"),(" \t\u00a0", "missing"),
    ("0", "unparsed"),("NaT", "unparsed"),("unknown", "unparsed"),
    ("9999999999999", "untrusted"),("1799-12-31", "untrusted"),("2101", "untrusted"),
    ("2023-02-29", "invalid"),("2024-00", "invalid"),("2024-13-01", "invalid"),
    ("2020-01-01T24:00:00Z", "invalid"),("2020-01-01T00:60:00Z", "invalid"),
    ("2020-01-01T00:00:61Z", "invalid"),("2020-01-01T00:00:60Z", "unresolved"),
    ("2020-01-01T00:00:00+99:99", "invalid"),("2020-01-01T00:00:00-00:00", "unresolved"),
    ("2020-01-01T00:00:00-0000", "unresolved"),(" 2020-01-01 ", "unparsed"),
    ("Taken on 1 January 2020 (uploaded 2021)", "untrusted"),
    ("1 January 2020 12:00 UTC", "untrusted"),("<time>2020-01-01</time>", "unparsed"),
    ("2020-01-01T00:00:00.1.2Z", "unparsed"),("２０２０-01-01", "unparsed"),
])
def test_missing_invalid_unresolved_preserved(raw, status):
    assert A.parse_recorded_date(raw).status == status


@pytest.mark.parametrize("bad", [0, True, 1.0, b"2020", ["2020"]])
def test_no_text_coercion(bad):
    with pytest.raises(ValueError): A.parse_recorded_date(bad)


def test_exact_submicrosecond_and_no_rounding():
    d = A.parse_recorded_date("2020-01-01T00:00:00.1234567890123456789Z")
    base = A.parse_recorded_date("2020-01-01T00:00:00Z")
    assert d.lower-base.lower == Fraction(1234567890123456789, 10**19)
    assert d.upper-d.lower == Fraction(1,10**19)


def test_width_refuses_not_truncates():
    with pytest.raises(ValueError, match="width"): A.parse_recorded_date("x"*155)
    with pytest.raises(ValueError, match="width"): A.parse_recorded_date(" "*155)
    with pytest.raises(ValueError, match="width"): A.producer_diagnostics(["x"*155])
    assert A.parse_recorded_date("x"*154).status == "unparsed"


def test_month_year_are_intervals_not_january_or_first_day_observations():
    leap = A.parse_recorded_date("2024-02"); year = A.parse_recorded_date("2024")
    assert leap.upper-leap.lower == 29*86400
    assert year.upper-year.lower == 366*86400
    assert leap.written_day is None and year.written_month is None
    assert A.relation(leap, A.parse_recorded_date("2024-02-15")) == "written_calendar_overlap_only"


def test_same_instant_different_written_days_and_offset_spelling():
    a = A.parse_recorded_date("2020-01-01T00:30:00+01:00")
    b = A.parse_recorded_date("2019-12-31T23:30:00Z")
    c = A.parse_recorded_date("2020-01-01 00:30:00+0100")
    assert a.written_day != b.written_day
    assert A.relation(a,b) == A.relation(a,c) == "UTC_equivalent_interval"
    assert A.producer_diagnostics(["2020-01-01T00:30:00+01:00", "2019-12-31T23:30:00Z"])[0]["year"] == 2020


def test_independent_datetime_oracle_512_offset_and_leap_calendar_cases():
    rng = random.Random(73413)
    epoch = datetime(1970,1,1,tzinfo=timezone.utc)
    for _ in range(512):
        seconds = rng.randrange(946684800, 1790985600)
        micros = rng.randrange(1000000)
        instant = epoch + timedelta(seconds=seconds, microseconds=micros)
        offset = timezone(timedelta(minutes=rng.randrange(-12*60, 14*60+1)))
        raw = instant.astimezone(offset).isoformat(timespec="microseconds")
        d = A.parse_recorded_date(raw)
        assert d.lower == Fraction(seconds) + Fraction(micros, 1000000)
        assert d.upper-d.lower == Fraction(1,1000000)
        assert A.relation(d, A.parse_recorded_date(instant.isoformat(timespec="microseconds"))) == "UTC_equivalent_interval"


def test_resolution_is_not_a_timestamp():
    raw = ["2020-01-01T00:00:00Z", "2020-01-01T12:00:00Z"]
    assert A.producer_diagnostics(raw)[0] == A.producer_diagnostics(raw)[1]
    assert A.relation(*map(A.parse_recorded_date, raw)) == "UTC_disjoint_recorded_intervals"


def test_fractions_different_precision_are_not_claimed_identical():
    a,b = map(A.parse_recorded_date, ["2020-01-01T00:00:00.1Z", "2020-01-01T00:00:00.100Z"])
    assert A.relation(a,b) == "UTC_same_value_different_precision"
    assert A.variant_class([a,b]) == "same_value_different_precision"


def test_unknown_zone_never_assigned_or_compared_as_utc():
    a,b = map(A.parse_recorded_date, ["2020-01-01T00:00:00Z", "2020-01-01T00:00:00"])
    assert A.relation(a,b) == A.variant_class([a,b]) == "incomparable_time_coordinates"


@pytest.mark.parametrize("dates,kind", [
    ([None,""],"no_nonempty_raw_variant"),
    (["2020-01-01","1.1.2020"],"equivalent_recorded_intervals"),
    (["2020-01","2020-01-03"],"common_interval_only"),
    (["2020-01-01","2020-01-02"],"no_common_recorded_interval"),
    (["n/a","2020-01-01"],"unresolved_evidence_present"),
    (["2020-01-01T00:00:00Z","2020-01-01"],"incomparable_time_coordinates"),
])
def test_complete_capture_variants(dates, kind):
    result = A.audit_capture(*fixture(dates))
    assert result["variant_class"] == kind
    assert result["exports"] == len(dates)
    assert result["independent_visits_qualified"] is False
    assert result["acquisition_truth_certified"] is False
    assert not any(k in str(result) for k in ("generated_100", "18446744073709551615"))


def test_sql_raw_variant_semantics_exact_and_whitespace_accounted():
    dates = [None,""," ","\t","2020","2020"]
    with sqlite3.connect(":memory:") as db:
        db.execute("create table d(capture_date text)")
        db.executemany("insert into d values(?)", [(x,) for x in dates])
        raw = db.execute("SELECT count(DISTINCT CASE WHEN trim(capture_date)!='' THEN capture_date END) FROM d").fetchone()[0]
    result = A.audit_capture(*fixture(dates))
    assert result["raw_nonempty_variants"] == raw == 2
    assert result["date_status"]["missing:null_or_whitespace"] == 4


def test_census_precedence_keeps_manifest_disagreement():
    f = fixture(["2020-09-13T12:26:40.000Z", "2021-01-01T00:00:00Z"], census=1600000000000)
    r = A.audit_capture(*f)
    assert r["plausible_matched_census"]
    assert r["census_comparison"] == {"UTC_disjoint_recorded_intervals":1, "UTC_equivalent_interval":1}
    assert r["recorded_positive_creator"] and r["recorded_sequence_present"]
    assert f[0]["creator_id"] == 2**60+1  # exact integer identity survives


def test_matched_but_implausible_census_uses_first_manifest_without_repair():
    f = fixture(["2020-01", "2021"], census=0)
    r = A.audit_capture(*f)
    assert not r["plausible_matched_census"] and r["census_comparison"] == {} and r["census_status"] == "matched_implausible"
    assert f[0]["date_basis"] == 0 and f[0]["date_resolution"] == 4


def test_original_calendar_parser_acceptance_does_not_certify_timezone_or_annotations():
    for raw in ("2020-01-01T00:00:00+99:99", "Taken on 1 January 2020 extra"):
        assert A.producer_diagnostics([raw])[0]["year"] == 2020
        r = A.audit_capture(*fixture([raw]))
        assert r["variant_class"] == "unresolved_evidence_present"


@pytest.mark.parametrize("source", A.SOURCES)
def test_provider_origins_remain_separate(source):
    r = A.audit_capture(*fixture(["2020-01-01"], source))
    assert r["provider_origins"] == {A.ORIGINS[source]:1}
    assert not r["independent_visits_qualified"]


def test_mixed_mapillary_exports_share_provider_key_not_source_label():
    c,e,m = fixture(["2020-01-01","2020-01-01"])
    e[1].update(source_code=6, view_slot="frame", row_role=0, canonical_row=101)
    m[1].update(source="mapillary_sequence", sample_key="unified_18446744073709551615_15_seq", image_type="img1",
                pano_id="18446744073709551615_15")
    r = A.audit_capture(c,e,m)
    assert len(r["provider_origins"]) == 2 and r["raw_nonempty_variants"] == 1


@pytest.mark.parametrize("mutation", [
    lambda c,e,m: c.update(n_rows=3),
    lambda c,e,m: c.update(source_code=0),
    lambda c,e,m: c.update(date_basis=1),
    lambda c,e,m: c.update(date_resolution=0),
    lambda c,e,m: c.update(year=2019),
    lambda c,e,m: c.update(season=4),
    lambda c,e,m: c.update(creator_id=0),
    lambda c,e,m: c.update(sequence_id="000new"),
    lambda c,e,m: c.update(sequence_id=True),
    lambda c,e,m: c.update(census_captured_at=1600000000000),
    lambda c,e,m: c.update(unrelated="field"),
    lambda c,e,m: e[1].update(canonical_row=999),
    lambda c,e,m: e[1].update(capture_id=8),
    lambda c,e,m: e[1].update(global_index=100),
    lambda c,e,m: e[1].update(source_code=0),
    lambda c,e,m: e[1].update(row_role=True),
    lambda c,e,m: m[1].update(global_index=200),
    lambda c,e,m: m[1].update(image_uid=m[0]["image_uid"]),
    lambda c,e,m: m[1].update(capture_date=2020),
    lambda c,e,m: m[1].update(mapillary_image_id="1234"),
])
def test_exact_shape_closure_and_saved_diagnostics_fail_closed(mutation):
    c,e,m = fixture(["2020-01-01", "2020-01-02"])
    mutation(c,e,m)
    with pytest.raises(ValueError): A.audit_capture(c,e,m)


def test_nonmapillary_census_is_rejected():
    f = fixture(["2020-01-01"], "google", census=1600000000000)
    with pytest.raises(ValueError, match="namespace"): A.audit_capture(*f)


def test_batch_matches_individual_and_is_order_invariant():
    groups=[fixture(["2020-01","2020-01-02"]), fixture(["n/a"], "commons", start=200, capture_id=9),
            fixture(["2020-09-13T12:26:40Z"], census=1600000000000, start=300, capture_id=15)]
    expected = [A.audit_capture(*f) for f in groups]
    assert A.audit_batch(groups) == expected
    shuffled=deepcopy(groups)
    shuffled[0][1].reverse(); shuffled[0][2].reverse()
    assert A.audit_batch(shuffled) == expected


def test_generated_sqlite_attachment_shapes_roundtrip():
    cap,exports,manifests = fixture(["1600000000000","2020-09-13T12:26:40.000Z"], census=1600000000000)
    with sqlite3.connect(":memory:") as db:
        db.row_factory=sqlite3.Row
        for name,columns,rows in (("capture_metadata",R.CAPTURE_COLUMNS,[cap]),
                                  ("capture_exports",R.ROW_COLUMNS,exports),("manifest_dates",R.MANIFEST_COLUMNS,manifests)):
            text = {"capture_key","sequence_id","view_slot", "image_uid","embedding_file","sample_key","image_type",
                    "source","pano_id","mapillary_image_id","capture_date"}
            definitions=','.join(k+(' TEXT' if k in text else ' INTEGER') for k in columns)
            db.execute(f'CREATE TABLE {name}({definitions})')
            db.executemany(f'INSERT INTO {name} VALUES('+','.join('?' for k in columns)+')',[[r[k] for k in columns] for r in rows])
        transported=dict(db.execute('SELECT '+','.join(R.CAPTURE_COLUMNS)+' FROM capture_metadata').fetchone())
        assert type(transported['census_matched']) is int
        got=A.audit_capture(A.capture_from_sqlite(transported),
                            [dict(r) for r in db.execute('SELECT '+','.join(R.ROW_COLUMNS)+' FROM capture_exports ORDER BY global_index')],
                            [dict(r) for r in db.execute('SELECT '+','.join(R.MANIFEST_COLUMNS)+' FROM manifest_dates ORDER BY global_index')])
    assert got==A.audit_capture(cap,exports,manifests)
    assert got['variant_class']=='equivalent_recorded_intervals'


@pytest.mark.parametrize('bad',[None,True,'1',1.0,2,-1])
def test_sqlite_boolean_transport_is_exact(bad):
    cap,_,_=fixture(['2020'])
    cap['census_matched']=bad
    with pytest.raises(ValueError): A.capture_from_sqlite(cap)


def test_no_actual_entry_or_caller_supplied_calendar_provenance():
    with pytest.raises(PermissionError): A.run_actual("/does/not/exist")
    with pytest.raises(TypeError): A.audit_capture(*fixture(["2020"]), first_diagnostic={"year":2020})
    with pytest.raises(ValueError): A.audit_batch([])
    with pytest.raises(ValueError): A.producer_diagnostics([])
