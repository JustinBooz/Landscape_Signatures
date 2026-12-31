"""Small metadata-only reconciliation tests; no national files are opened."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import national_a_coverage as coverage


def synthetic():
    ids = np.arange(10, 18, dtype=np.int64)
    track = np.array([0, 1, 2, 3, 0, 1, 2, 0], np.int8)
    complete = np.array([1, 1, 1, 1, 0, 1, 1, 1], bool)
    safe = np.array([1, 1, 1, 0, 1, 0, 1, 1], bool)
    public = np.array([1, 1, 1, 1, 1, 1, 2, 1], np.int8)
    strict = np.array([1, 2, 1, 2, 1, 2, 2, 1], np.int8)
    e = np.array([2_600_000., 2_602_000., 2_604_000., 2_606_000.,
                  2_608_000., 2_610_000., 2_612_000., np.nan])
    n = np.full(8, 1_200_000.)
    source = np.array([0, 1, 2, 3, 0, 1, 2, 0], np.int8)
    c = SimpleNamespace(ids=ids, catalog={"capture_track": track,
        "score_access": track != 3, "complete_four_supported": complete,
        "source_code": source, "capture_e": e, "capture_n": n,
        "group_id": np.array([1, 2, 3, 4, 5, 6, 7, 1], np.int64)},
        identity_has_protected_test=~safe,
        group_has_protected_test=np.zeros(8, bool),
        donor_eligible=track == 0,
        attachments={"public": np.array(list(zip(public)), dtype=[("status", "i1")]),
                     "strict": np.array(list(zip(strict)), dtype=[("status", "i1")])})
    expected = {"total": 8, "stages": {
        "all_panoramas": 8, "score_access": 7, "complete_four": 7,
        "public_matched": 7, "strict_matched": 4, "safe_identity_and_group": 6,
        "donor_fit_eligible": 3, "score_complete_public": 5,
        "score_complete_public_safe": 4, "primary_fit": 2,
        "legacy_track1": 1, "primary_strict": 2, "legacy_strict": 0},
        "public_attachment_status": {"1": 7, "2": 1},
        "strict_attachment_status": {"1": 4, "2": 4},
        "by_track": {
            "0": dict(all_panoramas=3, score_access=3, complete_four=2, public_matched=3,
                      strict_matched=3, safe_identity_and_group=3, donor_fit_eligible=3,
                      score_complete_public=2, score_complete_public_safe=2, primary_fit=2,
                      legacy_track1=0, primary_strict=2, legacy_strict=0),
            "1": dict(all_panoramas=2, score_access=2, complete_four=2, public_matched=2,
                      strict_matched=0, safe_identity_and_group=1, donor_fit_eligible=0,
                      score_complete_public=2, score_complete_public_safe=1, primary_fit=0,
                      legacy_track1=1, primary_strict=0, legacy_strict=0),
            "2": dict(all_panoramas=2, score_access=2, complete_four=2, public_matched=1,
                      strict_matched=1, safe_identity_and_group=2, donor_fit_eligible=0,
                      score_complete_public=1, score_complete_public_safe=1, primary_fit=0,
                      legacy_track1=0, primary_strict=0, legacy_strict=0),
            "3": dict(all_panoramas=1, score_access=0, complete_four=1, public_matched=1,
                      strict_matched=0, safe_identity_and_group=0, donor_fit_eligible=0,
                      score_complete_public=0, score_complete_public_safe=0, primary_fit=0,
                      legacy_track1=0, primary_strict=0, legacy_strict=0)},
        "source_complete_public_safe": {"0": 2, "1": 1, "2": 1},
        "source_primary": {"0": 2}, "source_legacy_track1": {"1": 1},
        "source_track_complete_public_safe": {
            "0": {"0": 2}, "1": {"1": 1}, "2": {"2": 1}, "3": {}}}
    return c, expected


def test_catalog_reconciliation_exclusions_and_coordinates():
    c, expected = synthetic()
    result, rows = coverage.catalog_accounting(c, expected, enforce_targets=False)
    assert rows.tolist() == [0, 1, 2, 7]
    assert result["sequential_exclusions"] == {
        "protected_test_track3": 1, "score_accessible_incomplete_four": 1,
        "complete_score_unsafe_identity_or_group": 1,
        "complete_score_safe_public_unmatched": 1,
        "eligible_public_anchors": 4}
    assert result["coordinate_valid_catalog"] == 7
    assert result["coordinate_valid_anchors"] == 3
    assert result["coordinate_invalid_anchors"] == 1
    assert result["unique_anchor_groups"] == 3
    assert result["anchors_by_track"] == {"0": 2, "1": 1, "2": 1}
    expected["stages"]["score_access"] += 1
    with pytest.raises(ValueError, match="Census stage"):
        coverage.catalog_accounting(c, expected, enforce_targets=False)


def test_four_radius_support_reasons_and_source_track_counts():
    c, _ = synthetic()
    rows = np.array([0, 1, 2, 7])
    donors = np.array([[0, 8, 8, 8], [8, 8, 8, 8],
                       [9, 9, 9, 9], [0, 0, 0, 8]], np.int32)
    groups = np.array([[0, 2, 2, 2], [1, 1, 2, 2],
                       [2, 2, 2, 2], [0, 0, 0, 2]], np.int32)
    supported = (donors >= 8) & (groups >= 2)
    counts = coverage.new_support_counts()
    coverage.add_field_chunk(counts, {"supported": supported, "donor_count": donors,
                                      "group_count": groups},
                             c.catalog["source_code"][rows], c.catalog["capture_track"][rows],
                             coverage.coordinate_valid(c.catalog["capture_e"][rows], c.catalog["capture_n"][rows]))
    assert [counts[str(r)]["supported"] for r in coverage.RADII] == [1, 2, 3, 4]
    assert [counts[str(r)]["unsupported"] for r in coverage.RADII] == [3, 2, 1, 0]
    assert [counts[str(r)]["under_8_donors"] for r in coverage.RADII] == [2, 1, 1, 0]
    assert [counts[str(r)]["under_2_groups_given_8_donors"] for r in coverage.RADII] == [1, 1, 0, 0]
    assert counts["500"]["supported_by_source"] == {"0": 1, "1": 1, "2": 1, "3": 0}
    assert counts["1000"]["coordinate_valid_supported"] == 3
    bad = supported.copy(); bad[0, 0] = True
    with pytest.raises(ValueError, match="support/count"):
        coverage.add_field_chunk(coverage.new_support_counts(),
                                 {"supported": bad, "donor_count": donors, "group_count": groups},
                                 c.catalog["source_code"][rows], c.catalog["capture_track"][rows],
                                 np.ones(4, bool))


def test_all_invalid_coordinates_have_explicit_empty_display(tmp_path):
    c, expected = synthetic()
    c.catalog["capture_e"][:] = np.nan
    result, rows = coverage.catalog_accounting(c, expected, enforce_targets=False)
    assert len(rows) == 4
    assert result["coordinate_valid_catalog"] == 0
    assert result["coordinate_valid_anchors"] == 0
    assert result["actual_valid_extent_en_m"] is None
    edges_e, edges_n, basis = coverage.display_edges(result["actual_valid_extent_en_m"])
    assert (edges_e[0], edges_e[-1], edges_n[0], edges_n[-1]) == coverage.LV95_BOUNDS
    assert "no valid observed coordinates" in basis
    path = tmp_path / "empty_epsg2056.png"
    coverage._plot_panels(path, [("All catalogued panoramas", np.ones(len(c.ids), bool))],
                          c.catalog["capture_e"], c.catalog["capture_n"],
                          coverage.coordinate_valid(c.catalog["capture_e"], c.catalog["capture_n"]),
                          edges_e, edges_n, columns=1)
    assert path.is_file() and path.stat().st_size > 0
