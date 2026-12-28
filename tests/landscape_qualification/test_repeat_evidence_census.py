import unittest
import tempfile
from pathlib import Path

from scripts.landscape_qualification.national.repeat_evidence_census import (
    EXPECTED_TYPES,
    PROJECTION,
    census_parquet,
    summarize_rows,
    validate_footer_row_count,
    validate_schema_fields,
)


def row(capture, verified, identity, evidence):
    return {
        "capture": capture,
        "campaign_identity_verified": verified,
        "campaign_identity": identity,
        "campaign_evidence": evidence,
    }


class CensusTests(unittest.TestCase):
    def test_exact_projection_and_schema_contract(self):
        self.assertEqual(PROJECTION, ("capture", "campaign_identity_verified", "campaign_identity", "campaign_evidence"))
        validate_schema_fields(PROJECTION, EXPECTED_TYPES)
        with self.assertRaisesRegex(ValueError, "lacks required"):
            validate_schema_fields(("capture", "campaign_identity_verified", "campaign_identity"), EXPECTED_TYPES)
        drift = dict(EXPECTED_TYPES, capture="string")
        with self.assertRaisesRegex(ValueError, "types differ"):
            validate_schema_fields(PROJECTION, drift)

    def test_state_counts_and_campaign_denominator(self):
        out = summarize_rows([
            row("a", True, "C1", "doc"),
            row("b", False, None, ""),
            row("c", None, "C2", "doc"),
            row("d", "true", "C3", "doc"),
            row("e", True, "C4", " "),
        ])
        self.assertEqual(out["verification_state_rows"], {"true": 2, "false": 1, "null": 1, "conflict": 1})
        self.assertEqual(out["raw_positive_campaign_rows"], 1)
        self.assertEqual(out["distinct_documented_verified_campaigns"], 1)
        self.assertEqual(out["missing_nonblank_identity_rows"], 1)
        self.assertEqual(out["missing_nonblank_evidence_rows"], 2)

    def test_conflict_quarantine_and_type_strict_true_vs_one(self):
        out = summarize_rows([
            row("clean", True, "C1", "doc"),
            row("clean", True, "C1", "doc"),
            row("conflict", True, "C2", "doc"),
            row("conflict", 1, "C2", "doc"),
            row("also-conflict", True, "C3", "doc"),
            row("also-conflict", False, "C3", "doc"),
        ])
        self.assertEqual(out["duplicate_capture_key_rows_after_first"], 3)
        self.assertEqual(out["inconsistent_capture_key_rows"], 2)
        self.assertEqual(out["capture_keys_with_conflicting_evidence"], 2)
        self.assertEqual(out["raw_positive_campaign_rows"], 4)
        self.assertEqual(out["distinct_documented_verified_campaigns"], 1)

    def test_blank_keys_do_not_enter_campaign_denominator(self):
        out = summarize_rows([
            row("", True, "C1", "doc"),
            row(None, True, "C2", "doc"),
            row("  ", True, "C3", "doc"),
        ])
        self.assertEqual(out["capture_key_missing_or_blank_rows"], 3)
        self.assertEqual(out["unique_nonblank_capture_keys"], 0)
        self.assertEqual(out["distinct_documented_verified_campaigns"], 0)

    def test_empty_and_footer_count_contract(self):
        out = summarize_rows([])
        self.assertEqual(out["rows"], 0)
        self.assertEqual(out["verification_state_rows"], {"true": 0, "false": 0, "null": 0, "conflict": 0})
        self.assertEqual(out["distinct_documented_verified_campaigns"], 0)
        validate_footer_row_count(0, 0)
        with self.assertRaisesRegex(ValueError, "differs from footer"):
            validate_footer_row_count(1, 2)

    def test_row_and_unique_key_caps(self):
        with self.assertRaisesRegex(ValueError, "row cap"):
            summarize_rows([row("a", True, "C", "doc")] * 2, max_rows=1)
        with self.assertRaisesRegex(ValueError, "unique capture-key cap"):
            summarize_rows([row("a", True, "C", "doc"), row("b", True, "D", "doc")], max_unique_keys=1)
        out = summarize_rows([row(123, True, "C", "doc")])
        self.assertEqual(out["capture_key_missing_or_blank_rows"], 1)
        self.assertEqual(out["distinct_documented_verified_campaigns"], 0)

    def test_generated_parquet_integration(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("PyArrow unavailable")
        table = pa.table({
            "capture": pa.array(["good", "good", "conflict", "conflict"], type=pa.large_string()),
            "campaign_identity_verified": pa.array([True, True, True, False], type=pa.bool_()),
            "campaign_identity": pa.array(["C_good", "C_good", "C_bad", "C_bad"], type=pa.large_string()),
            "campaign_evidence": pa.array(["doc", "doc", "doc", "doc"], type=pa.large_string()),
            "irrelevant_payload": pa.array(["x", "y", "z", "w"], type=pa.large_string()),
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generated.parquet"
            pq.write_table(table, path)
            out = census_parquet(path, batch_size=2)
        self.assertEqual(out["rows"], 4)
        self.assertEqual(out["source_rows_in_footer"], 4)
        self.assertEqual(out["projection"], list(PROJECTION))
        self.assertEqual(out["verification_state_rows"], {"true": 3, "false": 1, "null": 0, "conflict": 0})
        self.assertEqual(out["capture_keys_with_conflicting_evidence"], 1)
        self.assertEqual(out["distinct_documented_verified_campaigns"], 1)


if __name__ == "__main__":
    unittest.main()
