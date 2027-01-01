"""Independent small SQLite fixtures for the read-only stage coverage certificate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from bodily_connection_audit_certificate import certify
from bodily_connection_audit_merge import merge
from test_bodily_connection_audit_merge import make_db


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CoverageCertificateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.authority = base / 'authority.sqlite'
        self.stage = base / 'france.sqlite'
        self.output = base / 'certificate.json'
        make_db(self.authority, 'switzerland', 10, 100)

    def tearDown(self):
        self.tmp.cleanup()

    def merged(self, *, overlap=False):
        make_db(self.stage, 'france', 10 if overlap else 20, 100 if overlap else 200)
        merge(self.authority, self.stage, 'france', free_floor_bytes=0,
              max_transient_bytes=20_000_000, max_rss_bytes=1_000_000_000)

    def assert_read_only(self, action):
        before = (digest(self.authority), digest(self.stage))
        try:
            return action()
        finally:
            self.assertEqual((digest(self.authority), digest(self.stage)), before)

    def test_full_canonical_coverage_passes_after_disjoint_merge(self):
        self.merged()
        result = self.assert_read_only(lambda: certify(self.authority, self.stage, 'france', self.output))
        self.assertTrue(result['passed'])
        self.assertEqual(result['canonical_stage_counts'],
                         {'ways': 1, 'nodes': 2, 'segments': 1, 'rejected_segments': 1})
        self.assertTrue(all(n == 0 for n in result['failures'].values()))
        self.assertEqual(json.loads(self.output.read_text())['stage_sha256'], digest(self.stage))

    def test_overlap_passes_with_authoritative_first_source_and_row_id(self):
        self.merged(overlap=True)
        with sqlite3.connect(self.authority) as db:
            self.assertEqual(db.execute('SELECT first_source,source_mask FROM ways WHERE id=10').fetchone(),
                             ('switzerland', 3))
        result = self.assert_read_only(lambda: certify(self.authority, self.stage, 'france', self.output))
        self.assertTrue(result['passed'])

    def test_missing_or_changed_canonical_record_is_rejected(self):
        changes = (
            ('way', 'UPDATE ways SET tags_json=? WHERE id=20', ('[]',), 'way_record_or_source_bit_missing'),
            ('node', 'DELETE FROM nodes WHERE id=200', (), 'node_record_or_source_bit_missing'),
            ('segment', 'UPDATE segments SET x1=9 WHERE way_id=20', (), 'segment_record_missing'),
            ('rtree', 'DELETE FROM segment_bounds WHERE id=2', (), 'authoritative_rtree_missing_or_not_enclosing'),
        )
        for name, sql, args, failure in changes:
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as temp:
                    base = Path(temp)
                    authority, stage, output = (base / 'authority.sqlite', base / 'france.sqlite',
                                                base / 'certificate.json')
                    make_db(authority, 'switzerland', 10, 100)
                    make_db(stage, 'france', 20, 200)
                    merge(authority, stage, 'france', free_floor_bytes=0,
                          max_transient_bytes=20_000_000, max_rss_bytes=1_000_000_000)
                    with sqlite3.connect(authority) as db:
                        db.execute(sql, args)
                    before = (digest(authority), digest(stage))
                    with self.assertRaisesRegex(RuntimeError, 'coverage certificate failed'):
                        certify(authority, stage, 'france', output)
                    self.assertEqual((digest(authority), digest(stage)), before)
                    self.assertFalse(json.loads(output.read_text())['passed'])
                    self.assertGreater(json.loads(output.read_text())['failures'][failure], 0)

    def test_rejection_source_provenance_is_required(self):
        self.merged()
        with sqlite3.connect(self.authority) as db:
            db.execute('UPDATE rejected_segments SET source=? WHERE way_id=20', ('italy',))
        before = (digest(self.authority), digest(self.stage))
        with self.assertRaisesRegex(RuntimeError, 'coverage certificate failed'):
            certify(self.authority, self.stage, 'france', self.output)
        self.assertEqual((digest(self.authority), digest(self.stage)), before)
        result = json.loads(self.output.read_text())
        self.assertGreater(result['failures']['rejection_record_multiplicity_missing'], 0)

    def test_progress_and_adoption_binding_are_required(self):
        for table, sql in (
            ('progress', "UPDATE source_progress SET stats_json='{}' WHERE source='france'"),
            ('binding', "UPDATE merge_adoptions SET staged_sha256='bad' WHERE source='france'"),
        ):
            with self.subTest(table=table):
                with tempfile.TemporaryDirectory() as temp:
                    base = Path(temp)
                    authority, stage, output = (base / 'authority.sqlite', base / 'france.sqlite',
                                                base / 'certificate.json')
                    make_db(authority, 'switzerland', 10, 100)
                    make_db(stage, 'france', 20, 200)
                    merge(authority, stage, 'france', free_floor_bytes=0,
                          max_transient_bytes=20_000_000, max_rss_bytes=1_000_000_000)
                    with sqlite3.connect(authority) as db:
                        db.execute(sql)
                    before = (digest(authority), digest(stage))
                    with self.assertRaises(RuntimeError):
                        certify(authority, stage, 'france', output)
                    self.assertEqual((digest(authority), digest(stage)), before)


if __name__ == '__main__':
    unittest.main()
