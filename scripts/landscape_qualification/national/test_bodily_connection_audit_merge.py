"""Small, independently constructed SQLite fixtures for source-audit adoption."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from bodily_connection_audit_merge import free_bytes, merge


SCHEMA = '''
CREATE TABLE ways(id INTEGER PRIMARY KEY, version INTEGER, content_sha TEXT, tags_json TEXT, refs_json TEXT, first_source TEXT, source_mask INTEGER);
CREATE TABLE nodes(id INTEGER PRIMARY KEY, version INTEGER, content_sha TEXT, lon REAL, lat REAL, tags_json TEXT, first_source TEXT, source_mask INTEGER);
CREATE TABLE segments(id INTEGER PRIMARY KEY, way_id INTEGER, seq INTEGER, u INTEGER, v INTEGER, x0 REAL, y0 REAL, x1 REAL, y1 REAL, length_m REAL, UNIQUE(way_id,seq));
CREATE VIRTUAL TABLE segment_bounds USING rtree(id,minx,maxx,miny,maxy);
CREATE TABLE rejected_segments(way_id INTEGER, seq INTEGER, x REAL, y REAL, reason TEXT, source TEXT);
CREATE TABLE source_progress(source TEXT PRIMARY KEY, ways_done INTEGER, nodes_done INTEGER, stats_json TEXT);
'''


def make_db(path: Path, source: str, way_id: int, node_id: int,
            *, segment_x1: float = 10.0, done: bool = True):
    bit = {'switzerland': 1, 'france': 2, 'italy': 4}[source]
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA)
        db.execute('INSERT INTO ways VALUES (?,?,?,?,?,?,?)',
                   (way_id, 3, 'wayhash', '[ ["highway","path"] ]', f'[{node_id},{node_id+1}]', source, bit))
        for nid in (node_id, node_id + 1):
            db.execute('INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?)',
                       (nid, 2, f'nodehash{nid}', 7.0 + nid / 1000, 46.0,
                        '[ ["test","tag"] ]', source, bit))
        db.execute('INSERT INTO segments VALUES (?,?,?,?,?,?,?,?,?,?)',
                   (1, way_id, 0, node_id, node_id+1, 0.0, 0.0, segment_x1, 0.0, segment_x1))
        db.execute('INSERT INTO segment_bounds VALUES (?,?,?,?,?)',
                   (1, 0.0, segment_x1, 0.0, 0.0))
        db.execute('INSERT INTO rejected_segments VALUES (?,?,?,?,?,?)',
                   (way_id, 1, 0.0, 0.0, 'zero_length', source))
        db.execute('INSERT INTO source_progress VALUES (?,?,?,?)',
                   (source, 1, int(done), json.dumps({'source': source, 'way_stage': 7})))


def snapshot(path: Path):
    with sqlite3.connect(path) as db:
        return tuple(tuple(db.execute(f'SELECT * FROM {table} ORDER BY 1,2').fetchall())
                     for table in ('ways', 'nodes', 'segments', 'segment_bounds',
                                   'rejected_segments', 'source_progress'))


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.dest, self.stage = base / 'authoritative.sqlite', base / 'france.sqlite'
        make_db(self.dest, 'switzerland', 10, 100)

    def tearDown(self):
        self.tmp.cleanup()

    def adopt(self):
        return merge(self.dest, self.stage, 'france', free_floor_bytes=0,
                     max_transient_bytes=20_000_000, max_rss_bytes=1_000_000_000)

    def test_disjoint_fresh_segment_id_and_provenance(self):
        make_db(self.stage, 'france', 20, 200)
        result = self.adopt()
        self.assertEqual(result['counts']['segments_added'], 1)
        with sqlite3.connect(self.dest) as db:
            self.assertEqual(db.execute('SELECT id FROM segments WHERE way_id=20').fetchone(), (2,))
            self.assertEqual(db.execute('SELECT id,minx,maxx FROM segment_bounds WHERE id=2').fetchone(), (2, 0.0, 10.0))
            self.assertEqual(db.execute('SELECT first_source,source_mask FROM ways WHERE id=20').fetchone(), ('france', 2))
            self.assertEqual(db.execute('SELECT source,reason FROM rejected_segments WHERE way_id=20').fetchone(),
                             ('france', 'zero_length'))
            self.assertEqual(db.execute('SELECT ways_done,nodes_done,stats_json FROM source_progress WHERE source="france"').fetchone(),
                             (1, 1, json.dumps({'source': 'france', 'way_stage': 7})))

    def test_identical_overlap_unions_mask_without_duplicate_segment(self):
        make_db(self.stage, 'france', 10, 100)
        result = self.adopt()
        self.assertEqual((result['counts']['ways_duplicate'], result['counts']['nodes_duplicate'],
                          result['counts']['segments_duplicate']), (1, 2, 1))
        with sqlite3.connect(self.dest) as db:
            self.assertEqual(db.execute('SELECT first_source,source_mask FROM ways WHERE id=10').fetchone(), ('switzerland', 3))
            self.assertEqual(db.execute('SELECT source_mask FROM nodes WHERE id=100').fetchone(), (3,))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone(), (1,))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segment_bounds').fetchone(), (1,))
        self.assertEqual(self.adopt()['status'], 'already_merged_same_binding')

    def test_each_collision_rolls_back_all_tables(self):
        for kind in ('way', 'node', 'segment'):
            with self.subTest(kind=kind):
                self.stage.unlink(missing_ok=True)
                make_db(self.stage, 'france', 10, 100)
                with sqlite3.connect(self.stage) as db:
                    if kind == 'way':
                        db.execute('UPDATE ways SET refs_json=? WHERE id=10', ('[100,999]',))
                    elif kind == 'node':
                        db.execute('UPDATE nodes SET lon=8 WHERE id=100')
                    else:
                        db.execute('UPDATE segments SET x1=9,length_m=9 WHERE way_id=10')
                before = snapshot(self.dest)
                with self.assertRaisesRegex(RuntimeError, 'identity collision'):
                    self.adopt()
                self.assertEqual(snapshot(self.dest), before)
                with sqlite3.connect(self.dest) as db:
                    self.assertEqual(db.execute("SELECT name FROM sqlite_master WHERE name='merge_adoptions'").fetchone(), None)

    def test_incomplete_source_and_unknown_duplicate_rejected(self):
        make_db(self.stage, 'france', 20, 200, done=False)
        before = snapshot(self.dest)
        with self.assertRaisesRegex(RuntimeError, 'one completed'):
            self.adopt()
        self.assertEqual(snapshot(self.dest), before)
        self.stage.unlink()
        make_db(self.stage, 'france', 20, 200)
        with sqlite3.connect(self.dest) as db:
            db.execute('INSERT INTO source_progress VALUES (?,?,?,?)',
                       ('france', 1, 1, '{"source":"france"}'))
        before = snapshot(self.dest)
        with self.assertRaisesRegex(RuntimeError, 'without this merge binding'):
            self.adopt()
        self.assertEqual(snapshot(self.dest), before)

    def test_registered_baseline_bounds_cumulative_growth_before_mutation(self):
        make_db(self.stage, 'france', 20, 200)
        before = snapshot(self.dest)
        original_free = free_bytes(self.dest.parent)
        with self.assertRaisesRegex(RuntimeError, 'cumulative audit disk growth'):
            merge(self.dest, self.stage, 'france', baseline_free_bytes=original_free + 2_000_000,
                  free_floor_bytes=0, max_transient_bytes=1_000_000,
                  max_rss_bytes=1_000_000_000)
        self.assertEqual(snapshot(self.dest), before)

    def test_same_binding_recovers_missing_postcommit_receipt(self):
        make_db(self.stage, 'france', 20, 200)
        receipt = self.dest.parent / 'merge_receipt.json'
        first = merge(self.dest, self.stage, 'france', receipt=receipt, free_floor_bytes=0,
                      max_transient_bytes=20_000_000, max_rss_bytes=1_000_000_000)
        self.assertEqual(json.loads(receipt.read_text())['status'], 'merged')
        receipt.unlink()
        before = snapshot(self.dest)
        second = merge(self.dest, self.stage, 'france', receipt=receipt, free_floor_bytes=0,
                       max_transient_bytes=20_000_000, max_rss_bytes=1_000_000_000)
        self.assertEqual(second['status'], 'already_merged_same_binding')
        self.assertEqual(second['staged_sha256'], first['staged_sha256'])
        self.assertEqual(json.loads(receipt.read_text()), second)
        self.assertEqual(snapshot(self.dest), before)


if __name__ == '__main__':
    unittest.main()
