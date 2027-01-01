"""Read-only independent coverage certificate before retiring a merged stage.

This certifies canonical records and source provenance, not identical SQLite
containers or verified bodily routes. The original PBFs are never removed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time


SOURCES = ('switzerland', 'france', 'italy', 'germany', 'austria', 'liechtenstein')


def certify(authority: Path, stage: Path, source: str, output: Path) -> dict:
    authority, stage = authority.resolve(), stage.resolve()
    if authority == stage or source not in SOURCES:
        raise ValueError('Distinct databases and a known source are required')
    for suffix in ('-wal', '-journal'):
        p = Path(str(stage) + suffix)
        if p.exists() and p.stat().st_size:
            raise RuntimeError('Stage writer must close and checkpoint first')
    started = time.monotonic()
    before = (stage.stat().st_size, stage.stat().st_mtime_ns)
    digest = hashlib.sha256()
    with stage.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    db = sqlite3.connect(f'file:{authority}?mode=ro', uri=True)
    try:
        db.execute('PRAGMA cache_size=-65536')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('ATTACH DATABASE ? AS stage', (f'file:{stage}?mode=ro',))
        db.execute('BEGIN')
        adoption = db.execute('SELECT staged_path,staged_sha256,staged_bytes FROM merge_adoptions WHERE source=?',
                              (source,)).fetchone()
        if adoption != (str(stage), digest.hexdigest(), before[0]):
            raise RuntimeError('Stage does not match the committed adoption binding')
        stage_progress = db.execute('SELECT source,ways_done,nodes_done,stats_json FROM stage.source_progress').fetchall()
        authority_progress = db.execute('SELECT source,ways_done,nodes_done,stats_json FROM main.source_progress WHERE source=?',
                                        (source,)).fetchall()
        if len(stage_progress) != 1 or stage_progress[0][:3] != (source, 1, 1) or stage_progress != authority_progress:
            raise RuntimeError('Completed source receipt was not preserved exactly')
        bit = 1 << SOURCES.index(source)
        checks = {
            'way_record_or_source_bit_missing': '''SELECT COUNT(*) FROM stage.ways s LEFT JOIN main.ways a ON a.id=s.id
                WHERE a.id IS NULL OR NOT (a.version IS s.version AND a.content_sha IS s.content_sha
                AND a.tags_json IS s.tags_json AND a.refs_json IS s.refs_json) OR (a.source_mask & ?) = 0''',
            'node_record_or_source_bit_missing': '''SELECT COUNT(*) FROM stage.nodes s LEFT JOIN main.nodes a ON a.id=s.id
                WHERE a.id IS NULL OR NOT (a.version IS s.version AND a.content_sha IS s.content_sha
                AND a.lon IS s.lon AND a.lat IS s.lat AND a.tags_json IS s.tags_json) OR (a.source_mask & ?) = 0''',
            'segment_record_missing': '''SELECT COUNT(*) FROM stage.segments s LEFT JOIN main.segments a
                ON a.way_id=s.way_id AND a.seq=s.seq WHERE a.id IS NULL OR NOT
                (a.u IS s.u AND a.v IS s.v AND a.x0 IS s.x0 AND a.y0 IS s.y0
                AND a.x1 IS s.x1 AND a.y1 IS s.y1 AND a.length_m IS s.length_m)''',
            'authoritative_rtree_missing_or_not_enclosing': '''SELECT COUNT(*) FROM stage.segments s
                JOIN main.segments a ON a.way_id=s.way_id AND a.seq=s.seq
                LEFT JOIN main.segment_bounds b ON b.id=a.id
                WHERE b.id IS NULL OR b.minx>min(a.x0,a.x1) OR b.maxx<max(a.x0,a.x1)
                OR b.miny>min(a.y0,a.y1) OR b.maxy<max(a.y0,a.y1)''',
            'rejection_record_multiplicity_missing': '''WITH sc AS (
                SELECT way_id,seq,x,y,reason,source,COUNT(*) n FROM stage.rejected_segments
                GROUP BY way_id,seq,x,y,reason,source), ac AS (
                SELECT way_id,seq,x,y,reason,source,COUNT(*) n FROM main.rejected_segments WHERE source=?
                GROUP BY way_id,seq,x,y,reason,source)
                SELECT COUNT(*) FROM sc LEFT JOIN ac ON sc.way_id IS ac.way_id AND sc.seq IS ac.seq
                AND sc.x IS ac.x AND sc.y IS ac.y AND sc.reason IS ac.reason AND sc.source IS ac.source
                WHERE ac.n IS NULL OR ac.n<sc.n''',
        }
        failures = {}
        for name, sql in checks.items():
            args = (bit,) if 'source_bit' in name else ((source,) if 'rejection' in name else ())
            failures[name] = int(db.execute(sql, args).fetchone()[0])
        counts = {t: int(db.execute(f'SELECT COUNT(*) FROM stage.{t}').fetchone()[0])
                  for t in ('ways', 'nodes', 'segments', 'rejected_segments')}
        db.rollback()
        if (stage.stat().st_size, stage.stat().st_mtime_ns) != before:
            raise RuntimeError('Stage changed during certification')
        result = dict(schema='bodily_source_stage_coverage_certificate/1', source=source,
                      authority=str(authority), stage=str(stage), stage_sha256=digest.hexdigest(),
                      stage_bytes=before[0], canonical_stage_counts=counts, failures=failures,
                      passed=not any(failures.values()), elapsed_seconds=time.monotonic()-started,
                      source_PBF_read=False, deletion_performed=False,
                      scope='All staged canonical records and source provenance exist in authority; SQLite row IDs, first_source selection and container bytes may differ.')
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_suffix(output.suffix + '.tmp')
        temp.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        os.replace(temp, output)
        if not result['passed']:
            raise RuntimeError('Stage coverage certificate failed; preserve the stage')
        return result
    finally:
        db.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--authority', type=Path, required=True)
    ap.add_argument('--stage', type=Path, required=True)
    ap.add_argument('--source', choices=SOURCES, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(certify(a.authority, a.stage, a.source, a.output), sort_keys=True))
