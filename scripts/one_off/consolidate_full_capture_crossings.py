#!/usr/bin/env python3
"""Globally unique primary metadata candidates, bounded RAM and atomic part commits."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/full_capture_crossings_20260924'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def schema(db):
    db.execute('CREATE TABLE IF NOT EXISTS pairs (pair_key INTEGER PRIMARY KEY)')
    db.execute('CREATE TABLE IF NOT EXISTS parts (name TEXT PRIMARY KEY, digest TEXT, rows INTEGER)')
    db.execute('CREATE TABLE IF NOT EXISTS identity (key TEXT PRIMARY KEY, value TEXT)')


def battery():
    db = sqlite3.connect(':memory:'); schema(db)
    n = 9
    keys = [1*n+3, 1*n+3, 2*n+8]
    with db:
        db.executemany('INSERT OR IGNORE INTO pairs VALUES (?)', [(k,) for k in keys])
    assert list(db.execute('SELECT pair_key FROM pairs ORDER BY pair_key')) == [(12,), (26,)]
    assert [(k//n, k%n) for (k,) in db.execute('SELECT pair_key FROM pairs ORDER BY pair_key')] == [(1,3),(2,8)]
    try:
        with db:
            db.execute('INSERT INTO pairs VALUES (35)')
            raise RuntimeError('simulated interruption')
    except RuntimeError:
        pass
    assert db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0] == 2
    db.close()


def main():
    battery()
    if '--battery' in sys.argv:
        print('PASS: duplicate elimination, reversible identity, interrupted transaction'); return
    complete = json.loads((BASE/'complete.json').read_text())
    manifest = json.loads((BASE/'manifest.json').read_text())
    assert complete['complete'] and complete['key'] == manifest['key']
    n = manifest['eligible_unique_photos']; assert n*n < 2**63
    identity = json.dumps({'upstream': manifest['key'], 'script': sha(Path(__file__)), 'sqlite': sqlite3.sqlite_version}, sort_keys=True)
    dest = BASE/'primary_unique'; dest.mkdir(exist_ok=True)
    db = sqlite3.connect(dest/'pairs.sqlite')
    db.execute('PRAGMA cache_size=-131072'); db.execute('PRAGMA temp_store=FILE')
    schema(db)
    old = db.execute("SELECT value FROM identity WHERE key='generation'").fetchone()
    if old:
        assert old[0] == identity, 'Changed identity: use a new generation'
    else:
        with db: db.execute('INSERT INTO identity VALUES (?,?)', ('generation', identity))
    receipts = sorted((BASE/'parts').glob('*.json'))
    assert len(receipts) == complete['parts']
    for num, receipt in enumerate(receipts):
        r = json.loads(receipt.read_text()); p = receipt.with_suffix('.parquet')
        assert r['key'] == manifest['key'] and sha(p) == r['output_sha256']
        old = db.execute('SELECT digest FROM parts WHERE name=?', (p.name,)).fetchone()
        if old:
            assert old[0] == r['output_sha256']; continue
        rows = 0
        with db:
            for batch in pq.ParquetFile(p).iter_batches(batch_size=100000, columns=['i','j','primary_25m_20deg_different_creator']):
                d = batch.to_pandas(); d = d.loc[d.primary_25m_20deg_different_creator]
                i = d.i.to_numpy(dtype=np.int64); j = d.j.to_numpy(dtype=np.int64)
                assert ((i >= 0) & (i < j) & (j < n)).all()
                keys = i*n+j; rows += len(keys)
                db.executemany('INSERT OR IGNORE INTO pairs VALUES (?)', ((int(k),) for k in keys))
            assert rows == r['primary_pairs_in_part']
            db.execute('INSERT INTO parts VALUES (?,?,?)', (p.name, r['output_sha256'], rows))
        print(f'{num+1}/{len(receipts)} parts committed', flush=True)
    count = db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0]
    source_rows = db.execute('SELECT SUM(rows) FROM parts').fetchone()[0]
    assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    db.close()
    report = {'complete': True, 'identity': json.loads(identity), 'observations': n,
              'unique_primary_candidate_pairs': count, 'input_primary_pair_rows': source_rows,
              'duplicate_rows_removed': source_rows-count, 'parts': len(receipts),
              'database_sha256': sha(dest/'pairs.sqlite'),
              'endpoint_encoding': 'i = pair_key // observations; j = pair_key % observations',
              'scope': 'metadata candidate views only; scene overlap and landscape meaning unverified'}
    tmp = dest/'complete.tmp.json'; tmp.write_text(json.dumps(report, indent=2)+'\n'); tmp.replace(dest/'complete.json')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
