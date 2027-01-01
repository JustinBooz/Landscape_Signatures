"""Atomically adopt one completed, single-country source-audit SQLite stage.

This does not replay OSM sources or run graph/nearest work.  The staged database
is attached read-only; every adopted source is bound to its complete file hash.
Run only after the staged writer has closed SQLite and checkpointed its WAL.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time


SOURCE_ORDER = ('switzerland', 'france', 'italy', 'germany', 'austria', 'liechtenstein')
TABLES = ('ways', 'nodes', 'segments', 'segment_bounds', 'rejected_segments', 'source_progress')


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def memory_bytes() -> int:
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmHWM:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Cannot read process peak RSS')


def free_bytes(path: Path) -> int:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def one(db: sqlite3.Connection, sql: str, params=()) -> int:
    return int(db.execute(sql, params).fetchone()[0])


def write_receipt(path: Path | None, result: dict) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
    os.replace(temp, path)


def merge(destination: Path, staged: Path, source: str, *, receipt: Path | None = None,
          baseline_free_bytes: int | None = None,
          free_floor_bytes: int = 50_000_000_000,
          max_transient_bytes: int = 40_000_000_000,
          max_rss_bytes: int = 16_000_000_000) -> dict:
    """Merge or explicitly recognize the same previously merged file binding.

    Conflict or failed resource guard rolls back the entire destination change.
    The receipt is written after commit; the database ledger remains authoritative.
    """
    destination, staged = Path(destination).resolve(), Path(staged).resolve()
    if source not in SOURCE_ORDER:
        raise ValueError(f'unknown source: {source}')
    if destination == staged or not destination.is_file() or not staged.is_file():
        raise RuntimeError('Two different existing SQLite files are required')
    if staged.stat().st_size == 0:
        raise RuntimeError('empty staged database')
    if any(Path(str(staged) + suffix).exists() and Path(str(staged) + suffix).stat().st_size
           for suffix in ('-wal', '-journal')):
        raise RuntimeError('staged WAL/journal is not empty; close writer and checkpoint before binding')
    started = time.monotonic()
    before_free = free_bytes(destination.parent)
    if baseline_free_bytes is None:
        baseline_free_bytes = before_free
    if before_free < free_floor_bytes:
        raise RuntimeError(f'free disk below floor before merge: {before_free}')
    if baseline_free_bytes - before_free > max_transient_bytes:
        raise RuntimeError(f'cumulative audit disk growth already exceeds limit: {baseline_free_bytes-before_free}')
    stage_size = staged.stat().st_size
    stage_mtime = staged.stat().st_mtime_ns
    stage_hash = file_sha256(staged)
    if (staged.stat().st_size, staged.stat().st_mtime_ns) != (stage_size, stage_mtime):
        raise RuntimeError('staged database changed while hashing')
    source_bit = 1 << SOURCE_ORDER.index(source)

    def guard() -> int:
        free = free_bytes(destination.parent)
        if free < free_floor_bytes or baseline_free_bytes - free > max_transient_bytes:
            raise RuntimeError(f'merge disk guard: free={free}, cumulative_growth={baseline_free_bytes-free}')
        if memory_bytes() > max_rss_bytes:
            raise RuntimeError(f'merge RSS guard: peak={memory_bytes()}')
        return free

    db = sqlite3.connect(f'file:{destination}?mode=rw', uri=True, timeout=60)
    db.execute('PRAGMA cache_size=-65536')  # 64 MiB page cache
    db.execute('PRAGMA temp_store=FILE')
    db.execute('PRAGMA busy_timeout=60000')
    # A long SQL scan must still be interruptible by the physical resource guard.
    progress_error = []

    def progress_guard() -> int:
        try:
            guard()
            return 0
        except RuntimeError as exc:
            progress_error.append(str(exc))
            return 1

    db.set_progress_handler(progress_guard, 5_000_000)
    attached = False
    committed = False
    try:
        db.execute('ATTACH DATABASE ? AS incoming', (f'file:{staged}?mode=ro',))
        attached = True
        for schema in ('main', 'incoming'):
            found = {r[0] for r in db.execute(
                f"SELECT name FROM {schema}.sqlite_master WHERE type IN ('table','view')")}
            if not set(TABLES).issubset(found):
                raise RuntimeError(f'{schema} lacks audit schema tables: {set(TABLES)-found}')
        db.execute('BEGIN IMMEDIATE')
        db.execute('''CREATE TABLE IF NOT EXISTS merge_adoptions(
            source TEXT PRIMARY KEY, staged_path TEXT NOT NULL, staged_sha256 TEXT NOT NULL,
            staged_bytes INTEGER NOT NULL, merged_utc TEXT NOT NULL, counts_json TEXT NOT NULL)''')
        old = db.execute('SELECT staged_path,staged_sha256,staged_bytes,counts_json FROM merge_adoptions WHERE source=?',
                         (source,)).fetchone()
        if old is not None:
            if old[:3] != (str(staged), stage_hash, stage_size):
                raise RuntimeError(f'{source} already merged from a different file binding')
            if db.execute('SELECT ways_done,nodes_done FROM source_progress WHERE source=?',
                          (source,)).fetchone() != (1, 1):
                raise RuntimeError('recorded adoption has incomplete destination progress')
            result = {'status': 'already_merged_same_binding', 'source': source,
                      'destination': str(destination), 'staged_path': str(staged),
                      'staged_sha256': stage_hash, 'staged_bytes': stage_size,
                      'counts': json.loads(old[3])}
            db.rollback()
            write_receipt(receipt, result)
            return result
        if db.execute('SELECT 1 FROM source_progress WHERE source=?', (source,)).fetchone():
            raise RuntimeError(f'{source} already has destination progress without this merge binding')
        progress = db.execute('SELECT source,ways_done,nodes_done,stats_json FROM incoming.source_progress').fetchall()
        if len(progress) != 1 or progress[0][:3] != (source, 1, 1):
            raise RuntimeError('stage must have exactly one completed source_progress row')
        try:
            stats = json.loads(progress[0][3])
        except (TypeError, ValueError) as exc:
            raise RuntimeError('invalid staged source stats') from exc
        if stats.get('source') != source:
            raise RuntimeError('staged source stats do not match bound country')
        for table in ('ways', 'nodes'):
            if one(db, f'SELECT COUNT(*) FROM incoming.{table} WHERE first_source IS NOT ? OR source_mask IS NOT ?',
                   (source, source_bit)):
                raise RuntimeError(f'staged {table} has another source or non-singleton source mask')
        if one(db, 'SELECT COUNT(*) FROM incoming.rejected_segments WHERE source IS NOT ?', (source,)):
            raise RuntimeError('staged rejection source mismatch')
        if one(db, '''SELECT COUNT(*) FROM incoming.segments s
                      LEFT JOIN incoming.ways w ON w.id=s.way_id WHERE w.id IS NULL'''):
            raise RuntimeError('staged segment has no staged way')
        if one(db, '''SELECT COUNT(*) FROM incoming.segments s
                      LEFT JOIN incoming.segment_bounds b ON b.id=s.id WHERE b.id IS NULL'''):
            raise RuntimeError('staged segment lacks RTree row')
        if one(db, '''SELECT COUNT(*) FROM incoming.segment_bounds b
                      LEFT JOIN incoming.segments s ON s.id=b.id WHERE s.id IS NULL'''):
            raise RuntimeError('staged RTree has orphan row')
        guard()
        # SQLite IS compares NULLs and stored numeric values without NULL ambiguity.
        way_conflict = one(db, '''SELECT COUNT(*) FROM incoming.ways s JOIN main.ways d ON d.id=s.id
            WHERE NOT (d.version IS s.version AND d.content_sha IS s.content_sha
                AND d.tags_json IS s.tags_json AND d.refs_json IS s.refs_json)''')
        node_conflict = one(db, '''SELECT COUNT(*) FROM incoming.nodes s JOIN main.nodes d ON d.id=s.id
            WHERE NOT (d.version IS s.version AND d.content_sha IS s.content_sha
                AND d.lon IS s.lon AND d.lat IS s.lat AND d.tags_json IS s.tags_json)''')
        segment_conflict = one(db, '''SELECT COUNT(*) FROM incoming.segments s
            JOIN main.segments d ON d.way_id=s.way_id AND d.seq=s.seq
            WHERE NOT (d.u IS s.u AND d.v IS s.v AND d.x0 IS s.x0 AND d.y0 IS s.y0
                AND d.x1 IS s.x1 AND d.y1 IS s.y1 AND d.length_m IS s.length_m)''')
        if way_conflict or node_conflict or segment_conflict:
            raise RuntimeError(f'identity collision: ways={way_conflict}, nodes={node_conflict}, segments={segment_conflict}')
        guard()
        counts = {}
        for table in ('ways', 'nodes'):
            counts[f'{table}_duplicate'] = one(db, f'SELECT COUNT(*) FROM incoming.{table} s JOIN main.{table} d ON d.id=s.id')
            counts[f'{table}_added'] = one(db, f'''SELECT COUNT(*) FROM incoming.{table} s
                LEFT JOIN main.{table} d ON d.id=s.id WHERE d.id IS NULL''')
        counts['segments_duplicate'] = one(db, '''SELECT COUNT(*) FROM incoming.segments s
            JOIN main.segments d ON d.way_id=s.way_id AND d.seq=s.seq''')
        counts['segments_added'] = one(db, '''SELECT COUNT(*) FROM incoming.segments s
            LEFT JOIN main.segments d ON d.way_id=s.way_id AND d.seq=s.seq WHERE d.id IS NULL''')
        counts['rejected_added'] = one(db, 'SELECT COUNT(*) FROM incoming.rejected_segments')
        db.execute('''UPDATE main.ways SET source_mask=source_mask | ?
            WHERE (source_mask & ?) = 0 AND id IN (SELECT id FROM incoming.ways)''',
                   (source_bit, source_bit))
        db.execute('''INSERT INTO main.ways(id,version,content_sha,tags_json,refs_json,first_source,source_mask)
            SELECT s.id,s.version,s.content_sha,s.tags_json,s.refs_json,s.first_source,s.source_mask
            FROM incoming.ways s LEFT JOIN main.ways d ON d.id=s.id WHERE d.id IS NULL''')
        guard()
        db.execute('''UPDATE main.nodes SET source_mask=source_mask | ?
            WHERE (source_mask & ?) = 0 AND id IN (SELECT id FROM incoming.nodes)''',
                   (source_bit, source_bit))
        db.execute('''INSERT INTO main.nodes(id,version,content_sha,lon,lat,tags_json,first_source,source_mask)
            SELECT s.id,s.version,s.content_sha,s.lon,s.lat,s.tags_json,s.first_source,s.source_mask
            FROM incoming.nodes s LEFT JOIN main.nodes d ON d.id=s.id WHERE d.id IS NULL''')
        guard()
        # Omit staged segment row IDs: they are local to the staged database.
        db.execute('''INSERT INTO main.segments(way_id,seq,u,v,x0,y0,x1,y1,length_m)
            SELECT s.way_id,s.seq,s.u,s.v,s.x0,s.y0,s.x1,s.y1,s.length_m
            FROM incoming.segments s LEFT JOIN main.segments d ON d.way_id=s.way_id AND d.seq=s.seq
            WHERE d.id IS NULL''')
        # Every adopted segment has its definitive destination ID after insertion.
        db.execute('''INSERT INTO main.segment_bounds(id,minx,maxx,miny,maxy)
            SELECT d.id,min(d.x0,d.x1),max(d.x0,d.x1),min(d.y0,d.y1),max(d.y0,d.y1)
            FROM incoming.segments s JOIN main.segments d ON d.way_id=s.way_id AND d.seq=s.seq
            LEFT JOIN main.segment_bounds b ON b.id=d.id WHERE b.id IS NULL''')
        db.execute('''INSERT INTO main.rejected_segments(way_id,seq,x,y,reason,source)
            SELECT way_id,seq,x,y,reason,source FROM incoming.rejected_segments''')
        db.execute('INSERT INTO main.source_progress(source,ways_done,nodes_done,stats_json) VALUES (?,?,?,?)', progress[0])
        db.execute('''INSERT INTO merge_adoptions VALUES (?,?,?,?,?,?)''',
                   (source, str(staged), stage_hash, stage_size,
                    datetime.now(timezone.utc).isoformat(), json.dumps(counts, sort_keys=True)))
        guard()
        if (staged.stat().st_size, staged.stat().st_mtime_ns) != (stage_size, stage_mtime):
            raise RuntimeError('staged database changed after hashing and before commit')
        if any(Path(str(staged) + suffix).exists() and Path(str(staged) + suffix).stat().st_size
               for suffix in ('-wal', '-journal')):
            raise RuntimeError('staged WAL/journal appeared before commit')
        db.commit()
        committed = True
        result = {'status': 'merged', 'source': source, 'destination': str(destination),
                  'staged_path': str(staged), 'staged_sha256': stage_hash,
                  'staged_bytes': stage_size, 'counts': counts,
                  'elapsed_seconds': time.monotonic() - started,
                  'disk_growth_bytes': before_free - free_bytes(destination.parent),
                  'cumulative_disk_growth_bytes': baseline_free_bytes - free_bytes(destination.parent),
                  'peak_rss_bytes': memory_bytes()}
        write_receipt(receipt, result)
        return result
    except Exception as exc:
        if not committed:
            db.rollback()
        if progress_error:
            raise RuntimeError(progress_error[0]) from exc
        raise
    finally:
        if attached:
            db.execute('DETACH DATABASE incoming')
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--staged', type=Path, required=True)
    parser.add_argument('--source', choices=SOURCE_ORDER, required=True)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--resource-baseline', type=Path,
                        help='Registered resource_baseline.json; enforces cumulative DISK_1 growth from disk1_free_bytes')
    args = parser.parse_args()
    baseline = None
    if args.resource_baseline is not None:
        baseline = int(json.loads(args.resource_baseline.read_text())['disk1_free_bytes'])
    print(json.dumps(merge(args.destination, args.staged, args.source,
                           receipt=args.receipt, baseline_free_bytes=baseline), sort_keys=True))


if __name__ == '__main__':
    main()
