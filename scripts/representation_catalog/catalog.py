"""Resumable metadata-only UID catalog; never mutates representation sources."""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import numbers
from contextlib import closing
from pathlib import Path

import pyarrow.parquet as pq

SCHEMA = 'representation_catalog_v1'
NAMESPACE = 'national_native_global_index'
REPO = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def storage_check(path, reserve_bytes=2 << 30):
    parent = Path(path).resolve()
    while not parent.exists():
        if parent == parent.parent:
            raise FileNotFoundError(f'No accessible volume for {path}')
        parent = parent.parent
    usage = shutil.disk_usage(parent)
    if usage.free < reserve_bytes:
        raise OSError(f'Need {reserve_bytes} free bytes at {parent}, available {usage.free}')
    return dict(path=str(parent), total_bytes=usage.total, free_bytes=usage.free)


def _metadata(db, source=None):
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {'meta', 'images', 'shards'} <= tables:
        raise ValueError('Database is not a representation catalog')
    meta = dict(db.execute('SELECT key,value FROM meta'))
    if meta.get('schema') != SCHEMA or meta.get('identity_namespace') != NAMESPACE:
        raise ValueError('Unsupported catalog schema or identity namespace')
    if not meta.get('source') or not Path(meta['source']).is_absolute() or (
            source is not None and meta['source'] != str(source)):
        raise ValueError('Catalog source mismatch; use a new output')
    return meta


def _indexed_shards(db):
    """Compare committed counts with the actual rows, including partial builds."""
    counts = dict(db.execute('SELECT stem,row_count FROM shards'))
    actual = dict(db.execute('SELECT embedding_file,count(*) FROM images GROUP BY embedding_file'))
    for stem, expected in counts.items():
        if expected < 0 or actual.pop(stem + '.pt', 0) != expected:
            raise ValueError(f'Indexed row count mismatch for {stem}')
    if actual:
        raise ValueError('Indexed images have no shard checkpoint')
    return counts


def build_catalog(source, output, max_shards=None):
    """Index source sidecars, committing each verified shard as one checkpoint.

    Changed source files fail closed. Use a new catalog generation for changed
    sources; completed shards are never silently overwritten.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    storage_check(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    all_files = sorted((source / 'store').glob('*.sidecar.parquet'))
    if not all_files:
        raise FileNotFoundError(f'No source sidecars in {source}/store')
    source_stems = {p.name.removesuffix('.sidecar.parquet') for p in all_files}
    files = all_files
    if max_shards is not None:
        if max_shards < 1:
            raise ValueError('max_shards must be positive')
        files = files[:max_shards]
    with closing(sqlite3.connect(output)) as db, db:
        if not db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone():
            db.executescript('''
            BEGIN;
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE shards (stem TEXT PRIMARY KEY, sidecar_sha TEXT NOT NULL,
              receipt_sha TEXT NOT NULL, row_count INTEGER NOT NULL);
            CREATE TABLE images (global_index INTEGER PRIMARY KEY, image_uid TEXT UNIQUE NOT NULL,
              embedding_file TEXT NOT NULL, array_row INTEGER NOT NULL, source TEXT, payload TEXT NOT NULL);
            CREATE INDEX images_source ON images(source);
            ''')
            expected = {'schema': SCHEMA, 'source': str(source), 'identity_namespace': NAMESPACE}
            db.executemany('INSERT INTO meta VALUES (?,?)', expected.items())
            db.commit()
        _metadata(db, source)
        missing = _indexed_shards(db).keys() - source_stems
        if missing:
            raise ValueError(f'Missing source checkpoint {min(missing)}; use a new output')
        for path in files:
            stem = path.name.removesuffix('.sidecar.parquet')
            receipt_path = path.with_name(stem + '.receipt.json')
            side_hash, receipt_hash = sha256(path), sha256(receipt_path)
            previous = db.execute('SELECT sidecar_sha,receipt_sha,row_count FROM shards WHERE stem=?', (stem,)).fetchone()
            if previous:
                if previous[:2] != (side_hash, receipt_hash):
                    raise ValueError(f'Changed source checkpoint {stem}; use a new output')
                if previous[2] != json.loads(receipt_path.read_text()).get('rows'):
                    raise ValueError(f'Checkpoint row count mismatch: {stem}')
                continue
            receipt = json.loads(receipt_path.read_text())
            if not receipt.get('complete') or receipt.get('schema') != 'scene_graph_v2_20260928':
                raise ValueError(f'Incomplete or incompatible receipt: {receipt_path}')
            if receipt.get('sidecar_sha256') != side_hash:
                raise ValueError(f'Sidecar digest mismatch: {path}')
            records = pq.read_table(path).to_pylist()
            if receipt.get('rows') != len(records):
                raise ValueError(f'Row count mismatch: {path}')
            if sorted(r['array_row'] for r in records) != list(range(len(records))):
                raise ValueError(f'Array rows are not a complete unique range: {path}')
            for r in records:
                if r['embedding_file'] != stem + '.pt' or int(r['global_index']) < 0 or not r['image_uid']:
                    raise ValueError(f'Invalid source identity: {path}')
                r['identity_namespace'] = NAMESPACE
                r['stream_key'] = f"{r['sample_key']}::{r['image_type']}"
                r['source_sidecar_sha256'] = side_hash
                r['source_receipt_sha256'] = receipt_hash
                db.execute('INSERT INTO images VALUES (?,?,?,?,?,?)',
                           (int(r['global_index']), r['image_uid'], r['embedding_file'],
                            int(r['array_row']), r.get('source'), json.dumps(r, allow_nan=False)))
            db.execute('INSERT INTO shards VALUES (?,?,?,?)', (stem, side_hash, receipt_hash, len(records)))
            db.commit()
        counts = _indexed_shards(db)
        if all_files != sorted((source / 'store').glob('*.sidecar.parquet')):
            raise ValueError('Source sidecar inventory changed during indexing')
    return {'schema': SCHEMA, 'catalog': str(output), 'source': str(source),
            'images': sum(counts.values()), 'shards': len(counts), 'source_sidecars': len(all_files),
            'complete_source_index': len(files) == len(all_files) and counts.keys() == source_stems}


class Catalog:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.db = sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)
        try:
            self.meta = _metadata(self.db)
            self.source = Path(self.meta['source'])
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def resolve(self, *, global_index=None, image_uid=None):
        if (global_index is None) == (image_uid is None):
            raise ValueError('Specify exactly one national global_index or canonical image_uid')
        if global_index is not None and (isinstance(global_index,bool) or not isinstance(global_index,numbers.Integral) or global_index < 0):
            raise ValueError('National global_index must be a nonnegative integer')
        key, value = ('global_index', int(global_index)) if global_index is not None else ('image_uid', image_uid)
        row = self.db.execute(
            f'SELECT global_index,image_uid,embedding_file,array_row,source,payload FROM images WHERE {key}=?',
            (value,)).fetchone()
        if row is None:
            raise KeyError(value)
        record = json.loads(row[-1])
        fields = ('global_index', 'image_uid', 'embedding_file', 'array_row', 'source')
        if (tuple(record.get(k) for k in fields) != row[:-1]
                or record.get('identity_namespace') != NAMESPACE):
            raise ValueError('Indexed image identity and catalog payload disagree')
        stem = Path(record['embedding_file']).stem
        for suffix, key in [('.sidecar.parquet','source_sidecar_sha256'),('.receipt.json','source_receipt_sha256')]:
            if sha256(self.source/'store'/(stem+suffix)) != record[key]:
                raise ValueError(f'Source changed since catalog build: {stem}{suffix}')
        return record

    def select(self, limit=32, source=None):
        if not 1 <= limit <= 1024:
            raise ValueError('Selection must contain 1..1024 images')
        query, args = 'SELECT global_index FROM images', []
        if source:
            query += ' WHERE source=?'; args.append(source)
        query += ' ORDER BY global_index LIMIT ?'; args.append(limit)
        return [r[0] for r in self.db.execute(query, args)]
