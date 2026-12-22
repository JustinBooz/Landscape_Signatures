"""Checkpointed archive-header/sidecar join for the frozen Biel denominator.

No inference or pixel decoding. Local restart caching is stat-bound; the later
pixel/transfer stage must hash the actual selected bytes. Never calls this a
verified extraction or silently substitutes another tar with the same basename.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
from pyproj import Transformer

from common import digest, save_json, sha
from collection import atomic_parquet, manifest_identity

VERSION = 'biel_cloud_archive_index_v1'


def stat_key(path):
    s = Path(path).stat()
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list): return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError): return None


def text_value(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    s = str(value)
    return None if s in ('', 'None', 'nan', 'NaT') else s


def date_value(value):
    s = text_value(value)
    if s and s.isdigit() and len(s) == 13:
        return pd.to_datetime(int(s), unit='ms', utc=True).isoformat()
    return s


def metadata_fields(row, meta, transformer):
    typ = row['image_type']
    out = {'observation_id': row['observation_id']}
    out['archive_image_uid'] = meta.get(f'image_uid_{typ}') or meta.get('image_uid')
    expected = text_value(row.get('image_uid'))
    out['uid_status'] = ('unavailable' if not out['archive_image_uid'] else
                         ('not_in_native' if not expected else
                          ('matches_native' if expected == out['archive_image_uid'] else 'mismatch')))
    # Sequence metadata has a shared coordinate/date for the pair. Preserve it
    # as pair-level evidence, never promote it to independently measured img2.
    out['metadata_scope'] = 'pair_shared' if row['source'] == 'mapillary_sequence' else 'frame_or_panorama'
    out['captured_at'] = date_value(meta.get(f'capture_date_{typ}') or meta.get('capture_date') or
                                    meta.get('date') or meta.get('captured_at') or row.get('capture_date'))
    out['sequence_id'] = text_value(meta.get(f'sequence_id_{typ}') or meta.get('sequence_id'))
    out['camera_make'] = text_value(meta.get('camera_make') or meta.get('make') or row.get('camera_make'))
    out['camera_model'] = text_value(meta.get('camera_model') or meta.get('model') or row.get('camera_model'))
    out['license'] = text_value(meta.get('license'))
    lon, lat = number(meta.get('lon')), number(meta.get('lat'))
    if lon is not None and lat is not None and -180 <= lon <= 180 and -90 <= lat <= 90:
        out['camera_e'], out['camera_n'] = transformer.transform(lon, lat)
        out['coordinate_source'] = 'archive_sidecar_wgs84'
    else:
        out['camera_e'], out['camera_n'] = number(row.get('lv95_easting')), number(row.get('lv95_northing'))
        out['coordinate_source'] = 'native_manifest' if out['camera_e'] is not None else 'unavailable'
    fov = meta.get('fov_deg')
    if isinstance(fov, dict): fov = fov.get(typ)
    fov = number(fov)
    source = 'archive_manifest'
    if fov is None:
        lens = meta.get(f'lens_status_{typ}', meta.get('lens_status'))
        lens_fov = number(meta.get(f'fov_h_deg_{typ}', meta.get('fov_h_deg')))
        if lens in ('estimated', 'imputed') and lens_fov is not None:
            fov, source = lens_fov, f'lens_{lens}'
    if fov is None:
        fov, source = number(row.get('fov')), 'native_manifest'
    if fov is None or not 1 < fov < 179:
        fov, source = None, 'unavailable'
    out['stored_hfov_deg'], out['fov_source'] = fov, source
    out['metadata_json'] = json.dumps(clean(meta), sort_keys=True, allow_nan=False)
    return out


def index_one(path, rows, cache, binding):
    path = Path(path)
    key = digest(str(path))
    dest, receipt = cache / f'{key}.parquet', cache / f'{key}.json'
    if not path.is_file():
        return pd.DataFrame([dict(observation_id=r['observation_id'], archive_status='missing_archive') for r in rows])
    stamp = stat_key(path)
    dep = dict(binding=binding, archive=str(path), stat=stamp,
               observations=sorted(r['observation_id'] for r in rows))
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old['dependencies'] != dep:
            raise ValueError(f'stale archive checkpoint: {path}')
        if sha(dest) != old['sha256']: raise ValueError(f'corrupt archive checkpoint: {path}')
        return pd.read_parquet(dest)
    wanted = {r['member'] for r in rows}
    metas = {r['sample_key'] + '.meta.json' for r in rows}
    found, metadata = {}, {}
    with tarfile.open(path, mode='r:') as tf:
        for m in tf:
            if not m.isfile(): continue
            if m.name in wanted:
                if m.name in found: raise ValueError(f'ambiguous duplicate tar member: {path}/{m.name}')
                found[m.name] = (m.offset_data, m.size)
            if m.name in metas:
                if m.name in metadata: raise ValueError(f'ambiguous metadata member: {path}/{m.name}')
                if m.size > 4 << 20: raise ValueError('oversized sidecar')
                metadata[m.name] = json.loads(tf.extractfile(m).read())
    if stat_key(path) != stamp: raise ValueError(f'archive changed during scan: {path}')
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True)
    records = []
    for row in rows:
        rec = dict(observation_id=row['observation_id'], archive_status='missing_member')
        if row['member'] in found:
            off, size = found[row['member']]
            for name, val in (('offset_data', off), ('size', size)):
                previous = row.get(name)
                if pd.notna(previous) and int(previous) != val:
                    raise ValueError(f'acquisition offset/size disagrees: {path}/{row["member"]}')
            rec.update(archive_status='indexed', verified_offset=off, verified_size=size)
            meta = metadata.get(row['sample_key'] + '.meta.json')
            rec['metadata_status'] = 'available' if meta is not None else 'missing'
            rec.update(metadata_fields(row, meta or {}, transformer))
        records.append(rec)
    table = pd.DataFrame(records)
    atomic_parquet(table, dest)
    save_json(receipt, dict(dependencies=dep, sha256=sha(dest)))
    return table


def run(root, workers=4):
    start = time.monotonic()
    receipt = json.loads((root / 'collection.json').read_text())
    if sha(root / 'candidates.parquet') != receipt['output_sha256']:
        raise ValueError('candidate binding changed')
    rows = pd.read_parquet(root / 'candidates.parquet')
    fp = json.loads(Path(next(p for p in receipt['binding']['inputs'] if p.endswith('/footprint.json'))).read_text())
    binding = dict(version=VERSION, candidates=receipt['output_sha256'],
                   code={n: sha(Path(__file__).with_name(n)) for n in ('archive_index.py', 'collection.py', 'common.py')})
    cache = root / 'archive_checkpoints'; cache.mkdir(exist_ok=True)
    groups = list(rows[rows.archive_path.notna()].groupby('archive_path', sort=True))
    def process(group):
        path, frame = group
        return index_one(path, frame.to_dict('records'), cache, binding)
    tables = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, table in enumerate(pool.map(process, groups)):
            tables.append(table)
            if i % 50 == 0 or i + 1 == len(groups):
                print(f'archive metadata {i+1}/{len(groups)}', flush=True)
    table = pd.concat(tables, ignore_index=True)
    joined = rows.merge(table, on='observation_id', how='left', validate='one_to_one', suffixes=('_historical', ''))
    joined['archive_status'] = joined.archive_status.fillna('unresolved_archive')
    joined['metadata_status'] = joined.metadata_status.fillna('missing')
    e, n = joined.camera_e, joined.camera_n
    inside = e.between(fp['e_min'], fp['e_max']) & n.between(fp['n_min'], fp['n_max'])
    joined['footprint_status'] = np.where(e.isna() | n.isna(), 'unavailable', np.where(inside, 'inside', 'outside'))
    apple = joined.provider.eq('apple')
    date_ok = joined.captured_at.fillna('').str.startswith('2021')
    joined['metadata_admissible'] = (joined.acquisition_eligible & joined.archive_status.eq('indexed') &
        joined.metadata_status.eq('available') & joined.footprint_status.eq('inside') &
        ~joined.uid_status.eq('mismatch') & (~apple | date_ok))
    # Same original frame from several stored renditions shares this identity;
    # sequence/date grouping is added only where metadata explicitly supports it.
    joined['recorded_sequence_group'] = [digest([p, s]) if pd.notna(s) else None
                                         for p, s in zip(joined.provider, joined.sequence_id)]
    atomic_parquet(joined, root / 'indexed_candidates.parquet')
    states = joined.groupby(['generation', 'source', 'archive_status', 'footprint_status'], dropna=False).size()
    save_json(root / 'archive_index.json', dict(status='archive_metadata_indexed', binding=binding,
        output_sha256=sha(root / 'indexed_candidates.parquet'), rows=len(joined), archives=len(groups),
        metadata_admissible_renditions=int(joined.metadata_admissible.sum()),
        acquisition_eligible_renditions=int(joined.acquisition_eligible.sum()),
        acquisition_eligible_outside=int((joined.acquisition_eligible & joined.footprint_status.eq('outside')).sum()),
        uid_mismatches=int(joined.uid_status.eq('mismatch').sum()),
        states=[dict(generation=g, source=s, archive_status=a, footprint_status=f, rows=int(v))
                for (g, s, a, f), v in states.items()],
        pixel_identity='not_run', historical_mask_reuse='not_authorized_by_this_receipt',
        seconds=round(time.monotonic()-start, 3)))
    print(f'archive metadata complete: {len(joined)} candidates; {joined.metadata_admissible.sum()} admissible renditions', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('root', type=Path); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    with (a.root / '.archive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.root, a.workers)
