"""Package existing, identity-checked photographs for geographic inspection.

This small availability-limited catalog illustrates a selected area; it is not
a new spatial sample, a statistic of the area, or a retrieval from all images.
It reads cached photographs only, never the corpus archives.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil

import pandas as pd
from PIL import Image, ImageOps


MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
SOURCE = Path('/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009')
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
PANORAMAS = Path('/media/jubooz/DISK_4/direction_profiles_20261010/profiles.json')
CACHE = Path('/media/jubooz/DISK_4/atlas_area_photos_20261012')
PUBLIC = '/atlas/area_photos/'
TILE = 256
COLS = 16
ROWS = 16


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def assemble_area_photos():
    """Build fourteen sprite sheets and a geocoded catalog from cached images."""
    examples_path = SOURCE/'public/examples.json'
    examples = json.loads(examples_path.read_text())
    profiles = json.loads(PANORAMAS.read_text())
    assert examples['model'] == profiles['meta']['model'] == MODEL
    selected = sorted({int(row['capture_id']) for pair in examples['axes'].values() for row in pair})
    work = SOURCE/'example_work'
    retrieval = {int(record['global_index']): record
                 for record in map(json.loads, (work/'retrieval.jsonl').read_text().splitlines())
                 if 'global_index' in record and 'pixel_sha256' in record}
    frames = pd.read_parquet(work/'frames.parquet')
    frames = frames[frames.capture_id.isin(selected)]
    omitted_views = frames.loc[~frames.global_index.isin(retrieval), 'global_index'].astype(int).tolist()
    frames = frames[frames.global_index.isin(retrieval)]
    counts = frames.groupby('capture_id').size().to_dict()
    # Prefer the cached view with the most admitted patches, never a handpicked
    # scenic view. Global identity provides a stable, explicit tie breaker.
    chosen = frames.sort_values(['capture_id', 'n_usable', 'global_index'],
                                ascending=[True, False, True]).drop_duplicates('capture_id')
    omitted_captures = sorted(set(selected)-set(chosen.capture_id.astype(int)))
    selected = chosen.capture_id.astype(int).tolist()
    assert len(selected) == len(set(selected))
    positions = pd.read_parquet(RELEASE/'captures.parquet',
                                columns=['capture_id', 'capture_e', 'capture_n',
                                         'source_code', 'n_supported_views'],
                                filters=[('capture_id', 'in', selected)]).set_index('capture_id')
    assert positions.index.is_unique and set(positions.index) == set(selected)

    CACHE.mkdir(parents=True, exist_ok=True)
    records, sources = [], []
    bins = defaultdict(list)
    for index, row in enumerate(chosen.itertuples()):
        capture, gid = int(row.capture_id), int(row.global_index)
        image = work/f'{gid}.jpg'
        evidence = retrieval[gid]
        assert image.is_file() and evidence['identity_status'] in {
            'identical', 'equivalent_not_identical'}, gid
        position = positions.loc[capture]
        e, n = float(position.capture_e), float(position.capture_n)
        assert math.isfinite(e) and math.isfinite(n)
        group, slot = divmod(index, COLS*ROWS)
        row_count = min(ROWS, math.ceil((len(selected)-group*COLS*ROWS)/COLS))
        record = {'capture_id': capture, 'e': e, 'n': n, 'source': str(row.source),
                  'global_index': gid, 'image_uid': str(row.image_uid),
                  'view_count': int(counts[capture]),
                  'supported_views': int(position.n_supported_views),
                  'retained_patches': int(row.n_usable),
                  'identity_status': evidence['identity_status'],
                  'raw_member_sha256': evidence['pixel_sha256'],
                  'thumbnail_sha256': _sha(image),
                  'thumbnail': {'url': f'{PUBLIC}photos_{group:02d}.webp',
                                'x': (slot % COLS)*TILE, 'y': (slot // COLS)*TILE,
                                'width': TILE, 'height': TILE,
                                'sheet_width': COLS*TILE, 'sheet_height': row_count*TILE}}
        panorama = profiles['panoramas'].get(str(capture))
        if panorama:
            assert abs(panorama['east']-e) < .01 and abs(panorama['north']-n) < .01
            record['panorama'] = {'url': '/atlas/direction-profiles/'+panorama['file'],
                                  'width': 1024, 'height': 192,
                                  'global_indices': panorama['global_indices'],
                                  'image_sha256': panorama['image_sha256']}
        bins[f'{math.floor(e/2000)},{math.floor(n/2000)}'].append(index)
        records.append(record)
        sources.append(image)

    recipe = _sha(__file__)
    sheets = []
    for group in range(math.ceil(len(records)/(COLS*ROWS))):
        start, stop = group*COLS*ROWS, min((group+1)*COLS*ROWS, len(records))
        target = CACHE/f'photos_{group:02d}.webp'
        receipt = target.with_suffix('.json')
        binding = hashlib.sha256(_json({'recipe': recipe,
            'inputs': [r['thumbnail_sha256'] for r in records[start:stop]]}).encode()).hexdigest()
        old = json.loads(receipt.read_text()) if receipt.exists() else {}
        if not target.exists() or old.get('binding') != binding:
            height = records[start]['thumbnail']['sheet_height']
            sheet = Image.new('RGB', (COLS*TILE, height), '#08090b')
            for slot, source in enumerate(sources[start:stop]):
                with Image.open(source) as original:
                    # Contain the complete view. No crop, stretching, montage,
                    # or interpolation of different capture locations.
                    photo = ImageOps.contain(ImageOps.exif_transpose(original).convert('RGB'),
                                             (TILE, TILE), Image.Resampling.LANCZOS)
                    x = (slot % COLS)*TILE+(TILE-photo.width)//2
                    y = (slot // COLS)*TILE+(TILE-photo.height)//2
                    sheet.paste(photo, (x, y))
            sheet.save(target, 'WEBP', quality=87, method=4)
            receipt.write_text(_json({'binding': binding, 'sha256': _sha(target)}))
        assert target.stat().st_size < 25*1024**2
        sheets.append({'url': PUBLIC+target.name, 'sha256': _sha(target),
                       'bytes': target.stat().st_size,
                       'width': records[start]['thumbnail']['sheet_width'],
                       'height': records[start]['thumbnail']['sheet_height']})

    meta = {'model': MODEL, 'coordinate_system': 'EPSG:2056', 'count': len(records),
            'panoramas': sum('panorama' in record for record in records),
            'omitted_unreceipted_global_indices': omitted_views,
            'omitted_unreceipted_capture_ids': omitted_captures,
            'bbox': [min(r['e'] for r in records), min(r['n'] for r in records),
                     max(r['e'] for r in records), max(r['n'] for r in records)],
            'bbox_order': 'west,south,east,north',
            'selection': 'Existing current-model visual-direction photographs: the union of the '
                         'selected 2nd and 98th percentile examples across all 2,112 directions, '
                         'from a deterministic display sample of 18,649 capture means. '
                         'This is an availability-limited, score-selected gallery, not a '
                         'representative sample of any selected area or the full corpus.',
            'photo_choice': 'One cached view per exact capture: highest number of admitted '
                            'exterior patches, then lowest global_index. A complete existing '
                            'panorama of the same capture is preferred when present.',
            'display': 'Photographs show the full original view; analytical masks are not '
                       'overlaid. Panoramas contain four geometrically stitched views of '
                       'the same capture, without a north-facing orientation guarantee.',
            'query_rule': 'Filter by the actual requested radius or bounding box. Never '
                          'silently return the nearest photograph outside that area. '
                          'An explicitly expanded nearby search must retain its exact '
                          'distance and state that its photograph is outside the original area.',
            'distance': 'Euclidean distance in Swiss LV95 metres from the query centre to '
                        'the photographed capture coordinate. Photograph coverage is not '
                        'statistical support for the map estimate.',
            'sources': dict(sorted(Counter(r['source'] for r in records).items())),
            'identity_status_counts': dict(sorted(Counter(r['identity_status'] for r in records).items())),
            'identity_status': 'The existing canonical resolver records identical archives or '
                               'certified equivalent corrected expansion archives. The latter '
                               'retain the same image identity but are not claimed to contain '
                               'the exact original embedding pixels. Status is preserved per view.',
            'examples_sha256': _sha(examples_path), 'frames_sha256': _sha(work/'frames.parquet'),
            'recipe_sha256': recipe,
            'coordinates_sha256': hashlib.sha256(_json(
                [[r['capture_id'], r['e'], r['n']] for r in records]).encode()).hexdigest()}
    data = {'meta': meta, 'records': records, 'sheets': sheets,
            'spatial_index': {'cell_m': 2000, 'key': 'floor(e/2000),floor(n/2000)',
                              'purpose': 'Lookup acceleration only; never an analysis or selection boundary.',
                              'bins': dict(bins)}}
    (CACHE/'index.json').write_text(_json(data))
    return data


def package_area_photos(stage: Path):
    """Publish existing thumbnail sprites; referenced panorama assets are reused."""
    data = assemble_area_photos()
    target = Path(stage)/'atlas/area_photos'
    target.mkdir(parents=True, exist_ok=True)
    for sheet in data['sheets']:
        shutil.copy2(CACHE/Path(sheet['url']).name, target/Path(sheet['url']).name)
    shutil.copy2(CACHE/'index.json', target/'index.json')
    return {'path': PUBLIC+'index.json', 'model': MODEL,
            'captures': len(data['records']), 'panoramas': data['meta']['panoramas'],
            'sheets': len(data['sheets']), 'bytes': sum(x['bytes'] for x in data['sheets']),
            'index_sha256': _sha(target/'index.json'),
            'selection': 'Cached score-selected illustrations; filter strictly to the requested area.'}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path)
    args = parser.parse_args()
    if args.stage:
        print(_json(package_area_photos(args.stage)))
    else:
        data = assemble_area_photos()
        print(_json({'captures': data['meta']['count'], 'panoramas': data['meta']['panoramas'],
                     'sheets': len(data['sheets'])}))
