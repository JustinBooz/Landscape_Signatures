#!/usr/bin/env python3
"""Inventory and copy unchanged, explicitly equirectangular cached Biel sources.

No network, inference, model outcome, or original-corpus mutation. Recorded
orientation is a comparison field, never a fitted orientation input.
"""
import argparse
import collections
import hashlib
import json
import math
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path('/home/jubooz/landscape_signatures')
SOURCE = Path('/media/jubooz/Data_1/biel_acquisition_20260930/panoramax')
DEFAULT_OUT = ROOT / 'v2_data/biel_orientation_pilot_20261102/inventory'
DEFAULT_CACHE = Path('/media/jubooz/EXTERNAL_2/biel_orientation_pilot_20261102/panoramas')
BBOX = [2579152.75, 1213866.125, 2594152.75, 1228866.125]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def finite(value):
    try:
        val = float(value)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def run(out=DEFAULT_OUT, cache=DEFAULT_CACHE):
    out, cache = Path(out), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    candidates, excluded, source_counts = [], [], {}
    for mp in sorted(SOURCE.glob('*.manifest.json')):
        tp = mp.with_name(mp.name.replace('.manifest.json', '.tar'))
        entries = json.loads(mp.read_text())
        dims = collections.Counter()
        with tarfile.open(tp, mode='r:') as archive:
            for entry in entries:
                member = archive.getmember(entry['member'])
                if not member.isfile():
                    raise ValueError('Expected a regular archive member')
                with archive.extractfile(member) as stream:
                    im = Image.open(stream)
                    width, height = im.size
                    dims[f'{width}x{height}'] += 1
                    xmp = im.info.get('xmp', b'')
                    if isinstance(xmp, bytes):
                        xmp = xmp.decode('utf-8', errors='replace')
                    equirect = '<GPano:ProjectionType>equirectangular</GPano:ProjectionType>' in xmp
                    e, n = float(entry['lv95_e']), float(entry['lv95_n'])
                    inside = BBOX[0] <= e <= BBOX[2] and BBOX[1] <= n <= BBOX[3]
                    if not (width == 2 * height and equirect and inside):
                        excluded.append(dict(capture_id=entry['source_id'], width=width, height=height,
                                             explicit_equirectangular=equirect, inside_biel_frame=inside,
                                             metadata_path=str(mp), member=entry['member']))
                        continue
                    exif = im.getexif()
                    gps = exif.get_ifd(34853)
                    heading, alt = finite(gps.get(17)), finite(gps.get(6))
                    ref = gps.get(16)
                    camera_make, camera_model = str(exif.get(271, '')), str(exif.get(272, ''))
                with archive.extractfile(member) as stream:
                    payload = stream.read()
                sha = hashlib.sha256(payload).hexdigest()
                if sha != entry['sha256'] or len(payload) != int(entry['bytes']):
                    raise ValueError(f"Source identity differs: {entry['source_id']}")
                dest = cache / (entry['source_id'] + '.jpg')
                if dest.exists():
                    if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
                        raise ValueError(f'Existing pilot copy differs: {dest}')
                else:
                    temp = dest.with_suffix('.tmp')
                    temp.write_bytes(payload)
                    temp.replace(dest)
                with Image.open(dest) as verify:
                    verify.load()
                    if verify.size != (width, height):
                        raise ValueError('Copied image dimensions differ')
                cid = str(entry['source_id'])
                record = dict(capture_id=cid, provider='panoramax', e=e, n=n, crs='EPSG:2056',
                              image_path=str(dest), metadata_path=str(mp), source_archive=str(tp),
                              source_member=entry['member'], source_offset=member.offset_data,
                              image_sha256=sha, image_bytes=len(payload), width=width, height=height,
                              representation='full_equirectangular_source',
                              explicit_projection_metadata=True, unchanged_source_bytes=True,
                              captured_at=entry.get('captured_at'), license=entry.get('license'),
                              camera_make=camera_make, camera_model=camera_model,
                              cell_250m=[math.floor(e / 250), math.floor(n / 250)],
                              recorded_orientation=dict(yaw_degrees=heading, reference=ref,
                                  source='JPEG EXIF GPSImgDirection / GPSImgDirectionRef',
                                  use='comparison_only_not_fit_input',
                                  image_center_convention='not independently established'),
                              recorded_altitude_m=alt, altitude_datum='not independently established',
                              protection_status='new_source_unassigned_not_integrated_with_old_training',
                              protection_limit='No sealed outcomes read. This source is absent from the old m6/cached-teacher integration. Spatial/protocol protection must be checked separately before any training.',
                              source_inventory_evidence=str(ROOT / 'v2_data/predictive_landscape_acquisition_20261028/a35_panorama_inventory.json'))
                candidates.append(record)
        source_counts[str(mp)] = dict(entries=len(entries), dimensions=dict(dims), archive=str(tp))
    candidates.sort(key=lambda x: (x['cell_250m'], x['e'], x['n'], x['capture_id']))
    write_json(out / 'panoramax_full_candidates.json', candidates)
    with (out / 'panoramax_full_candidates.jsonl').open('w') as f:
        for r in candidates:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
    write_json(out / 'panoramax_excluded_representations.json', excluded)
    cells = collections.Counter(','.join(map(str, r['cell_250m'])) for r in candidates)
    receipt = dict(schema='biel_orientation_existing_full_panorama_inventory_v1',
                   generated_at=datetime.now(timezone.utc).isoformat(), bbox_lv95=BBOX,
                   all_sources=source_counts, candidate_count=len(candidates),
                   source_counts=dict(collections.Counter(r['provider'] for r in candidates)),
                   cell_250m_counts=dict(cells), excluded_count=len(excluded),
                   extent_lv95=[min(r['e'] for r in candidates), min(r['n'] for r in candidates),
                                max(r['e'] for r in candidates), max(r['n'] for r in candidates)],
                   heading_available=sum(r['recorded_orientation']['yaw_degrees'] is not None for r in candidates),
                   candidate_manifest=str(out / 'panoramax_full_candidates.json'), cache=str(cache),
                   no_downloads=True, no_pixel_transform=True, no_training=True, no_test_outcomes=True,
                   protection_status='new_source_unassigned_not_integrated_with_old_training',
                   scope='Existing explicitly marked full-sphere imagery. The three-cell route is an operational orientation pilot, not a citywide success-rate sample.')
    write_json(out / 'panoramax_inventory_receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    run(args.out, args.cache)
