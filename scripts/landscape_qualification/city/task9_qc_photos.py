#!/usr/bin/env python3
"""Exact canonical-source photo eligibility packet for Task 9.

Only captures in frozen within-500m paired-place comparisons are read. This
checks byte identity and crop dimensions, and creates neutral contact sheets;
no machine labels or feature outcomes are computed.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path('/home/jubooz/landscape_signatures')
INPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_family_qualification_20261230')
COHORT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_matched_experiment_20261230/cohort')
OUTPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_matched_experiment_20261230/photos')
sys.path.insert(0, str(REPO / 'graph_pipeline'))
import corpus_tars  # noqa: E402


def canonical_decode(row: dict, payload: bytes) -> np.ndarray:
    # Load the historical decoder by exact source file; it performs no model
    # operation. The input's stored 518 crop should be an identity decode.
    spec = importlib.util.spec_from_file_location('task9_vitl_decoder', REPO / 'scripts/archive_ingestion/extract_vitl_patch_stream.py')
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    _, arr = module._decode((row, payload))
    if arr is None:
        raise ValueError('canonical JPEG decode failed')
    return arr


def selected_rows() -> tuple[list[dict], dict]:
    ids = set()
    source_files = []
    for prefix in ('unspaced_', 'paired_', 'allfit_0m_', 'allfit_20m_'):
        for threshold in (50, 100, 250):
            name = f'{prefix}paired_place_comparisons_{threshold}m_within_500m_block.jsonl'
            if prefix == 'paired_':
                name = f'paired_place_comparisons_{threshold}m_within_500m_block.jsonl'
            path = COHORT / name
            # The frozen cohort script writes each exact source file.
            if not path.is_file():
                raise FileNotFoundError(path)
            source_files.append({'name': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            with path.open() as f:
                for line in f:
                    edge = json.loads(line)
                    for place in (edge['place_i'], edge['place_j']):
                        ids.update(place.values())
    with (INPUT / 'images.jsonl').open() as f:
        rows = [row for line in f if (row := json.loads(line))['capture_id'] in ids]
    assert len(rows) == len(ids) * 4
    assert all(len({x['view_in_capture'] for x in rows if x['capture_id'] == cid}) == 4 for cid in ids)
    return rows, {'selected_captures': len(ids), 'selected_views': len(rows), 'source_files': source_files}


def preflight(rows: list[dict], selection: dict) -> dict:
    by_tar = collections.defaultdict(list)
    for row in rows:
        by_tar[row['embedding_file']].append(row)
    shards = []
    for embedding_file, members in sorted(by_tar.items()):
        path, status = corpus_tars.resolve(embedding_file, allow_equivalent=False)
        if status != 'identical':
            raise ValueError(f'nonidentical source: {embedding_file}: {status}')
        shards.append({'embedding_file': embedding_file, 'tar_path': path,
                       'status': status, 'tar_bytes': Path(path).stat().st_size,
                       'selected_views': len(members)})
    return {**selection, 'shards': shards, 'total_tar_bytes': sum(x['tar_bytes'] for x in shards),
            'operation': f'exact member seeks in {len(shards)} canonical tars; no nonselected payload decode',
            'decode': 'historical _decode, uint8 CHW 518x518', 'contact_sheets': '6 captures/page, 4 view slots/capture, 256px neutral thumbnails',
            'max_expected_peak_ram_gib': 8, 'max_contact_sheet_bytes': 100_000_000}


def render_sheets(views: dict[tuple[int, int], Image.Image], ids: list[int]) -> list[dict]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rendered = []
    cell = 256
    label = 25
    for page, start in enumerate(range(0, len(ids), 6), 1):
        group = ids[start:start + 6]
        sheet = Image.new('RGB', (4 * cell, len(group) * (cell + label)), 'white')
        draw = ImageDraw.Draw(sheet)
        for ri, cid in enumerate(group):
            for slot in range(4):
                x, y = slot * cell, ri * (cell + label)
                thumb = views[(cid, slot)]
                sheet.paste(thumb, (x, y + label))
                draw.text((x + 4, y + 4), f'C{cid}  view {slot}', fill='black')
        path = OUTPUT / f'contact_{page:03d}.jpg'
        sheet.save(path, 'JPEG', quality=85, optimize=True)
        rendered.append({'name': path.name, 'captures': group, 'bytes': path.stat().st_size})
    return rendered


def run(rows: list[dict], pf: dict) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    by_tar = collections.defaultdict(list)
    for row in rows:
        by_tar[row['embedding_file']].append(row)
    receipts = []
    views = {}
    for embedding_file, members in sorted(by_tar.items()):
        tf, path, status = corpus_tars.open_tar(embedding_file, allow_equivalent=False)
        try:
            for row in sorted(members, key=lambda x: (x['capture_id'], x['view_in_capture'])):
                member = f"{row['sample_key']}.{row['image_type']}.jpg"
                payload = tf.extractfile(member).read()
                raw_sha = hashlib.sha256(payload).hexdigest()
                with Image.open(io.BytesIO(payload)) as im:
                    width, height = im.size
                arr = canonical_decode(row, payload)
                if arr.shape != (3, 518, 518):
                    raise ValueError(f'canonical crop shape mismatch: {arr.shape}')
                decoded_sha = hashlib.sha256(arr.tobytes()).hexdigest()
                decoded_match = decoded_sha == row['pixel_sha256']
                cid, slot = row['capture_id'], row['view_in_capture']
                img = Image.fromarray(np.transpose(arr, (1, 2, 0)))
                img.thumbnail((256, 256), Image.Resampling.LANCZOS)
                views[(cid, slot)] = img.copy()
                receipts.append({'capture_id': cid, 'view_in_capture': slot, 'embedding_file': embedding_file,
                                 'member_name': member, 'source_status': status, 'source_path': str(path),
                                 'source_width': width, 'source_height': height, 'raw_bytes': len(payload),
                                 'raw_sha256': raw_sha, 'roster_pixel_sha256': row['pixel_sha256'],
                                 'roster_pixel_sha256_match': decoded_match,
                                 'canonical_chw_shape': list(arr.shape),
                                 'canonical_chw_sha256': decoded_sha,
                                 'camera_json': row['camera_json'], 'E_bits_hex': row['E_bits_hex']})
        finally:
            tf.close()
    ids = sorted({x['capture_id'] for x in receipts})
    sheets = render_sheets(views, ids)
    with (OUTPUT / 'views.jsonl').open('w') as f:
        for receipt in sorted(receipts, key=lambda x: (x['capture_id'], x['view_in_capture'])):
            f.write(json.dumps(receipt, sort_keys=True) + '\n')
    result = {**pf, 'views_verified': len(receipts), 'captures_verified': len(ids),
              'source_dimensions': dict(collections.Counter(f"{x['source_width']}x{x['source_height']}" for x in receipts)),
              'roster_pixel_sha256_matches': sum(x['roster_pixel_sha256_match'] for x in receipts),
              'roster_pixel_sha256_mismatches': sum(not x['roster_pixel_sha256_match'] for x in receipts),
              'mismatched_capture_count': len({x['capture_id'] for x in receipts if not x['roster_pixel_sha256_match']}),
              'pixel_hash_comparison_method': 'SHA-256 of decoded uint8 CHW bytes, as in scene_graph_pass.py:156',
              'contact_sheets': sheets, 'total_contact_sheet_bytes': sum(x['bytes'] for x in sheets),
              'eligibility': 'Unassessed by machine. Decoded city/source pixel-hash mismatch requires provenance resolution; human photo review required for tunnel/indoor/black/corrupt and matched view eligibility.'}
    if result['total_contact_sheet_bytes'] > pf['max_contact_sheet_bytes']:
        raise ValueError('contact-sheet budget exceeded')
    (OUTPUT / 'report.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'views_verified': len(receipts), 'captures_verified': len(ids),
                      'source_dimensions': result['source_dimensions'],
                      'roster_pixel_sha256_mismatches': result['roster_pixel_sha256_mismatches'],
                      'contact_sheets': len(sheets), 'contact_sheet_bytes': result['total_contact_sheet_bytes']}))


def main() -> None:
    global OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.preflight == args.run:
        parser.error('choose exactly one of --preflight or --run')
    OUTPUT = args.output
    rows, selection = selected_rows()
    pf = preflight(rows, selection)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'preflight.json').write_text(json.dumps(pf, indent=2, sort_keys=True) + '\n')
    if args.preflight:
        print(json.dumps({'captures': pf['selected_captures'], 'views': pf['selected_views'],
                          'shards': len(pf['shards']), 'tar_bytes': pf['total_tar_bytes']}))
    else:
        run(rows, pf)


if __name__ == '__main__':
    main()
