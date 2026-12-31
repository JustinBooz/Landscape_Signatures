#!/usr/bin/env python3
"""Extract costs from the completed finite pilot; never read model/array values."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import time
import zipfile


def read(path):
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError(f'Receipt exceeds 2 MiB: {path}')
    return json.loads(path.read_text())


def distribution(values):
    return {'n': len(values), 'minimum': min(values),
            'median': statistics.median(values), 'maximum': max(values),
            'sum': sum(values)} if values else {'n': 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    started = time.monotonic()
    teacher = read(root / 'measurement/run_receipt.json')
    native = read(root / 'native/run_receipt.json')
    if teacher['status'] != 'complete' or native['status'] != 'complete':
        raise ValueError('Both complete producer receipts are required')
    manifest = read(root / 'pilot_manifest.json')
    by_key = {r['key']: r for r in manifest['captures']}
    categories = defaultdict(lambda: dict(files=0, file_bytes=0, allocated_bytes=0))
    members = defaultdict(lambda: dict(count=0, npy_member_bytes=0, compressed_member_bytes=0))
    for folder in ['measurement', 'native']:
        for path in sorted((root / folder).rglob('*')):
            if not path.is_file():
                continue
            if folder == 'native' and path.suffix == '.npz':
                category = 'native_moments' if 'moments' in path.parts else 'native_patch_and_regional'
            elif path.name in ['visual.npz', 'moments.npz', 'teacher.npz', 'graph.json']:
                category = 'teacher_' + path.stem
            elif path.suffix == '.png':
                category = 'prepared_faces'
            else:
                category = folder + '_metadata'
            st = path.stat()
            c = categories[category]
            c['files'] += 1
            c['file_bytes'] += st.st_size
            c['allocated_bytes'] += st.st_blocks * 512
            if path.suffix == '.npz':
                # Only ZIP central directories: no array decompression.
                with zipfile.ZipFile(path) as z:
                    for info in z.infolist():
                        value = members[category + ':' + info.filename]
                        value['count'] += 1
                        value['npy_member_bytes'] += info.file_size
                        value['compressed_member_bytes'] += info.compress_size
    unit_rows, statuses = [], Counter()
    for path in sorted((root / 'measurement/units').glob('*/w1024/p*/receipt.json')):
        row = read(path)
        statuses.update(row['statuses'])
        unit_rows.append({'capture_key': row['capture_key'], 'phase_deg': row['phase_deg'],
                          'source_width': by_key[row['capture_key']]['source_wh'][0],
                          'seconds': row['elapsed_seconds_including_readback'],
                          'stage_seconds': row.get('stage_seconds', {})})
    native_face_rows, native_captures = [], []
    for path in sorted((root / 'native/receipts').glob('*.json')):
        row = read(path)
        native_captures.append(row)
        for face in row['faces']:
            native_face_rows.append({'capture_key': row['capture_key'],
                                     'source_width': by_key[row['capture_key']]['source_wh'][0],
                                     'sequence_index': face['sequence_index'],
                                     **{k: v for k, v in face.items() if k.endswith('_seconds')}})
    if len(unit_rows) != 96 or len(native_captures) != 48 or len(native_face_rows) != 384:
        raise ValueError('Incomplete cost population')
    per_width = {}
    for width in [1024, 1664]:
        rows = [r for r in unit_rows if r['source_width'] == width]
        per_width[str(width)] = {
            'teacher_four_view_seconds': distribution([r['seconds'] for r in rows]),
            'teacher_stage_totals': {k: sum(r['stage_seconds'].get(k, 0) for r in rows)
                                    for k in set().union(*(r['stage_seconds'] for r in rows))}}
    out = {
        'schema': 'step10_pilot_cost_summary/1', 'captures': 48, 'views': 384,
        'teacher': teacher, 'native': native,
        'teacher_outer': read(root / 'teacher_outer.json'),
        'native_outer': read(root / 'native_outer.json'),
        'categories': dict(categories), 'npz_members': dict(members),
        'compressed_member_note': 'Member sizes exclude ZIP container overhead; uncompressed NPY member sizes include NPY headers. No array values read.',
        'relationship_face_statuses': dict(statuses), 'teacher_units': unit_rows,
        'native_faces': native_face_rows, 'source_width_costs': per_width,
        'native_capture_costs': [{'capture_key': r['capture_key'],
                                 'seconds': r['capture_elapsed_seconds'],
                                 'source_width': by_key[r['capture_key']]['source_wh'][0]}
                                for r in native_captures],
        'elapsed_seconds': time.monotonic() - started,
        'limits': ['One retained Google PNG regime, not a national source census.',
                   'Uncontrolled OS page cache; physical counters are not cold-storage benchmarks.',
                   'Whole-host counters cannot be attributed exclusively to the pilot.',
                   'Original sources and original Step9 arrays were preserved.']}
    (root / 'cost_summary.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'categories': out['categories'], 'relationship_face_statuses': dict(statuses),
                      'elapsed_seconds': out['elapsed_seconds']}))


if __name__ == '__main__':
    main()
