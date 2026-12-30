#!/usr/bin/env python3
"""Immutable dense review sheets with stable Step 9 capture indices.

Selection uses image completion and exact image-hash review entries only. It
does not alter the frozen image fetch or scientific candidate population.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/images')
BATCH = ROOT / 'review_batches'


def binding(path):
    p = Path(path)
    raw = p.read_bytes()
    return {'path': str(p), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def reviewed_keys(path):
    if not path.exists():
        return set(), None
    data = json.loads(path.read_text())
    rows = data.get('records', data.get('reviews', []))
    if not isinstance(rows, list):
        raise RuntimeError('visual review ledger must contain a records/reviews array')
    pairs = set()
    for q in rows:
        native = q.get('native_assembly') or {}
        native_sha = q.get('native_assembly_sha256') or native.get('sha256')
        if q.get('key') and native_sha and q.get('decision'):
            pairs.add((q['key'], native_sha))
    return pairs, binding(path)


def main():
    selection_path = ROOT / 'image_selection_plan.json'
    assembly_path = ROOT / 'assembly_index.json'
    selection = json.loads(selection_path.read_text())
    assembly = json.loads(assembly_path.read_text())
    by_key = {q['key']: q for q in assembly['records']}
    reviewed, ledger_binding = reviewed_keys(ROOT / 'visual_review.json')
    BATCH.mkdir(parents=True, exist_ok=True)
    previous = set()
    numbered = []
    for path in sorted(BATCH.glob('batch_*.json')):
        doc = json.loads(path.read_text())
        numbered.append(int(path.stem.split('_')[-1]))
        previous.update((q['key'],q['native_assembly_sha256']) for q in doc['captures'])
    ready = []
    for q in selection['captures']:
        row = by_key[q['key']]
        if row['status'] != 'complete':
            continue
        native = row['native_assembly']
        identity = (q['key'], native['sha256'])
        if identity in reviewed or identity in previous:
            continue
        review = next((x['binding'] for x in row['review_copies'] if x['width'] == 512), None)
        if review is None:
            continue
        if binding(review['path'])['sha256'] != review['sha256']:
            raise RuntimeError('review copy changed: ' + q['key'])
        ready.append({'index': q['index'], 'key': q['key'], 'provider_id': q['provider_id'],
                      'priority': q['priority'], 'capture_date': q['capture_date'],
                      'native_assembly_sha256': native['sha256'], 'review_copy': review})
    next_number = max(numbered, default=0) + 1
    made = []
    for start in range(0,len(ready),32):
        group = ready[start:start+32]
        number = next_number + len(made)
        canvas = Image.new('RGB',(2048,2048),(35,35,35))
        draw = ImageDraw.Draw(canvas)
        for i,q in enumerate(group):
            x,y = (i%4)*512,(i//4)*256
            with Image.open(q['review_copy']['path']) as image:
                canvas.paste(image.convert('RGB'),(x,y))
            draw.rectangle((x,y,x+512,y+21),fill=(0,0,0))
            draw.text((x+4,y+4),f"{q['index']:03d} {q['provider_id'][:12]}",fill='white')
        image_path = BATCH / f'batch_{number:02d}.png'
        manifest_path = BATCH / f'batch_{number:02d}.json'
        if image_path.exists() or manifest_path.exists():
            raise RuntimeError('review batch path already exists')
        canvas.save(image_path,'PNG')
        atomic(manifest_path,{'schema':'step9_repeat_review_batch_v1',
              'sheet':binding(image_path), 'cell_pixels':[512,256], 'sheet_pixels':[2048,2048],
              'selection_plan':binding(selection_path), 'assembly_index_snapshot':binding(assembly_path),
              'visual_review_ledger_at_creation':ledger_binding, 'captures':group})
        made.append({'manifest':binding(manifest_path),'sheet':binding(image_path),
                     'capture_count':len(group),'stable_indices':[q['index'] for q in group]})
    print(json.dumps({'batches_created':made,'ready_unreviewed_count':len(ready),
                      'reviewed_exact_hash_count':len(reviewed),'previous_batch_exact_hash_count':len(previous)}))


if __name__=='__main__':
    main()
