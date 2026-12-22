#!/usr/bin/env python3
"""Audit all twelve fixed photographs against canonical tar pixels and producer row keys.

Read-only inputs; no fresh encoding and no claim to close historical runtime provenance.
"""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'graph_pipeline'), str(REPO / 'scripts/archive_ingestion')]
import corpus_tars
from extract_vitl_patch_stream import _decode, load_cls_shard, member_name
from s37c_region_crop_select import square518


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    base = REPO / 'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923'
    protocol = base / 'local_perturbation_baseline_generation_01/protocol.json'
    out = base / 'twelve_photo_identity_audit'
    out.mkdir(exist_ok=True)
    records = []
    for x in json.loads(protocol.read_text())['examples']:
        start = time.monotonic()
        keys, types = load_cls_shard(x['stem'])
        row = x['local_row']
        checks = {'producer_row_member': member_name(keys[row], types[row]) == x['member']}
        gi = np.load(x['global_index_identity']['path'], mmap_mode='r')
        checks['code_row_global_index'] = int(gi[row]) == x['native_row']
        checks['global_index_hash'] = sha(Path(x['global_index_identity']['path']).read_bytes()) == x['global_index_identity']['sha256']
        receipt_bytes = Path(x['patch_receipt']['path']).read_bytes()
        receipt = json.loads(receipt_bytes)
        checks['patch_receipt_hash'] = sha(receipt_bytes) == x['patch_receipt']['sha256']
        tar, path, status = corpus_tars.open_tar(embedding_file=x['stem'] + '.pt')
        checks['patch_receipt_tar'] = Path(receipt['tar_path']).resolve() == Path(path).resolve()
        raw = None
        with tar:
            for member in tar:
                if member.name == x['member']:
                    raw = tar.extractfile(member).read()
                    break
        if raw is None:
            raise RuntimeError(f'Missing member: {x["member"]}')
        cached = Path(x['cache_raw']['path']).read_bytes()
        checks['canonical_equals_cached_bytes'] = raw == cached
        checks['cache_hash_unchanged'] = sha(cached) == x['cache_raw']['sha256']
        _, decoded = _decode((row, raw))
        if decoded is None:
            raise RuntimeError(f'Decode failed: {x["image_uid"]}')
        producer = np.moveaxis(decoded, 0, -1)
        with Image.open(io.BytesIO(cached)) as im:
            cache_crop = np.asarray(square518(im.convert('RGB')))
        with Image.open(x['canonical_crop']['path']) as im:
            staged = np.asarray(im.convert('RGB'))
        checks['producer_equals_cached_crop'] = bool(np.array_equal(producer, cache_crop))
        checks['producer_equals_staged_crop'] = bool(np.array_equal(producer, staged))
        record = dict(image_uid=x['image_uid'], stem=x['stem'], local_row=row,
                      native_row=x['native_row'], member=x['member'], canonical_tar=str(path),
                      resolver_status=status, canonical_member_sha256=sha(raw), checks=checks,
                      passed=all(checks.values()), seconds=time.monotonic()-start)
        records.append(record)
        (out / (x['image_uid'] + '.json')).write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record), flush=True)
    summary = dict(complete=True, examples=len(records), passed=sum(r['passed'] for r in records),
                   protocol_sha256=sha(protocol.read_bytes()), script_sha256=sha(Path(__file__).read_bytes()),
                   scope='Canonical archive, producer row/member, stored-code index, cached bytes and staged pixels; no historical encoder equivalence claim.',
                   records=records)
    (out / 'complete.json').write_text(json.dumps(summary, indent=2)+'\n')
    if summary['passed'] != summary['examples']:
        raise SystemExit('Identity discrepancy: inspect complete.json')


if __name__ == '__main__':
    main()
