#!/usr/bin/env python3
"""Recover a frozen automated illustration selection using exact local evidence.

No selection is made here. Missing photographs and ambiguous archived scores are
retained. Existing adapters provide resumable exact-identity photo recovery and
selected archived per-view scores, with no sparse decoding or GPU computation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from threadpoolctl import threadpool_limits


DEFAULT_OUT = Path.home()/'.cache/landscape-signatures/national-structure-20261013'
ROOT = Path(__file__).resolve().parents[2]
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
SCHEMA = 'national-structure-illustrations-v1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    with temp.open('w') as handle:
        json.dump(value, handle, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temp.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def locked(out):
    with (out/'.illustration-recovery.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _conditions(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 4:
        raise ValueError('Each illustration needs one to four frozen axis conditions')
    clean = []
    for value in values:
        if not isinstance(value, dict):
            raise ValueError('Condition must be an object')
        a, p, t = value.get('axis'), value.get('pole'), value.get('threshold')
        if isinstance(a, bool) or not isinstance(a, int) or not 0 <= a < 2112:
            raise ValueError('Frozen condition axis is invalid')
        if p not in ('low', 'high') or isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
            raise ValueError('Frozen condition pole or threshold is invalid')
        if value.get('comparison', '>=' if p == 'high' else '<=') != ('>=' if p == 'high' else '<='):
            raise ValueError('Frozen condition comparison disagrees with its pole')
        clean.append(dict(axis=a, pole=p, threshold=float(t)))
    if len({c['axis'] for c in clean}) != len(clean):
        raise ValueError('Frozen conditions repeat an axis')
    return clean


def validate_selection(selection):
    candidates = selection.get('candidates') if isinstance(selection, dict) else None
    if not isinstance(candidates, list) or not candidates:
        raise ValueError('Frozen selection needs a nonempty candidate list')
    seen, capture_ids = set(), []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError('Frozen candidate must be an object')
        key = candidate.get('id')
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', key) or key in seen:
            raise ValueError('Candidate IDs must be unique safe local identifiers')
        seen.add(key)
        _conditions(candidate.get('conditions'))
        examples = candidate.get('examples')
        if not isinstance(examples, list):
            raise ValueError('Candidate examples must be a frozen list')
        for example in examples:
            cid = example.get('capture_id') if isinstance(example, dict) else None
            if isinstance(cid, bool) or not isinstance(cid, int) or not 0 <= cid < 2**63:
                raise ValueError('Example capture identity is invalid')
            if not isinstance(example.get('selection_role'), str):
                raise ValueError('Example must retain its frozen selection role')
            if {'photo', 'view_conditions', 'view_identity_validation'} & set(example):
                raise ValueError('Frozen example contains reserved recovery fields')
            if cid not in capture_ids:
                capture_ids.append(cid)
    return candidates, capture_ids


def _sources():
    here = Path(__file__).parent
    names = ('national_structure_photographs.py', 'national_review_photos.py',
             'direct_recurrence_review_20261013.py', 'national_pattern_parts.py',
             'national_review_parts.py')
    return {name:sha(here/name) for name in names}


def _image_inventory(out):
    images = out/'photographs/images'
    result = {}
    if images.exists():
        for path in images.glob('*.jpg'):
            if not re.fullmatch(r'[0-9]+\.jpg', path.name) or path.is_symlink():
                raise ValueError('Unexpected file in dedicated photograph cache')
            stat = path.stat()
            result[path.name] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    return result


def _relative_photo(record, cid, out):
    """Preserve the adapter's public fields and bind safe report-relative images."""
    if record.get('capture_id') != cid:
        raise ValueError('Photograph adapter returned a different capture')
    result = copy.deepcopy(record)
    seen = set()
    for view in result.get('views', []):
        gid = view['global_index']
        if isinstance(gid, bool) or not isinstance(gid, int) or gid < 0 or gid in seen:
            raise ValueError('Photograph has an invalid or duplicate view identity')
        seen.add(gid)
        name = f'{gid}.jpg'
        if view.get('url') != '/photos/'+name or view.get('status') != 'available':
            raise ValueError('Photograph adapter returned an unexpected view reference')
        path = out/'photographs/images'/name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != (out/'photographs/images').resolve():
            raise ValueError('Recovered photograph is not a regular local cache file')
        if sha(path) != view.get('image_sha256'):
            raise ValueError('Recovered photograph bytes differ from identity receipt')
        relative = path.relative_to(out).as_posix()
        view.update(file=relative, url=relative, image_bytes=path.stat().st_size)
    missing_ids = [v['global_index'] for v in result.get('missing_views', [])]
    if any(isinstance(gid, bool) or not isinstance(gid, int) or gid < 0 for gid in missing_ids):
        raise ValueError('Missing photograph has an invalid view identity')
    if len(set(missing_ids)) != len(missing_ids) or seen & set(missing_ids):
        raise ValueError('Missing and available photograph identities overlap')
    return result


def _unavailable_photo(cid):
    return dict(capture_id=cid, status='unavailable', views=[], missing_views=[],
                missing_view_identities_unknown=True,
                reason='Exact local photograph metadata or archive is unavailable; no substitute was selected.')


def recover_photos(ids, out, loader, cached_only):
    """At most six captures per adapter call; adapter uses two archive workers."""
    photos = {}
    for start in range(0, len(ids), 6):
        batch = ids[start:start+6]
        try:
            result = loader(batch, out/'photographs', cached_only=cached_only)
        except FileNotFoundError:
            # Preserve separate failures; a missing archive for one capture must
            # not remove the other frozen examples. Identity errors still abort.
            result = []
            for cid in batch:
                try:
                    result.extend(loader([cid], out/'photographs', cached_only=cached_only))
                except FileNotFoundError:
                    result.append(_unavailable_photo(cid))
        by_id = {item['capture_id']:item for item in result}
        if set(by_id) != set(batch) or len(by_id) != len(result):
            raise ValueError('Photograph adapter lost, duplicated or substituted a selected capture')
        for cid in batch:
            photos[cid] = _relative_photo(by_id[cid], cid, out)
        print(f'photographs {min(start+6,len(ids))}/{len(ids)} captures', flush=True)
    return photos


def _view_check(cid, conditions, out, checker):
    try:
        result = checker(cid, conditions, out/'parts')
    except FileNotFoundError:
        return dict(status='unavailable', capture_id=cid, conditions=conditions,
                    reason='Archived per-view scores are unavailable locally; no substitute score was calculated.', views=[])
    if result.get('capture_id') != cid or result.get('conditions') != conditions:
        raise ValueError('Per-view score check changed capture identity or frozen conditions')
    validation = result['validation']
    if validation.get('sparse_bytes_read') != 0 or validation.get('gpu_used') is not False:
        raise ValueError('Illustration checks must use only already released CPU view scores')
    if result.get('provenance', {}).get('model') != MODEL:
        raise ValueError('Per-view score check belongs to another model')
    if not result.get('views'):
        raise ValueError('Available archived per-view check contains no supported views')
    result = copy.deepcopy(result)
    result['status'] = 'available'
    return result


def _join_views(photo, check):
    """Confirm every available photograph is the actual released supported view."""
    if check['status'] != 'available':
        return photo, dict(status='score_metadata_unavailable', checked_available_views=0)
    score_views = {v['global_index']:v for v in check['views']}
    if len(score_views) != len(check['views']):
        raise ValueError('Archived score check repeats a view')
    available = {v['global_index']:v for v in photo['views']}
    for gid, view in available.items():
        if gid not in score_views:
            raise ValueError('Available photograph is not a supported archived view')
        score = score_views[gid]
        if view['usable_bits_hex'] != score['usable_bits_hex'] or view['n_usable'] != score['n_usable']:
            raise ValueError('Photograph and score retained support disagree')
    missing = {v['global_index']:v for v in photo.get('missing_views', [])}
    if not set(missing).issubset(score_views):
        raise ValueError('Missing photograph metadata references another supported-view generation')
    # A missing photograph metadata file can leave known missing view identities
    # empty. Released score identities restore explicit placeholders, not images.
    photo = copy.deepcopy(photo)
    photo['missing_views'] = [missing.get(gid, dict(global_index=gid, status='unavailable',
        reason='Exact canonical photograph is unavailable locally; no substitute selected.'))
        for gid in sorted(set(score_views)-set(available))]
    photo['missing_view_identities_unknown'] = False
    photo['status'] = 'available' if len(available) == len(score_views) else 'partial' if available else 'unavailable'
    return photo, dict(status='matched', checked_available_views=len(available),
                       archived_supported_views=len(score_views),
                       unavailable_photograph_views=len(photo['missing_views']))


def _receipt(candidates, photos, before, after, started, checkpoint_reuse):
    examples = [example for candidate in candidates for example in candidate['examples']]
    # Missing counts by unique identity coexist with occurrence counts because
    # one photograph may appear in several separately defined combinations.
    unique_available = {v['global_index']:v for photo in photos.values() for v in photo['views']}
    unique_missing = {v['global_index'] for photo in photos.values() for v in photo.get('missing_views', [])}
    checks = [e['view_conditions'] for e in examples]
    score_views = [v for c in checks if c['status'] == 'available' for v in c['views']]
    new_files = [name for name, info in after.items() if before.get(name) != info]
    return dict(elapsed_seconds=time.monotonic()-started, candidate_count=len(candidates),
        example_occurrences=len(examples), unique_capture_count=len(photos),
        available_captures=sum(p['status'] == 'available' for p in photos.values()),
        partial_captures=sum(p['status'] == 'partial' for p in photos.values()),
        unavailable_captures=sum(p['status'] == 'unavailable' for p in photos.values()),
        available_unique_views=len(unique_available), unavailable_unique_views=len(unique_missing),
        unknown_missing_view_identity_captures=sum(bool(p.get('missing_view_identities_unknown')) for p in photos.values()),
        equivalent_not_identical_views=sum(v.get('identity_status') == 'equivalent_not_identical' for v in unique_available.values()),
        archived_view_check_unavailable_occurrences=sum(c['status'] != 'available' for c in checks),
        threshold_ambiguous_view_occurrences=sum(v.get('any_threshold_ambiguous', False) for v in score_views),
        same_view_all_conditions_occurrences=sum(c.get('any_view_all_conditions', False) for c in checks),
        same_view_all_conditions_unambiguous_occurrences=sum(any(v['all_conditions_pass'] and not v['any_threshold_ambiguous']
            for v in c['views']) for c in checks if c['status'] == 'available'),
        newly_written_photo_files=len(new_files), new_photo_bytes=sum(after[name][0] for name in new_files),
        total_photo_bytes=sum(info[0] for info in after.values()),
        byte_measure='New or replaced JPEGs in the dedicated local cache during this invocation; excludes sidecars.',
        existing_candidate_checkpoints=checkpoint_reuse, photo_batch_limit=6, archive_workers=2,
        cpu_thread_limit=4, gpu_used=False, sparse_bytes_decoded=0, model_fits=0)


def _run(out, cached_only, selection_sha256, loader, checker):
    started = time.monotonic()
    selection_path = out/'ILLUSTRATION_SELECTION.json'
    selection_hash = sha(selection_path)
    if selection_sha256 is not None and selection_hash != selection_sha256:
        raise ValueError('Illustration selection hash differs from the authorized frozen selection')
    selection = read(selection_path)
    candidates, capture_ids = validate_selection(selection)
    binding = dict(model=MODEL, selection_sha256=selection_hash, source_sha256=_sources(),
                   cached_only=bool(cached_only), recovery='exact local adapter; no replacement or network lookup',
                   per_view_check='released float16 scores only; no sparse decode')
    checkpoints = out/'illustration_checkpoints'; checkpoints.mkdir(exist_ok=True)
    before = _image_inventory(out)
    photos = recover_photos(capture_ids, out, loader, cached_only)
    output, checkpoint_reuse = [], 0
    for candidate in candidates:
        path = checkpoints/(candidate['id']+'.json')
        if path.exists():
            old = read(path)
            if old.get('binding') != binding:
                raise ValueError('Existing illustration checkpoint has a different frozen binding')
            checkpoint_reuse += 1
        conditions = _conditions(candidate['conditions'])
        examples = []
        for original in candidate['examples']:
            cid = original['capture_id']
            check = _view_check(cid, conditions, out, checker)
            photo, identity = _join_views(photos[cid], check)
            photos[cid] = photo
            examples.append(dict(original, photo=photo, view_conditions=check, view_identity_validation=identity))
        result = {key:value for key,value in candidate.items() if key != 'examples'}
        result['examples'] = examples
        write(path, dict(schema=SCHEMA, binding=binding, candidate=result,
                         payload_sha256=digest(result)))
        output.append(result)
        print(f'illustration {candidate["id"]}: {len(examples)} fixed examples', flush=True)
    if sha(selection_path) != selection_hash or _sources() != binding['source_sha256']:
        raise ValueError('Frozen selection or recovery source changed during execution')
    receipt = _receipt(output, photos, before, _image_inventory(out), started, checkpoint_reuse)
    record = dict(schema=SCHEMA, complete=True, created_utc=datetime.now(timezone.utc).isoformat(),
                  binding=binding, candidates=output, receipt=receipt,
                  meaning='Fixed automated illustration selection. Same-view numerical conditions are not validated semantic composition; missing and ambiguous evidence remains explicit.')
    write(out/'ILLUSTRATIONS.json', record)
    print(json.dumps(receipt), flush=True)
    return record


def run(out=DEFAULT_OUT, *, cached_only=False, selection_sha256=None):
    out = Path(out).expanduser().resolve()
    if not (out/'ILLUSTRATION_SELECTION.json').is_file():
        raise ValueError('No frozen illustration selection exists; recovery is not admitted')
    if selection_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}', selection_sha256):
        raise ValueError('Expected selection SHA256 must be 64 lowercase hexadecimal characters')
    from national_review_photos import load_photos
    from national_pattern_parts import view_conditions
    with locked(out), threadpool_limits(limits=4):
        return _run(out, cached_only, selection_sha256, load_photos, view_conditions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--cached-only', action='store_true', help='Use existing exact photographs without archive reads')
    parser.add_argument('--selection-sha256', help='Refuse recovery unless this frozen selection identity matches')
    args = parser.parse_args()
    run(args.out, cached_only=args.cached_only, selection_sha256=args.selection_sha256)
