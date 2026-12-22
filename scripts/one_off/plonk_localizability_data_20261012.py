#!/usr/bin/env python3
"""Bounded, resumable data adapter for the frozen-profile geography pilot.

Production preparation must run through _gated_run.sh after registration. Only
selected rows are copied from the existing mmap cache. Original calibration and
test scores (capture_track 2 and 3) are never selected. Coordinates are targets
and metadata; the .npy predictor arrays contain only the 2,112 observed axes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path('/home/jubooz/landscape_signatures')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
PLAN = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011/observed/PLAN.json')
PHOTOS = Path('/media/jubooz/DISK_4/atlas_area_photos_20261012/index.json')
OUT = Path('/media/jubooz/DISK_4/plonk_localizability_20261012')
AXES = 2112
SCHEMA = 'frozen-profile-conditional-geography-cohort-v1'
SEED = 20261012
SPLITS = ('train', 'tune', 'confirmation', 'gallery')
SLIM = ['capture_id', 'group_id', 'capture_track', 'capture_e', 'capture_n',
        'capture_supported', 'source_code', 'independent_support_eligible',
        'development_only', 'identity_stratum']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def loadj(path):
    return json.loads(Path(path).read_text())


def savej(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def file_record(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def statok(path, expected):
    stat = Path(path).stat()
    require(stat.st_size == expected['bytes'] and stat.st_mtime_ns == expected['mtime_ns'],
            f'Input identity changed: {path}')


def hashed(values, purpose, seed=SEED):
    salt = int.from_bytes(hashlib.sha256(f'{seed}:{purpose}'.encode()).digest()[:8], 'little')
    value = np.asarray(values, dtype=np.uint64).copy() ^ np.uint64(salt)
    with np.errstate(over='ignore'):
        value += np.uint64(0x9e3779b97f4a7c15)
        value = (value ^ (value >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
        value = (value ^ (value >> 27)) * np.uint64(0x94d049bb133111eb)
    return value ^ (value >> 31)


def choose(frame, count, purpose, seed=SEED, unique_group=False):
    require(count >= 0, 'Cohort sizes must be nonnegative')
    if not count or not len(frame):
        return frame.iloc[:0].copy()
    scores = hashed(frame.capture_id.to_numpy(), purpose, seed)
    if unique_group:
        order = np.argsort(scores, kind='stable')
        ranked = frame.iloc[order]
        return ranked.drop_duplicates('group_id').iloc[:count].sort_values('capture_id').copy()
    count = min(count, len(frame))
    positions = np.argpartition(scores, count - 1)[:count]
    return frame.iloc[positions].sort_values('capture_id').copy()


def select(frame, photo_ids, counts, seed=SEED):
    """Selectors use frozen IDs and tracks only, never profile values or labels."""
    require(frame.capture_id.is_unique, 'Duplicate capture IDs')
    require(frame.capture_track.isin([0, 1]).all(), 'Calibration/test rows reached the development selector')
    require(frame.capture_supported.all(), 'Unsupported capture reached the selector')
    require(frame.group_id.ge(0).all(), 'Missing registered dependence group')
    require(np.isfinite(frame[['capture_e', 'capture_n']].to_numpy()).all(), 'Missing target coordinates')
    require(frame.groupby('group_id').capture_track.nunique().max() == 1,
            'A dependence group crosses original tracks')
    fit = frame[frame.capture_track.eq(0)]
    held = frame[frame.capture_track.eq(1)].copy()
    held['new_group_half'] = (hashed(held.group_id.to_numpy(), 'track1-group-half', seed) & 1).astype(np.int8)
    tune = held[held.new_group_half.eq(0)]
    confirmation = held[held.new_group_half.eq(1)]
    gallery_pool = confirmation[confirmation.capture_id.isin(photo_ids)]
    pools = dict(train=fit, tune=tune, confirmation=confirmation, gallery=gallery_pool)
    selected = {name: choose(pool, counts[name], name + '-capture-draw', seed,
                             unique_group=(name == 'gallery')) for name, pool in pools.items()}
    groups = {name: set(selected[name].group_id) for name in SPLITS}
    for left, right in [('train', 'tune'), ('train', 'confirmation'), ('train', 'gallery'),
                        ('tune', 'confirmation'), ('tune', 'gallery')]:
        require(not groups[left] & groups[right], f'{left}/{right} dependence group leakage')
    return selected, {name: summarize(pool) for name, pool in pools.items()}


def summarize(frame):
    eligible = frame.independent_support_eligible.astype(bool)
    return dict(captures=len(frame), groups=int(frame.group_id.nunique()),
                verified_acquisition_captures=int(eligible.sum()),
                verified_acquisition_groups=int(frame.loc[eligible, 'group_id'].nunique()),
                source_counts={str(k): int(v) for k, v in frame.source_code.value_counts().sort_index().items()},
                original_track_counts={str(k): int(v) for k, v in frame.capture_track.value_counts().sort_index().items()},
                development_only_captures=int(frame.development_only.sum()))


def inputs(args):
    registration = Path(args.registration)
    require(registration.is_file() and registration.stat().st_size > 0, 'A written registration is required')
    plan = loadj(args.plan)
    binding = plan['binding']
    require(binding['model'] == MODEL and binding['axes'] == AXES and binding['mode'] == 'observed',
            'Wrong input model, axes or score mode')
    require(len(binding['shards']) == 256, 'Unexpected capture shard layout')
    statok(binding['metadata'], binding['metadata_identity'])
    require(sha(binding['metadata']) == binding['metadata_sha256'], 'Metadata content hash changed')
    photo = loadj(args.photos)
    require(photo['meta']['model'] == MODEL, 'Photo catalog model differs')
    counts = {name: int(getattr(args, name + '_count')) for name in SPLITS}
    identity = dict(schema=SCHEMA, model=MODEL, axes=AXES, seed=args.seed, counts=counts,
                    plan=file_record(args.plan), source_binding_sha256=plan['binding_sha256'],
                    metadata=dict(path=binding['metadata'], sha256=binding['metadata_sha256']),
                    photos=file_record(args.photos), registration=file_record(registration),
                    producer=file_record(__file__),
                    selector='track0 fit; track1 whole-group salted hash parity for tune/confirmation; '
                             'equal-capture hash draws within each; gallery one capture per confirmation-half group',
                    original_tracks_never_selected=[2, 3],
                    predictors='all 2112 observed raw unwhitened signed coordinates only',
                    coordinate_target='capture_e,capture_n float64 EPSG:2056 metres',
                    score_integrity='Existing full-file cache SHA receipts plus unchanged size/mtime; '
                                    'selected copied bytes hashed. The 80GB cache is not rehashed by this adapter.')
    return plan, photo, identity


def copy_scores(binding, selected, output, identity_hash, axes=AXES):
    """Read only selected score rows, checkpointing verified destination rows per shard."""
    checkpoint = output / 'checkpoints'
    checkpoint.mkdir(exist_ok=True)
    arrays, identifiers = {}, {}
    for name in SPLITS:
        identifiers[name] = selected[name].capture_id.to_numpy(np.int64)
        path = output / f'{name}.npy'
        shape = (len(identifiers[name]), axes)
        if path.exists():
            arrays[name] = np.load(path, mmap_mode='r+')
            require(arrays[name].shape == shape and arrays[name].dtype == np.float32,
                    f'Partial output shape/dtype changed: {path}')
        else:
            arrays[name] = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)
    seen = {name: np.zeros(len(identifiers[name]), bool) for name in SPLITS}
    for number, shard in enumerate(binding['shards']):
        statok(shard['shard'], shard['shard_identity'])
        statok(shard['mean'], shard['mean_identity'])
        require(sha(shard['shard']) == shard['shard_sha256'], 'Capture-ID shard changed')
        cache_receipt = loadj(shard['receipt'])
        require(sha(shard['receipt']) == shard['receipt_sha256'] and
                cache_receipt['sha256'] == shard['mean_sha256'], 'Score cache binding changed')
        with np.load(shard['shard']) as data:
            source_ids = data['capture_id']
        require(np.all(np.diff(source_ids) > 0), 'Capture shard IDs must be strictly sorted')
        source = np.load(shard['mean'], mmap_mode='r')
        require(source.shape == (shard['rows'], axes) and source.dtype == np.float32,
                'Wrong observed capture array shape/dtype')
        target = checkpoint / f'{number:03d}.json'
        previous = loadj(target) if target.exists() else None
        if previous is not None:
            require(previous['identity_hash'] == identity_hash, 'Mixed checkpoint generation')
        results = {}
        for name in SPLITS:
            ids = identifiers[name]
            positions = np.searchsorted(source_ids, ids)
            found = positions < len(source_ids)
            found[found] &= source_ids[positions[found]] == ids[found]
            destination = np.flatnonzero(found)
            require(not seen[name][destination].any(), 'Capture occurs in multiple source shards')
            seen[name][destination] = True
            if previous is None:
                value = np.asarray(source[positions[found]], dtype=np.float32)
                require(np.isfinite(value).all(), 'Nonfinite observed profile; do not impute')
                arrays[name][destination] = value
                arrays[name].flush()
            else:
                value = np.asarray(arrays[name][destination])
            result = dict(rows=len(destination), capture_ids_sha256=array_sha(ids[found]),
                          copied_scores_sha256=array_sha(value))
            if previous is not None:
                require(result == previous['splits'][name], 'Copied score checkpoint is corrupt')
            results[name] = result
        if previous is None:
            savej(target, dict(identity_hash=identity_hash, source_mean=shard['mean'],
                               source_mean_sha256=shard['mean_sha256'], splits=results))
    require(all(value.all() for value in seen.values()), 'Selected IDs missing from score shards')
    for array in arrays.values():
        array.flush()


def prepare(args):
    plan, photos, identity = inputs(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / 'INPUTS.json'
    if identity_path.exists():
        require(loadj(identity_path) == identity, 'Inputs/configuration changed; use a new output generation')
    else:
        savej(identity_path, identity)
    identity_hash = sha(identity_path)
    complete = output / 'PREPARED.json'
    if complete.exists():
        saved = loadj(complete)
        require(saved['identity_hash'] == identity_hash, 'Prepared identity differs')
        for record in saved['files'].values():
            require(sha(record['path']) == record['sha256'], 'Prepared file content changed')
        return saved
    binding = plan['binding']
    slim = pd.read_parquet(binding['metadata'], columns=SLIM,
                           filters=[('capture_track', 'in', [0, 1])])
    photo_by_id = {int(row['capture_id']): row for row in photos['records']}
    require(len(photo_by_id) == len(photos['records']), 'Duplicate photo capture identities')
    selected, pool_counts = select(slim, set(photo_by_id), identity['counts'], args.seed)
    require(all(len(selected[name]) for name in SPLITS), 'An empty requested cohort cannot support this pilot')
    target_ids = sorted(set().union(*(set(value.capture_id) for value in selected.values())))
    full = pd.read_parquet(binding['metadata'], filters=[('capture_id', 'in', target_ids)]).set_index('capture_id')
    require(full.index.is_unique and len(full) == len(target_ids), 'Incomplete selected metadata')
    for name in SPLITS:
        frame = full.loc[selected[name].capture_id].reset_index()
        frame['cohort'] = name
        frame['score_row'] = np.arange(len(frame), dtype=np.int64)
        if name != 'train':
            frame['new_group_half'] = (hashed(frame.group_id.to_numpy(), 'track1-group-half', args.seed) & 1).astype(np.int8)
        require(frame.capture_track.eq(0 if name == 'train' else 1).all(), 'Forbidden original track selected')
        selected[name] = frame
        path = output / f'{name}.parquet'
        temp = path.with_name(path.name + '.tmp')
        frame.to_parquet(temp, index=False)
        temp.replace(path)
    gallery = []
    for row in selected['gallery'].itertuples():
        photo = photo_by_id[int(row.capture_id)]
        require(abs(photo['e'] - row.capture_e) < .01 and abs(photo['n'] - row.capture_n) < .01,
                'Photo coordinates disagree with current capture metadata')
        gallery.append(dict(photo, score_row=int(row.score_row),
                            local_thumbnail=f'/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009/example_work/{photo["global_index"]}.jpg'))
    savej(output / 'gallery.json', dict(meta=photos['meta'], records=gallery,
                                       scope='Separate availability-limited illustration cohort from track1 confirmation-half groups; '
                                             'not the quantitative confirmation cohort or a representative photo sample'))
    selection = dict(pool_counts=pool_counts, selected_counts={name: summarize(value) for name, value in selected.items()},
                     group_disjoint_pairs=[['train', 'tune'], ['train', 'confirmation'], ['train', 'gallery'],
                                           ['tune', 'confirmation'], ['tune', 'gallery']],
                     gallery_confirmation_overlap_captures=len(set(selected['gallery'].capture_id) & set(selected['confirmation'].capture_id)),
                     verification_scope='Independent acquisition interpretation applies only where independent_support_eligible is true; '
                                        'in this frozen generation all such captures are from Mapillary.')
    savej(output / 'SELECTION.json', selection)
    copy_scores(binding, selected, output, identity_hash)
    paths = [output / f'{name}.{ext}' for name in SPLITS for ext in ('npy', 'parquet')]
    paths += [output / 'SELECTION.json', output / 'gallery.json']
    result = dict(schema=SCHEMA, complete=True, identity_hash=identity_hash, model=MODEL, axes=AXES,
                  **selection, original_calibration_and_test_scores_accessed=False,
                  files={path.name: file_record(path) for path in paths},
                  limitations=['Frozen visual coordinates were learned on the original fit track; this is a new conditional-head experiment.',
                               'Original selection data participated in earlier model selection; no new untouched end-to-end model test is claimed.',
                               'Unknown acquisition identities stay in the empirical population but do not certify independent capture replication.',
                               'Finite hash cohorts are explicit development budgets; the national population is not reduced to these rows.'])
    savej(complete, result)
    return result


def selftest():
    """Known-answer identity tests, with no access to production score arrays."""
    groups = np.repeat(np.arange(120), 3)
    ids = np.arange(len(groups))
    frame = pd.DataFrame(dict(capture_id=ids, group_id=groups, capture_track=(groups >= 40).astype(np.int8),
        capture_e=2600000. + ids, capture_n=1200000. + ids, capture_supported=True, source_code=7,
        independent_support_eligible=True, development_only=False, identity_stratum=0))
    counts = dict(train=40, tune=30, confirmation=30, gallery=8)
    left, _ = select(frame, set(ids), counts)
    right, _ = select(frame.sample(frac=1, random_state=13), set(ids), counts)
    for name in SPLITS:
        require(np.array_equal(left[name].capture_id, right[name].capture_id), 'Selector depends on input row order')
    require(not set(left['tune'].group_id) & set(left['confirmation'].group_id), 'Group split leaked')
    require(left['gallery'].group_id.is_unique, 'Illustration groups duplicated')
    bad = frame.copy()
    bad.loc[0, 'capture_track'] = 3
    try:
        select(bad, set(ids), counts)
    except ValueError:
        pass
    else:
        raise AssertionError('Original test rows were not refused')
    bad = frame.copy()
    bad.loc[0, 'capture_track'] = 1
    try:
        select(bad, set(ids), counts)
    except ValueError:
        pass
    else:
        raise AssertionError('Cross-track dependence group was not refused')
    import tempfile
    with tempfile.TemporaryDirectory(prefix='plonk-data-fixture-') as directory:
        directory = Path(directory)
        output = directory / 'out'
        output.mkdir()
        shards = []
        truth = np.arange(48, dtype=np.float32).reshape(24, 2) / 7
        for number in range(2):
            source_ids = np.arange(number, 24, 2)
            mp = directory / f'capture_{number}.mean.npy'
            np.save(mp, truth[source_ids])
            sp = directory / f'capture_{number}.npz'
            np.savez(sp, capture_id=source_ids)
            rp = directory / f'capture_{number}.json'
            savej(rp, dict(sha256=sha(mp)))
            def ident(path):
                stat = path.stat()
                return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            shards.append(dict(shard=str(sp), shard_sha256=sha(sp), shard_identity=ident(sp),
                               mean=str(mp), mean_sha256=sha(mp), mean_identity=ident(mp),
                               receipt=str(rp), receipt_sha256=sha(rp), rows=len(source_ids)))
        cohorts = {name: pd.DataFrame(dict(capture_id=np.array(value, dtype=np.int64)))
                   for name, value in dict(train=[0, 3, 6], tune=[7, 8], confirmation=[11, 15], gallery=[11, 19]).items()}
        copy_scores(dict(shards=shards), cohorts, output, 'fixture', axes=2)
        for name, cohort in cohorts.items():
            require(np.array_equal(np.load(output / f'{name}.npy'), truth[cohort.capture_id]),
                    'Copied rows differ from exact source rows')
        copy_scores(dict(shards=shards), cohorts, output, 'fixture', axes=2)
        broken = np.load(output / 'confirmation.npy', mmap_mode='r+')
        broken[0, 0] += 1
        broken.flush()
        try:
            copy_scores(dict(shards=shards), cohorts, output, 'fixture', axes=2)
        except ValueError:
            pass
        else:
            raise AssertionError('Corrupt resumable score output was not refused')
    return dict(passed=True, tests=['row-order invariance', 'whole-group disjointness',
                                  'one gallery capture per group', 'test-track rejection', 'corrupt original group rejection',
                                  'exact sparse row copying', 'checkpoint resume', 'corrupt checkpoint rejection'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('selftest')
    prep = sub.add_parser('prepare')
    prep.add_argument('--registration', type=Path, required=True)
    prep.add_argument('--plan', type=Path, default=PLAN)
    prep.add_argument('--photos', type=Path, default=PHOTOS)
    prep.add_argument('--output', type=Path, default=OUT)
    prep.add_argument('--seed', type=int, default=SEED)
    for name, count in [('train', 262144), ('tune', 16384), ('confirmation', 16384), ('gallery', 24)]:
        prep.add_argument(f'--{name}-count', type=int, default=count)
    args = parser.parse_args()
    result = selftest() if args.action == 'selftest' else prepare(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
