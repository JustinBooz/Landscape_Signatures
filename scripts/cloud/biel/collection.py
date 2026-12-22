"""Freeze the full Biel candidate denominator without pretending masks/pixels exist.

Run with the project conda Python through _gated_run.sh. No GPU/network calls.
One row per stored rendition, including exclusions; source-view groups are NOT
pixel duplicates. Actual archive metadata/pixel verification is a later stage.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from common import digest, save_json, sha

VERSION = 'biel_cloud_candidates_v1'
PANO = re.compile(r'^(?:unified_|mlypanoch_)(.+)_(\d+_\d+|face\d+_face\d+)$')
SEQUENCE = re.compile(r'^unified_(\d+)_(\d+)_seq$')
ALIASES = {s: 'mapillary' for s in ('mapillary_expansion', 'mapillary_sequence',
                                   'mapillary_pano', 'mapillary_pano_ch')}


def identity(source, key, image_type):
    """Right-anchored panorama parsing preserves underscores in Google IDs.

    A sequence pair holds TWO frame IDs; img2 must not inherit img1's ID.
    Perspective Mapillary sequence/native renditions can share source identity
    while retaining separate pixels, masks and provenance.
    """
    provider = ALIASES.get(source, source)
    seq = SEQUENCE.fullmatch(key)
    pano = PANO.fullmatch(key)
    if seq:
        if image_type not in ('img1', 'img2'):
            raise ValueError('sequence image_type is not img1/img2')
        return provider, seq.group(1 if image_type == 'img1' else 2), 'img'
    if pano:
        if image_type not in ('img1', 'img2'):
            raise ValueError('panorama image_type is not img1/img2')
        return provider, pano.group(1), f'{pano.group(2)}.{image_type}'
    if image_type != 'img':
        raise ValueError(f'unrecognised identity: {source}/{key}/{image_type}')
    return provider, key, 'img'


def manifest_identity(source, member):
    name = Path(member).name
    if not name.endswith('.jpg'):
        raise ValueError('not a JPEG member')
    key, image_type = name[:-4].rsplit('.', 1)
    return identity(source, key, image_type)


def safe_relative(path):
    p = Path(path)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError(f'unsafe relative archive path: {path}')
    return p.as_posix()


def frame_hash(frame, columns):
    # IDs are based on semantic keys, never row order or dataframe index.
    return [digest([str(v) for v in row]) for row in frame[columns].itertuples(index=False, name=None)]


def freeze_join(native, held, ledger, acq, canonical, raw_root, footprint):
    """Pure table joins, deliberately strict about missing/duplicated identities."""
    if native.image_uid.duplicated().any() or native.global_index.duplicated().any():
        raise ValueError('native identities are not unique')
    if held.held_uid.duplicated().any() or set(held.held_uid) != set(native.image_uid):
        raise ValueError('held/native identity join differs')
    if ledger.global_index.duplicated().any() or set(native.global_index) != set(ledger.global_index):
        raise ValueError('mask ledger/native identity join differs')
    old = native.merge(ledger[['global_index', 'image_uid', 'E', 'U', 'C', 'invalid',
                                'E_bits_hex', 'eligible', 'exclusion_reason', 'place']],
                       on=['global_index', 'image_uid'], validate='one_to_one')
    if len(old) != len(native):
        raise ValueError('mask ledger image_uid mismatch')
    old = old.rename(columns={'eligible': 'historical_mask_eligible',
                              'exclusion_reason': 'historical_mask_reason',
                              'E_bits_hex': 'historical_E_bits_hex'})
    old['generation'] = 'native_corpus'
    old['member'] = old.sample_key + '.' + old.image_type + '.jpg'
    old['stem'] = old.embedding_file.map(lambda x: Path(x).name.removesuffix('.pt'))
    if canonical.stem.duplicated().any():
        raise ValueError('canonical tar index has duplicate stems')
    ci = canonical.set_index('stem')
    if not set(old.stem) <= set(ci.index):
        raise ValueError('canonical tar index lacks native stems')
    old['archive_path'] = old.stem.map(ci.tar_path)
    old['archive_resolution'] = old.stem.map(ci.status)
    old['offset_data'] = pd.NA
    old['size'] = pd.NA
    old['acquisition_eligible'] = True
    old['acquisition_exclusion_reason'] = None
    # The standing Apple 2021 and Bing hold apply to the merged population too.
    year = old.capture_date.fillna('').astype(str).str[:4]
    cut = old.source.eq('apple') & year.ne('2021')
    old.loc[cut, 'acquisition_eligible'] = False
    old.loc[cut, 'acquisition_exclusion_reason'] = 'apple capture outside 2021 or date unavailable'
    cut = old.source.eq('bing')
    old.loc[cut, 'acquisition_eligible'] = False
    old.loc[cut, 'acquisition_exclusion_reason'] = 'bing held'
    new = acq.copy()
    if new.duplicated(['source', 'source_id', 'view']).any():
        raise ValueError('acquisition provider/view identities duplicated')
    new = new.rename(columns={'eligible': 'acquisition_eligible',
                              'exclusion_reason': 'acquisition_exclusion_reason'})
    new['generation'] = 'acquisition_20260930'
    new['archive_path'] = new.tar.map(lambda x: str(raw_root / safe_relative(x)))
    new['archive_resolution'] = 'acquisition_manifest_offsets_unverified'
    new['sample_key'] = new.member.map(lambda x: Path(x).name[:-4].rsplit('.', 1)[0])
    new['image_type'] = new.member.map(lambda x: Path(x).name[:-4].rsplit('.', 1)[1])
    parsed = [manifest_identity(s, m) for s, m in zip(new.source, new.member)]
    if [(p[1], p[2]) for p in parsed] != list(zip(new.source_id.astype(str), new.view)):
        raise ValueError('acquisition member/provider ID disagrees')
    old_ids = [identity(s, k, t) for s, k, t in zip(old.source, old.sample_key, old.image_type)]
    for table, ids in ((old, old_ids), (new, parsed)):
        table[['provider', 'provider_id', 'provider_view']] = pd.DataFrame(ids, index=table.index)
    frame = pd.concat([old, new], ignore_index=True, sort=False)
    for c in ('global_index', 'offset_data', 'size', 'E', 'U', 'C', 'invalid', 'place'):
        frame[c] = frame[c].astype('Int64')
    frame['historical_mask_eligible'] = frame.historical_mask_eligible.astype('boolean')
    frame['observation_id'] = frame_hash(frame, ['generation', 'source', 'member', 'archive_path'])
    if frame.observation_id.duplicated().any():
        raise ValueError('duplicate observation ID')
    frame['source_view_group'] = frame_hash(frame, ['provider', 'provider_id', 'provider_view'])
    frame['source_capture_group'] = frame_hash(frame, ['provider', 'provider_id'])
    frame['source_view_renditions'] = frame.groupby('source_view_group').observation_id.transform('size')
    frame['mask_status'] = np.where(frame.generation.eq('native_corpus'),
                                   'historical_requires_pixel_identity', 'pending_extraction')
    frame['pixel_status'] = 'not_verified'
    frame['teacher_status'] = 'not_ready'
    frame['coordinate_frame'] = 'EPSG:2056'
    # Missing metadata are never a default inside-the-frame verdict.
    e, n = frame.lv95_easting, frame.lv95_northing
    inside = (e.between(footprint['e_min'], footprint['e_max']) &
              n.between(footprint['n_min'], footprint['n_max']))
    frame['footprint_status'] = np.where(e.isna() | n.isna(), 'pending_archive_metadata',
                                        np.where(inside, 'inside', 'outside'))
    return frame.sort_values('observation_id').reset_index(drop=True)


def atomic_parquet(frame, path):
    path = Path(path)
    tmp = path.with_suffix('.tmp.parquet')
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def run(repo, out, raw_root):
    t0 = time.monotonic()
    acqroot = repo / 'v2_data/biel_acquisition_20260930'
    gp = repo / 'graph_pipeline'
    meta = gp / 'outputs_v2_7b/landscape_signal_index_20260923/metadata'
    led = gp / 'outputs_v2_vitl/attention_lane/scene_graph_campaign/ledger_U8E8.parquet'
    canon = gp / 'outputs_v2_7b/canonical_tar_index.parquet'
    inputs = [acqroot / n for n in ('footprint.json', 'held.parquet',
              'collection_manifest.parquet', 'collection_manifest_receipt.json')]
    inputs += [canon, led, Path(__file__), Path(__file__).with_name('common.py')]
    inputs += sorted(meta.glob('*.parquet'))
    # Hash only row groups that COULD intersect Biel, by Arrow statistics. Other
    # metadata files are not read by the selected scan or bound as dependencies.
    fp = json.loads((acqroot / 'footprint.json').read_text())
    filt = ((ds.field('lv95_easting') >= fp['e_min']) & (ds.field('lv95_easting') <= fp['e_max']) &
            (ds.field('lv95_northing') >= fp['n_min']) & (ds.field('lv95_northing') <= fp['n_max']))
    # All file hashes remain bound: fragment-level absence is also an input.
    binding = {'version': VERSION, 'raw_root': str(raw_root),
               'inputs': {str(p): sha(p) for p in inputs}}
    recpath = out / 'collection.json'
    if recpath.exists():
        rec = json.loads(recpath.read_text())
        if rec['binding'] != binding:
            raise ValueError('stale collection generation: choose a new output directory')
        if sha(out / 'candidates.parquet') != rec['output_sha256']:
            raise ValueError('candidate table changed')
        print('collection checkpoint verified', flush=True)
        return rec
    native = ds.dataset(meta, format='parquet').to_table(filter=filt).to_pandas()
    held = pd.read_parquet(acqroot / 'held.parquet')
    ledger = ds.dataset(led, format='parquet').to_table(
        filter=ds.field('global_index').isin(native.global_index.to_numpy())).to_pandas()
    acquisition = pd.read_parquet(acqroot / 'collection_manifest.parquet')
    reported = json.loads((acqroot / 'collection_manifest_receipt.json').read_text())
    if len(acquisition) != reported['rows'] or int(acquisition.eligible.sum()) != reported['eligible_total']:
        raise ValueError('acquisition receipt/count mismatch')
    frame = freeze_join(native, held, ledger, acquisition, pd.read_parquet(canon), raw_root, fp)
    atomic_parquet(frame, out / 'candidates.parquet')
    groups = frame.groupby(['generation', 'source'], sort=True)
    by_source = [dict(generation=g, source=s, candidates=len(f),
                     acquisition_eligible=int(f.acquisition_eligible.sum()),
                     historical_U8E8_eligible=int(f.historical_mask_eligible.fillna(False).sum()))
                 for (g, s), f in groups]
    counts = frame.groupby('source_view_group').generation.nunique()
    rec = dict(status='candidate_inventory_complete', binding=binding,
               output_sha256=sha(out / 'candidates.parquet'), candidates=len(frame),
               acquisition_eligible_renditions=int(frame.acquisition_eligible.sum()),
               source_view_groups=int(frame.source_view_group.nunique()),
               source_views_in_both_generations=int((counts > 1).sum()), by_source=by_source,
               pixel_deduplication='not_run', full_teacher_extraction='not_run',
               unique_training_population=None, pending_panoramax=reported.get('pending', {}).get('panoramax'),
               seconds=round(time.monotonic() - t0, 3))
    save_json(recpath, rec)
    print(json.dumps({k: v for k, v in rec.items() if k != 'binding'}, indent=2), flush=True)
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument('--raw-root', type=Path, default=Path('/media/jubooz/Data_1/biel_acquisition_20260930'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.repo.resolve(), a.out.resolve(), a.raw_root.resolve())
