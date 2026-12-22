#!/usr/bin/env python3
"""Exact Apple parent-identity links for the exhaustive temporal-pair inventory.

CPU only. Run through the inventory's memory-gated supervisor. A held Apple
panorama parent does not certify its downloaded build revision or pixel identity.
No scores, nearest-image substitutions, or photographic eligibility are inferred.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from prepare_landscape_capture_metadata import parse_ids

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
MANIFEST = ROOT / 'graph_pipeline/outputs_v2_vitl/manifest.parquet'
ROWS = MODEL / 'rows.parquet'
CAPTURES = MODEL / 'captures_partition.parquet'
OUTPUTS = ['corpus_captures.parquet', 'corpus_frames.parquet', 'endpoint_corpus_links.parquet']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ident(path):
    path = Path(path)
    s = path.stat()
    return dict(path=str(path), resolved_path=str(path.resolve()), bytes=s.st_size,
                mtime_ns=s.st_mtime_ns, sha256=sha(path))


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def save(path, frame):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_parquet(temp, index=False, compression='zstd')
    temp.replace(path)


def canonical_ids(values):
    """Same exact uint64 parser as the model, retaining invalid raw text."""
    values = pc.cast(values, pa.large_string())
    ids, valid = parse_ids(values)
    return pc.if_else(valid, pc.cast(ids, pa.large_string()), values)


def candidate_groups(file, column, low, high=None):
    """Only skip a row group when its recorded bounds prove exclusion."""
    high = low if high is None else high
    index = file.schema_arrow.get_field_index(column)
    result = []
    for group in range(file.num_row_groups):
        s = file.metadata.row_group(group).column(index).statistics
        if s is None or not s.has_min_max or (s.min <= high and s.max >= low):
            result.append(group)
    return result


def table_batches(path, groups):
    return pq.ParquetFile(path).iter_batches(batch_size=65536, row_groups=groups, use_threads=False)


def concat_or_empty(parts, schema):
    return pa.concat_tables(parts).to_pandas() if parts else pa.Table.from_batches([], schema=schema).to_pandas()


def release_snapshot(out):
    """Preserve this generation's observation time rather than track a live job."""
    path = out / 'model_release_snapshot.json'
    if not path.exists():
        files = {}
        for relative in ['continuation_status.json', 'release/freeze.json', 'release/scores.json',
                         'release/places/places.json']:
            source = RELEASE / relative
            if source.exists():
                raw = source.read_bytes()
                files[relative] = dict(path=str(source), sha256=hashlib.sha256(raw).hexdigest(),
                                       contents=json.loads(raw))
            else:
                files[relative] = dict(path=str(source), exists=False)
        dump(path, dict(observed_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        release_root=str(RELEASE), files=files,
                        values_imported=False,
                        meaning='Read-only status snapshot; not release qualification or a score artifact.'))
    return ident(path)


def endpoint_links(endpoints, captures, frames):
    c = captures.set_index('capture_key', drop=False)
    grouped = {k: d for k, d in frames.groupby('capture_id', sort=False)}
    result = []
    for q in endpoints.itertuples(index=False):
        row = dict(endpoint_id=q.endpoint_id, pano_id=q.pano_id, build_id=q.build_id,
                   provider='apple', capture_key=q.capture_key,
                   corpus_parent_matched=q.capture_key in c.index,
                   build_revision_verified=False, pixel_identity_verified=False,
                   capture_id=None, held_frame_rows=0, held_distinct_image_uids=0,
                   held_canonical_frames=0, held_canonical_supported_frames=0,
                   held_capture_supported=None, held_capture_year=None,
                   endpoint_to_canonical_m=None, endpoint_to_raw_m=None,
                   held_manifest_distinct_dates=0, held_manifest_valid_date_rows=0,
                   exact_timestamp_match_any=None, capture_day_match_any=None,
                   capture_year_match_any=None, manifest_timestamp_conflict=None,
                   identity_status='not_in_frozen_corpus',
                   model_values_status='requires_pixels_processing_and_out_of_corpus_scoring')
        if row['corpus_parent_matched']:
            cap = c.loc[q.capture_key]
            cid = int(cap.capture_id)
            f = grouped[cid]
            dates = pd.to_datetime(f.capture_date, utc=True, errors='coerce', format='mixed')
            valid = dates.notna()
            endpoint_date = pd.to_datetime(q.date, utc=True)
            row.update(capture_id=cid, held_frame_rows=len(f),
                       held_distinct_image_uids=int(f.image_uid.nunique()),
                       held_canonical_frames=int(f.row_role.eq(0).sum()),
                       held_canonical_supported_frames=int((f.row_role.eq(0) & f.n_usable.gt(0)).sum()),
                       held_capture_supported=bool(cap.capture_supported), held_capture_year=int(cap.year),
                       endpoint_to_canonical_m=float(np.hypot(q.e-cap.capture_e, q.n-cap.capture_n)),
                       endpoint_to_raw_m=float(np.hypot(q.e-cap.raw_e, q.n-cap.raw_n)),
                       held_manifest_distinct_dates=int(f.capture_date.nunique(dropna=True)),
                       held_manifest_valid_date_rows=int(valid.sum()),
                       identity_status='provider_panorama_parent_match_build_unverified',
                       model_values_status=('awaiting_qualified_release' if cap.capture_supported
                                            else 'held_capture_has_no_supported_views'))
            if valid.any():
                parsed = dates[valid]
                row.update(exact_timestamp_match_any=bool(parsed.eq(endpoint_date).any()),
                           capture_day_match_any=bool(parsed.dt.floor('D').eq(endpoint_date.floor('D')).any()),
                           capture_year_match_any=bool(parsed.dt.year.eq(q.year).any()),
                           manifest_timestamp_conflict=bool(parsed.ne(endpoint_date).any()))
        for k, v in list(row.items()):
            if isinstance(v, float) and not np.isfinite(v):
                row[k] = None
        result.append(row)
    output = pd.DataFrame(result)
    output['capture_id'] = output.capture_id.astype('Int64')
    output['held_capture_year'] = output.held_capture_year.astype('Int16')
    for key in ['held_capture_supported', 'exact_timestamp_match_any', 'capture_day_match_any',
                'capture_year_match_any', 'manifest_timestamp_conflict']:
        output[key] = output[key].astype('boolean')
    return output


def build(out: Path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source_inputs = json.loads((MODEL / 'inputs.json').read_text())
    binding = dict(script=ident(__file__), parser=ident(Path(__file__).with_name('prepare_landscape_capture_metadata.py')),
                   panoramas=ident(out / 'panoramas.parquet'), manifest=ident(MANIFEST),
                   rows=ident(ROWS), captures=ident(CAPTURES), model_inputs=ident(MODEL / 'inputs.json'),
                   model_release_snapshot=release_snapshot(out), join='apple canonical decimal panorama parent; no build-id assertion')
    assert binding['manifest']['sha256'] == source_inputs['manifest']['sha256'], 'Model manifest hash mismatch'
    receipt_path = out / 'model_join_receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        assert receipt['binding'] == binding, 'Model join inputs changed; use a new inventory generation'
        assert all(sha(out / name) == value['sha256'] for name, value in receipt['outputs'].items()), 'Model join output changed'
        return receipt
    binding_path = out / 'model_join_binding.json'
    if binding_path.exists():
        assert json.loads(binding_path.read_text()) == binding, 'Unfinished model join inputs changed'
    else:
        dump(binding_path, binding)

    endpoints = pd.read_parquet(out / 'panoramas.parquet',
                                columns=['endpoint_id', 'pano_id', 'build_id', 'date', 'e', 'n', 'year'])
    assert endpoints.endpoint_id.is_unique
    assert endpoints[['pano_id', 'build_id']].notna().all().all()
    assert not endpoints.duplicated(['pano_id', 'build_id']).any()
    ep_ids = canonical_ids(pa.array(endpoints.pano_id, type=pa.large_string())).to_pylist()
    endpoints['capture_key'] = ['apple:' + v for v in ep_ids]
    target_ids = pa.array(sorted(set(ep_ids)), type=pa.large_string())
    target_keys = pa.array(sorted(set(endpoints.capture_key)), type=pa.string())

    mf = pq.ParquetFile(MANIFEST)
    manifest_groups = candidate_groups(mf, 'source', 'apple')
    parts = []
    for batch in table_batches(MANIFEST, manifest_groups):
        table = pa.Table.from_batches([batch])
        table = table.filter(pc.equal(table['source'], 'apple'))
        canonical = canonical_ids(table['pano_id'])
        table = table.append_column('canonical_pano_id', canonical)
        table = table.filter(pc.is_in(canonical, value_set=target_ids))
        if len(table):
            parts.append(table)
    schema = mf.schema_arrow.append(pa.field('canonical_pano_id', pa.large_string()))
    frames = concat_or_empty(parts, schema)
    assert frames.global_index.is_unique

    rf = pq.ParquetFile(ROWS)
    row_groups = candidate_groups(rf, 'source_code', 3)
    target_rows = pa.array(frames.global_index, type=pa.int64())
    parts = []
    for batch in table_batches(ROWS, row_groups):
        table = pa.Table.from_batches([batch])
        table = table.filter(pc.is_in(table['global_index'], value_set=target_rows))
        if len(table):
            parts.append(table)
    ledger = concat_or_empty(parts, rf.schema_arrow)
    assert ledger.global_index.is_unique and set(ledger.global_index) == set(frames.global_index)
    assert ledger.source_code.eq(3).all()
    frames = frames.merge(ledger, on='global_index', how='left', validate='one_to_one')

    cf = pq.ParquetFile(CAPTURES)
    capture_groups = candidate_groups(cf, 'capture_key', min(endpoints.capture_key), max(endpoints.capture_key))
    parts = []
    for batch in table_batches(CAPTURES, capture_groups):
        table = pa.Table.from_batches([batch])
        table = table.filter(pc.is_in(table['capture_key'], value_set=target_keys))
        if len(table):
            parts.append(table)
    captures = concat_or_empty(parts, cf.schema_arrow).sort_values('capture_id').reset_index(drop=True)
    assert captures.capture_id.is_unique and captures.capture_key.is_unique
    assert captures.source_code.eq(3).all()
    assert set(captures.capture_id) == set(frames.capture_id), 'Capture/frame identity population mismatch'
    lookup = captures.set_index('capture_id').capture_key
    assert frames.capture_id.map(lookup).eq('apple:' + frames.canonical_pano_id).all()
    frame_counts = frames.groupby('capture_id').size()
    assert np.array_equal(captures.capture_id.map(frame_counts).to_numpy(), captures.n_rows.to_numpy())
    canonical_counts = frames[frames.row_role.eq(0)].groupby('capture_id').size()
    supported_counts = frames[frames.row_role.eq(0) & frames.n_usable.gt(0)].groupby('capture_id').size()
    assert np.array_equal(captures.capture_id.map(canonical_counts).fillna(0), captures.n_canonical_views)
    assert np.array_equal(captures.capture_id.map(supported_counts).fillna(0), captures.n_supported_views)
    frames = frames.sort_values('global_index').reset_index(drop=True)
    links = endpoint_links(endpoints, captures, frames)
    assert len(links) == len(endpoints) and links.endpoint_id.is_unique
    assert set(links.capture_id.dropna().astype(int)) == set(captures.capture_id)
    for name, frame in zip(OUTPUTS, [captures, frames, links]):
        save(out / name, frame)
    receipt = dict(binding=binding, outputs={name: ident(out / name) for name in OUTPUTS},
                   counts=dict(endpoints=len(endpoints), matched_endpoints=int(links.corpus_parent_matched.sum()),
                               unmatched_endpoints=int((~links.corpus_parent_matched).sum()),
                               distinct_held_captures=len(captures), held_frame_rows=len(frames),
                               held_supported_captures=int(captures.capture_supported.sum()),
                               timestamp_conflict_endpoints=int(links.manifest_timestamp_conflict.fillna(False).sum()),
                               exact_timestamp_match_endpoints=int(links.exact_timestamp_match_any.fillna(False).sum()),
                               endpoint_statuses=links.identity_status.value_counts().to_dict(),
                               matched_by_year={str(k): int(v) for k, v in endpoints.loc[links.corpus_parent_matched].groupby('year').size().items()}),
                   checked_row_groups=dict(manifest=manifest_groups, rows=row_groups, captures=capture_groups),
                   checks=dict(all_endpoint_identities_retained=True, exact_capture_frame_keys=True,
                               manifest_hash_matches_model=True, all_capture_frame_counts_match_model=True,
                               canonical_and_supported_view_counts_match_model=True,
                               no_build_revision_or_pixel_identity_claim=True),
                   scope='All exact Apple parent matches, including unsupported captures and duplicate exports; no scores imported.',
                   model_interface=dict(release_root=str(RELEASE), freeze='release/freeze.json',
                                        view_and_capture_scores='release/scores.json', places='release/places/places.json',
                                        view_key='global_index', capture_key='capture_id',
                                        new_endpoint_requirement='New pixels need the frozen crop/exterior-mask/ViT-L/atom pipeline and qualified instrument scoring.'),
                   limitations=['Held manifest has no Apple build_id. Parent matches do not prove revision or byte identity.',
                                'Coordinates and dates are diagnostics, never nearest-capture identity substitutions.',
                                'Unmatched endpoints are absent from this frozen corpus, not evidence of provider pixel unavailability.',
                                'Image UID is recipe-and-identity derived, not a content hash.',
                                'The model release snapshot is an observation, not an attestation of scientific readiness.'])
    dump(receipt_path, receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out)['counts'], indent=2))
