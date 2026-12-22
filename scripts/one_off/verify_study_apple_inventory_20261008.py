#!/usr/bin/env python3
"""Independent exhaustive read-back of the Apple temporal-pair inventory.

Run in the inventory's bounded CPU lane after all packaging has completed.
This script changes no source/model files and writes one verification receipt.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/human_study_20261001/apple_2021_2026_20261008'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def endpoint(pano, build):
    assert isinstance(pano, str) and isinstance(build, str)
    assert pano.isdecimal() and build.isdecimal()
    return f'apple:{pano}:{build}'


def pairkey(before, after):
    return 'applepair:' + hashlib.sha256((before + '\n' + after).encode()).hexdigest()


def canonical_pano(x):
    if isinstance(x, str) and x.isascii() and x.isdecimal() and 0 < int(x) <= 18446744073709551615:
        return str(int(x))
    return x


def value(x):
    if x is None or x is pd.NA or x is pd.NaT:
        return None
    if isinstance(x, np.generic):
        return value(x.item())
    if isinstance(x, (list, tuple, np.ndarray)):
        return [value(v) for v in x]
    if isinstance(x, dict):
        return {k: value(v) for k, v in x.items()}
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def equal_columns(actual, expected, label):
    assert len(actual) == len(expected), label
    assert [value(x) for x in actual] == [value(x) for x in expected], label


def verify_source_pairs(out, source, pairs):
    indexed = pairs.set_index('pair_id', drop=False)
    parts = pd.read_parquet(out / 'source_parts.parquet').set_index('path')
    done = read_json(source / 'matching/DONE.json')
    discovered = sorted((source / 'matching/parts').glob('*.parquet'))
    assert len(discovered) == done['parts'] == len(parts)
    seen = set()
    rows = 0
    for number, path in enumerate(discovered):
        relative = str(path.relative_to(source))
        receipt = read_json(path.with_suffix('.json'))
        assert receipt['key'] == done['key']
        assert receipt['sha256'] == parts.loc[relative, 'sha256'] == sha(path)
        assert receipt['pairs'] == parts.loc[relative, 'rows']
        if not receipt['pairs']:
            assert pq.ParquetFile(path).metadata.num_rows == 0
            continue
        frame = pd.read_parquet(path)
        assert len(frame) == receipt['pairs']
        keys = [pairkey(endpoint(b, bb), endpoint(a, ab)) for b, bb, a, ab in zip(
            frame.before_pano_id, frame.before_build_id, frame.after_pano_id, frame.after_build_id)]
        assert not seen.intersection(keys), 'Duplicate original pair identity'
        assert len(set(keys)) == len(keys)
        seen.update(keys)
        assert set(keys).issubset(indexed.index)
        output = indexed.loc[keys]
        assert output.source_match_part.eq(relative).all()
        for column in frame:
            equal_columns(output[column], frame[column], relative + ':' + column)
        rows += len(frame)
        if number % 2000 == 0:
            print(f'Independent source comparison: {number + 1} parts', flush=True)
    assert rows == done['pair_rows'] == len(pairs)
    assert seen == set(pairs.pair_id)
    return dict(parts=len(discovered), pairs=rows, original_pair_fields_exact=True)


def verify_sqlite(out, mapping):
    con = sqlite3.connect(f'file:{out / "inventory.sqlite"}?mode=ro', uri=True)
    try:
        assert con.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
        total_values = total_rows = uint64_columns = sql_tables = 0
        empty_diagnostics = []
        for item in mapping:
            path = out / item['parquet']
            assert sha(path) == item['sha256'], item['parquet']
            pf = pq.ParquetFile(path)
            name = item['sqlite_table']
            if name is None:
                assert item['rows'] == pf.metadata.num_rows == 0
                assert item['columns'] == len(pf.schema_arrow) == 0
                assert item.get('sqlite_omission_reason'), 'Missing explicit zero-column diagnostic reason'
                assert item.get('sqlite_decimal_text_columns', []) == []
                empty_diagnostics.append(item['parquet'])
                continue
            assert name.replace('_', '').isalnum(), name
            sql_tables += 1
            types = {r[1]: r[2].upper() for r in con.execute(f'PRAGMA table_info("{name}")')}
            assert list(types) == pf.schema_arrow.names, name
            assert con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] == pf.metadata.num_rows == item['rows']
            for field in pf.schema_arrow:
                if pa.types.is_uint64(field.type):
                    assert types[field.name] == 'TEXT', f'{name}.{field.name}: uint64 must use exact TEXT'
                    uint64_columns += 1
                if field.name in {'pano_id', 'build_id', 'before_pano_id', 'before_build_id', 'after_pano_id', 'after_build_id'}:
                    assert types[field.name] == 'TEXT', f'{name}.{field.name}: provider ID must use TEXT'
            cursor = con.execute(f'SELECT * FROM "{name}" ORDER BY rowid')
            row_count = 0
            for batch in pf.iter_batches(batch_size=10000):
                sql = cursor.fetchmany(len(batch))
                assert len(sql) == len(batch)
                for j, field in enumerate(batch.schema):
                    expected = batch.column(j).to_pylist()
                    actual = [r[j] for r in sql]
                    if pa.types.is_uint64(field.type):
                        expected = [None if x is None else str(x) for x in expected]
                    elif pa.types.is_list(field.type) or pa.types.is_large_list(field.type) or pa.types.is_struct(field.type):
                        actual = [None if x is None else json.loads(x) for x in actual]
                    elif pa.types.is_timestamp(field.type) or pa.types.is_date(field.type):
                        expected = [None if x is None else pd.Timestamp(x).isoformat() for x in expected]
                        actual = [None if x is None else pd.Timestamp(x).isoformat() for x in actual]
                    equal_columns(actual, expected, f'SQLite lossless read-back: {name}.{field.name}')
                row_count += len(batch)
                total_values += len(batch) * len(batch.schema)
            assert row_count == item['rows'] and cursor.fetchone() is None
            total_rows += row_count
            print(f'Independent SQLite read-back: {name}, {row_count:,} rows', flush=True)
        fk_queries = {
            'pair_before': 'SELECT count(*) FROM pairs p LEFT JOIN panoramas e ON p.before_endpoint_id=e.endpoint_id WHERE e.endpoint_id IS NULL',
            'pair_after': 'SELECT count(*) FROM pairs p LEFT JOIN panoramas e ON p.after_endpoint_id=e.endpoint_id WHERE e.endpoint_id IS NULL',
            'bridge_pair': 'SELECT count(*) FROM pair_buildings b LEFT JOIN pairs p USING(pair_id) WHERE p.pair_id IS NULL',
            'bridge_building': 'SELECT count(*) FROM pair_buildings b LEFT JOIN buildings e USING(EGID) WHERE e.EGID IS NULL',
            'entrance_building': 'SELECT count(*) FROM entrances a LEFT JOIN buildings b USING(EGID) WHERE b.EGID IS NULL',
            'link_endpoint': 'SELECT count(*) FROM endpoint_corpus_links l LEFT JOIN panoramas e USING(endpoint_id) WHERE e.endpoint_id IS NULL',
            'link_capture': 'SELECT count(*) FROM endpoint_corpus_links l LEFT JOIN corpus_captures c USING(capture_id) WHERE l.capture_id IS NOT NULL AND c.capture_id IS NULL',
            'frame_capture': 'SELECT count(*) FROM corpus_frames f LEFT JOIN corpus_captures c USING(capture_id) WHERE c.capture_id IS NULL',
            'pair_readiness': 'SELECT count(*) FROM pairs p LEFT JOIN pair_readiness r USING(pair_id) WHERE r.pair_id IS NULL',
        }
        for name, query in fk_queries.items():
            assert con.execute(query).fetchone()[0] == 0, name
        return dict(tables=sql_tables, catalog_artifacts=len(mapping),
                    retained_zero_by_zero_parquet_diagnostics=empty_diagnostics,
                    rows=total_rows, values=total_values,
                    exact_uint64_text_columns=uint64_columns, foreign_keys=list(fk_queries), integrity_check='ok')
    finally:
        con.close()


def verify(out, source=SOURCE):
    out, source = Path(out).resolve(), Path(source).resolve()
    summary = read_json(out / 'SUMMARY.json')
    inventory = read_json(out / 'inventory_receipt.json')
    assert summary['inventory'] == inventory
    # Collection and packaging have distinct implementations. The accepted
    # collection source is preserved even when later packaging code changes.
    collector = out / 'code_snapshot/collector_at_run.py'
    assert sha(collector) == inventory['binding']['implementation_sha256']
    packager = Path(__file__).with_name('inventory_study_apple_pairs_20261008.py')
    assert sha(packager) == summary['packaging_implementation_sha256']
    assert sha(ROOT / 'v2/human_study_pair_inventory_20261008.md') == inventory['binding']['registration_sha256']
    for name, expected in inventory['binding'].items():
        if not name.endswith('_sha256'):
            assert sha(source / name) == expected, 'Accepted collection source changed: ' + name
    assert summary['sqlite_sha256'] == sha(out / 'inventory.sqlite')
    for name, record in inventory['outputs'].items():
        assert sha(out / name) == record['sha256'], name
    pairs = pd.read_parquet(out / 'pairs.parquet')
    panos = pd.read_parquet(out / 'panoramas.parquet')
    bridge = pd.read_parquet(out / 'pair_buildings.parquet')
    buildings = pd.read_parquet(out / 'buildings.parquet')
    assert pairs.pair_id.is_unique and panos.endpoint_id.is_unique and buildings.EGID.is_unique
    assert not bridge.duplicated(['pair_id', 'EGID']).any()
    assert len(pairs) == inventory['pairs'] == 157591
    assert len(panos) == inventory['endpoints'] and len(bridge) == inventory['building_associations']
    assert bridge.EGID.nunique() == inventory['matched_buildings'] == 5083
    assert len(buildings) == inventory['all_interval_buildings'] == 68108
    assert buildings.GBAUJ.between(2022, 2025).all()
    assert not pairs.study_selected.any() and summary['selected_pairs'] == 0
    for p in panos.itertuples():
        assert p.endpoint_id == endpoint(p.pano_id, p.build_id)
    assert set(panos.endpoint_id) == set(pairs.before_endpoint_id) | set(pairs.after_endpoint_id)
    index = panos.set_index('endpoint_id')
    for prefix, year in [('before', 2021), ('after', 2026)]:
        ends = index.loc[pairs[prefix + '_endpoint_id']]
        assert ends.year.eq(year).all()
        for column in ['pano_id', 'build_id', 'date', 'e', 'n', 'lat', 'lon', 'camera_type']:
            equal_columns(ends[column], pairs[prefix + '_' + column], prefix + '_' + column)
    distance = np.hypot(pairs.before_e - pairs.after_e, pairs.before_n - pairs.after_n)
    assert (distance <= 10 + 1e-7).all()
    assert np.allclose(distance, pairs.separation_m, atol=1e-7, rtol=0)
    times = (pd.to_datetime(pairs.after_date, format='ISO8601', utc=True) -
             pd.to_datetime(pairs.before_date, format='ISO8601', utc=True)).dt.total_seconds() / 86400
    assert np.allclose(times, pairs.capture_interval_days, atol=1e-9, rtol=0)
    counts = bridge.groupby('pair_id').size()
    assert np.array_equal(pairs.pair_id.map(counts), pairs.building_count)
    associations = bridge.merge(pairs[['pair_id', 'before_e', 'before_n', 'after_e', 'after_n']],
                                 on='pair_id', validate='many_to_one').merge(
        buildings[['EGID', 'GKODE', 'GKODN', 'query_eligible']], on='EGID', validate='many_to_one')
    assert associations.query_eligible.all()
    for prefix in ['before', 'after']:
        dist = np.hypot(associations[prefix + '_e'] - associations.GKODE,
                        associations[prefix + '_n'] - associations.GKODN)
        assert np.allclose(dist, associations['building_distance_' + prefix + '_m'], atol=1e-7, rtol=0)
        assert (dist <= 100 + 1e-7).all()
    for source_name, result_name, key in [('inventory/buildings.parquet', 'buildings.parquet', 'EGID'),
                                          ('inventory/entrances.parquet', 'entrances.parquet', None)]:
        original = pd.read_parquet(source / source_name)
        result = pd.read_parquet(out / result_name)
        assert len(original) == len(result)
        if key:
            result = result.set_index(key, drop=False).loc[original[key]]
        for col in original:
            equal_columns(result[col], original[col], source_name + ':' + col)
    source_checks = verify_source_pairs(out, source, pairs)

    model = read_json(out / 'model_join_receipt.json')
    assert summary['model'] == model
    for name, rec in model['outputs'].items():
        assert sha(out / name) == rec['sha256']
    links = pd.read_parquet(out / 'endpoint_corpus_links.parquet')
    caps = pd.read_parquet(out / 'corpus_captures.parquet')
    frames = pd.read_parquet(out / 'corpus_frames.parquet')
    assert set(links.endpoint_id) == set(panos.endpoint_id) and links.endpoint_id.is_unique
    assert caps.capture_id.is_unique and caps.capture_key.is_unique and frames.global_index.is_unique
    assert not links.build_revision_verified.any() and not links.pixel_identity_verified.any()
    assert links.capture_id.notna().equals(links.corpus_parent_matched)
    assert set(links.capture_id.dropna().astype(int)) == set(caps.capture_id) == set(frames.capture_id)
    parent = links.pano_id.map(lambda x: 'apple:' + canonical_pano(x))
    assert parent.equals(links.capture_key)
    matched = links[links.corpus_parent_matched]
    cap_lookup = caps.set_index('capture_id')
    assert matched.capture_id.map(cap_lookup.capture_key).equals(matched.capture_key)
    expected_counts = frames.groupby('capture_id').size()
    assert np.array_equal(caps.capture_id.map(expected_counts), caps.n_rows)
    assert frames.source.eq('apple').all() and frames.source_code.eq(3).all()
    manifest = Path(model['binding']['manifest']['path'])
    assert sha(manifest) == model['binding']['manifest']['sha256']
    # Independent whole-Apple source check proves no held parent frames were omitted.
    raw = pq.read_table(manifest, columns=['global_index', 'source', 'pano_id', 'image_uid'],
                        filters=[('source', '=', 'apple')]).to_pandas()
    raw['parent'] = raw.pano_id.map(canonical_pano)
    raw = raw[raw.parent.isin(set(links.pano_id.map(canonical_pano)))]
    assert set(raw.global_index) == set(frames.global_index)
    check = raw.set_index('global_index').loc[frames.global_index]
    equal_columns(check.image_uid, frames.image_uid, 'Model manifest image UIDs')
    for k in ['rows', 'captures', 'model_inputs', 'model_release_snapshot']:
        bound = model['binding'][k]
        assert sha(bound['path']) == bound['sha256'], k
    processing = pd.read_parquet(out / 'endpoint_processing_inventory.parquet')
    readiness = pd.read_parquet(out / 'pair_readiness.parquet')
    assert set(processing.endpoint_id) == set(panos.endpoint_id) and processing.endpoint_id.is_unique
    assert set(readiness.pair_id) == set(pairs.pair_id) and readiness.pair_id.is_unique
    assert not readiness.qualified_temporal_visual_scores_available.any() and not readiness.study_selected.any()
    assert processing.canonical_environment_join_available.equals(processing.capture_id.notna())
    assert processing.new_coordinate_environment_derivation_required.equals(~processing.capture_id.notna())

    env = read_json(out / 'environment_receipt.json')
    assert env == summary['environment']
    assert env['exact_linked_canonical_captures'] == len(caps)
    assert not env['historical_environment_reconstructed'] and not env['nearest_coordinate_substitution']
    assert sorted(env['radii']) == [512, 1024, 2048]
    registry = read_json(out / 'environment/FIELDS.json')
    required_sql_products = set()
    for rec in [env['inputs'], env['data_dictionary'], *env['provenance'], *env['survey_context_references']]:
        assert sha(out / rec['path']) == rec['sha256']
    product_count = 0
    for product in env['products']:
        receipt = read_json(out / product['receipt']['path'])
        assert sha(out / product['receipt']['path']) == product['receipt']['sha256']
        consolidated = product['consolidated_output']
        assert consolidated == receipt['consolidated_output']
        required_sql_products.add(consolidated['path'])
        assert sha(out / consolidated['path']) == consolidated['sha256']
        combined = pd.read_parquet(out / consolidated['path']).set_index('capture_id', drop=False)
        assert combined.index.is_unique and set(combined.index) == set(caps.capture_id)
        owned = {name for name, entry in registry.items() if entry['source'] == receipt['binding']['source']}
        assert owned.issubset(combined.columns)
        seen = set()
        for part in product['outputs']:
            path = out / part['path']
            assert sha(path) == part['sha256']
            f = pd.read_parquet(path)
            assert not seen.intersection(f.capture_id) and f.capture_id.is_unique
            seen.update(f.capture_id)
            expected = cap_lookup.loc[f.capture_id]
            for col in ['capture_e', 'capture_n']:
                if col in f:
                    assert np.array_equal(f[col], expected[col])
            if 'radius_m' in f:
                assert f.radius_m.eq(receipt['binding']['radius_m']).all()
            block = combined.loc[f.capture_id]
            for column in f:
                equal_columns(block[column], f[column], product['source'] + ':consolidated:' + column)
            for column in owned - set(f.columns):
                if registry[column]['missing_field_value'].startswith('zero'):
                    assert block[column].eq(0).all(), product['source'] + ':' + column
                else:
                    assert block[column].isna().all(), product['source'] + ':' + column
        assert seen == set(caps.capture_id)
        product_count += 1
    assets = pd.read_parquet(out / 'local_assets.parquet')
    assert set(assets.endpoint_id).issubset(set(panos.endpoint_id))
    for path, group in assets.groupby('path'):
        assert group.sha256.nunique() == 1 and sha(path) == group.sha256.iloc[0]
        for item in group.itertuples():
            receipt = read_json(item.source_receipt)
            base = Path(item.source_receipt).parents[2]
            matches = [im for im in receipt['source_images'] if endpoint(str(im['pano_id']), str(im['build_id'])) == item.endpoint_id
                       and im['face'] == item.face and str((base / im[item.kind + '_path']).resolve()) == item.path]
            assert matches and all(im[item.kind + '_sha256'] == item.sha256 for im in matches)
    raw_faces = assets[assets.kind.eq('raw')].groupby('endpoint_id').face.nunique()
    assert np.array_equal(panos.endpoint_id.map(raw_faces).fillna(0), panos.verified_local_raw_face_count)
    for p in pd.read_parquet(out / 'inspection_links.parquet').contact_sheet:
        assert Path(p).is_file()
    mapping = read_json(out / 'tables.json')
    assert mapping == summary['tables']
    assert required_sql_products.issubset({row['parquet'] for row in mapping if row['sqlite_table'] is not None}), 'An environmental product is absent from SQLite'
    sql_checks = verify_sqlite(out, mapping)
    receipt = dict(passed=True, verified_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                   verifier_sha256=sha(__file__), source_inventory=source_checks,
                   geometry=dict(pair_max_separation_m=float(distance.max()), all_shared_buildings_within100m=True),
                   endpoint_identity_count=len(panos), bridge_associations=len(bridge),
                   corpus=dict(captures=len(caps), frames=len(frames), every_parent_match_checked_against_manifest=True),
                   environmental_products=product_count, assets=len(assets), sqlite=sql_checks,
                   selected_pairs=0, source_and_model_values_unchanged=True,
                   summary_sha256=sha(out / 'SUMMARY.json'), sqlite_sha256=sha(out / 'inventory.sqlite'),
                   tables_sha256=sha(out / 'tables.json'))
    target = out / 'INDEPENDENT_VERIFICATION.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(receipt, indent=2) + '\n')
    temporary.replace(target)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=SOURCE / 'pair_inventory_v1')
    parser.add_argument('--source', type=Path, default=SOURCE)
    args = parser.parse_args()
    print(json.dumps(verify(args.out, args.source), indent=2))
