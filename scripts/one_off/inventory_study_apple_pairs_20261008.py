#!/usr/bin/env python3
"""Complete, identity-preserving Apple temporal-pair inventory; CPU only."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / 'outputs/human_study_20261001/apple_2021_2026_20261008'
DEFAULT_OUT = SOURCE / 'pair_inventory_v1'
SPEC = REPO / 'v2/human_study_pair_inventory_20261008.md'
ENDPOINT_FIELDS = ['pano_id', 'build_id', 'lat', 'lon', 'e', 'n', 'date', 'year',
                   'month', 'camera_type', 'heading_rad', 'pitch_rad', 'roll_rad', 'tile_x', 'tile_y']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def plain(x):
    if isinstance(x, (np.ndarray, list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if x is pd.NA or x is pd.NaT:
        return None
    return x


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(plain(obj), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def save(out, name, frame):
    p = out / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp.parquet')
    frame.to_parquet(tmp, index=False, compression='zstd')
    tmp.replace(p)
    return dict(rows=len(frame), columns=len(frame.columns), sha256=sha(p))


def endpoint_id(pano, build):
    assert isinstance(pano, str) and pano.isdecimal(), repr(pano)
    assert isinstance(build, str) and build.isdecimal(), repr(build)
    return f'apple:{pano}:{build}'


def pair_id(before, after):
    return 'applepair:' + hashlib.sha256((before + '\n' + after).encode()).hexdigest()


def stage_binding():
    inputs = ['matching/DONE.json', 'matching/binding.json', 'inventory/DONE.json',
              'inventory/buildings.parquet', 'inventory/entrances.parquet',
              'matching/building_coverage.parquet', 'coverage/DONE.json', 'SUMMARY.json']
    b = {name: sha(SOURCE / name) for name in inputs}
    b['implementation_sha256'] = sha(__file__)
    b['registration_sha256'] = sha(SPEC)
    return b


def collect(out):
    out.mkdir(parents=True, exist_ok=True)
    binding = stage_binding()
    done = out / 'inventory_receipt.json'
    if done.exists():
        old = json.loads(done.read_text())
        assert old['binding'] == binding, 'Changed inputs/code require a new inventory generation'
        for name, record in old['outputs'].items():
            assert sha(out / name) == record['sha256'], name
        print('Inventory checkpoint verified', flush=True)
        return
    source_done = json.loads((SOURCE / 'matching/DONE.json').read_text())
    chunks, source_parts = [], []
    for i, p in enumerate(sorted((SOURCE / 'matching/parts').glob('*.parquet'))):
        r = json.loads(p.with_suffix('.json').read_text())
        assert r['key'] == source_done['key']
        assert sha(p) == r['sha256'], str(p)
        source_parts.append(dict(path=str(p.relative_to(SOURCE)), rows=r['pairs'], sha256=r['sha256']))
        if r['pairs']:
            d = pd.read_parquet(p)
            assert len(d) == r['pairs']
            d['source_match_part'] = str(p.relative_to(SOURCE))
            chunks.append(d)
        if i % 2000 == 0:
            print(f'Checked matching part {i + 1}', flush=True)
    pairs = pd.concat(chunks, ignore_index=True)
    assert len(source_parts) == source_done['parts']
    assert len(pairs) == source_done['pair_rows']
    for prefix in ('before', 'after'):
        pairs[prefix + '_endpoint_id'] = [endpoint_id(p, b) for p, b in zip(
            pairs[prefix + '_pano_id'], pairs[prefix + '_build_id'])]
    pairs['pair_id'] = [pair_id(b, a) for b, a in zip(pairs.before_endpoint_id, pairs.after_endpoint_id)]
    assert pairs.pair_id.is_unique
    assert pairs.before_year.eq(2021).all() and pairs.after_year.eq(2026).all()
    distance = np.hypot(pairs.before_e - pairs.after_e, pairs.before_n - pairs.after_n)
    assert np.allclose(distance, pairs.separation_m, rtol=0, atol=1e-7)
    assert distance.le(10 + 1e-7).all()
    pairs['capture_interval_days'] = (pd.to_datetime(pairs.after_date, format='ISO8601', utc=True) - pd.to_datetime(pairs.before_date, format='ISO8601', utc=True)).dt.total_seconds() / 86400
    assert pairs.capture_interval_days.gt(0).all()
    pairs['month_offset_circular'] = np.minimum(abs(pairs.before_month - pairs.after_month), 12 - abs(pairs.before_month - pairs.after_month))
    pairs['heading_difference_rad'] = np.arctan2(np.sin(pairs.after_heading_rad - pairs.before_heading_rad), np.cos(pairs.after_heading_rad - pairs.before_heading_rad))
    pairs['study_selected'] = False

    endpoints = []
    for prefix in ('before', 'after'):
        ren = {prefix + '_' + c: c for c in ENDPOINT_FIELDS + ['endpoint_id']}
        endpoints.append(pairs[list(ren)].rename(columns=ren).drop_duplicates())
    panos = pd.concat(endpoints, ignore_index=True).drop_duplicates()
    assert panos.endpoint_id.is_unique, 'Provider identity has contradictory metadata'
    panos['provider'] = 'apple'
    panos['source_parsed_tile'] = [f'coverage/parsed/{x}_{y}.parquet' for x, y in zip(panos.tile_x, panos.tile_y)]
    panos['source_raw_tile'] = [f'coverage/raw/{x}_{y}.pb.gz' for x, y in zip(panos.tile_x, panos.tile_y)]
    panos['source_root'] = str(SOURCE.resolve())
    panos['source_query_receipts'] = str((SOURCE / 'coverage/receipts.jsonl').resolve())
    panos = panos.sort_values('endpoint_id').reset_index(drop=True)

    all_buildings = pd.read_parquet(SOURCE / 'inventory/buildings.parquet')
    coverage = pd.read_parquet(SOURCE / 'matching/building_coverage.parquet')
    flags = ['apple_2021_within100m', 'apple_2026_within100m', 'matched_pair_within10m']
    all_buildings = all_buildings.merge(coverage[['EGID'] + flags], on='EGID', how='left', validate='one_to_one')
    entrances = pd.read_parquet(SOURCE / 'inventory/entrances.parquet')
    entrances['address'] = entrances.STRNAME.fillna('') + ' ' + entrances.DEINR.fillna('') + ', ' + entrances.DPLZ4.fillna('') + ' ' + entrances.DPLZNAME.fillna('')
    addresses = entrances.groupby('EGID').address.agg(lambda s: ' / '.join(dict.fromkeys(s)))
    all_buildings['registered_addresses'] = all_buildings.EGID.map(addresses)
    assert all_buildings.EGID.is_unique and all_buildings.GBAUJ.between(2022, 2025).all()
    bridge = pairs[['pair_id', 'egids', 'before_e', 'before_n', 'after_e', 'after_n']].explode('egids').rename(columns={'egids': 'EGID'})
    bridge['EGID'] = bridge.EGID.astype('int64')
    bridge = bridge.merge(all_buildings[['EGID', 'GKODE', 'GKODN', 'query_eligible']], on='EGID', how='left', validate='many_to_one')
    assert bridge.query_eligible.all()
    for prefix in ('before', 'after'):
        bridge['building_distance_' + prefix + '_m'] = np.hypot(bridge[prefix + '_e'] - bridge.GKODE, bridge[prefix + '_n'] - bridge.GKODN)
        assert bridge['building_distance_' + prefix + '_m'].le(100 + 1e-7).all()
    bridge = bridge[['pair_id', 'EGID', 'building_distance_before_m', 'building_distance_after_m']]
    assert not bridge.duplicated(['pair_id', 'EGID']).any()
    assert bridge.EGID.nunique() == source_done['buildings_with_matched_pair']
    assert bridge.groupby('pair_id').size().reindex(pairs.pair_id).to_numpy().tolist() == pairs.building_count.tolist()
    attrs = bridge[['pair_id', 'EGID']].merge(all_buildings[['EGID', 'GGDENAME', 'GDEKT', 'registered_addresses']], on='EGID', validate='many_to_one')
    attrs = attrs.groupby('pair_id').agg({c: lambda s: ' / '.join(sorted(set(s.dropna()))) for c in ['GGDENAME', 'GDEKT', 'registered_addresses']})
    attrs = attrs.rename(columns={'GGDENAME': 'building_municipalities', 'GDEKT': 'building_cantons', 'registered_addresses': 'building_addresses'})
    pairs = pairs.merge(attrs, left_on='pair_id', right_index=True, validate='one_to_one')
    association_count = bridge.groupby('EGID').size()
    all_buildings['pair_count'] = all_buildings.EGID.map(association_count).fillna(0).astype('int64')

    # Keep all verified existing photo assets, including negative/scout examples.
    assets = []
    endpoint_set = set(panos.endpoint_id)
    review_pairs = []
    for receipt_path in sorted(SOURCE.glob('**/receipt.json')):
        receipt = json.loads(receipt_path.read_text())
        if 'source_images' not in receipt:
            continue
        base = receipt_path.parents[2]
        pair = receipt['pair']
        before = endpoint_id(pair['before_pano_id'], pair['before_build_id'])
        after = endpoint_id(pair['after_pano_id'], pair['after_build_id'])
        pid = pair_id(before, after)
        if pid in set(pairs.pair_id):
            review_pairs.append(dict(pair_id=pid, receipt_path=str(receipt_path.resolve()),
                contact_sheet=str((base / receipt['contact_sheet']).resolve()),
                inspection_only=True, selection_basis=False))
        for im in receipt['source_images']:
            eid = endpoint_id(str(im['pano_id']), str(im['build_id']))
            if eid not in endpoint_set:
                continue
            for kind in ['raw', 'preview']:
                key = kind + '_path'
                if key not in im:
                    continue
                p = base / im[key]
                digest = sha(p)
                assert digest == im[kind + '_sha256'], str(p)
                assets.append(dict(endpoint_id=eid, face=int(im['face']), kind=kind,
                    path=str(p.resolve()), sha256=digest, source_receipt=str(receipt_path.resolve()),
                    harmonized_stimulus=False))
    asset_df = pd.DataFrame(assets).drop_duplicates(['endpoint_id', 'path'])
    raw_faces = asset_df[asset_df.kind.eq('raw')].groupby('endpoint_id').face.nunique()
    panos['verified_local_raw_face_count'] = panos.endpoint_id.map(raw_faces).fillna(0).astype('int16')
    panos['verified_local_raw_faces_available'] = panos.verified_local_raw_face_count.gt(0)
    panos['harmonized_stimulus_available'] = False
    outputs = {}
    for name, df in [('pairs.parquet', pairs), ('panoramas.parquet', panos), ('pair_buildings.parquet', bridge),
                     ('buildings.parquet', all_buildings), ('entrances.parquet', entrances),
                     ('local_assets.parquet', asset_df), ('inspection_links.parquet', pd.DataFrame(review_pairs)),
                     ('source_parts.parquet', pd.DataFrame(source_parts))]:
        outputs[name] = save(out, name, df)
    report = dict(binding=binding, outputs=outputs, all_source_parts_verified=len(source_parts),
        pairs=len(pairs), endpoints=len(panos), building_associations=len(bridge), matched_buildings=bridge.EGID.nunique(),
        all_interval_buildings=len(all_buildings), before_endpoints=int(panos.year.eq(2021).sum()),
        after_endpoints=int(panos.year.eq(2026).sum()), locally_verified_endpoints=int(panos.verified_local_raw_faces_available.sum()),
        selected_pairs=0, completed_at=datetime.now(timezone.utc).isoformat())
    dump(done, report)
    print(json.dumps({k: plain(v) for k, v in report.items() if k not in ('binding', 'outputs')}), flush=True)


DESCRIPTIONS = {
    'pair_id': 'Stable SHA256 key of ordered before and after endpoint IDs; not a site or selection rank.',
    'endpoint_id': 'Exact provider:pano_id:build_id string key.',
    'pano_id': 'Apple panorama decimal ID, stored as a string to prevent >2^53 rounding.',
    'build_id': 'Apple imagery build revision decimal ID, stored as a string.',
    'EGID': 'Swiss Federal Building Register identifier.',
    'egids': 'All qualifying shared buildings for this pair; authoritative bridge is pair_buildings.',
    'e': 'Provider camera coordinate in EPSG:2056, metres.',
    'n': 'Provider camera coordinate in EPSG:2056, metres.',
    'lat': 'Provider latitude in WGS84, degrees.', 'lon': 'Provider longitude in WGS84, degrees.',
    'date': 'Provider capture timestamp, ISO8601 UTC; not acquisition date.',
    'year': 'Provider capture year.', 'month': 'Provider capture month.',
    'camera_type': 'Provider camera category; CAR and BACKPACK are distinct acquisition conditions.',
    'heading_rad': 'Provider camera heading in radians; not a harmonized stimulus view.',
    'pitch_rad': 'Provider camera pitch in radians.', 'roll_rad': 'Provider camera roll in radians.',
    'tile_x': 'Apple z17 provider metadata tile x.', 'tile_y': 'Apple z17 provider metadata tile y.',
    'separation_m': 'Euclidean before/after camera displacement in EPSG:2056 metres.',
    'building_distance_before_m': 'Before camera distance to this EGID registered point, metres.',
    'building_distance_after_m': 'After camera distance to this EGID registered point, metres.',
    'nearest_building_before_m': 'Minimum before distance over shared EGIDs; may differ from after-nearest building.',
    'nearest_building_after_m': 'Minimum after distance over shared EGIDs; may differ from before-nearest building.',
    'building_count': 'Number of qualifying shared EGIDs; not independent projects.',
    'ground_area_sum_m2': 'Sum of known GWR ground areas over shared EGIDs; not new built area, union cover or visible change.',
    'ground_area_known_buildings': 'Shared buildings with valid GAREA; denominator for known-area sum.',
    'buildings_pre2026': 'Number of shared buildings whose registered year precedes2026.',
    'buildings_2026': 'Legacy search field; zero under adopted2022–2025 cutoff.',
    'building_years': 'Distinct registered construction years among shared EGIDs.',
    'capture_interval_days': 'Actual elapsed capture timestamp difference in days.',
    'month_offset_circular': 'Minimum calendar-month separation modulo12; descriptive seasonal mismatch.',
    'heading_difference_rad': 'Signed wrapped after−before camera heading difference in [−pi,pi].',
    'same_camera_type': 'Equality of before/after provider camera type; no matching camera/FOV claim.',
    'study_selected': 'Always false: inventory construction performs no scientific selection.',
    'GKODE': 'Registered building point easting EPSG:2056 metres.',
    'GKODN': 'Registered building point northing EPSG:2056 metres.',
    'GBAUJ': 'Exact registered construction year, inclusive2022–2025; not proof of visible completion.',
    'GBAUP': 'Native GWR construction period code.', 'GBAUM': 'Raw GWR construction month.',
    'GAREA': 'Registered ground area in m²; not floor area or change area.',
    'GASTW': 'Registered floor count.', 'GANZWHG': 'Registered dwelling count.',
    'GSTAT': 'Native GWR building status code; eligibility flag retains its interpretation.',
    'GKAT': 'Native GWR building category code.', 'GKLAS': 'Native GWR building class code.',
    'GDEKT': 'Registered canton.', 'GGDENR': 'Registered municipality code.', 'GGDENAME': 'Registered municipality name.',
    'GBEZ': 'Registered building name.', 'GEXPDAT': 'Building-register export date.',
    'construction_month': 'Parsed registered construction month; null when absent.',
    'query_eligible': 'Original national-search eligibility; excludes invalid or nonexisting/conflicted records.',
    'registered_addresses': 'All distinct source entrance address strings; multilingual entries preserved separately.',
    'pair_count': 'Number of full-inventory pair combinations associated with this building.',
    'EDID': 'Native entrance ID within EGID.', 'EGAID': 'Native federal building address ID.',
    'DEINR': 'Source entrance/house number.', 'STRNAME': 'Source street name.', 'STRSP': 'Source street-name language.',
    'DPLZ4': 'Source four-digit postal code.', 'DPLZNAME': 'Source postal locality.',
    'DKODE': 'Entrance easting EPSG:2056 metres.', 'DKODN': 'Entrance northing EPSG:2056 metres.',
    'DOFFADR': 'Native official-address flag.', 'DEXPDAT': 'Entrance-register export date.',
    'verified_local_raw_face_count': 'Distinct faces with locally verified raw source-file SHA; not proof of full panorama or standard preprocessing.',
    'verified_local_raw_faces_available': 'At least one source-face asset has been independently hashed locally.',
    'harmonized_stimulus_available': 'False until orientation/FOV/stimulus preparation is separately verified.',
    'new_coordinate_environment_derivation_required': 'No exact canonical context join exists. Even linked captures require a separate derivation if measurements at the precise new provider coordinate are needed; consult endpoint_to_canonical_m.',
}


def sql_frame(df):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_unsigned_integer_dtype(df[c].dtype) and df[c].dtype.itemsize == 8:
            # SQLite has signed int64 only. Exact decimal TEXT preserves bitmasks
            # such as 2**64-1; a float or signed cast would corrupt their identity.
            df[c] = df[c].map(lambda v: None if pd.isna(v) else str(int(v))).astype(object)
        elif df[c].dtype == object:
            df[c] = df[c].map(lambda v: json.dumps(plain(v), ensure_ascii=False) if isinstance(v, (list, tuple, dict, np.ndarray)) else v)
    return df


def package(out):
    panos = pd.read_parquet(out / 'panoramas.parquet')
    links = pd.read_parquet(out / 'endpoint_corpus_links.parquet')
    processing = panos.merge(links.drop(columns=['pano_id', 'build_id', 'provider']), on='endpoint_id', validate='one_to_one')
    processing['canonical_environment_join_available'] = processing.capture_id.notna()
    processing['qualified_visual_scoring_required'] = True
    processing['new_coordinate_environment_derivation_required'] = ~processing.canonical_environment_join_available
    processing['pixel_revision_and_preprocessing_verification_required'] = True
    save(out, 'endpoint_processing_inventory.parquet', processing)
    pairs = pd.read_parquet(out / 'pairs.parquet')
    readiness = pairs[['pair_id', 'before_endpoint_id', 'after_endpoint_id']].copy()
    byid = processing.set_index('endpoint_id')
    for prefix in ['before', 'after']:
        for column in ['corpus_parent_matched', 'capture_id', 'endpoint_to_canonical_m',
                       'verified_local_raw_faces_available', 'canonical_environment_join_available',
                       'model_values_status']:
            readiness[prefix + '_' + column] = readiness[prefix + '_endpoint_id'].map(byid[column])
    readiness['both_parent_identities_in_corpus'] = readiness.before_corpus_parent_matched & readiness.after_corpus_parent_matched
    readiness['both_source_face_assets_verified'] = readiness.before_verified_local_raw_faces_available & readiness.after_verified_local_raw_faces_available
    readiness['qualified_temporal_visual_scores_available'] = False
    readiness['study_selected'] = False
    save(out, 'pair_readiness.parquet', readiness)
    # The complete normalized products enter SQLite; source partition copies remain
    # in Parquet for audit without making thousands of small SQL tables.
    tables = sorted(list(out.glob('*.parquet')) + list((out / 'environment/products').glob('*.parquet'))
                    + list((out / 'environment/survey_context_reference').rglob('*.parquet')))
    dictionary, mapping = {}, []
    tmp = out / 'inventory.tmp.sqlite'
    if tmp.exists():
        tmp.unlink()
    connection = sqlite3.connect(tmp)
    connection.execute('PRAGMA journal_mode=OFF')
    connection.execute('PRAGMA synchronous=OFF')
    for p in tables:
        rel = str(p.relative_to(out))
        name = rel.removesuffix('.parquet').replace('/', '__').replace('-', '_')
        pf = pq.ParquetFile(p)
        dictionary[rel] = {}
        if len(pf.schema_arrow) == 0:
            assert pf.metadata.num_rows == 0, 'Nonempty source cannot have no columns'
            mapping.append(dict(parquet=rel, sqlite_table=None, rows=0, columns=0,
                sha256=sha(p), sqlite_decimal_text_columns=[],
                sqlite_omission_reason='Empty source diagnostic has no columns; unchanged Parquet is retained.'))
            continue
        for field in pf.schema_arrow:
            bare = field.name
            for prefix in ['before_', 'after_']:
                if bare.startswith(prefix):
                    bare = bare[len(prefix):]
                    break
            dictionary[rel][field.name] = dict(type=str(field.type), description=DESCRIPTIONS.get(field.name, DESCRIPTIONS.get(bare, 'Retained source field; consult the table source contract and environment/FIELDS.json or model join receipt.')))
        first = True
        for b in pf.iter_batches(batch_size=10000):
            df = sql_frame(b.to_pandas())
            df.to_sql(name, connection, if_exists='replace' if first else 'append', index=False, chunksize=500)
            first = False
        if first:
            sql_frame(pf.read().to_pandas()).to_sql(name, connection, if_exists='replace', index=False)
        for key in ['pair_id', 'endpoint_id', 'capture_id', 'global_index', 'EGID', 'before_endpoint_id', 'after_endpoint_id']:
            if key in pf.schema_arrow.names:
                connection.execute(f'CREATE INDEX "idx_{name}_{key}" ON "{name}"("{key}")')
        mapping.append(dict(parquet=rel, sqlite_table=name, rows=pf.metadata.num_rows,
                            columns=len(pf.schema_arrow), sha256=sha(p),
                            sqlite_decimal_text_columns=[f.name for f in pf.schema_arrow if pa.types.is_uint64(f.type)]))
        print(f'Packaged {name}: {pf.metadata.num_rows:,} rows', flush=True)
    connection.execute('CREATE VIEW pair_building_metadata AS SELECT p.*, b.GBAUJ, b.GAREA, b.GASTW, b.GANZWHG, b.GGDENAME, b.GDEKT, b.registered_addresses FROM pair_buildings p JOIN buildings b USING(EGID)')
    result = connection.execute('PRAGMA integrity_check').fetchall()
    assert result == [('ok',)], result
    assert connection.execute('SELECT count(*) FROM pairs').fetchone()[0] == 157591
    assert connection.execute('SELECT count(*) FROM pairs p LEFT JOIN panoramas b ON p.before_endpoint_id=b.endpoint_id LEFT JOIN panoramas a ON p.after_endpoint_id=a.endpoint_id WHERE b.endpoint_id IS NULL OR a.endpoint_id IS NULL').fetchone()[0] == 0
    connection.close()
    tmp.replace(out / 'inventory.sqlite')
    dump(out / 'data_dictionary.json', dictionary)
    dump(out / 'tables.json', mapping)
    inv = json.loads((out / 'inventory_receipt.json').read_text())
    model = json.loads((out / 'model_join_receipt.json').read_text())
    env = json.loads((out / 'environment_receipt.json').read_text())
    # The receipt keeps full module-specific status/counts rather than silently merging incompatible denominators.
    summary = dict(inventory=inv, model=model, environment=env, selected_pairs=0,
                   sqlite_sha256=sha(out / 'inventory.sqlite'), tables=mapping,
                   packaging_implementation_sha256=sha(__file__),
                   completed_at=datetime.now(timezone.utc).isoformat())
    dump(out / 'SUMMARY.json', summary)
    esc = lambda value: html.escape(str(value))
    table_rows = ''.join(f'<tr><td><a href="{esc(r["parquet"])}">{esc(r["parquet"])}</a></td><td>{r["rows"]:,}</td><td>{r["columns"]}</td><td><code>{esc(r["sqlite_table"] or "Empty source diagnostic; Parquet only")}</code></td></tr>' for r in mapping)
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Complete Apple temporal-pair inventory</title>
<style>body{{font:17px/1.55 system-ui;max-width:1350px;margin:45px auto;padding:0 25px;background:#fafaf6;color:#162723}}h1{{font-size:36px}}h2{{margin-top:36px}}a{{color:#006c58}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:left}}code{{font-size:13px;overflow-wrap:anywhere}}pre{{padding:18px;background:#eaf0ed;overflow:auto}}.note{{background:#eaf0ed;padding:18px}}.stats{{font-size:23px}}</style>
<h1>Complete Apple temporal-pair inventory</h1>
<p class="stats">{inv['pairs']:,} pairs · {inv['endpoints']:,} distinct panorama/build identities · {inv['matched_buildings']:,} associated buildings</p>
<p>Construction years 2022–2025 inclusive; captures from 2021 and 2026; ≤10 m between camera positions; both positions within 100 m of the same registered building point.</p>
<p class="note"><b>All pairs are retained. No final pairs have been selected.</b> Final choice will use the qualified trained model and environmental metadata, following the same principle as the other study locations and photos. Previous photograph inspections are illustrative evidence, not a shortlist or sampling rule.</p>
<p><a href="inventory.sqlite"><b>Download the complete indexed SQLite inventory</b></a> · <a href="pairs.parquet">All pair records (Parquet)</a> · <a href="SUMMARY.json">Counts, readiness and provenance</a> · <a href="data_dictionary.json">Data dictionary</a> · <a href="environment/FIELDS.json">Environmental field contract</a></p>
<h2>How to use the inventory</h2>
<p><code>pairs</code> connects to <code>panoramas</code> through <code>before_endpoint_id</code> and <code>after_endpoint_id</code>. <code>pair_buildings</code> retains every shared EGID and both per-building distances. <code>buildings</code> and <code>entrances</code> contain register details and all source address/language rows. <code>endpoint_corpus_links</code> connects exact provider/panorama IDs to canonical captures; <code>corpus_frames</code> supplies frame and model-row identities. Environmental tables join by canonical <code>capture_id</code>.</p>
<p>Panorama and build IDs are strings. A pair, an EGID and a physical study location are different units: pairs can share endpoints and buildings. Do not treat their rows as independent observations.</p>
<h2>Readiness and interpretation</h2>
<p>Capture/building metadata covers the complete pair inventory. Local source-face availability is explicitly recorded; provider metadata does not mean every photograph has been downloaded or processed. Only {inv['locally_verified_endpoints']:,} endpoints have source faces independently verified by this packet. The held corpus may index additional photographs; those are recorded separately.</p>
<p>The held corpus does not record Apple build revisions. Exact panorama-ID matches retain a build-unverified flag, date checks and coordinate offsets. Absent corpus captures require compatible acquisition/preprocessing and model scoring. No old score or nearest-neighbor embedding fills a missing endpoint.</p>
<p>Environmental tables contain the available exact canonical-capture subset, with 512/1,024/2,048 m radii and full support/quality fields. Their coordinates and source dates remain explicit. They are dated contextual measurements, not reconstructed 2021/2026 conditions. Endpoints without canonical identities require new coordinate-specific environmental derivation; no spatial proxy has been silently inserted.</p>
<p><a href="model_join_receipt.json">Model/corpus readiness detail</a> · <a href="environment_receipt.json">Environmental subset coverage</a> · <a href="inventory_receipt.json">Full inventory verification</a></p>
<h2>Example queries</h2>
<pre>-- Complete pairs; this is a display limit, not a candidate filter.
SELECT pair_id, before_date, after_date, separation_m,
       before_camera_type, after_camera_type, building_municipalities
FROM pairs ORDER BY pair_id LIMIT 100;

-- Every building linked to a chosen pair, with both exact distances.
SELECT * FROM pair_building_metadata WHERE pair_id = 'applepair:…';

-- Shared endpoints reveal dependence between pair combinations.
SELECT before_endpoint_id, count(*) AS combinations
FROM pairs GROUP BY before_endpoint_id ORDER BY combinations DESC;</pre>
<h2>All tables</h2><table><tr><th>Authoritative Parquet table</th><th>Rows</th><th>Columns</th><th>SQLite name</th></tr>{table_rows}</table>
<p><a href="../map.html">Earlier building coverage map</a> · <a href="../review.html">Earlier photographic inspections</a>. The map’s one-pair-per-building convenience view is not the full pair inventory above.</p></html>'''
    (out / 'index.html').write_text(page)
    # Static verification is independent of blocked browser file-URL navigation.
    import re
    for href in re.findall(r'href="([^"]+)"', page):
        assert (out / href).exists(), href
    dump(out / 'VERIFIED.json', dict(complete_pair_inventory=True, all_pair_foreign_keys_valid=True,
        sqlite_integrity_check='ok', static_links_valid=True, interactive_browser_verified=False,
        summary_sha256=sha(out / 'SUMMARY.json'), index_sha256=sha(out / 'index.html'),
        dictionary_sha256=sha(out / 'data_dictionary.json'), tables_sha256=sha(out / 'tables.json'),
        selected_pairs=0, verified_at=datetime.now(timezone.utc).isoformat()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--stage', choices=['collect', 'model', 'environment', 'package', 'all'], default='all')
    args = parser.parse_args()
    if args.stage in ('collect', 'all'):
        collect(args.out)
    if args.stage in ('model', 'all'):
        from inventory_apple_model_links_20261008 import build
        build(args.out)
    if args.stage in ('environment', 'all'):
        from inventory_apple_environment_links_20261008 import build
        build(args.out)
    if args.stage in ('package', 'all'):
        package(args.out)


if __name__ == '__main__':
    main()
