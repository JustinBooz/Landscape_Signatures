#!/usr/bin/env python3
"""Fixed G2 ten-image context audit using the original registered instruments.

Run through _gated_run.sh with the baukultur_vpr conda Python. Current mapped
context is shared by each temporal pair at its before coordinate. Actual after
coordinates are measured only as a camera-displacement sensitivity. No model is
fitted, no imagery is decoded, no nearest-site imputation is allowed, and no
historical environmental change is inferred. Stages are resumable and bound to
source identities; all outputs live on the mounted data disk.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '2'

import argparse
import gc
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
from assemble_study_population_20261007 import BASE, DEFAULT_OUT, binding, digest, dump
from study_panel_metadata_audit_20261011 import (
    BOUND, STATPOP, FIELDS, R, boundary, clean, exact_border, population_source, pop_query,
)
from national_study_neighborhoods_v2_20261007 import source, lattice_counts

OUT = Path('/media/jubooz/EXTERNAL_2/human_study_joint_audit_20261202/context')
CACHE = Path('/media/jubooz/EXTERNAL_2/human_study_geographic_options_20261018')
EVIDENCE = CACHE / 'website_release/evidence.json'
EVIDENCE_SHA = '6ab4f198ecde85b60865071d867a1adfb322c4a25670c1bba0007be333e9e935'
NAT = Path('/media/jubooz/DISK_4/study_panel_20261010/national')
DATA = Path('/media/jubooz/EXTERNAL_2/human_study_full_database_sets_20261014')
REL = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
IDS = [312384, 404345, 7586, 416675, 476698, 350834]
UNITS = ['fraction', 'fraction of known-period building record area', 'm2', 'nats',
         'NDVI index', 'fraction', 'fraction', 'm/ha', 'm above sea level', 'residents/ha']


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def save_array(name, value):
    path = OUT / name
    with path.with_suffix('.npy.tmp').open('wb') as f:
        np.save(f, value)
    path.with_suffix('.npy.tmp').replace(path)
    return dict(path=str(path), sha256=digest(path), shape=list(value.shape), dtype=str(value.dtype))


def receipt_ok(name):
    path = OUT / name
    if not path.exists():
        return False
    rec = json.loads(path.read_text())
    assert rec['inputs_sha256'] == digest(OUT / 'INPUTS.json'), 'Changed stage inputs'
    for item in rec.get('outputs', {}).values():
        assert digest(item['path']) == item['sha256'], 'Changed stage output'
    log(name + ' already verified complete')
    return True


def initialize():
    OUT.mkdir(parents=True, exist_ok=True)
    assert digest(EVIDENCE) == EVIDENCE_SHA
    ev = json.loads(EVIDENCE.read_text())
    assert next(o['state'] for o in ev['options'] if o['id'] == 'g2') == IDS
    assert json.loads((NAT / 'TABLE.json').read_text())['env_fields'] == FIELDS
    ids = np.load(CACHE / 'ids.npy', mmap_mode='r')
    # The geographic-search cache follows its eligibility order, not capture ID.
    found = np.flatnonzero(np.isin(ids, IDS))
    by_id = {int(ids[i]): int(i) for i in found}
    assert len(found) == len(by_id) == 6
    positions = np.array([by_id[cid] for cid in IDS], np.int64)
    assert np.array_equal(ids[positions], IDS)
    xy = np.asarray(np.load(CACHE / 'xy.npy', mmap_mode='r')[positions])
    rows = []
    for i, cid in enumerate(IDS):
        s = ev['scenes'][str(cid)]
        assert np.allclose(xy[i], [s['e'], s['n']], rtol=0, atol=1e-6)
        rows.append(dict(row=i, row_id=str(cid), capture_id=cid, name=s['name'],
                         source=s['source'], date=s['date'], pano_id=s['pano_id'],
                         e=float(xy[i, 0]), n=float(xy[i, 1]), kind='single'))
    for pid in ('T03', 'T04'):
        pair = next(p for p in ev['pairs'] if p['id'] == pid)
        for endpoint in ('before', 'after'):
            p = pair[endpoint]
            rows.append(dict(row=len(rows), row_id=pid + '_' + endpoint, pair=pid,
                             pair_id=pair['pair_id'], name=pair['name'], kind='temporal',
                             endpoint=endpoint, source='Google' if endpoint == 'before' else 'Apple',
                             date=p['date'], pano_id=p['pano_id'], e=p['e'], n=p['n'],
                             native_image_sha256=p.get('native_sha256', p['sha256'])))
    capture_xy = np.array([(r['e'], r['n']) for r in rows], np.float64)
    site_xy = capture_xy.copy()
    site_xy[7] = site_xy[6]
    site_xy[9] = site_xy[8]
    from derive_environment_neighborhoods_20261007 import TLM
    helpers = ['study_panel_metadata_audit_20261011.py', 'national_study_geometry_20261007.py',
               'national_study_terrain_20261007.py', 'national_study_neighborhoods_20261007.py',
               'national_study_neighborhoods_v2_20261007.py', 'derive_study_environment_predictors_20261007.py',
               'derive_environment_neighborhoods_20261007.py', 'study_panel_selector_20261010.py',
               'human_study_database_prepare_20261014.py']
    src = [BOUND, STATPOP, TLM, DEFAULT_OUT / 'dem_source/tiles.parquet']
    src += [ROOT / 'geodata/external/labes_rasters' / n for n in
            ['labes_ind_neu14_ndvi_2020_lv95.tif', 'labes_ind_neu12_lwi_2019_lv95.tif']]
    for directory in ('footprint_features', 'arealstatistik'):
        src += sorted((BASE / 'v1/sources' / directory).glob('part*.parquet'))
    src += [NAT / n for n in ['env10.npy', 'capture_id.npy', 'border.npz', 'geo_basis.npz', 'TABLE.json']]
    src += [CACHE / (n + '.npy') for n in ['ids', 'xy', 'e', 'g']]
    src += [DATA / 'capture_to_national_row.npy', REL / 'production/final.json', REL / 'release/freeze.json']
    inp = dict(schema='g2-fixed-ten-context-inputs-v1', rows=rows, fields=FIELDS, units=UNITS,
               code_sha256=digest(__file__), helpers_sha256={n: digest(Path(__file__).with_name(n)) for n in helpers},
               evidence_path=str(EVIDENCE), evidence_sha256=EVIDENCE_SHA,
               source_files=binding(src), radius_m=R, crs='EPSG:2056', model=MODEL,
               shared_temporal_context='Before coordinate repeated for both dates; current mapped context only.',
               source_binding_policy='Existing large geodata bound by resolved path, size and nanosecond mtime; original source provenance retained. Frozen model and small receipts SHA-256 verified.')
    path = OUT / 'INPUTS.json'
    if path.exists():
        assert json.loads(path.read_text()) == inp, 'Changed inputs; refuse in-place resume'
    else:
        dump(path, inp)
    return rows, positions, capture_xy, site_xy


def environment(rows, positions, capture_xy):
    if receipt_ok('ENVIRONMENT_DONE.json'):
        return
    from national_study_geometry_20261007 import Engine
    from national_study_terrain_20261007 import measure as terrain_measure
    from derive_study_environment_predictors_20261007 import derive
    xy = capture_xy[6:]
    folder = OUT / 'endpoint_measurements'
    folder.mkdir(exist_ok=True)
    g, bhash = boundary()
    inside, border = exact_border(g, xy)
    points_path = folder / 'point_sources.json'
    if points_path.exists():
        contexts = json.loads(points_path.read_text())['rows']
    else:
        contexts = [dict(place_index=i, row_id=rows[6 + i]['row_id'], e=float(p[0]), n=float(p[1])) for i, p in enumerate(xy)]
        d, lxy = source('arealstatistik', ['AS_72', 'FJ'])
        tree = cKDTree(lxy)
        expected = lattice_counts(xy, R, 100.)
        for i, indices in enumerate(tree.query_ball_point(xy, R)):
            sub = d.iloc[indices]
            count = len(sub)
            _, counts = np.unique(sub.AS_72, return_counts=True)
            prob = counts / count if count else np.array([])
            contexts[i].update(land_entropy=float(-np.sum(prob * np.log(prob))) if count else None,
                               landuse_reported_statistical_points=count, landuse_expected_lattice_points=int(expected[i]),
                               landuse_point_support_fraction=float(count / expected[i]),
                               landuse_observation_year_min=int(sub.FJ.min()) if count else None,
                               landuse_observation_year_max=int(sub.FJ.max()) if count else None)
        del d, lxy, tree
        gc.collect()
        # Spatial predicate only narrows the source read. The exact original
        # 100 m centre-allocation and circular inclusion are applied afterwards.
        dataset = ds.dataset([str(p) for p in sorted((BASE / 'v1/sources/footprint_features').glob('part*.parquet'))], format='parquet')
        pred = None
        for x, y in xy:
            one = ((ds.field('centroid_e') >= x - R - 100) & (ds.field('centroid_e') <= x + R + 100)
                   & (ds.field('centroid_n') >= y - R - 100) & (ds.field('centroid_n') <= y + R + 100))
            pred = one if pred is None else pred | one
        cols = ['geometry_valid', 'centroid_e', 'centroid_n', 'footprint_area_m2']
        d = dataset.to_table(columns=cols, filter=pred).to_pandas()
        valid = d.geometry_valid & np.isfinite(d.centroid_e) & np.isfinite(d.centroid_n) & (d.footprint_area_m2 > 0)
        d = d.loc[valid]
        bxy = np.floor(d[['centroid_e', 'centroid_n']].to_numpy() / 100) * 100 + 50
        tree = cKDTree(bxy)
        area = d.footprint_area_m2.to_numpy()
        for i, indices in enumerate(tree.query_ball_point(xy, R)):
            contexts[i].update(mean_footprint=float(area[indices].mean()) if len(indices) else None,
                               building_centre_allocated_count=len(indices))
        del d, bxy, tree, area, dataset
        gc.collect()
        tree, val, valid = population_source()
        pop = pop_query(tree, val, xy)
        for i, indices in enumerate(tree.query_ball_point(xy, R)):
            contexts[i].update(population=float(pop[i]), population_hectare_cells=len(indices),
                               population_valid_hectare_cells=int(valid[indices].sum()))
        del tree, val, valid
        dump(points_path, clean(dict(rows=contexts, boundary_geojson_sha256=bhash)))
        log('Exact endpoint statistical-point, footprint and population contexts measured')
    engines = None
    dem = {(r['easting_km'], r['northing_km']): r for r in pq.read_table(DEFAULT_OUT / 'dem_source/tiles.parquet').to_pylist() if r['status'] == 'verified'}
    tile_size = 2000
    tile = np.floor(xy / tile_size).astype(int)
    halo = math.ceil((R + 40) / 20) * 20
    for tx, ty in sorted(set(map(tuple, tile))):
        q = np.flatnonzero((tile == [tx, ty]).all(1))
        target = folder / f'tile_{tx}_{ty}.json'
        if target.exists():
            for row in json.loads(target.read_text())['rows']:
                contexts[row['place_index']].update(row)
            continue
        if engines is None:
            engines = {'geometry': Engine('geometry'), 'rasters': Engine('rasters')}
        table = pa.table(dict(capture_id=q, capture_e=xy[q, 0], capture_n=xy[q, 1]))
        values, reports = {}, {}
        for mode, engine in engines.items():
            result, report = engine.measure(int(tx), int(ty), table, [R], tile_size, 2)
            values.update(result[R])
            reports[mode] = report
        values.update(derive(pa.table(values), R))
        bounds = (tx * tile_size - halo, ty * tile_size - halo, (tx + 1) * tile_size + halo, (ty + 1) * tile_size + halo)
        tr, report = terrain_measure(xy[q], bounds, [R], dem, 2)
        values.update(tr[R])
        reports['terrain'] = report
        reports['terrain']['source_files'] = binding([v['path'] for (x, y), v in dem.items()
            if math.floor(bounds[0] / 1000) <= x < math.ceil(bounds[2] / 1000)
            and math.floor(bounds[1] / 1000) <= y < math.ceil(bounds[3] / 1000)])
        for j, i in enumerate(q):
            r = contexts[i]
            r.update({k: clean(v[j]) for k, v in values.items()})
            known = r['building_known_period_record_area_share_estimate']
            pre = sum((r[f'building_period_{x}_record_area_share_estimate'] or 0) for x in (8011, 8012))
            r.update(built=r['building_union_cover_fraction_estimate'], pre1946_known=pre / known if known and known > 0 else None,
                     ndvi=r['ndvi_mean'], forest=r['forest_cover_fraction_estimate'], water=r['water_cover_fraction_estimate'],
                     roads=r['road_source_group_union_length_m_per_ha_estimate'], elevation=r['terrain_elevation_mean_m'],
                     inside_switzerland=bool(inside[i]), exact_G1_border_distance_m=float(border[i]),
                     whole_window_inside_switzerland=bool(border[i] >= R))
        dump(target, clean(dict(rows=[contexts[i] for i in q], source_reports=reports)))
        log(f'Endpoint tile {tx}, {ty} complete')
    temporal = np.array([[r[k] for k in FIELDS] for r in contexts], np.float64)
    assert np.isfinite(temporal).all(), 'Missing temporal fields; no imputation permitted'
    lookup = np.load(DATA / 'capture_to_national_row.npy', mmap_mode='r')
    ix = lookup[IDS]
    assert np.array_equal(np.load(NAT / 'capture_id.npy', mmap_mode='r')[ix], IDS)
    raw = np.load(NAT / 'env10.npy', mmap_mode='r')
    full = np.vstack([raw[ix].astype(np.float64), temporal])
    b = np.load(NAT / 'border.npz')
    spatial = b['inside'] & (b['border_distance_m'] >= R)
    ranks = np.empty(full.shape, np.float32)
    ref_counts = {}
    for j, field in enumerate(FIELDS):
        ref = np.sort(raw[spatial & np.isfinite(raw[:, j]), j])
        ranks[:, j] = (np.searchsorted(ref, full[:, j], 'left') + np.searchsorted(ref, full[:, j], 'right')) / (2 * len(ref))
        ref_counts[field] = len(ref)
        log(f'Original national percentile reference applied: {field}')
    cached = np.load(CACHE / 'e.npy', mmap_mode='r')[positions]
    assert np.array_equal(ranks[:6], cached), 'Original six-single ranks not reproduced exactly'
    primary, primary_rank = full.copy(), ranks.copy()
    primary[[7, 9]] = primary[[6, 8]]
    primary_rank[[7, 9]] = primary_rank[[6, 8]]
    outputs = {n: save_array(n + '.npy', a) for n, a in {
        'environment_raw10': primary, 'environment_rank10': primary_rank,
        'environment_raw10_exact_endpoints': full, 'environment_rank10_exact_endpoints': ranks}.items()}
    dump(OUT / 'TEMPORAL_CONTEXTS.json', clean(dict(fields=FIELDS, units=UNITS, rows=contexts,
         radius_m=R, boundary_geojson_sha256=bhash,
         meaning='Four current mapped contexts at exact camera coordinates. Primary matrices share the before context; these are not historical before/after measurements.')))
    outputs['temporal_contexts'] = dict(path=str(OUT / 'TEMPORAL_CONTEXTS.json'), sha256=digest(OUT / 'TEMPORAL_CONTEXTS.json'))
    dump(OUT / 'ENVIRONMENT_DONE.json', dict(complete=True, inputs_sha256=digest(OUT / 'INPUTS.json'), outputs=outputs,
         percentile_reference='Per-field finite national scored captures with border.inside AND border_distance_m >= 1024; original 2026-10-14 midrank CDF, before photographic eligibility filtering.',
         percentile_formula='(count(reference < value) + count(reference <= value)) / (2 * len(reference))',
         percentile_reference_counts=ref_counts, six_single_cached_rank_exactly_reproduced=True,
         temporal_no_missing_fields=True, temporal_all_full_windows_inside=bool((border >= R).all()),
         coordinate_sensitivity_rank_delta_by_pair=[dict(pair=pid, absolute_delta_by_field=dict(zip(FIELDS, np.abs(ranks[a] - ranks[b]).astype(float).tolist())))
              for pid, a, b in [('T03', 6, 7), ('T04', 8, 9)]], finished_at=datetime.now(timezone.utc).isoformat()))


def geography(positions, capture_xy):
    if receipt_ok('GEOGRAPHY_DONE.json'):
        return
    import torch
    from threadpoolctl import threadpool_limits
    from study_panel_selector_20261010 import instrument, geo_at
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    final = json.loads((REL / 'production/final.json').read_text())
    freeze = json.loads((REL / 'release/freeze.json').read_text())
    assert final['primary'] == freeze['primary'] == MODEL
    item = final['models'][MODEL]
    state_path = Path(item['axes']['state'])
    expected = item['two_component']['state_two_component']['sha256']
    log('Verifying frozen 2112-profile instrument state SHA-256')
    assert digest(state_path) == expected, 'Frozen state changed'
    with np.load(NAT / 'geo_basis.npz') as z:
        basis = {k: np.array(z[k]) for k in ('c', 'U')}
    log('Loading frozen geographic instrument on CPU')
    inst = instrument()
    with torch.no_grad(), threadpool_limits(2):
        exact = geo_at(capture_xy, inst, basis)
    assert exact.shape == (10, 8) and np.isfinite(exact).all()
    cached = np.load(CACHE / 'g.npy', mmap_mode='r')[positions]
    error = np.abs(exact[:6] - cached)
    assert error.max() < .002, f'Cached geographic prediction mismatch: {error.max()}'
    # Preserve the actual frozen G2 single inputs; their older native scores were
    # stored at float16 precision before projection to the eight-coordinate basis.
    full = exact.copy()
    full[:6] = cached
    primary = full.copy()
    primary[[7, 9]] = primary[[6, 8]]
    outputs = {n: save_array(n + '.npy', a) for n, a in {
        'geographic8': primary, 'geographic8_exact_endpoints': full,
        'geographic8_all_exact_recomputed': exact}.items()}
    dump(OUT / 'GEOGRAPHY_DONE.json', dict(complete=True, inputs_sha256=digest(OUT / 'INPUTS.json'), outputs=outputs,
         model=MODEL, state_path=str(state_path), state_sha256=expected, basis_path=str(NAT / 'geo_basis.npz'),
         basis_sha256=digest(NAT / 'geo_basis.npz'), six_single_frozen_cache_preserved=True,
         six_single_exact_recomputed_cache_max_abs_error=float(error.max()),
         six_single_exact_recomputed_cache_rms_error=float(np.sqrt(np.mean(error ** 2))), validation_tolerance=.002,
         coordinate_sensitivity_geographic8_l2_by_pair={pid: float(np.linalg.norm(exact[a] - exact[b]))
              for pid, a, b in [('T03', 6, 7), ('T04', 8, 9)]},
         meaning='Intact-reference geographic prediction in the original rank-eight affine coordinates, at current coordinates; no historical environmental prediction or observed photographic score.',
         no_model_fit=True, no_gpu=True, finished_at=datetime.now(timezone.utc).isoformat()))
    log('Frozen geographic inputs and coordinate sensitivity complete')


def assemble(rows, capture_xy, site_xy):
    assert receipt_ok('ENVIRONMENT_DONE.json') and receipt_ok('GEOGRAPHY_DONE.json')
    outputs = {n: save_array(n + '.npy', a) for n, a in {'capture_xy': capture_xy, 'site_xy': site_xy}.items()}
    env = json.loads((OUT / 'ENVIRONMENT_DONE.json').read_text())
    geo = json.loads((OUT / 'GEOGRAPHY_DONE.json').read_text())
    outputs.update(env['outputs'])
    outputs.update(geo['outputs'])
    matrices = {n: np.load(OUT / (n + '.npy')) for n in ['environment_raw10', 'environment_rank10', 'geographic8']}
    for a in matrices.values():
        assert len(a) == 10 and np.isfinite(a).all()
        assert np.array_equal(a[6], a[7]) and np.array_equal(a[8], a[9])
    assert ((matrices['environment_rank10'] >= 0) & (matrices['environment_rank10'] <= 1)).all()
    validation = dict(complete=True, finite=True, row_count=10, distinct_sites=8, six_singles=6, temporal_pairs=2,
         pair_context_rows_equal=True, percentile_range_valid=True, six_single_cached_ranks_exact=True,
         six_single_cached_geography_preserved=True, no_imputation=True, no_historical_environment_change=True,
         temporal_all_windows_inside=env['temporal_all_full_windows_inside'],
         six_single_geography_recompute_max_abs_error=geo['six_single_exact_recomputed_cache_max_abs_error'])
    dump(OUT / 'VALIDATION.json', validation)
    dump(OUT / 'CONTEXT.json', dict(schema='g2-fixed-ten-context-v1', complete=True,
         inputs_sha256=digest(OUT / 'INPUTS.json'), rows=rows, row_ids=[r['row_id'] for r in rows],
         fields=FIELDS, units=UNITS, radius_m=R, crs='EPSG:2056', outputs=outputs,
         environment_receipt_sha256=digest(OUT / 'ENVIRONMENT_DONE.json'),
         geography_receipt_sha256=digest(OUT / 'GEOGRAPHY_DONE.json'), validation=validation,
         primary_policy='Before coordinate shared by both temporal dates; six-single cached G2 inputs preserved.',
         sensitivity_policy='Exact after-camera context measured separately. Change is camera-position sensitivity only, not temporal environmental change.',
         limits=['Mapped source dates differ from panorama dates: NDVI 2020, population 2024, AS72 observation years and DEM tile years recorded per endpoint; TLM layer 2026.',
                 'Geometry estimates retain the registered 2 m raster / 20 m aggregation numerical bounds and mapped-record support; zero mapped coverage is not certified absence.',
                 'National percentiles are capture-weighted reference ranks, not equal-area national ranks or panel-specific ranks.',
                 'Geographic profiles are model predictions, not observed image profiles or human responses.',
                 'Six-single environmental measurements are preserved from the frozen original preparation; temporal sites are measured with its same bound sources and functions.'],
         created_at=datetime.now(timezone.utc).isoformat()))
    log('Fixed ten-image context ready: ' + str(OUT / 'CONTEXT.json'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['all', 'environment', 'geography', 'assemble'], default='all')
    args = ap.parse_args()
    rows, positions, capture_xy, site_xy = initialize()
    if args.stage in ('all', 'environment'):
        environment(rows, positions, capture_xy)
    if args.stage in ('all', 'geography'):
        geography(positions, capture_xy)
    if args.stage in ('all', 'assemble'):
        assemble(rows, capture_xy, site_xy)


if __name__ == '__main__':
    main()
