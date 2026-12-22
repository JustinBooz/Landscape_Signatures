"""Package completed conditional geographic-separation scores at capture positions."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .plonk_homogeneity import MODEL, PALETTE, _binary, _json, _public_provenance, sha
else:
    from plonk_homogeneity import MODEL, PALETTE, _binary, _json, _public_provenance, sha

BASE = '/atlas/geographic_separation/'
METRIC = 'swiss-conditional-geographic-separation-v1'
RADII = (1, 5, 20, 50, 100)
PROBS = tuple(f'p_gt_{r}_km' for r in RADII)
ERRORS = tuple(f'{p}_se' for p in PROBS)
ENDPOINTS = tuple(f'{p}_endpoint_unresolved' for p in PROBS)
MEASURES = PROBS + ERRORS + ('mean_pair_distance_km', 'mean_pair_distance_se_km',
                            'pair_inside_probability', 'pair_inside_probability_se',
                            'probability_resolution')


def read_source(source):
    source = Path(source)
    national = json.loads((source/'NATIONAL.json').read_text())
    if not (national.get('complete') and national.get('model') == MODEL
            and national.get('axes') == 2112):
        raise ValueError('Complete frozen-model national separation results are required')
    chunks = []
    required = {'capture_id', 'capture_e', 'capture_n', 'source_code', 'status',
                'finite_in_domain_estimate', 'precision_target_met', *MEASURES, *ENDPOINTS}
    for item in national['files']:
        path = (source/item['file']).resolve()
        if not path.is_relative_to(source.resolve()) or sha(path) != item['sha256']:
            raise ValueError('Separation source receipt differs')
        part = pd.read_parquet(path, columns=sorted(required | {'independent_support_eligible'}))
        if len(part) != item['rows'] or not required.issubset(part.columns):
            raise ValueError('Incomplete separation columns')
        chunks.append(part)
    frame = pd.concat(chunks, ignore_index=True)
    if len(frame) != national['captures'] or frame.capture_id.duplicated().any():
        raise ValueError('Capture identity/count mismatch')
    if not np.isfinite(frame[['capture_e','capture_n']].to_numpy()).all():
        raise ValueError('Missing original coordinates')
    frame['supported'] = frame.finite_in_domain_estimate.fillna(False).astype(bool)
    frame['numerical_low_precision'] = frame.supported & ~frame.precision_target_met.fillna(False)
    valid = frame.loc[frame.supported]
    p = valid[list(PROBS)].to_numpy()
    if (not len(valid) or not np.isfinite(valid[list(MEASURES)].to_numpy()).all()
            or np.any(p < 0) or np.any(p > 1) or np.any(np.diff(p, axis=1) > 1e-12)
            or np.any(valid[list(ERRORS)].to_numpy() < 0)
            or np.any(valid.mean_pair_distance_km < 0)):
        raise ValueError('Invalid supported separation values')
    if frame.capture_id.min() < 0 or frame.capture_id.max() > 2**53-1:
        raise ValueError('Capture IDs cannot be represented in the browser')
    return national, frame


def summary(frame):
    good = frame.loc[frame.supported]
    return dict(captures=len(frame), supported=len(good),
                low_precision=int(good.numerical_low_precision.sum()),
                sums={k: float(good[k].sum()) for k in MEASURES},
                endpoint_counts={k: int(good[k].fillna(False).sum()) for k in ENDPOINTS},
                source_counts=[int((good.source_code == k).sum()) for k in range(8)],
                verified=int(good.independent_support_eligible.fillna(False).sum())
                         if 'independent_support_eligible' in good else 0)


def manifold_summary(target, frame, cell_source):
    cells = pd.read_parquet(cell_source)
    keys = np.floor(cells.e.to_numpy()/500).astype('i8')*10000 + np.floor(cells.n.to_numpy()/500).astype('i8')
    if (len(np.unique(keys)) != len(keys) or not np.all(cells.e % 500 == 250)
            or not np.all(cells.n % 500 == 250)):
        raise ValueError('Unexpected existing 3D display footprints')
    capture_keys = np.floor(frame.capture_e.to_numpy()/500).astype('i8')*10000 + np.floor(frame.capture_n.to_numpy()/500).astype('i8')
    order = np.argsort(keys)
    pos = np.searchsorted(keys[order], capture_keys)
    if np.any(pos >= len(keys)) or not np.array_equal(keys[order][pos], capture_keys):
        raise ValueError('Capture cannot be joined to its existing 3D footprint')
    indices = order[pos]
    total = np.bincount(indices, minlength=len(cells))
    if not np.array_equal(total, cells.captures.to_numpy()):
        raise ValueError('3D capture population changed')
    good = frame.supported.to_numpy()
    counts = np.bincount(indices[good], minlength=len(cells))
    columns = dict(scored_capture_count=counts.astype('<u4'), total_capture_count=total.astype('<u4'),
                   low_precision_capture_count=np.bincount(indices, weights=frame.numerical_low_precision,
                                                          minlength=len(cells)).astype('<u4'))
    for k in MEASURES:
        values = np.full(len(cells), np.nan, dtype='<f4')
        sums = np.bincount(indices[good], weights=frame[k].to_numpy()[good], minlength=len(cells))
        np.divide(sums, counts, out=values, where=counts>0)
        columns['mean_'+k] = values
    for k in ENDPOINTS:
        columns[k+'_count'] = np.bincount(indices[good], weights=frame[k].to_numpy()[good],
                                          minlength=len(cells)).astype('<u4')
    rec = _binary(target, 'manifold_summary.bin.gz', columns)
    for col in rec['layout'].values(): col['shape'] = [len(cells)]
    rec.update(url=BASE+rec['file'], rows=len(cells), cell_source_sha256=sha(cell_source),
               meaning='Equal-capture means in the existing 3D display footprints; no combined area posterior.')
    return rec


def package(stage, source, *, tile_m=20000, max_points=100000,
            cells=Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009/cells.parquet')):
    source, stage = Path(source), Path(stage)
    national, frame = read_source(source)
    target = stage/'atlas/geographic_separation'
    target.mkdir(parents=True, exist_ok=True)
    frame['_te'] = np.floor(frame.capture_e/tile_m).astype('i8')
    frame['_tn'] = np.floor(frame.capture_n/tile_m).astype('i8')
    records = []
    coordinate_error = 0.
    for (te,tn), tile in frame.groupby(['_te','_tn'], sort=True):
        tile = tile.sort_values('capture_id')
        for offset in range(0,len(tile),max_points):
            part = tile.iloc[offset:offset+max_points]
            xy = part[['capture_e','capture_n']].to_numpy('f8')
            display = xy.astype('<f4')
            coordinate_error = max(coordinate_error, float(np.abs(xy-display).max()))
            good = part.supported.to_numpy()
            columns = {'capture_id':part.capture_id.to_numpy('<f8'), 'e':display[:,0], 'n':display[:,1]}
            columns.update({k:part[k].where(good).to_numpy('<f4') for k in MEASURES})
            columns.update({k:part[k].fillna(False).to_numpy('<u4') for k in ENDPOINTS})
            columns.update(supported=good.astype('<u4'),
                           numerical_low_precision=part.numerical_low_precision.to_numpy('<u4'),
                           source_code=part.source_code.to_numpy('<i4'),
                           verified_acquisition=part.independent_support_eligible.fillna(False).to_numpy('<u4'))
            rec = _binary(target,f'points_{te}_{tn}_{offset//max_points}.bin.gz',columns)
            rec.update(points=len(part),supported=int(good.sum()),
                       bounds=[float(np.minimum(xy,display)[:,0].min()),float(np.minimum(xy,display)[:,1].min()),
                               float(np.maximum(xy,display)[:,0].max()),float(np.maximum(xy,display)[:,1].max())],
                       summary=summary(part))
            records.append(rec)
    if sum(r['points'] for r in records) != len(frame):
        raise ValueError('Output tiles lost capture identities')
    good = frame.loc[frame.supported, ['capture_e','capture_n',*PROBS,'capture_id']].copy()
    good['_e'] = np.floor(good.capture_e/50).astype('i8')
    good['_n'] = np.floor(good.capture_n/50).astype('i8')
    agg = {'e':('capture_e','mean'), 'n':('capture_n','mean'), 'count':('capture_id','size')}
    agg.update({k:(k,'mean') for k in PROBS})
    overview = good.groupby(['_e','_n'],sort=True).agg(**agg).reset_index(drop=True)
    overviews = []
    for start in range(0,len(overview),250000):
        part = overview.iloc[start:start+250000]
        columns = {k:part[k].to_numpy('<f4') for k in ('e','n',*PROBS)}
        columns['count'] = part['count'].to_numpy('<u4')
        rec = _binary(target,f'overview_{start:07d}.bin.gz',columns)
        rec['points'] = len(part)
        overviews.append(rec)
    manifest = dict(schema='geographic-separation-field-v1', complete=True, metric_id=METRIC,
                    model=MODEL, axes=2112, crs='EPSG:2056', captures=len(frame),
                    supported=int(frame.supported.sum()), low_precision_captures=int(frame.numerical_low_precision.sum()),
                    radii_km=list(RADII), default_radius_km=50, palette_stops_rgb=PALETTE,
                    domain_area_km2=national['domain_area_km2'], parts=records, summary=summary(frame),
                    overview=dict(parts=overviews,spacing_m=50,captures=int(overview['count'].sum()),
                                  use='Rendering only when 50 m is subpixel; individual capture score means and counts.'),
                    storage=dict(tile_m=tile_m,max_points=max_points,meaning='Retrieval chunks, not geographic estimates.'),
                    display=dict(scale='Raw probability 0–1, fixed across locations and zoom levels.',
                                 homogeneity='100 * C(r)',uniqueness='100 * (1-C(r))',
                                 max_coordinate_error_m=coordinate_error,
                                 max_probability_float32_error=2**-25),
                    measurement=dict(formula='C(r) = P(distance(S,Sprime)>r | observed profile, both locations in Switzerland)',
                                     units='Probability; companion mean pair distance in km.',
                                     interpretation='Geographic separation of model-predicted alternatives, a proxy for geographic interchangeability.',
                                     limits='Not human-validated sameness or change over time; frozen predictive calibration and sampling limitations remain.',
                                     aggregation='Equal-capture averages of individual statistics, not an area posterior.'),
                    provenance=_public_provenance(dict(source_receipt_sha256=sha(source/'NATIONAL.json'),
                        source_identity=national.get('identity_hash'), checkpoint=national.get('checkpoint'),
                        validation=national.get('validation'),packager_sha256=sha(__file__),
                        evidence_url=BASE+'evidence/')),
                    checks=dict(all_captures_preserved=True, unique_capture_ids=True, bounded_monotone_curves=True,
                                binary_roundtrip=True,missing_remains_missing=True))
    manifest['manifold_summary'] = manifold_summary(target,frame,cells)
    current = json.loads((stage/'atlas/current_manifold/MANIFOLD.json').read_text())
    area_record = current['areas']
    area_file = stage/area_record['url'].lstrip('/')
    if sha(area_file) != area_record['sha256']:
        raise ValueError('Existing 3D area geometry hash differs')
    area_data = np.frombuffer(gzip.decompress(area_file.read_bytes()),dtype='<f4').reshape(area_record['shape'])
    cell_frame = pd.read_parquet(cells,columns=['e','n','captures'])
    if not np.array_equal(area_data[:,:3],cell_frame.to_numpy().astype('<f4')):
        raise ValueError('Existing 3D row order differs from the aggregated footprints')
    manifest['manifold_summary']['areas_sha256'] = area_record['sha256']
    _json(target/'SEPARATION.json',manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    args = parser.parse_args()
    result = package(args.stage,args.source)
    print(json.dumps({k:result[k] for k in ('schema','captures','supported','low_precision_captures')}))
