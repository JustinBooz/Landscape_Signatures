"""Package conditional geographic uncertainty at original capture locations.

The source is an explicitly completed national scoring receipt, not the bounded
training/gallery output. Storage tiles preserve every capture and score; they
never define the scientific unit or average profiles into map cells. This module
writes only ``atlas/plonk_field`` and leaves the existing metric available for
comparison until its consumer is deliberately switched.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
METRIC = 'swiss-conditional-geographic-entropy-v1'
BASE = '/atlas/plonk_field/'
REQUIRED = ('capture_id', 'capture_e', 'capture_n', 'entropy_bits',
            'effective_area_km2', 'inside_fraction', 'status')
# The hue convention is inherited; the new metric is not the old metric's rank.
PALETTE = [[85, 64, 95], [125, 108, 148], [167, 180, 198],
           [214, 217, 170], [234, 207, 104]]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def _atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(value)
    temporary.replace(path)


def _json(path, value):
    _atomic(path, (json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n').encode())


def _public_provenance(value):
    """Retain hashes/numbers while removing host filesystem locators."""
    if isinstance(value, dict):
        return {key: _public_provenance(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_public_provenance(item) for item in value]
    if isinstance(value, str):
        return re.sub(r'(?<![:\w])/(?:home|media|mnt|tmp|root|data|var)/[^\s<>\"\']+',
                      lambda match: Path(match.group()).name, value)
    return value


def _binary(target, name, columns):
    raw, layout = bytearray(), {}
    for key, value in columns.items():
        value = np.ascontiguousarray(value)
        layout[key] = dict(offset=len(raw), dtype=value.dtype.str, length=len(value))
        raw.extend(value.tobytes())
    encoded = gzip.compress(raw, compresslevel=6, mtime=0)
    if len(encoded) > 25 * 1024 * 1024:
        raise ValueError('A public payload exceeds the hosting file limit')
    _atomic(target / name, encoded)
    if gzip.decompress((target / name).read_bytes()) != raw:
        raise ValueError('Compressed score payload does not reproduce')
    return dict(file=name, sha256=sha(target / name), bytes=len(encoded),
                raw_bytes=len(raw), raw_sha256=hashlib.sha256(raw).hexdigest(), layout=layout)


def entropy_cdf(frame, max_knots=8193):
    """Bound the error of the compact national colour transfer function.

    Scientific entropy is untouched. Exact midranks remain in the point files;
    this compact display curve colours mean entropy where points share pixels.
    """
    values, counts = np.unique(frame.loc[frame.supported, 'entropy_bits'].to_numpy(), return_counts=True)
    cumulative = np.cumsum(counts)
    ranks = (cumulative - (counts + 1) / 2) / max(1, int(cumulative[-1]) - 1) * 100
    if len(values) == 1:
        ranks[:] = 50
    # Quantile-spaced knots retain dense and rare parts of the distribution.
    target = np.linspace(0, cumulative[-1], min(max_knots, len(values)))
    chosen = np.unique(np.r_[0, np.minimum(np.searchsorted(cumulative, target), len(values) - 1), len(values) - 1])
    interp = np.interp(values, values[chosen], ranks[chosen])
    return dict(entropy_bits=values[chosen].tolist(), percentile=ranks[chosen].tolist(),
                max_error_percentage_points=float(np.abs(interp - ranks).max()),
                purpose='Fixed national display transform; scientific entropy and exact individual midranks remain available.')


def aggregate_manifold(target, frame, cell_source):
    """Summarize capture entropies on the existing 3D *display* footprint."""
    cells = pd.read_parquet(cell_source)
    key = np.floor(cells.e.to_numpy() / 500).astype('int64') * 10000 + np.floor(cells.n.to_numpy() / 500).astype('int64')
    if len(np.unique(key)) != len(key) or not np.all(cells.e % 500 == 250) or not np.all(cells.n % 500 == 250):
        raise ValueError('Current 3D footprint is not the expected unique 500 m reference')
    capture_key = (np.floor(frame.capture_e.to_numpy() / 500).astype('int64') * 10000
                   + np.floor(frame.capture_n.to_numpy() / 500).astype('int64'))
    order = np.argsort(key)
    positions = np.searchsorted(key[order], capture_key)
    if np.any(positions == len(key)) or not np.array_equal(key[order][positions], capture_key):
        raise ValueError('National capture scores are outside the existing 3D footprint')
    rows = order[positions]
    total = np.bincount(rows, minlength=len(cells))
    if not np.array_equal(total, cells.captures.to_numpy()):
        raise ValueError('National scores do not preserve the current 3D capture population')
    good = frame.supported.to_numpy()
    count = np.bincount(rows[good], minlength=len(cells))
    def mean(value):
        out = np.full(len(cells), np.nan, dtype='<f4')
        sums = np.bincount(rows[good], weights=np.asarray(value)[good], minlength=len(cells))
        np.divide(sums, count, out=out, where=count > 0)
        return out
    se = frame.entropy_se_nats.to_numpy() / np.log(2) if 'entropy_se_nats' in frame else np.full(len(frame), np.nan)
    record = _binary(target, 'manifold_summary.bin.gz', {
        'mean_entropy_bits': mean(frame.entropy_bits),
        'scored_capture_count': count.astype('<u4'),
        'total_capture_count': total.astype('<u4'),
        'low_precision_capture_count': np.bincount(rows, weights=frame.numerical_low_precision.to_numpy(dtype=int), minlength=len(cells)).astype('<u4'),
        'mean_entropy_se_bits': mean(se),
        'mean_inside_fraction': mean(frame.inside_fraction)})
    for field in record['layout'].values():
        field['shape'] = [len(cells)]
    record.update(url=BASE + record['file'], rows=len(cells), cell_source_sha256=sha(cell_source),
                  meaning='Equal-capture mean entropy in the existing 3D display footprint, followed by the same fixed national entropy colour/height transfer. No new area posterior.')
    return record


def read_source(source):
    """Verify a complete national output, preserving unavailable score rows."""
    source = Path(source)
    receipt = json.loads((source / 'NATIONAL.json').read_text())
    if (receipt.get('complete') is not True or
            receipt.get('schema') != 'conditional-geography-national-v1' or
            receipt.get('model') != MODEL or receipt.get('axes') != 2112):
        raise ValueError('A complete, model-bound national score receipt is required')
    area = float(receipt['domain_area_km2'])
    if not np.isfinite(area) or area <= 0:
        raise ValueError('Invalid geographic conditioning domain area')
    chunks = []
    for record in receipt['files']:
        path = (source / record['file']).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError('Source file escapes the scoring directory')
        if sha(path) != record['sha256']:
            raise ValueError('Scoring file checksum differs: ' + record['file'])
        part = pd.read_parquet(path)
        if len(part) != record['rows'] or not set(REQUIRED).issubset(part.columns):
            raise ValueError('Incomplete capture score columns: ' + record['file'])
        chunks.append(part)
    if not chunks:
        raise ValueError('National score receipt contains no score files')
    frame = pd.concat(chunks, ignore_index=True)
    if len(frame) != receipt['captures']:
        raise ValueError('National score row count does not reproduce')
    ids = frame.capture_id.to_numpy(dtype=np.int64)
    if np.any(ids < 0) or np.any(ids > 2**53 - 1) or frame.capture_id.duplicated().any():
        raise ValueError('Capture identifiers are duplicate or unsafe in the browser')
    if not np.isfinite(frame[['capture_e', 'capture_n']].to_numpy()).all():
        raise ValueError('Capture coordinates are missing')
    # The MC precision target is a diagnostic, never an image-admission rule.
    status = frame.status.astype(str).to_numpy()
    good = (frame.finite_in_domain_estimate.fillna(False).to_numpy(dtype=bool)
            if 'finite_in_domain_estimate' in frame
            else np.isin(status, ['ok', 'numerical_precision_not_met']))
    if not good.any():
        raise ValueError('No successful conditional-geography estimates')
    fields = frame.loc[good, ['entropy_bits', 'effective_area_km2', 'inside_fraction']].to_numpy()
    if (not np.isfinite(fields).all() or np.any(fields[:, 1] <= 0) or
            np.any(fields[:, 2] <= 0) or np.any(fields[:, 2] > 1)):
        raise ValueError('A supported score contains invalid scientific quantities')
    if not np.allclose(np.log2(fields[:, 1]), fields[:, 0], atol=1e-4, rtol=1e-6):
        raise ValueError('Entropy and effective geographic area disagree')
    # Monte Carlo entropy can very slightly exceed the uniform-domain maximum.
    # Preserve this estimate; never clip its scientific value to hide MC error.
    frame['supported'] = good
    frame['numerical_low_precision'] = good & (
        ~frame.precision_target_met.fillna(False).to_numpy(dtype=bool)
        if 'precision_target_met' in frame else status != 'ok')
    frame['homogeneity_display_percentile'] = np.nan
    if good.sum() == 1:
        frame.loc[good, 'homogeneity_display_percentile'] = 50.
    else:
        frame.loc[good, 'homogeneity_display_percentile'] = (
            100 * (rankdata(fields[:, 0], method='average') - 1) / (good.sum() - 1))
    frame['concentration_relative_uniform_bits'] = np.log2(area) - frame.entropy_bits
    return receipt, frame


def package_plonk_field(stage, source, *, tile_m=20000, max_points=100000,
                       manifold_cells=Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009/cells.parquet')):
    """Write lossless scientific-score columns with precise display coordinates.

    Float32 coordinates introduce at most 0.125 m public rendering error in
    Switzerland. Coordinates are never rounded before routing to storage tiles.
    Entropy/effective area use float64; display ranks use float32.
    """
    if tile_m <= 0 or max_points <= 0:
        raise ValueError('Invalid storage chunk size')
    source, stage = Path(source), Path(stage)
    receipt, frame = read_source(source)
    cdf = entropy_cdf(frame)
    target = stage / 'atlas/plonk_field'
    target.mkdir(parents=True, exist_ok=True)
    frame['_tile_e'] = np.floor(frame.capture_e / tile_m).astype('int64')
    frame['_tile_n'] = np.floor(frame.capture_n / tile_m).astype('int64')
    parts, max_position_error, metric_rows = [], 0., 0
    for (te, tn), tile in frame.groupby(['_tile_e', '_tile_n'], sort=True):
        tile = tile.sort_values('capture_id')
        for offset in range(0, len(tile), max_points):
            part = tile.iloc[offset:offset + max_points]
            n = len(part)
            native_xy = part[['capture_e', 'capture_n']].to_numpy(dtype='f8')
            display_xy = native_xy.astype('<f4')
            max_position_error = max(max_position_error, float(np.abs(display_xy - native_xy).max()))
            supported = part.supported.to_numpy()
            columns = {
                'capture_id': part.capture_id.to_numpy(dtype='<f8'),
                'e': display_xy[:, 0], 'n': display_xy[:, 1],
                'entropy_bits': part.entropy_bits.where(supported).to_numpy(dtype='<f8'),
                'effective_area_km2': part.effective_area_km2.where(supported).to_numpy(dtype='<f8'),
                'inside_fraction': part.inside_fraction.where(supported).to_numpy(dtype='<f4'),
                'homogeneity': part.homogeneity_display_percentile.to_numpy(dtype='<f4'),
                'supported': supported.astype('<u4'),
                'numerical_low_precision': part.numerical_low_precision.to_numpy(dtype='<u4'),
                'source_code': (part.source_code.to_numpy(dtype='<i4') if 'source_code' in part
                                else np.full(n, -1, dtype='<i4')),
                'verified_acquisition': (part.independent_support_eligible.fillna(False).to_numpy(dtype='<u4')
                                         if 'independent_support_eligible' in part
                                         else np.zeros(n, dtype='<u4')),
            }
            if 'entropy_se_nats' in part:
                columns['entropy_se_bits'] = (part.entropy_se_nats / np.log(2)).where(supported).to_numpy(dtype='<f4')
            name = f'points_{te}_{tn}_{offset // max_points}.bin.gz'
            record = _binary(target, name, columns)
            record.update(points=n, supported=int(supported.sum()),
                          bounds=[float(native_xy[:, 0].min()), float(native_xy[:, 1].min()),
                                  float(native_xy[:, 0].max()), float(native_xy[:, 1].max())])
            ok = part.loc[supported]
            record['summary'] = dict(
                captures=len(part), supported=len(ok),
                low_precision=int(ok.numerical_low_precision.sum()),
                entropy_sum=float(ok.entropy_bits.sum()),
                homogeneity_sum=float(ok.homogeneity_display_percentile.sum()),
                inside_fraction_sum=float(ok.inside_fraction.sum()),
                source_counts=[int((ok.source_code == k).sum()) if 'source_code' in ok else 0 for k in range(8)],
                verified=int(ok.independent_support_eligible.fillna(False).sum()) if 'independent_support_eligible' in ok else 0)
            parts.append(record)
            metric_rows += n
    if metric_rows != len(frame):
        raise ValueError('Point partition lost captures')
    # A 50 m grouping is used only when it occupies less than one screen pixel.
    # It stores sums/counts of *individual* scores for point rendering; close
    # views always use the exact capture records above.
    valid = frame.loc[frame.supported].copy()
    valid['_display_e'] = np.floor(valid.capture_e / 50).astype('int64')
    valid['_display_n'] = np.floor(valid.capture_n / 50).astype('int64')
    overview = valid.groupby(['_display_e', '_display_n'], sort=True).agg(
        e=('capture_e', 'mean'), n=('capture_n', 'mean'),
        entropy_bits=('entropy_bits', 'mean'), count=('capture_id', 'size')).reset_index(drop=True)
    overview_parts = []
    for start in range(0, len(overview), 250000):
        part = overview.iloc[start:start + 250000]
        record = _binary(target, f'overview_{start:07d}.bin.gz', {
            'e': part.e.to_numpy(dtype='<f4'), 'n': part.n.to_numpy(dtype='<f4'),
            'entropy_bits': part.entropy_bits.to_numpy(dtype='<f4'),
            'count': part['count'].to_numpy(dtype='<u4')})
        record['points'] = len(part)
        overview_parts.append(record)
    status_counts = {str(k): int(v) for k, v in frame.status.value_counts(dropna=False).items()}
    manifest = dict(schema='plonk-capture-field-v1', complete=True, metric_id=METRIC,
        model=MODEL, axes=2112, crs='EPSG:2056', captures=len(frame),
        supported=int(frame.supported.sum()), status_counts=status_counts,
        low_precision_captures=int(frame.numerical_low_precision.sum()),
        admission='All source-declared finite in-domain estimates, including numerical diagnostic flags. MC precision is not a geographic-admission threshold.',
        domain_area_km2=receipt['domain_area_km2'], parts=parts, palette_stops_rgb=PALETTE,
        overview=dict(parts=overview_parts, spacing_m=50, captures=int(overview['count'].sum()),
                      use='Rendering only, when 50 m occupies less than one screen pixel. Capture-weighted score and position, never an area posterior.'),
        storage=dict(tile_m=tile_m, max_points=max_points,
                     meaning='Spatial retrieval containers only. No averaging, cell scores, or geographic predictions.'),
        display=dict(reference='Equal weight per finite in-domain scored capture across the national scoring population, including flagged numerical-precision estimates.',
                     entropy_cdf_knots=cdf,
                     homogeneity='National midrank percentile of conditional geographic entropy; higher means a less geographically specific visual profile.',
                     uniqueness='100 minus the homogeneity display percentile. A display rank, not a percentage of unique landscape.',
                     formula='100 * (average_rank(entropy_bits) - 1) / (supported_captures - 1)',
                     coordinates='Original capture positions stored as float32 for display only.',
                     max_coordinate_absolute_error_m=max_position_error),
        measurement=dict(input='All 2,112 frozen observed visual coordinates of each recorded capture.',
                         posterior='Continuous conditional geographic probability, normalized within Switzerland.',
                         entropy_bits='Minus the expected log2 density measured per square kilometre.',
                         effective_area_km2='2 ** entropy_bits; the area of a uniform distribution with the same entropy.',
                         concentration_relative_uniform_bits='log2(Swiss domain area in km²) minus entropy_bits.',
                         limits='A model-based proxy for geographic specificity within Switzerland. Dense probability in several distant locations can have the same entropy as one compact location. No claim of change through time.'),
        provenance=_public_provenance(dict(source_receipt_sha256=sha(source / 'NATIONAL.json'),
                        checkpoint=receipt.get('checkpoint'), validation=receipt.get('validation'),
                        scope=receipt.get('scope'), source_files=receipt['files'],
                        evidence_url='/atlas/plonk_field/evidence/', packager_sha256=sha(__file__))),
        checks=dict(unique_capture_ids=True, all_source_rows_preserved=True,
                    effective_area_matches_entropy=True, failed_scores_remain_missing=True,
                    no_spatial_profile_averaging=True, binary_roundtrip=True))
    if manifold_cells is not None:
        manifest['manifold_summary'] = aggregate_manifold(target, frame, manifold_cells)
    _json(target / 'PLONK_FIELD.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    args = parser.parse_args()
    result = package_plonk_field(args.stage, args.source)
    print(json.dumps({key: result[key] for key in ('schema', 'captures', 'supported', 'status_counts')}))


if __name__ == '__main__':
    main()
