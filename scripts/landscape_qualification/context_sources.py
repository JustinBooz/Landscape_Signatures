"""Metadata-only audit of the two pre-nominated R4 context fields.

Reads definitions, file identities and Parquet footers only. No target values,
photographs, model features or scientific outcomes are inspected.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CONTEXT = Path('/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1')
FOOTPRINTS = Path('/media/jubooz/DISK_2/human_study_metadata_cpu_20261007/v1/sources/footprint_features')
FIELDS = {
    'road__endpoint_branch_count_1024m': (
        'point_context/road', '', 'national_study_point_context_20261007.py'),
    'building_full_record_area_mean_m2_centre_allocation': (
        'neighborhood_buildings', 'r1024', 'national_study_neighborhoods_v2_20261007.py'),
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def declared_stat(binding):
    p = Path(binding['path'])
    try:
        s = p.stat()
        return {'path': str(p), 'resolved': str(p.resolve()), 'exists': True,
                'size_matches': s.st_size == binding['bytes'],
                'mtime_matches': s.st_mtime_ns == binding['mtime_ns'],
                'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}
    except OSError as e:
        return {'path': str(p), 'exists': False, 'error_type': type(e).__name__}


def audit():
    registry = json.loads((CONTEXT / 'verified_bundle/FIELDS.json').read_text())
    bundle = json.loads((CONTEXT / 'verified_bundle/DONE.json').read_text())
    captured = digest(CONTEXT / 'captures/DONE.json')
    result = {'schema': 'qualification.context_sources.v1',
              'scope': 'Metadata/schema inspection, not context outcome or population qualification',
              'instrument_sha256': digest(Path(__file__)),
              'registry_sha256': digest(CONTEXT / 'verified_bundle/FIELDS.json'),
              'fields': {}, 'capture_receipt_sha256': captured}
    for name, (owner, subdir, producer) in FIELDS.items():
        stage = CONTEXT / owner
        inputs = json.loads((stage / 'INPUTS.json').read_text())
        done = json.loads((stage / 'DONE.json').read_text())
        bundle_key = str(Path(owner) / subdir)
        recorded = next(x for x in bundle['sources'] if x['source'] == bundle_key)
        files = sorted((stage / subdir).glob('part-*.parquet'))
        if not files:
            raise ValueError(f'No context partitions: {stage / subdir}')
        headers = []
        for index in sorted({0, len(files)//2, len(files)-1}):
            p = files[index]
            pf = pq.ParquetFile(p)
            names = pf.schema_arrow.names
            if name not in names or 'capture_id' not in names:
                raise ValueError(f'Field/key absent: {p}')
            headers.append({'path': str(p), 'rows': pf.metadata.num_rows,
                            'field_type': str(pf.schema_arrow.field(name).type),
                            'support_columns': [c for c in names if any(s in c for s in
                                ('radius', 'record_count', 'lower', 'upper', 'count', 'status'))]})
        result['fields'][name] = {
            'registry_definition': registry[name], 'owner': owner, 'radius_m': 1024,
            'partitions_located': len(files), 'sampled_partition_headers': headers,
            'inputs_sha256': digest(stage / 'INPUTS.json'),
            'inputs_match_done': digest(stage / 'INPUTS.json') == done['inputs_sha256'],
            'done_matches_verified_bundle': digest(stage / 'DONE.json') == recorded['source_receipt_sha256'],
            'capture_binding_matches': inputs.get('capture_receipt_sha256', inputs.get('captures_sha256')) == captured,
            'producer_path': str(ROOT / 'scripts/one_off' / producer),
            'producer_matches': digest(ROOT / 'scripts/one_off' / producer) == inputs['implementation_sha256'],
            'source_stat_checks': [declared_stat(b) for b in inputs['source_files']],
            'source_full_payload_hashes_recomputed': False,
            'historical_done': done,
        }
        if (stage / 'METHOD.json').exists():
            method = json.loads((stage / 'METHOD.json').read_text())
            result['fields'][name]['method'] = {
                'sha256_matches_done': digest(stage / 'METHOD.json') == done['method_sha256'],
                'scope': method['scope'], 'coordinate_error_bound_m': method['coordinate_error_bound_m']}
    footprint_input = json.loads((FOOTPRINTS / 'INPUTS.json').read_text())
    result['footprint_provenance'] = {
        'inputs_sha256': digest(FOOTPRINTS / 'INPUTS.json'),
        'geometry_stat': declared_stat(footprint_input['inputs']['geometry']),
        'registry_stat': declared_stat(footprint_input['inputs']['registry']['file']),
        'match_definition': footprint_input['inputs']['match'],
        'geometry_named_edition': 'SWISSTLM3D_2026_LV95_LN02',
        'observation_vintage_qualified': False,
    }
    result['remaining'] = [
        'Selected and full authorized city/capture identity joins and actual support/missingness counts.',
        'Protected-role exclusion before reading targets for development; no final outcomes inspected here.',
        'Observation-level geometry vintage, inventory coverage and compatibility with photograph dates.',
        'Shared-source footprint and acquisition dependence, buffered folds and independent block counts.',
        'Meaningful effect/precision criteria and complete read/fit/control/uncertainty operating cost.',
        'Full source payload and imported-helper chain verification where required for admission.',
    ]
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    r = audit()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(r, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({name: {k: v for k, v in field.items() if k in
        ['inputs_match_done', 'done_matches_verified_bundle', 'capture_binding_matches', 'producer_matches', 'partitions_located']}
        for name, field in r['fields'].items()}, indent=2))
