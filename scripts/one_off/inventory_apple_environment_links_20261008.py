"""Extract the verified environmental bundle for exact linked canonical captures.

This is an inventory join, not a new environmental estimator. Measurement
coordinates, source dates, support and uncertainty remain those of the national
bundle. In particular, no nearest-capture substitution or historical change
inference is performed here. Production execution belongs in the shared CPU gate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


NATIONAL = Path('/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1')
TILED = {'neighborhood_cultural', 'neighborhood_geometry',
         'neighborhood_predictors', 'neighborhood_rasters', 'neighborhood_terrain'}
KEYS = {'capture_id', 'capture_e', 'capture_n', 'radius_m'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_table(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    pq.write_table(table, temporary, compression='zstd')
    temporary.replace(path)


def output_record(path, base, rows=None):
    result = dict(path=str(path.relative_to(base)), bytes=path.stat().st_size,
                  sha256=digest(path))
    if rows is not None:
        result['rows'] = rows
    return result


def validate_captures(table):
    required = ['capture_id', 'capture_e', 'capture_n']
    if not set(required).issubset(table.column_names):
        raise ValueError('Canonical capture table lacks identity or coordinates')
    if not pa.types.is_integer(table.schema.field('capture_id').type):
        raise ValueError('Canonical capture IDs must be integers')
    if any(table[c].null_count for c in required):
        raise ValueError('Null canonical identity or coordinate')
    table = table.sort_by([('capture_id', 'ascending')])
    ids = table['capture_id'].to_numpy()
    xy = np.column_stack([table[c].to_numpy() for c in required[1:]])
    if len(np.unique(ids)) != len(ids) or (ids < 0).any():
        raise ValueError('Duplicate or invalid canonical capture ID')
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite canonical coordinate')
    return table, ids, xy


def verify_identity(table, ids, xy, seen, radius):
    current = table['capture_id'].to_numpy()
    index = np.searchsorted(ids, current)
    if (index >= len(ids)).any() or not np.array_equal(ids[index], current):
        raise ValueError('Unexpected canonical identity in extracted source')
    if len(np.unique(current)) != len(current) or seen[index].any():
        raise ValueError('Duplicated source identity')
    for j, column in enumerate(['capture_e', 'capture_n']):
        if column in table.column_names and not np.array_equal(table[column].to_numpy(), xy[index, j]):
            raise ValueError('Source coordinate differs from linked canonical coordinate')
    if radius is not None:
        if 'radius_m' not in table.column_names or not np.all(table['radius_m'].to_numpy() == radius):
            raise ValueError('Source radius differs from registered radius')
    seen[index] = True


def products(registry, radii):
    sources = sorted({entry['source'] for entry in registry.values()})
    for source in sources:
        is_neighborhood = source.startswith('neighborhood_')
        for radius in radii if is_neighborhood else [None]:
            key = source + (f'/r{radius:g}' if radius is not None else '')
            yield source, radius, key


def source_names(source, ids, xy):
    if source in TILED:
        tiles = np.floor(xy / 8000).astype(np.int64)
        return {f'{e}_{n}.parquet' for e, n in tiles}
    return {f'part-{index:05d}.parquet' for index in np.unique(ids // 50000)}


def copy_bound_file(source, destination, base, expected=None):
    actual = digest(source)
    if expected is not None and actual != expected:
        raise ValueError('Bound source changed: ' + str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if digest(destination) != actual:
            raise ValueError('Existing copied provenance changed: ' + str(destination))
    else:
        temporary = destination.with_suffix(destination.suffix + '.tmp')
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    return output_record(destination, base)


def consolidate_product(out, ids, xy, source, radius, key, records, registry, previous=None):
    """Materialize one canonical-ID-sorted table, applying only registered fills."""
    target = out / 'environment' / 'products' / (key.replace('/', '__') + '.parquet')
    field_names = sorted(name for name, entry in registry.items() if entry['source'] == source)
    key_types = [('capture_id', pa.int64()), ('capture_e', pa.float64()), ('capture_n', pa.float64())]
    if radius is not None:
        key_types.append(('radius_m', pa.float64()))
    schema = pa.schema(key_types + [(name, pa.type_for_alias(registry[name]['type'])) for name in field_names])
    if previous is not None:
        if not target.exists() or digest(target) != previous['sha256']:
            raise ValueError('Consolidated environmental artifact changed: ' + str(target))
        table = pq.read_table(target)
        if table.schema.remove_metadata() != schema:
            raise ValueError('Consolidated schema differs from registered schema')
    else:
        tables = []
        for record in records:
            partition = pq.read_table(out / record['path'])
            local_ids = partition['capture_id'].to_numpy()
            index = np.searchsorted(ids, local_ids)
            values = []
            for field in schema:
                name = field.name
                if name in partition.column_names:
                    value = pc.cast(partition[name], field.type, safe=True)
                elif name in ['capture_e', 'capture_n']:
                    value = pa.array(xy[index, 0 if name == 'capture_e' else 1], type=field.type)
                elif name == 'radius_m':
                    value = pa.repeat(pa.scalar(radius, type=field.type), len(partition))
                elif registry[name]['missing_field_value'].startswith('zero'):
                    value = pa.repeat(pa.scalar(0, type=field.type), len(partition))
                else:
                    value = pa.nulls(len(partition), type=field.type)
                values.append(value)
            tables.append(pa.Table.from_arrays(values, schema=schema))
        # The registry supplies the union schema, including source classes absent
        # from every selected tile. Casts above preserve that schema across parts.
        table = pa.concat_tables(tables) if tables else pa.Table.from_batches([], schema=schema)
        table = table.sort_by([('capture_id', 'ascending')])
    if not np.array_equal(table['capture_id'].to_numpy(), ids):
        raise ValueError('Consolidated environmental table omits or duplicates identities')
    seen = np.zeros(len(ids), dtype=bool)
    verify_identity(table, ids, xy, seen, radius)
    if not seen.all():
        raise ValueError('Consolidated environmental coverage is incomplete')
    if previous is None:
        write_table(target, table)
    return dict(**output_record(target, out, len(table)), columns=len(schema),
                source_fields=len(field_names), sorted_by='capture_id',
                absent_field_policy='Only registry-designated zero mapped measures are filled with zero per partition; all other absent fields remain null.')


def load_national_contract(national):
    """Check both distinct registries against the receipts that actually own them."""
    verification = national / 'verified_bundle'
    ready = json.loads((national / 'READY.json').read_text())
    accepted = json.loads((verification / 'DONE.json').read_text())
    final = json.loads((national / 'final_acceptance.json').read_text())
    if not final['passed'] or digest(national / 'READY.json') != final['ready_sha256']:
        raise ValueError('National readiness receipt changed after final acceptance')
    if not ready['metadata_bundle_verified'] or not accepted['all_sources_identity_checked']:
        raise ValueError('National metadata generation has not passed identity verification')
    # READY calls the scientific field disposition the registry; the bundle's
    # DONE separately binds the exact machine-readable field/type registry.
    if digest(national / 'column_readiness.json') != ready['registry_sha256']:
        raise ValueError('National column disposition changed after acceptance')
    if digest(verification / 'DONE.json') != ready['bundle_receipt_sha256']:
        raise ValueError('National bundle receipt changed after acceptance')
    if digest(verification / 'FIELDS.json') != accepted['field_registry_sha256']:
        raise ValueError('National field registry changed after bundle verification')
    if digest(national / 'context_surveys.json') != ready['context_surveys_receipt_sha256']:
        raise ValueError('National survey context binding changed after acceptance')
    disposition = json.loads((national / 'column_readiness.json').read_text())
    if disposition['bundle_receipt_sha256'] != ready['bundle_receipt_sha256']:
        raise ValueError('Field disposition refers to a different metadata generation')
    if Path(disposition['field_registry_path']).resolve() != (verification / 'FIELDS.json').resolve():
        raise ValueError('Field disposition names a different exact field registry')
    registry = json.loads((verification / 'FIELDS.json').read_text())
    if len(registry) != accepted['fields'] or accepted['fields'] != ready['fields']:
        raise ValueError('Accepted metadata field count differs between receipts')
    if not final['rows'] == ready['rows'] == accepted['rows'] == disposition['population_rows']:
        raise ValueError('Accepted metadata population differs between receipts')
    if not ready['radii'] == accepted['radii'] == disposition['radii']:
        raise ValueError('Accepted metadata radii differ between receipts')
    return ready, accepted, registry


def extract_product(out, captures, ids, xy, source, radius, key, report, registry):
    """Preserve source partitions and variable schemas, with keyed coverage checks."""
    directory = out / 'environment' / 'tables' / key
    receipt_path = out / 'environment' / 'receipts' / (key.replace('/', '__') + '.json')
    required = source_names(source, ids, xy)
    by_name = {}
    for record in report['outputs']:
        name = Path(record['path']).name
        if name in by_name:
            raise ValueError('Ambiguous source basename in verified product: ' + key)
        by_name[name] = record
    if required - set(by_name):
        raise ValueError('Required canonical partition absent: ' + key)
    chosen = [by_name[name] for name in sorted(required)]
    expected = dict(source=source, radius_m=radius, capture_rows=len(ids),
                    inputs=[dict(path=r['path'], sha256=r['sha256']) for r in chosen])
    previous = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    if previous is not None and previous['binding'] != expected:
        raise ValueError('Changed source binding on resume: ' + key)
    previous_outputs = {Path(r['path']).name: r for r in previous['outputs']} if previous else {}
    seen = np.zeros(len(ids), dtype=bool)
    records = []
    field_rows = {}
    values = pa.array(ids)
    for record in chosen:
        path = Path(record['path'])
        target = directory / path.name
        old = previous_outputs.get(path.name)
        if old is not None:
            if not target.exists() or digest(target) != old['sha256']:
                raise ValueError('Extracted environmental artifact changed: ' + str(target))
            # The source is hashed again even on resume: read-back must not certify
            # a stale output if a supposedly immutable source was replaced.
            if digest(path) != record['sha256']:
                raise ValueError('Source changed after national verification: ' + str(path))
            table = pq.read_table(target)
        else:
            if digest(path) != record['sha256']:
                raise ValueError('Source changed after national verification: ' + str(path))
            original = pq.read_table(path)
            table = original.filter(pc.is_in(original['capture_id'], value_set=values))
            table = table.sort_by([('capture_id', 'ascending')])
            write_table(target, table)
        verify_identity(table, ids, xy, seen, radius)
        for column in table.column_names:
            if column not in KEYS:
                if column not in registry or registry[column]['source'] != source:
                    raise ValueError('Field owner differs from verified registry: ' + column)
                field_rows[column] = field_rows.get(column, 0) + len(table)
        records.append(dict(**output_record(target, out, len(table)),
                            source_path=str(path), source_sha256=record['sha256']))
    if not seen.all():
        raise ValueError(f'{key} omits {int((~seen).sum())} linked canonical captures')
    fields = {name: dict(present_rows=field_rows.get(name, 0),
                        absent_field_rows=len(ids) - field_rows.get(name, 0),
                        absent_field_meaning=entry['missing_field_value'])
              for name, entry in registry.items() if entry['source'] == source}
    consolidated = consolidate_product(out, ids, xy, source, radius, key, records, registry,
                                       previous.get('consolidated_output') if previous else None)
    receipt = dict(binding=expected, source=key, rows=len(ids),
                   every_linked_capture_present=True, outputs=records, fields=fields,
                   consolidated_output=consolidated)
    dump(receipt_path, receipt)
    print(json.dumps(dict(environment_source=key, captures=len(ids), files=len(records))), flush=True)
    return dict(source=key, rows=len(ids), files=len(records),
                fields=len(fields), receipt=output_record(receipt_path, out), outputs=records,
                consolidated_output=consolidated)


def build(out: Path, national: Path = NATIONAL):
    out = Path(out).resolve()
    national = Path(national).resolve()
    start = time.time()
    source_capture = out / 'corpus_captures.parquet'
    captures, ids, xy = validate_captures(pq.read_table(source_capture))
    verification = national / 'verified_bundle'
    ready, accepted, registry = load_national_contract(national)
    if len(ids) and int(ids[-1]) >= accepted['rows']:
        raise ValueError('Canonical ID lies outside verified national population')
    radii = accepted['radii']
    product_specs = list(products(registry, radii))
    reports = {}
    for _, _, key in product_specs:
        path = verification / (key.replace('/', '__') + '.json')
        reports[key] = (path, json.loads(path.read_text()))
    contract = dict(implementation_sha256=digest(__file__),
                    canonical_capture_sha256=digest(source_capture),
                    canonical_capture_rows=len(ids), national_root=str(national),
                    final_acceptance_sha256=digest(national / 'final_acceptance.json'),
                    ready_sha256=digest(national / 'READY.json'),
                    column_readiness_sha256=digest(national / 'column_readiness.json'),
                    bundle_receipt_sha256=digest(verification / 'DONE.json'),
                    registry_sha256=digest(verification / 'FIELDS.json'),
                    source_reports={key: digest(path) for key, (path, _) in reports.items()},
                    survey_receipt_sha256=digest(national / 'context_surveys.json'),
                    radii=radii, nearest_coordinate_substitution=False,
                    new_environmental_measurements_computed=False)
    root = out / 'environment'
    root.mkdir(parents=True, exist_ok=True)
    inputs = root / 'INPUTS.json'
    if inputs.exists() and json.loads(inputs.read_text()) != contract:
        raise ValueError('Changed-input environmental inventory resume refused')
    dump(inputs, contract)
    provenance = []
    for relative in ['READY.json', 'final_acceptance.json', 'column_readiness.json',
                     'context_surveys.json', 'verified_bundle/DONE.json', 'verified_bundle/FIELDS.json']:
        path = national / relative
        provenance.append(copy_bound_file(path, root / 'provenance' / relative, out))
    provenance.append(copy_bound_file(verification / 'FIELDS.json', root / 'FIELDS.json', out,
                                      accepted['field_registry_sha256']))
    records = []
    copied_stage_provenance = set()
    for source, radius, key in product_specs:
        path, report = reports[key]
        provenance.append(copy_bound_file(path, root / 'provenance' / 'verified_bundle' / path.name, out))
        if source not in copied_stage_provenance:
            for name in ['DONE.json', 'INPUTS.json', 'METHOD.json', 'SOURCE_SUMMARY.json']:
                stage_file = national / source / name
                if stage_file.exists():
                    if name == 'DONE.json' and digest(stage_file) != report['source_receipt_sha256']:
                        raise ValueError('Source stage receipt changed: ' + source)
                    provenance.append(copy_bound_file(stage_file, root / 'provenance' / 'source_stages' / source / name, out))
            copied_stage_provenance.add(source)
        records.append(extract_product(out, captures, ids, xy, source, radius, key, report, registry))
    # These relatively small tables retain all support categories and codebooks.
    # They remain separate contextual records; copying is not a site-level join.
    survey_binding = json.loads((national / 'context_surveys.json').read_text())
    surveys = []
    for name, survey in survey_binding.items():
        for record in survey['outputs']:
            source = Path(record['path'])
            target = root / 'survey_context_reference' / name / source.name
            result = copy_bound_file(source, target, out, record['sha256'])
            surveys.append(dict(**result, source_path=str(source), source_sha256=record['sha256'],
                                source_rows=record['rows'], reference_only=True, scope=survey['scope']))
    dictionary = dict(
        fields=registry, keys={
            'capture_id': 'Exact canonical capture identity; join to ../corpus_captures.parquet.',
            'capture_e': 'Canonical measurement easting, EPSG:2056; not automatically the current Apple coordinate.',
            'capture_n': 'Canonical measurement northing, EPSG:2056; not automatically the current Apple coordinate.',
            'radius_m': 'Neighborhood radius in metres; all prepared radii retained and no primary radius adopted.'},
        table_layout='tables/<source>[/r<radius>]/<source partition>.parquet; join by capture_id, never by row order.',
        consolidated_table_layout='products/<source with slashes replaced by double underscores>[__r<radius>].parquet; one table per product, sorted by capture_id and containing the complete registered source schema.',
        consolidated_missing_field_policy='Absent registry-designated zero mapped measures are filled only for the applicable partition. Every other absent field remains null. Original source partitions and absent-field row counts are retained for audit.',
        endpoint_join='../endpoint_corpus_links.parquet supplies endpoint-specific identity, displacement and date qualifications.',
        missing_endpoint_rule='No exact linked canonical capture means no canonical environmental table join. Do not substitute nearest coordinates.',
        source_field_policy='Original fields, source categories, vintage, support and uncertainty are preserved. The readiness registry determines permitted interpretation; physically present legacy/raw fields are not automatically valid predictors.',
        variable_schema_rule='Some tile columns are absent. Use each field missing_field_value; do not fill all absent fields with zero.',
        temporal_scope='Dated contextual measurements at canonical coordinates. They do not reconstruct separate 2021 and 2026 environments, and differences between nearby coordinates are not temporal environmental change.',
        survey_join_rules={
            'labes': 'Municipality estimates join captures.survey_context_bfs_2020 to context_id only with support=municipality_2020. National and regional supports remain separate. Null/unmatched contexts stay missing.',
            'zurich': 'Copied city/district/year distributions and codebook are contextual references. No district assignment is inferred here. City support_id 261 may be used only with independently established Zürich municipal membership.'},
        pending_new_coordinates='Unlinked/new provider coordinates require a separate derivation generation before endpoint-exact contextual fields can be claimed.',
        products=[{k: v for k, v in record.items() if k != 'outputs'} for record in records])
    dump(root / 'DATA_DICTIONARY.json', dictionary)
    receipt = dict(complete=True, elapsed_seconds=time.time() - start,
                   exact_linked_canonical_captures=len(ids), registered_fields=len(registry),
                   radii=radii, primary_radius_adopted=False,
                   environmental_measurements_at='canonical capture coordinates',
                   all_products_cover_every_linked_capture=True,
                   endpoint_exact_coordinates_assumed=False,
                   historical_environment_reconstructed=False,
                   nearest_coordinate_substitution=False,
                   unknown_or_unlinked_endpoints='Remain unjoined in endpoint_corpus_links.parquet; not filtered from pair inventory.',
                   inputs=output_record(inputs, out),
                   data_dictionary=output_record(root / 'DATA_DICTIONARY.json', out),
                   products=records, provenance=provenance,
                   survey_context_references=surveys)
    dump(out / 'environment_receipt.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.out)


if __name__ == '__main__':
    main()
