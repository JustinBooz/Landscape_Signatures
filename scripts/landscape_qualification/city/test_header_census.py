"""Generated-only tests of city.header_census. Every file is produced here in the shape the producer SOURCE
writes (large_string / int32 sidecars, one row group per table, gapped national ids, mixed-city shards, absent
parts with skipped relation triples, a shard without any decodable image, an all-null column). Feature and
payload cells hold sentinels, so a test can prove that none of them reaches any output."""
import hashlib
import io
import json
import os
import shutil
import sqlite3
import struct
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import header_census as H
from .receipts import ChangedInputError, ResourceBoundError

SENTINEL, SENTINEL_NUMBER = 'SENTINELVALUE', 0.8675309123
LS, I32, I64, F8, B = pa.large_string(), pa.int32(), pa.int64(), pa.float64(), pa.bool_()
SHARDS = {  # stem -> (first national row of the embedding file, national ids offsets, statuses, absent parts, flag)
    'native_a-000001': (1000, (0, 3, 4, 9, 17, 30), 'ok', {}, None),
    'native_a-000002': (1100, (1, 2, 8, 20, 21), 'ok', {(8, 6): (7,)}, None),        # image 8: slot 7 absent, layer 6
    'native_b-000001': (1200, (0, 1, 2, 3), 'ok', {}, None),                            # contiguous ids
    'native_b-000002': (1300, (5, 6), 'undecodable', {}, None),                          # no decodable image
    'native_c-000001': (1400, (2, 50, 51), 'ok', {}, 'null_column')}
CITY_OF = lambda index: 'biel' if index % 2 else 'zurich'                                # mixed inside every shard


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(rows, types):
    if not rows:                    # the producer adds registered fields as None: null-typed, zero rows
        return pa.table({name: pa.array([], pa.null()) for name in ('global_index', 'layer')})
    return pa.table({n: pa.array([r.get(n) for r in rows], type=t) for n, t in types.items()})


def make_fixture(root, shards=SHARDS):
    root = Path(root)
    city, bank, ledger_dir = root / 'src' / 'city', root / 'src' / 'bank', root / 'ledger'
    for folder in (city / 'store', city / 'graphs', bank, ledger_dir):
        folder.mkdir(parents=True)
    marker = json.dumps({'schema': H.FIXTURE_SCHEMA, 'contains_measurements': False})
    (city / H.FIXTURE_MARKER).write_text(marker)
    (bank / H.FIXTURE_MARKER).write_text(marker)
    code = {'scene_graph_pass.py': 'a' * 64, 'scene_graph_assemble.py': 'b' * 64}
    db = sqlite3.connect(ledger_dir / 'identity.sqlite')
    db.execute('CREATE TABLE generated_fixture(note TEXT)')
    db.execute('CREATE TABLE shards(stem TEXT PRIMARY KEY,sidecar_sha TEXT,receipt_sha TEXT,row_count INTEGER)')
    db.execute('CREATE TABLE observations(global_index INTEGER PRIMARY KEY,image_uid TEXT UNIQUE NOT NULL,'
               'embedding_file TEXT NOT NULL,row_index_in_file INTEGER,sample_key TEXT,image_type TEXT,source TEXT,'
               'array_row INTEGER,status TEXT,pixel_sha256 TEXT,E_bits_hex TEXT,camera_json TEXT,camera_sha256 TEXT,'
               'place INTEGER,UNIQUE(embedding_file,array_row))')
    parts, total = [], 0
    for stem, (first, offsets, status, absent, flag) in shards.items():
        ids, n = [first + o for o in offsets], len(offsets)
        ident = lambda i, k: {'global_index': i, 'image_uid': f'uid-{SENTINEL}-{i}', 'embedding_file': stem + '.pt',
                              'row_index_in_file': i - first, 'sample_key': f'key-{SENTINEL}-{i}',
                              'image_type': 'generated', 'pixel_sha256': hashlib.sha256(b'%d' % i).hexdigest(),
                              'atom_codes_sha256': hashlib.sha256(b'c%d' % i).hexdigest(),
                              'status': status, 'support_patches': 500 + k}
        sidecar = [{**ident(i, k), 'array_row': k, 'E_bits_hex': f'{i:016x}', 'E': 9, 'place': 77 + i,
                    'source': CITY_OF(i), 'camera_json': json.dumps({'note': SENTINEL})} for k, i in enumerate(ids)]
        pq.write_table(table(sidecar, {
            'global_index': I32, 'image_uid': LS, 'embedding_file': LS, 'row_index_in_file': I32, 'sample_key': LS,
            'image_type': LS, 'E': pa.uint8(), 'E_bits_hex': LS, 'place': I32, 'source': LS, 'status': LS,
            'support_patches': I64, 'array_row': I64, 'camera_json': LS, 'pixel_sha256': LS,
            'atom_codes_sha256': LS}), city / 'store' / f'{stem}.sidecar.parquet')
        scenes = [{**ident(i, k), 'schema': H.GRAPH_SCHEMA, 'lv95_easting': SENTINEL_NUMBER,
                   'provenance_json': SENTINEL} for k, i in enumerate(ids)]
        nodes, edges, relations = [], [], []
        for i in ids if status == 'ok' else ():
            for layer in (6, 12, 18, 24):
                gone = set(absent.get((i - first, layer), ()))
                for slot in range(8):
                    nodes.append({'global_index': i, 'layer': layer, 'heap_id': slot + 7, 'exists': slot not in gone,
                                  **({} if slot in gone else {
                                      'area_share': SENTINEL_NUMBER, 'patches': 86753, 'centroid_row': SENTINEL_NUMBER,
                                      'cls_attention_heads': [SENTINEL_NUMBER] * 16})})
                for a in range(8):
                    for b in range(a + 1, 8):
                        both = not gone & {a, b}
                        edges.append({'global_index': i, 'layer': layer, 'node_a': a + 7, 'node_b': b + 7,
                                      'both_exist': both, **({'attention_a_to_b': SENTINEL_NUMBER, 'touches': True,
                                                              'semantic_cos': SENTINEL_NUMBER,
                                                              'occludes': SENTINEL if flag else 'none',
                                                              'relative_depth': None if flag else SENTINEL}
                                                             if both else {})})
                for middle in range(8):
                    for a in range(8):
                        for b in range(a + 1, 8):
                            if middle in (a, b) or gone & {a, b, middle}:
                                continue                            # the producer skips these triples
                            relations.append({'global_index': i, 'layer': layer, 'node_middle': middle + 7,
                                              'node_a': a + 7, 'node_b': b + 7, 'depth_between': True})
        graphs = city / 'graphs'
        pq.write_table(table(scenes, {
            'global_index': I64, 'image_uid': LS, 'embedding_file': LS, 'row_index_in_file': I64, 'sample_key': LS,
            'image_type': LS, 'status': LS, 'lv95_easting': F8, 'schema': LS, 'provenance_json': LS,
            'pixel_sha256': LS, 'atom_codes_sha256': LS, 'support_patches': I64}), graphs / f'{stem}.scenes.parquet')
        pq.write_table(table(nodes, {
            'global_index': I64, 'layer': I64, 'heap_id': I64, 'exists': B, 'area_share': F8, 'patches': I64,
            'centroid_row': F8, 'cls_attention_heads': pa.list_(F8)}), graphs / f'{stem}.nodes.parquet')
        pq.write_table(table(edges, {
            'global_index': I64, 'layer': I64, 'node_a': I64, 'node_b': I64, 'both_exist': B,
            'attention_a_to_b': F8, 'touches': B, 'semantic_cos': F8, 'occludes': LS,
            'relative_depth': pa.null() if flag else LS}), graphs / f'{stem}.edges.parquet')
        pq.write_table(table(relations, {
            'global_index': I64, 'layer': I64, 'node_middle': I64, 'node_a': I64, 'node_b': I64,
            'depth_between': B}), graphs / f'{stem}.relations.parquet')
        np.savez(city / 'store' / f'{stem}.npz', labels=np.full((n, 4, 1089), 86, np.uint8),
                 global_index=np.asarray(ids, np.int32), support=np.full((n, 137), 0x86, np.uint8),
                 cell_depth=np.full((n, 33, 33), SENTINEL_NUMBER, np.float32))
        np.savez_compressed(graphs / f'{stem}.part_atoms.npz', act_data=np.full(64, SENTINEL_NUMBER, np.float32))
        ok = n if status == 'ok' else 0
        store_receipt = {'complete': True, 'schema': H.GRAPH_SCHEMA, 'stem': stem, 'rows': n, 'ok': ok,
                         'undecodable': n - ok, 'failed': 0, 'missing': 0, 'identity_cos_median': SENTINEL_NUMBER,
                         'dependencies': {'code': code, 'rule': 'U8E8', 'ledger_rows': 'c' * 64,
                                          'atom_inputs': {'/generated/primary_bits.npy': 'd' * 64}},
                         'npz_sha256': sha(city / 'store' / f'{stem}.npz'),
                         'sidecar_sha256': sha(city / 'store' / f'{stem}.sidecar.parquet')}
        (city / 'store' / f'{stem}.receipt.json').write_text(json.dumps(store_receipt, indent=1))
        (graphs / f'{stem}.receipt.json').write_text(json.dumps({
            'complete': True, 'schema': H.GRAPH_SCHEMA, 'stem': stem, 'scenes': n, 'scenes_ok': ok,
            'nodes': len(nodes), 'nodes_existing': sum(r['exists'] for r in nodes), 'edges': len(edges),
            'relations': len(relations), 'atoms_format': 'part_atom_csr_v1', 'words_joined': True,
            'dependencies': {'code': code, 'fast_assembler': 'e' * 64, 'atoms_format': 'part_atom_csr_v1',
                             'store_sha256': store_receipt['npz_sha256'], 'words_sha256': 'f' * 64,
                             'sidecar_sha256': store_receipt['sidecar_sha256'], 'context': SENTINEL},
            **{f'{t}_sha256': sha(graphs / f'{stem}.{t}.parquet') for t in H.TABLES},
            'part_atoms_sha256': sha(graphs / f'{stem}.part_atoms.npz')}, indent=1))
        db.execute('INSERT INTO shards VALUES (?,?,?,?)', (stem, store_receipt['sidecar_sha256'],
                                                           sha(city / 'store' / f'{stem}.receipt.json'), n))
        for k, i in enumerate(ids):
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                i, f'uid-{SENTINEL}-{i}', stem + '.pt', i - first, 'k', 'generated', CITY_OF(i), k, status, 'p',
                'e', json.dumps({'ledger': SENTINEL * 20}), 'h', 77))
        parts.append({'stem': stem, 'row_start': first, 'row_end': first + 100, 'token_start': first * 64,
                      'token_end': (first + 100) * 64, 'nnz_start': 0, 'nnz_end': 0, 'source_bytes': 1,
                      'source_mtime_ns': 1})
        total = first + 100
    db.commit()
    db.close()
    (city / 'verify_complete.json').write_text(json.dumps({
        'complete': True, 'schema': H.GRAPH_SCHEMA, 'scope': 'gallery', 'production_complete': False,
        'all_rows_covered': True, 'rows_expected': 20, 'rows_covered': 20, 'bad_count': 0, 'uid_mismatches': 0,
        'duplicates': 0, 'status_counts': {'ok': 18}, 'bad': [], 'code': code, 'verifier_sha256': '9' * 64}))
    nnz = 4096
    layout = {'rows': total, 'tokens': total * 64, 'nnz': nnz, 'parts': parts, 'inventory_sha256': '1' * 64,
              'script_sha256': '2' * 64, 'spec_sha256': '3' * 64, 'index_dtype': 'uint16',
              'value_dtype': 'float16_bits_uint16', 'pointer_dtype': 'int64'}
    (bank / 'layout.json').write_text(json.dumps(layout))
    np.save(bank / 'indptr.npy', np.zeros(total * 64 + 1, np.int64))
    for name in ('indices_uint16.mmap', 'values_uint16.mmap'):
        np.full(nnz, 0x8686, np.uint16).tofile(bank / name)
    (bank / 'complete.json').write_text(json.dumps({
        'complete': True, 'rows': total, 'tokens': total * 64, 'nnz': nnz, 'layout_sha256': sha(bank / 'layout.json'),
        'products': {str(bank / 'indptr.npy'): '4' * 64}}))
    return write_job(root)


def write_job(root, name='job.json', run='out', **changes):
    root = Path(root)
    ledger = root / 'ledger' / 'identity.sqlite'
    job = {'schema': H.JOB_SCHEMA, 'kind': H.GENERATED, 'profile': 'generated_engineering',
           'city_root': str(root / 'src' / 'city'), 'bank_root': str(root / 'src' / 'bank'),
           'ledger_path': str(ledger), 'ledger_sha256': sha(ledger), 'ledger_bytes': ledger.stat().st_size,
           'run_root': str(root / run), 'limits': {'batch_shards': 2},
           'current_source_sha256': {'scene_graph_pass.py': 'a' * 64, 'scene_graph_assemble_fast.py': '0' * 64},
           **changes}
    (root / run).mkdir(exist_ok=True)
    path = root / name
    path.write_text(json.dumps(job))
    return path, sha(path)


def expected_bytes(root):
    """Independent arithmetic of every range the census may read, from the generated files themselves."""
    city, bank = Path(root) / 'src' / 'city', Path(root) / 'src' / 'bank'
    out = {k: 0 for k in ('json', 'footer_tail', 'footer', 'zip_end', 'zip_directory', 'zip_local_header',
                          'npy_header')}
    out['json'] = sum(p.stat().st_size for p in (
        city / H.FIXTURE_MARKER, bank / H.FIXTURE_MARKER, city / 'verify_complete.json', bank / 'layout.json',
        bank / 'complete.json', *city.glob('*/*.receipt.json')))
    for path in city.glob('*/*.parquet'):
        raw = path.read_bytes()
        out['footer_tail'] += 8
        out['footer'] += struct.unpack('<I', raw[-8:-4])[0]
    for path in (city / 'store').glob('*.npz'):
        with zipfile.ZipFile(path) as archive:
            out['zip_end'] += 22
            out['zip_directory'] += path.stat().st_size - 22 - archive.start_dir
            for member in ('global_index.npy', 'support.npy'):
                info = archive.getinfo(member)
                out['zip_local_header'] += 30 + len(member)
                with archive.open(info) as handle:
                    np.lib.format.read_array_header_1_0(handle) if np.lib.format.read_magic(handle) == (1, 0) else None
                    out['npy_header'] += handle.tell()
    with open(bank / 'indptr.npy', 'rb') as handle:
        np.lib.format.read_magic(handle)
        np.lib.format.read_array_header_1_0(handle)
        out['npy_header'] += handle.tell()
    return out


class Case(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='census_')
        self.root = Path(os.path.realpath(self.folder.name))
        self.job, self.job_sha = make_fixture(self.root)
        self.addCleanup(self.folder.cleanup)

    def run_census(self, job=None, **kwargs):
        path, digest = job or (self.job, self.job_sha)
        return H.run_census(path, digest, **kwargs)

    def out(self, run='out'):
        return self.root / run / 'census'

    def document(self, run='out'):
        return json.loads((self.out(run) / 'census.json').read_text())

    def assertUnpublished(self, run='out'):
        self.assertFalse((self.out(run) / 'census.json').exists())

    def failed(self, needle, job=None, **kwargs):
        closure = self.run_census(job, **kwargs)
        self.assertEqual(closure['state'], 'worker_failed')
        self.assertIn(needle, json.dumps(closure['worker_report']['error']))
        return closure


class CompleteCensus(Case):
    def test_a1r9_facts_of_producer_shaped_files(self):
        closure = self.run_census()
        self.assertEqual(closure['state'], 'completed', closure['worker_report'].get('error'))
        doc = self.document()
        self.assertEqual(doc['summary']['shards'], 5)
        self.assertEqual(doc['summary']['ledger_rows'], 20)
        self.assertEqual(doc['summary']['shards_with_gapped_national_ids'], 3)
        self.assertEqual(doc['summary']['tables'], 25)
        self.assertEqual(doc['summary']['tables_with_one_row_group'] + doc['summary']['tables_with_no_row_group'], 25)
        self.assertEqual(doc['summary']['shards_with_relation_rows_below_672_per_ok_image'], 1)
        self.assertEqual(doc['summary']['shards_with_structural_discrepancies'], 0)
        self.assertEqual(doc['summary']['shards_with_source_identity_differences'], 5)
        shards = doc['shards']
        gapped = shards['native_a-000001']
        self.assertEqual(gapped['tables']['sidecar']['projected_types']['image_uid'], 'large_string')
        self.assertEqual(gapped['tables']['sidecar']['projected_types']['global_index'], 'int32')
        self.assertEqual(gapped['tables']['sidecar']['row_groups'][0]['min'], 1000)
        self.assertEqual(gapped['tables']['sidecar']['row_groups'][0]['max'], 1030)
        self.assertEqual(gapped['tables']['sidecar']['coverage'][0],
                         {'span': 31, 'ledger_rows_in_span': 6, 'not_rows_of_this_shard': 25})
        self.assertEqual(gapped['tables']['relations']['rows'], 6 * 672)
        self.assertEqual(gapped['store']['global_index']['shape'], [6])
        self.assertEqual(gapped['store']['support']['shape'], [6, 137])
        self.assertEqual(gapped['store']['member_names'], ['cell_depth', 'global_index', 'labels', 'support'])
        deficit = shards['native_a-000002']
        self.assertEqual(deficit['relation_rows_below_672_per_ok_image'], 63)      # 168 - C(7,2)*5 at one layer
        self.assertEqual(deficit['tables']['nodes']['rows'], 5 * 32)               # absent parts keep a node row
        self.assertEqual(shards['native_b-000001']['tables']['scenes']['coverage'][0]['not_rows_of_this_shard'], 0)
        empty = shards['native_b-000002']
        self.assertEqual(empty['store_receipt']['ok'], 0)
        self.assertEqual(empty['tables']['edges']['rows'], 0)
        self.assertEqual(empty['tables']['edges']['projected_null_typed'], ['global_index', 'layer'])
        self.assertIn('touches', empty['tables']['edges']['projected_missing'])
        self.assertEqual(empty['structural_discrepancies'], [])
        self.assertEqual(shards['native_c-000001']['tables']['edges']['projected_null_typed'], ['relative_depth'])
        # provenance difference is reported as such, never as a discrepancy of the data
        self.assertEqual(gapped['source_identity']['differs_from_current'], ['scene_graph_assemble_fast.py'])
        self.assertEqual(gapped['source_identity']['not_bound_today'], ['scene_graph_assemble.py'])
        self.assertIn('unavailable', doc['bank']['dictionary_binding'])
        self.assertEqual(doc['bank']['structural_discrepancies'], [])
        self.assertEqual(doc['generation']['scope'], 'gallery')

    def test_a1r9_accounting_is_exact_and_equals_independent_file_arithmetic(self):
        closure = self.run_census()
        report = closure['worker_report']
        acc, want, n = report['accounting'], expected_bytes(self.root), 5
        for kind, size in want.items():
            self.assertEqual(acc[f'{kind}_bytes'], size, kind)
        self.assertEqual(acc['source_bytes_read'], sum(want.values()))
        self.assertEqual(acc['input_envelope_bytes'], acc['source_bytes_read'] + acc['ledger_seal_hash_bytes']
                         + acc['ledger_query_process_read_chars'])
        self.assertEqual(report['input_envelope']['spent'], acc['input_envelope_bytes'])
        self.assertGreater(acc['ledger_query_process_read_chars'], 0)
        self.assertEqual(acc['path_identity_checks'], 4 + 5 * (2 + 5 + 3 + 2))   # 4 opens; 12 passes over 4 folders + ledger
        self.assertEqual(acc['range_bytes_hashed'], acc['source_bytes_read'])        # every range hashed once
        self.assertEqual(acc['ledger_seal_hash_bytes'], (self.root / 'ledger' / 'identity.sqlite').stat().st_size)
        planned = report['planned_files']
        self.assertEqual(planned, H.planned_files(n))
        self.assertEqual(acc['files_opened'], planned['opened']['total'])
        self.assertEqual(acc['files_opened'], 6 + 8 * n)
        self.assertEqual(acc['files_stat_only'], n + 2)
        self.assertEqual(acc['final_restat_files'], planned['final_restat'])
        self.assertEqual(report['files_in_final_snapshot'], planned['final_restat'])
        self.assertEqual(acc['identity_checks'], acc['files_opened'])
        self.assertEqual(acc['directories_opened'], 4)
        self.assertEqual((acc['checkpoint_files'], report['batches'], report['batches_resumed']), (3, 3, 0))
        self.assertEqual(acc['checkpoint_bytes_read_back'], acc['checkpoint_bytes_written'])
        self.assertEqual(acc['output_bytes_read_back'], acc['output_bytes_written'])
        self.assertEqual(acc['output_bytes_written'], (self.out() / 'census.json').stat().st_size)
        self.assertIn('COVERING INDEX', report['ledger']['query_plans']['observations'])
        self.assertNotIn('TEMP B-TREE', json.dumps(report['ledger']['query_plans']))
        # a Parquet file costs its 8-byte tail and its footer, never more
        sizes = sum(p.stat().st_size for p in (self.root / 'src' / 'city').glob('*/*.parquet'))
        self.assertLess(acc['footer_tail_bytes'] + acc['footer_bytes'], sizes)
        stores = sum(p.stat().st_size for p in (self.root / 'src' / 'city' / 'store').glob('*.npz'))
        self.assertLess(acc['zip_end_bytes'] + acc['zip_directory_bytes'] + acc['zip_local_header_bytes'], stores / 20)
        for key in ('launch_to_main', 'imports_pyarrow_sqlite', 'ledger_seal_and_identity_query_s',
                    'final_snapshot_check_s', 'assembly_publication_and_readback_s'):
            self.assertIn(key, report['phases_s'])
        self.assertGreater(closure['worker_kernel_accounting']['peak_rss_bytes'], 0)
        self.assertLessEqual(closure['charged_wall_s'], closure['claim_wall_s'])

    def test_a1r9_no_cell_value_or_nonidentity_statistic_reaches_any_output(self):
        self.run_census()
        for path in self.out().iterdir():
            data = path.read_bytes()
            for needle in (SENTINEL.encode(), b'8675309', b'86753', b'biel', b'zurich'):
                self.assertNotIn(needle, data, f'{needle!r} in {path.name}')

    def test_a1r9_pages_and_array_payloads_are_never_read(self):
        self.run_census()
        before = self.document()['shards']
        city = self.root / 'src' / 'city'
        for path in city.glob('*/*.parquet'):                    # destroy every page, keep the footer
            raw = bytearray(path.read_bytes())
            keep = 8 + struct.unpack('<I', raw[-8:-4])[0]
            raw[4:len(raw) - keep] = b'\xff' * (len(raw) - keep - 4)
            path.write_bytes(raw)
        for path in (city / 'store').glob('*.npz'):              # destroy array data, keep headers and directory
            with zipfile.ZipFile(path) as archive:
                spans = []
                for info in archive.infolist():
                    with archive.open(info) as handle:
                        np.lib.format.read_magic(handle)
                        np.lib.format.read_array_header_1_0(handle)
                        header = handle.tell()
                    local = path.read_bytes()[info.header_offset:info.header_offset + 30]
                    start = info.header_offset + 30 + sum(struct.unpack('<HH', local[26:30])) + header
                    spans.append((start, info.header_offset + 30 + sum(struct.unpack('<HH', local[26:30])) + info.file_size))
            raw = bytearray(path.read_bytes())
            for start, stop in spans:
                raw[start:stop] = b'\xee' * (stop - start)
            path.write_bytes(raw)
        closure = self.run_census(write_job(self.root, 'job2.json', 'out2'))
        self.assertEqual(closure['state'], 'completed', closure['worker_report'].get('error'))
        self.assertEqual(self.document('out2')['shards'], before)


class Refusals(Case):
    def test_a1r9_actual_entry_refuses_unconditionally(self):
        with self.assertRaisesRegex(H.CensusRefused, 'not admitted'):
            H.census_actual('/anything', enable=True, admitted=True)
        for change in ({'kind': 'actual'}, {'profile': 'actual_admission'}):
            job = write_job(self.root, 'actual.json', 'out_actual', city_root='/nonexistent/city', **change)
            with self.assertRaisesRegex(H.CensusRefused, 'not admitted'):
                self.run_census(job)
            self.assertEqual(list((self.root / 'out_actual').iterdir()), [])      # nothing claimed, nothing read
        self.assertFalse(hasattr(H, 'ACTUAL_ENABLED'))

    def test_a1r9_sources_without_the_generated_marker_are_refused(self):
        (self.root / 'src' / 'bank' / H.FIXTURE_MARKER).unlink()
        self.failed('not admitted')
        self.assertUnpublished()

    def test_a1r9_ledger_without_generated_table_or_with_another_digest_is_refused(self):
        ledger = self.root / 'ledger' / 'identity.sqlite'
        self.failed('differs from the digest', write_job(self.root, 'j.json', 'o1', ledger_sha256='0' * 64))
        db = sqlite3.connect(ledger)
        db.execute('DROP TABLE generated_fixture')
        db.commit()
        db.close()
        self.failed('not admitted', write_job(self.root, 'j2.json', 'o2'))
        (self.root / 'ledger' / 'identity.sqlite-wal').write_bytes(b'')
        self.failed('companion', write_job(self.root, 'j3.json', 'o3'))

    def test_a1r9_identity_query_that_would_scan_observation_rows_is_refused(self):
        ledger = self.root / 'ledger' / 'identity.sqlite'
        db = sqlite3.connect(ledger)
        db.execute('CREATE TABLE plain AS SELECT * FROM observations')      # same rows, no covering index
        db.execute('DROP TABLE observations')
        db.execute('ALTER TABLE plain RENAME TO observations')
        db.commit()
        db.close()
        self.failed('not answered from a covering index', write_job(self.root, 'j.json', 'o1'))
        self.assertUnpublished('o1')

    def test_a1r9_output_inside_a_source_and_linked_sources_are_refused_before_any_claim(self):
        inside = self.root / 'src' / 'city' / 'out'
        with self.assertRaisesRegex(H.CensusRefused, 'same tree'):
            self.run_census(write_job(self.root, 'j.json', 'src/city/out'))
        self.assertEqual(list(inside.iterdir()), [])
        with self.assertRaisesRegex(H.CensusRefused, 'same tree'):
            self.run_census(write_job(self.root, 'j1.json', 'ledger/out'))
        os.symlink(self.root / 'src' / 'city', self.root / 'alias')
        with self.assertRaisesRegex(H.CensusRefused, 'symbolic link'):
            self.run_census(write_job(self.root, 'j2.json', 'o2', city_root=str(self.root / 'alias')))
        with self.assertRaisesRegex(H.CensusRefused, 'same directory'):
            self.run_census(write_job(self.root, 'j3.json', 'o3', bank_root=str(self.root / 'src' / 'city')))
        with self.assertRaisesRegex(ValueError, 'normalised'):
            self.run_census(write_job(self.root, 'j4.json', 'o4', city_root=str(self.root / 'src' / '..' / 'src' / 'city')))

    def test_a1r9_aliased_and_replaced_source_files_are_refused(self):
        graphs = self.root / 'src' / 'city' / 'graphs'
        os.link(graphs / 'native_a-000001.edges.parquet', self.root / 'second_name.parquet')
        self.failed('hard links')
        self.assertUnpublished()
        os.unlink(self.root / 'second_name.parquet')
        target = graphs / 'native_a-000001.nodes.parquet'
        shutil.move(target, self.root / 'moved.parquet')
        os.symlink(self.root / 'moved.parquet', target)
        closure = self.run_census(write_job(self.root, 'j.json', 'o2'))
        self.assertEqual(closure['state'], 'worker_failed')                     # O_NOFOLLOW: the link is not opened
        self.assertUnpublished('o2')

    def test_a1r9_inventory_that_differs_from_the_ledger_is_refused(self):
        (self.root / 'src' / 'city' / 'store' / 'native_z-000009.receipt.json').write_text('{}')
        self.failed('differ from the shards the ledger names')


class MalformedRanges(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='census_m_')
        self.addCleanup(self.folder.cleanup)
        self.root = Path(os.path.realpath(self.folder.name))
        self.tally = H.Tally(H.DEFAULT_LIMITS)
        self.dir = H.Folder(str(self.root), self.tally, 'tmp')
        self.addCleanup(self.dir.close)

    def parse(self, parser, data, limits=H.DEFAULT_LIMITS):
        (self.root / 'f').write_bytes(data)
        held = self.dir.open('f', 1 << 62)
        try:
            return parser(held, limits)
        finally:
            held.close()

    def parquet(self):
        sink = io.BytesIO()
        pq.write_table(pa.table({'global_index': pa.array([5, 9], I32), 'x': pa.array([SENTINEL_NUMBER] * 2)}), sink)
        return sink.getvalue()

    def store(self, **arrays):
        sink = io.BytesIO()
        np.savez(sink, **(arrays or {'global_index': np.arange(3, dtype=np.int32),
                                     'support': np.zeros((3, 137), np.uint8)}))
        return sink.getvalue()

    def test_a1r9_parquet_footer_ranges(self):
        raw = self.parquet()
        fact = self.parse(H.parquet_footer, raw)
        self.assertEqual((fact['rows'], fact['row_groups'][0]['min'], fact['row_groups'][0]['max']), (2, 5, 9))
        length = struct.unpack('<I', raw[-8:-4])[0]
        self.assertEqual(self.tally['source_bytes_read'], 8 + length)
        for bad, why in ((raw[:-4] + b'PARE', 'plain Parquet magic'),
                         (raw[:-8] + struct.pack('<I', len(raw)) + b'PAR1', 'declares a footer outside the file'),
                         (raw[:-8] + struct.pack('<I', len(raw) - 11) + b'PAR1', 'declares a footer outside the file'),
                         (raw[:-8] + struct.pack('<I', 0) + b'PAR1', 'declares a footer outside the file'),
                         (raw[-11:], 'too short'), (b'PAR1', 'too short'),
                         (raw[:-8 - length] + b'\x00' * length + raw[-8:], 'undecodable footer')):
            with self.assertRaisesRegex(H.MalformedError, why):
                self.parse(H.parquet_footer, bad)
        with self.assertRaises(ResourceBoundError):
            self.parse(H.parquet_footer, raw, {**H.DEFAULT_LIMITS, 'max_footer_bytes': length - 1})

    def test_a1r9_store_directory_bounds(self):
        raw = self.store()
        for limit in ({'max_members': 1}, {'max_directory_bytes': 10}):
            with self.assertRaisesRegex(ResourceBoundError, 'above its member or byte bound'):
                self.parse(H.store_directory, raw, {**H.DEFAULT_LIMITS, **limit})
        with self.assertRaisesRegex(H.MalformedError, 'header length'):
            self.parse(H.store_directory, raw, {**H.DEFAULT_LIMITS, 'max_npy_header_bytes': 16})

    def test_a1r9_store_directory_ranges(self):
        raw = self.store()
        fact = self.parse(H.store_directory, raw)
        self.assertEqual(fact['global_index']['shape'], [3])
        self.assertEqual(fact['support']['data_bytes'], 3 * 137)
        end = raw[-22:]
        entries_at, size_at, offset_at = len(raw) - 22 + 10, len(raw) - 22 + 12, len(raw) - 22 + 16
        patch = lambda at, fmt, value: raw[:at] + struct.pack(fmt, value) + raw[at + struct.calcsize(fmt):]
        offset = struct.unpack('<I', end[16:20])[0]
        local_name_len = offset_first = 0
        bads = [(raw + b'x', 'no ZIP end record at the end'),       # trailing bytes
                (raw[:-2] + struct.pack('<H', 3) + b'abc', 'no ZIP end record at the end'),   # real comment
                (raw[:-2] + struct.pack('<H', 3), 'archive comment'),                       # declared comment
                (patch(offset_at, '<I', offset + 1), 'does not end at the end record'),
                (patch(offset_at, '<I', offset - 1), 'does not end at the end record'),
                (patch(offset_at, '<I', 2 ** 32 - 1), 'ZIP64'), (patch(entries_at, '<H', 0xFFFF), 'ZIP64'),
                (patch(size_at, '<I', 5), 'does not end at the end record'),
                (patch(entries_at, '<H', 1), 'member counts disagree'),
                (patch(entries_at, '<H', 1)[:entries_at - 2] + struct.pack('<H', 1) + patch(entries_at, '<H', 1)[entries_at:],
                 'beyond its entries'),
                (raw[:offset] + b'XX' + raw[offset + 2:], 'malformed central directory'),
                (raw[:10], 'too short')]
        for bad, why in bads:
            with self.assertRaisesRegex((H.MalformedError, ResourceBoundError), why):
                self.parse(H.store_directory, bad)
        # NPY header that claims more rows than the member stores; compressed members; object arrays
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            info = archive.getinfo('global_index.npy')
        local = raw[info.header_offset:info.header_offset + 30]
        start = info.header_offset + 30 + sum(struct.unpack('<HH', local[26:30]))
        lying = raw[:start] + raw[start:start + 128].replace(b'(3,)', b'(4,)') + raw[start + 128:]
        with self.assertRaisesRegex(H.MalformedError, 'disagrees with the stored length'):
            self.parse(H.store_directory, lying)
        long_header = raw[:start + 8] + struct.pack('<H', 60000) + raw[start + 10:]
        with self.assertRaisesRegex(H.MalformedError, 'header length'):
            self.parse(H.store_directory, long_header)
        sink = io.BytesIO()
        np.savez_compressed(sink, global_index=np.arange(3, dtype=np.int32))
        with self.assertRaisesRegex(H.MalformedError, 'not a stored'):
            self.parse(H.store_directory, sink.getvalue())
        self.assertIsNone(self.parse(H.store_directory, self.store(other=np.arange(2)))['support'])

    def test_a1r9_a_read_outside_the_pinned_file_and_the_total_budget_are_refused(self):
        (self.root / 'f').write_bytes(b'0123456789')
        held = self.dir.open('f', 100)
        self.addCleanup(lambda: os.close(held.fd))
        for offset, size in ((5, 6), (-1, 2), (0, -1), (11, 0)):
            with self.assertRaises(H.MalformedError):
                held.read(offset, size, 'json')
        self.assertEqual(held.read(2, 3, 'json'), b'234')
        small = H.Tally({**H.DEFAULT_LIMITS, 'max_read_bytes': 4})
        folder = H.Folder(str(self.root), small, 'tmp')
        self.addCleanup(folder.close)
        other = folder.open('f', 100)
        self.addCleanup(lambda: os.close(other.fd))
        other.read(0, 4, 'json')
        with self.assertRaises(ResourceBoundError):
            other.read(4, 1, 'json')
        with self.assertRaises(ResourceBoundError):
            self.dir.open('f', 9)


class DriftAndResume(Case):
    def in_process(self, run, hook=None):
        job, digest = write_job(self.root, f'{run}.json', run)
        folder = self.root / run / 'census'
        folder.mkdir()
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, fd)
        original = H.shard_facts
        if hook:
            def wrapped(stem, *args):
                record = original(stem, *args)
                hook(stem)
                return record
            H.shard_facts = wrapped
            self.addCleanup(setattr, H, 'shard_facts', original)
        return H.census(H.validate_job(json.loads(job.read_text())), digest, fd)

    def test_a1r9_a_source_changed_after_it_was_read_stops_publication(self):
        victim = self.root / 'src' / 'city' / 'graphs' / 'native_a-000001.relations.parquet'

        def touch(stem):
            if stem == 'native_c-000001':
                os.utime(victim, ns=(1, 1))
        with self.assertRaisesRegex(ChangedInputError, 'changed during the census; nothing is published'):
            self.in_process('drift', touch)
        self.assertUnpublished('drift')

    def test_a1r9_a_ledger_changed_after_its_seal_stops_the_census(self):
        ledger = self.root / 'ledger' / 'identity.sqlite'

        def touch(stem):
            os.utime(ledger, ns=(1, 1))
        with self.assertRaisesRegex(ChangedInputError, 'ledger changed during the census'):
            self.in_process('drift2', touch)
        self.assertUnpublished('drift2')

    def test_a1r9_a_ledger_changed_between_its_seal_and_the_end_of_the_query_is_refused(self):
        ledger, original, calls = self.root / 'ledger' / 'identity.sqlite', H.process_io, []

        def counted():
            calls.append(1)
            if len(calls) == 2:                                  # the call that closes the query measurement
                os.utime(ledger, ns=(1, 1))
            return original()
        H.process_io = counted
        self.addCleanup(setattr, H, 'process_io', original)
        with self.assertRaisesRegex(ChangedInputError, 'changed while it was being queried'):
            self.in_process('drift3')
        self.assertUnpublished('drift3')

    def test_a1r9_interrupted_census_resumes_to_the_same_document_and_is_then_closed(self):
        reference = self.run_census(write_job(self.root, 'ref.json', 'ref'))
        self.assertEqual(reference['state'], 'completed')
        first = self.run_census(_fault=['exit_after_batches', 1])
        self.assertEqual((first['state'], first['exit_code'], first['census_sha256']), ('worker_failed', 17, None))
        self.assertUnpublished()
        self.assertEqual(sorted(p.name for p in self.out().glob('batch_*')), ['batch_0000.json'])
        second = self.run_census()
        self.assertEqual(second['state'], 'completed', second['worker_report'].get('error'))
        report = second['worker_report']
        self.assertEqual((report['batches_resumed'], report['accounting']['checkpoint_files']), (1, 2))
        self.assertEqual(report['accounting']['resume_restat_files'], 2 * 9)       # two finished shards, 9 files each
        self.assertEqual(report['accounting']['final_restat_files'], H.planned_files(5)['final_restat'])
        self.assertAlmostEqual(second['prior_charged_wall_s'], first['final']['entry_to_closure_record_durable_s'])
        self.assertAlmostEqual(second['final']['cumulative_durable_wall_s'], first['final']['entry_to_closure_record_durable_s']
                               + second['final']['entry_to_closure_record_durable_s'])
        strip = lambda d: {k: v for k, v in d.items() if k != 'binding'}
        self.assertEqual(strip(self.document()), strip(self.document('ref')))
        with self.assertRaisesRegex(ResourceBoundError, 'already published'):
            self.run_census()
        self.assertEqual(len(list(self.out().glob('claim_*'))), 2)

    def test_a1r9_one_replay_only(self):
        for batches in (1, 2):                                  # the replay resumes batch 0 and dies after batch 1
            self.assertEqual(self.run_census(_fault=['exit_after_batches', batches])['state'], 'worker_failed')
        self.assertEqual(sorted(p.name for p in self.out().glob('batch_*')), ['batch_0000.json', 'batch_0001.json'])
        with self.assertRaisesRegex(ResourceBoundError, 'single replay'):
            self.run_census()
        self.assertEqual(len(list(self.out().glob('claim_*'))), 2)
        self.assertUnpublished()

    def test_a1r9_resume_refuses_a_changed_checkpoint_and_a_changed_source(self):
        self.run_census(_fault=['exit_after_batches', 1])
        batch = self.out() / 'batch_0000.json'
        original = batch.read_bytes()
        batch.write_bytes(original.replace(b'"ledger_rows": 6', b'"ledger_rows": 7'))
        self.failed('malformed or belongs to another operation')
        self.assertUnpublished()
        self.assertEqual(sorted(p.name for p in self.out().glob('batch_*')), ['batch_0000.json'])   # not overwritten
        other = self.root / 'copy'
        shutil.copytree(self.root / 'src', other / 'src')
        shutil.copytree(self.root / 'ledger', other / 'ledger')
        job = write_job(other)
        self.assertEqual(H.run_census(*job, _fault=['exit_after_batches', 1])['state'], 'worker_failed')
        os.utime(other / 'src' / 'city' / 'store' / 'native_a-000001.npz', ns=(5, 5))
        closure = H.run_census(*job)
        self.assertEqual(closure['state'], 'worker_failed')
        self.assertIn('changed after it was recorded', closure['worker_report']['error']['message'])
        self.assertFalse((other / 'out' / 'census' / 'census.json').exists())

    def test_a1r9_claim_without_closure_costs_its_grant_and_foreign_records_are_refused(self):
        folder = self.out()
        folder.mkdir()
        bundle = H.code_bundle()[1]
        profile = H.validate_profile('generated_engineering')
        claim = {'schema': H.SCHEMA, 'attempt': 0, 'claim_wall_s': 300.0, 'supervisor_pid': 1,
                 'job_sha256': self.job_sha, 'code_bundle_sha256': bundle, 'prior_charged_wall_s': 0.0}
        (folder / 'claim_000.json').write_text(json.dumps(claim))
        pinned = H.Supervision(folder)
        self.addCleanup(pinned.close)
        self.assertEqual(H.attempts(pinned, profile, self.job_sha, bundle), (1, 300.0))
        with self.assertRaises(ChangedInputError):
            H.attempts(pinned, profile, '0' * 64, bundle)                      # another job
        (folder / 'closure_000.json').write_text(json.dumps({'schema': H.SCHEMA, 'attempt': 0}))
        with self.assertRaises(ChangedInputError):
            H.attempts(pinned, profile, self.job_sha, bundle)                  # contradictory closure
        (folder / 'closure_000.json').unlink()
        (folder / 'claim_002.json').write_text(json.dumps(claim))
        with self.assertRaises(ChangedInputError):
            H.attempts(pinned, profile, self.job_sha, bundle)                  # not contiguous
        (folder / 'claim_002.json').unlink()
        (folder / 'claim_000.json').write_text(json.dumps({**claim, 'claim_wall_s': 898.5}))
        with self.assertRaisesRegex(ResourceBoundError, 'cumulative wall budget'):
            H.attempts(pinned, H.validate_profile('generated_engineering', {'max_attempt_wall_s': 899.0}),
                       self.job_sha, bundle)

    def test_a1r9_worker_is_killed_at_the_external_wall_bound_and_charged(self):
        closure = self.run_census(overrides={'max_attempt_wall_s': 0.30, 'closure_reserve_s': 0.29})
        self.assertIn(closure['state'], ('killed_wall', 'overrun'))
        self.assertUnpublished()
        self.assertGreater(closure['charged_wall_s'], 0)
        again = self.run_census()
        self.assertEqual(again['state'], 'completed')
        self.assertAlmostEqual(again['prior_charged_wall_s'], closure['final']['entry_to_closure_record_durable_s'])

    def test_a1r9_census_reuses_the_reviewed_bootstrap_unchanged(self):
        from . import supervisor
        self.assertTrue(H.CENSUS_BOOTSTRAP.startswith(supervisor.BOOTSTRAP[:-len(H._TAIL)]))
        self.assertIn('header_census.main', H.CENSUS_BOOTSTRAP)
        self.assertNotIn('worker.main', H.CENSUS_BOOTSTRAP)


class A1r10Repairs(Case):
    """Regressions for the three defects root reproduced against A1r9."""

    in_process = DriftAndResume.in_process

    def after_first_shard(self, action):
        done = []

        def hook(stem):
            if not done:
                done.append(action())
        return hook

    def test_a1r10_renamed_and_replaced_source_root_is_refused(self):            # root probe 1, verbatim action
        city = self.root / 'src' / 'city'

        def replace():
            city.rename(city.with_name('city_detached'))
            city.mkdir()
        with self.assertRaisesRegex(ChangedInputError, 'no longer the directory at its declared path'):
            self.in_process('r1', self.after_first_shard(replace))
        self.assertUnpublished('r1')
        self.assertEqual(sorted(p.name for p in (self.root / 'r1' / 'census').iterdir()), [])   # no checkpoint either

    def test_a1r10_identical_copy_at_the_path_and_replaced_parents_are_refused(self):
        src = self.root / 'src'
        for run, action in (
                ('r2', lambda: (src.rename(self.root / 'src_moved'), shutil.copytree(self.root / 'src_moved', src))),
                ('r3', lambda: ((src / 'city' / 'store').rename(src / 'city' / 'store_old'),
                                shutil.copytree(src / 'city' / 'store_old', src / 'city' / 'store'))),
                ('r4', lambda: ((src / 'bank').rename(src / 'bank_old'), shutil.copytree(src / 'bank_old', src / 'bank'))),
                ('r5', lambda: ((self.root / 'ledger').rename(self.root / 'ledger_old'),
                                shutil.copytree(self.root / 'ledger_old', self.root / 'ledger')))):
            with self.subTest(run):
                with self.assertRaisesRegex(ChangedInputError, 'no longer the (directory|file) at its declared path'):
                    self.in_process(run, self.after_first_shard(action))
                self.assertUnpublished(run)
                for name in ('src_moved', 'ledger_old'):                 # restore for the next case
                    if (self.root / name).exists():
                        target = self.root / name.split('_')[0]
                        shutil.rmtree(target)
                        (self.root / name).rename(target)
                for old in (src / 'city' / 'store_old', src / 'bank_old'):
                    if old.exists():
                        shutil.rmtree(old.with_name(old.name[:-4]))
                        old.rename(old.with_name(old.name[:-4]))

    def test_a1r10_same_directories_under_a_replaced_parent_are_refused(self):
        src = self.root / 'src'

        def reparent():                 # the pinned inodes end up at their declared paths, under another parent
            src.rename(self.root / 'src_old')
            src.mkdir()
            for name in ('city', 'bank'):
                (self.root / 'src_old' / name).rename(src / name)
        with self.assertRaisesRegex(ChangedInputError, 'no longer the directory at its declared path'):
            self.in_process('r7', self.after_first_shard(reparent))
        self.assertUnpublished('r7')

    def test_a1r10_a_changed_mount_under_the_declared_path_is_refused(self):
        self.assertEqual(H._mount_of('/')[2], '/')
        mount = H._mount_of(str(self.root))
        self.assertTrue(str(self.root).startswith(mount[2]))
        original = H._mount_of

        def remount():
            H._mount_of = lambda path: (mount[0] + 1, *mount[1:])
        self.addCleanup(setattr, H, '_mount_of', original)
        with self.assertRaisesRegex(ChangedInputError, 'no longer the directory at its declared path'):
            self.in_process('r6', self.after_first_shard(remount))
        self.assertUnpublished('r6')

    def test_a1r10_replacement_between_attempts_is_refused_on_replay(self):
        self.assertEqual(self.run_census(_fault=['exit_after_batches', 1])['state'], 'worker_failed')
        city = self.root / 'src' / 'city'
        city.rename(city.with_name('city_detached'))
        shutil.copytree(city.with_name('city_detached'), city, copy_function=shutil.copy2)
        closure = self.run_census()
        self.assertEqual(closure['state'], 'worker_failed')
        self.assertIn('changed after it was recorded', closure['worker_report']['error']['message'])
        self.assertUnpublished()

    def slow_closure(self, seconds):
        original = self.original_write = H.Supervision.write

        def slow(pinned, name, data):
            if name.startswith('closure_'):
                time.sleep(seconds)
            return original(pinned, name, data)
        H.Supervision.write = slow
        self.addCleanup(setattr, H.Supervision, 'write', original)

    def test_a1r10_slow_closure_write_is_charged_and_never_completed(self):       # root probe 2, same numbers
        self.slow_closure(1.0)
        started = time.monotonic()
        result = self.run_census(overrides={'max_attempt_wall_s': 0.8, 'closure_reserve_s': 0.3,
                                            'max_cumulative_wall_s': 1.0})
        elapsed = time.monotonic() - started
        self.assertEqual((result['state'], result['recorded_state']), ('overrun', 'completed'))
        final = result['final']
        self.assertGreater(final['entry_to_closure_record_durable_s'], 1.0)
        self.assertGreaterEqual(final['closure_record_write_s'], 1.0)
        self.assertLessEqual(final['entry_to_closure_record_durable_s'], elapsed)
        self.assertLess(elapsed - final['entry_to_closure_record_durable_s'], 0.2)      # only the final write is outside
        self.assertGreaterEqual(final['entry_to_closure_record_durable_s'] + H.COMPONENT_TOLERANCE_S,
                                result['charged_wall_s'] + final['closure_record_write_s'])
        H.Supervision.write = self.original_write
        pinned = H.Supervision(self.out())
        profile = H.validate_profile('generated_engineering', {'max_attempt_wall_s': 0.8, 'closure_reserve_s': 0.3,
                                                               'max_cumulative_wall_s': 1.0})
        try:
            with self.assertRaisesRegex(ResourceBoundError, 'cumulative wall budget'):  # 1.2 s of 1.0 s are spent
                H.attempts(pinned, profile, self.job_sha, H.code_bundle()[1])
        finally:
            pinned.close()
        with self.assertRaisesRegex(ResourceBoundError, 'already published'):         # published, but not certified
            self.run_census()

    def test_a1r10_ledger_charges_durable_totals_and_refuses_contradictory_final_records(self):
        first = self.run_census(_fault=['exit_after_batches', 1])
        folder, bundle = self.out(), H.code_bundle()[1]
        profile = H.validate_profile('generated_engineering')
        pinned = H.Supervision(folder)
        self.addCleanup(pinned.close)
        io = {}
        durable = first['final']['entry_to_closure_record_durable_s']
        self.assertEqual(H.attempts(pinned, profile, self.job_sha, bundle, io), (1, durable))
        self.assertEqual(io['ledger_records_read'], 3)
        self.assertEqual(io['ledger_record_bytes_read'], sum(
            (folder / f'{n}_000.json').stat().st_size for n in ('claim', 'closure', 'final')))
        good = json.loads((folder / 'final_000.json').read_text())
        charged = json.loads((folder / 'closure_000.json').read_text())['charged_wall_s']
        for change in ({'entry_to_closure_record_durable_s': charged / 2},                 # below the pre-write time
                       {'closure_record_write_s': durable * 2},                           # write longer than the total
                       {'closure_record_write_s': durable - charged + 0.01},              # sum above the total
                       {'closure_record_sha256': '0' * 64}, {'final_state': 'completed'},
                       {'entry_to_closure_record_durable_s': 400.0, 'cumulative_durable_wall_s': 400.0},  # no overrun state
                       {'cumulative_durable_wall_s': durable + 1}, {'extra': 1}):
            with self.subTest(change):
                (folder / 'final_000.json').write_text(json.dumps({**good, **change}))
                with self.assertRaises(ChangedInputError):
                    H.attempts(pinned, profile, self.job_sha, bundle)
        (folder / 'final_000.json').unlink()                # closure without final: its write was never measured
        self.assertEqual(H.attempts(pinned, profile, self.job_sha, bundle), (1, 300.0))
        (folder / 'final_000.json').write_text(json.dumps(good))
        (folder / 'closure_000.json').rename(folder / 'kept')
        with self.assertRaisesRegex(ChangedInputError, 'final record has no closure'):
            H.attempts(pinned, profile, self.job_sha, bundle)

    def ledger_phase(self, limit):
        job = H.validate_job(json.loads(self.job.read_text()))
        job['limits']['max_read_bytes'] = limit
        tally = H.Tally(job['limits'])
        return tally, lambda: H.ledger_identity(job, tally)

    def test_a1r10_ledger_phase_is_inside_the_input_envelope(self):               # root probe 3, same call
        size = (self.root / 'ledger' / 'identity.sqlite').stat().st_size
        original = os.pread
        reads = []
        os.pread = lambda *a: reads.append(a) or original(*a)
        self.addCleanup(setattr, os, 'pread', original)
        for limit in (1, size, 2 * size - 1):
            tally, call = self.ledger_phase(limit)
            before = H._read_chars()
            with self.assertRaisesRegex(ResourceBoundError, 'Sealing and querying the ledger needs up to'):
                call()
            self.assertEqual((reads, tally['input_envelope_bytes'], tally['ledger_seal_hash_bytes']), ([], 0, 0))
            self.assertLess(H._read_chars() - before, 400)        # only the two /proc reads of this assertion
        tally, call = self.ledger_phase(2 * size)
        _, _, ledger = call()
        spent = tally['ledger_query_process_read_chars']
        self.assertEqual(tally['ledger_seal_hash_bytes'], size)
        self.assertEqual(ledger['query_cost']['process_read_chars'], spent)
        self.assertEqual(tally['input_envelope_bytes'], size + spent)
        self.assertEqual(tally['source_bytes_read'], 0)                        # counters stay separate
        self.assertEqual(sum(a[1] for a in reads), size)
        tally.debit('source_bytes_read', tally.allowance(), 'rest')
        with self.assertRaises(ResourceBoundError):
            tally.charge('json', 1)

    def test_a1r10_ledger_query_reading_past_its_reservation_is_aborted(self):
        size = (self.root / 'ledger' / 'identity.sqlite').stat().st_size
        tally, call = self.ledger_phase(2 * size)
        original_io, seen = H.process_io, []

        def inflated_io():                                     # the reading that closes the measurement
            seen.append(1)
            return {**original_io(), 'rchar': original_io()['rchar'] + (10 * size if len(seen) == 2 else 0)}
        H.process_io = inflated_io
        self.addCleanup(setattr, H, 'process_io', original_io)
        with self.assertRaisesRegex(ResourceBoundError, 'above its reservation of'):
            call()
        self.assertEqual((tally['ledger_query_process_read_chars'], tally['input_envelope_bytes']), (0, size))
        H.process_io = original_io
        tally, call = self.ledger_phase(2 * size)             # the same during the query: aborted by the handler
        original, calls = H._read_chars, []

        def inflated():
            calls.append(1)
            return original() + (10 * size if len(calls) > 1 else 0)
        H._read_chars, steps = inflated, H.QUERY_CHECK_STEPS
        H.QUERY_CHECK_STEPS = 1
        self.addCleanup(setattr, H, '_read_chars', original)
        self.addCleanup(setattr, H, 'QUERY_CHECK_STEPS', steps)
        with self.assertRaisesRegex(ResourceBoundError, 'aborted'):
            call()
        H._read_chars = original
        H.process_io = lambda: {}
        with self.assertRaisesRegex(ResourceBoundError, 'counters are unavailable'):
            self.ledger_phase(2 * size)[1]()

    def test_a1r10_whole_census_stops_at_the_declared_envelope_and_passes_exactly_at_it(self):
        reference = self.run_census(write_job(self.root, 'ref.json', 'ref'))
        spent = reference['worker_report']['accounting']['input_envelope_bytes']
        exact = self.run_census(write_job(self.root, 'e.json', 'exact', limits={'batch_shards': 2, 'max_read_bytes': spent}))
        self.assertEqual(exact['state'], 'completed', exact['worker_report'].get('error'))
        self.assertEqual(exact['worker_report']['accounting']['input_envelope_bytes'], spent)
        self.failed('exceed the declared total input envelope',
                    write_job(self.root, 's.json', 'short', limits={'batch_shards': 2, 'max_read_bytes': spent - 1}))
        self.assertUnpublished('short')
        self.failed('max_readback_bytes',
                    write_job(self.root, 'b.json', 'back', limits={'batch_shards': 2, 'max_readback_bytes': 1000}))
        self.assertUnpublished('back')


if __name__ == '__main__':
    unittest.main()
