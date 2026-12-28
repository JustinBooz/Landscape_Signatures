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
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import census_watchdog as W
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
# Column sets of the ACTUAL producer. Sidecar, scenes and edges: names and Arrow types of the one footer per
# table that root's C0 inventory recorded (C0_source_metadata.json). Nodes and relations: names from the
# producer source text (scene_graph_assemble_fast.py, node_geometry, scene_graph_verify.FIELDS); no footer of
# either was ever inspected, so their types are what pandas/pyarrow derive from the Python values written.
def _types(text):
    kinds = {'i32': I32, 'i64': I64, 'i16': pa.int16(), 'u8': pa.uint8(), 'f4': pa.float32(), 'f8': F8, 'b': B,
             's': LS, 'li': pa.list_(I64), 'lf': pa.list_(F8)}
    return {name: kinds[kind] for name, kind in (item.split(':') for item in text.split())}


SIDECAR_TYPES = _types(
    'global_index:i32 image_uid:s embedding_file:s row_index_in_file:i32 sample_key:s image_type:s E:u8 U:u8 C:u8 '
    'E_bits_hex:s place:i32 source:s status:s reason:s support_patches:i64 stream_identity_cos:f4 array_row:i64 '
    'camera_json:s pixel_sha256:s atom_codes_sha256:s')
SCENES_TYPES = _types(
    'global_index:i64 image_uid:s embedding_file:s row_index_in_file:i64 sample_key:s image_type:s source:s '
    'place:i64 E:i64 U:i64 C:i64 status:s reason:s lv95_easting:f8 lv95_northing:f8 stl_type:i16 capture_date:s '
    'camera_make:s camera_model:s fov_variant:s context_missing_json:s schema:s provenance_json:s camera_json:s '
    'pixel_sha256:s atom_codes_sha256:s support_patches:i64 stream_identity_cos:f8 fov_known:b fov_x_out:f8 '
    'mass_landscape:f8 mass_mixed:f8 mass_capture:f8 mass_weak:f8 mass_tunnel:f8 top_atoms:s reason_missing:s '
    'extractor_version:s moge:s store_sha256:s mass_total:f8')
NODES_TYPES = _types(
    'global_index:i64 layer:i64 depth:i64 heap_id:i64 group_d2:i64 group_d1:i64 exists:b reason_missing:s '
    'store_ref:s patches:i64 area_share:f8 row_min:i64 row_max:i64 col_min:i64 col_max:i64 centroid_row:f8 '
    'centroid_col:f8 pieces:i64 largest_piece_share:f8 pieces_8c:i64 largest_piece_share_8c:f8 '
    'cls_attention_heads:lf head_dispersion_mean:f8 nonE_attention_share:f8 boundary_share:f8 dist_m:f8 '
    'dist_tier:s logdepth_mad:f8 logdepth_iqr:f8 left_right:s above_below_horizon:s reason_horizon:s '
    'surface_orientation:s reason_orientation:s orientation_shares:lf orientation_frame:s valid_depth_share:f8 '
    'normal_valid_share:f8 depth_reason:s cls_removed_heads:lf patch_removed_heads:lf all_atom_count:i64 atoms:s '
    'mass_landscape:f8 mass_mixed:f8 mass_capture:f8 mass_weak:f8 mass_tunnel:f8 word_reference_count:i64 '
    'word_reference_underpowered:b distance_zone:s distance_band_m:lf distance_band_interpretation:s '
    'depth_reliability_json:s ground_geometry_m:f8 ground_moge_m:f8 ground_reason:s terms_measured.templated:s '
    'term_evidence_measured.templated:s terms_open.bare:s term_evidence_open.bare:s')
EDGES_TYPES = _types(
    'global_index:i64 layer:i64 node_a:i64 node_b:i64 both_exist:b reason:s attention_a_to_b:f8 '
    'attention_a_to_b_head_sd:f8 attention_b_to_a:f8 attention_b_to_a_head_sd:f8 touches:b shared_boundary_4c:i64 '
    'contact_8c_only:b semantic_cos:f8 shared_top_atoms:i64 shared_atoms:li shared_terms_json:s a_left_of_b:b '
    'a_above_b_in_image:b above_below_horizon:li horizon_reason:s dist_a_m:f8 dist_b_m:f8 tier_a:s tier_b:s '
    'relative_depth:s depth_reason:s boundary_pairs:i64 boundary_valid_pairs:i64 boundary_jump_pairs:i64 '
    'boundary_jump_share:f8 boundary_relation:s boundary_reason:s occludes:s front_behind:s occlusion_reason:s '
    'boundary_sensitivity_json:s')
RELATIONS_TYPES = _types(
    'global_index:i64 layer:i64 node_middle:i64 node_a:i64 node_b:i64 depth_between:b depth_reason:s '
    'image_segment_t:f8 image_line_residual:f8 interpretation:s')
#: The observation table exactly as scripts/landscape_qualification/national/identity_join.py creates it
#: (sha256 534f844f...2c5e, line 692), and its shards table (line 680).
C0_SHARDS_DDL = 'CREATE TABLE shards(stem TEXT PRIMARY KEY,sidecar_sha TEXT,receipt_sha TEXT,row_count INTEGER)'
C0_OBSERVATIONS_DDL = (
    'CREATE TABLE observations(global_index INTEGER PRIMARY KEY,image_uid TEXT UNIQUE NOT NULL,embedding_file TEXT '
    'NOT NULL,row_index_in_file INTEGER,sample_key TEXT,image_type TEXT,source TEXT,array_row INTEGER,status TEXT,'
    'pixel_sha256 TEXT,E_bits_hex TEXT,camera_json TEXT,camera_sha256 TEXT,place INTEGER,source_capture_group TEXT,'
    'source_view_group TEXT,provider TEXT,source_identity_status TEXT,UNIQUE(embedding_file,array_row))')
CITY_OF = lambda index: 'biel' if index % 2 else 'zurich'                                # mixed inside every shard


# Member names np.savez receives in scene_graph_pass.extract_shard besides the four written explicitly below.
STORE_OTHER_MEMBERS = (
    'ncut lam al_q al_s raw_q raw_s cls_part pp pp_sd nonE_share cnt boundary_share stream_identity_cos atom_id '
    'atom_w atom_mass cell_valid node_dist node_logdepth_mad node_logdepth_iqr node_tier node_valid_share '
    'node_normal_valid_share node_orientation node_orientation_shares node_horizon node_ground_geometry_m '
    'node_ground_moge_m fov_known fov_x_out cls_removed patch_removed row_ok cell_normals').split()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(rows, types):
    if not rows:                    # the producer adds registered fields as None: null-typed, zero rows
        return pa.table({name: pa.array([], pa.null()) for name in ('global_index', 'layer')})
    return pa.table({n: pa.array([r.get(n) for r in rows], type=t) for n, t in types.items()})


def savez(path, zip64=False, **arrays):
    """np.savez; with ``zip64`` through the same writer with its ZIP64 threshold lowered, so that zipfile itself
    emits ZIP64 extra fields, the ZIP64 end record and its locator, as it does for archives beyond 2 GiB."""
    if not zip64:
        return np.savez(path, **arrays)
    limit = zipfile.ZIP64_LIMIT
    zipfile.ZIP64_LIMIT = 64
    try:
        np.savez(path, **arrays)
    finally:
        zipfile.ZIP64_LIMIT = limit


def make_fixture(root, shards=SHARDS, markers=True, zip64=False):
    root = Path(root)
    city, bank, ledger_dir = root / 'src' / 'city', root / 'src' / 'bank', root / 'ledger'
    for folder in (city / 'store', city / 'graphs', bank, ledger_dir):
        folder.mkdir(parents=True)
    marker = json.dumps({'schema': H.FIXTURE_SCHEMA, 'contains_measurements': False})
    if markers:
        (city / H.FIXTURE_MARKER).write_text(marker)
        (bank / H.FIXTURE_MARKER).write_text(marker)
    code = {'scene_graph_pass.py': 'a' * 64, 'scene_graph_assemble.py': 'b' * 64}
    db = sqlite3.connect(ledger_dir / 'identity.sqlite')
    if markers:
        db.execute('CREATE TABLE generated_fixture(note TEXT)')
    db.execute(C0_SHARDS_DDL)
    db.execute(C0_OBSERVATIONS_DDL)
    db.execute('CREATE TABLE manifest(global_index INTEGER PRIMARY KEY, image_uid TEXT)')   # other C0 tables exist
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
        pq.write_table(table(sidecar, SIDECAR_TYPES), city / 'store' / f'{stem}.sidecar.parquet')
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
        pq.write_table(table(scenes, SCENES_TYPES), graphs / f'{stem}.scenes.parquet')
        pq.write_table(table(nodes, NODES_TYPES), graphs / f'{stem}.nodes.parquet')
        pq.write_table(table(edges, {**EDGES_TYPES, **({'relative_depth': pa.null()} if flag else {})}),
                       graphs / f'{stem}.edges.parquet')
        pq.write_table(table(relations, RELATIONS_TYPES), graphs / f'{stem}.relations.parquet')
        savez(city / 'store' / f'{stem}.npz', zip64, labels=np.full((n, 4, 1089), 86, np.uint8),
              global_index=np.asarray(ids, np.int32), support=np.full((n, 137), 0x86, np.uint8),
              cell_depth=np.full((n, 33, 33), SENTINEL_NUMBER, np.float32),
              **{name: np.full((n, 2), SENTINEL_NUMBER, np.float16) for name in STORE_OTHER_MEMBERS})
        np.savez_compressed(graphs / f'{stem}.part_atoms.npz', act_data=np.full(64, SENTINEL_NUMBER, np.float32))
        ok = n if status == 'ok' else 0
        # key for key what scene_graph_pass.extract_shard saves (line 214 of the source bound in A1r8)
        store_receipt = {'complete': True, 'schema': H.GRAPH_SCHEMA,
                         'dependencies': {'schema': H.GRAPH_SCHEMA, 'code': code, 'rule': 'U8E8', 'ledger_rows': 'c' * 64,
                                          'models': {'dinotxt': {'head_sha256': '5' * 64, 'backbone_sha256': '6' * 64},
                                                     'moge': {'ckpt_sha256': '7' * 64}, 'moge_config': {'variant': SENTINEL}},
                                          'atom_inputs': {'/generated/layout.json': '8' * 64,
                                                          '/generated/primary_bits.npy': 'd' * 64}},
                         'stem': stem, 'rows': n, 'ok': ok, 'undecodable': n - ok, 'failed': 0, 'missing': 0,
                         'identity_cos_median': SENTINEL_NUMBER, 'npz_sha256': sha(city / 'store' / f'{stem}.npz'),
                         'sidecar_sha256': sha(city / 'store' / f'{stem}.sidecar.parquet'),
                         'version': 'sg_pass_v2_20260928', 'rule': 'U8E8', 'moge': SENTINEL, 'seconds': SENTINEL_NUMBER,
                         'written': '2026-09-30T06:05:00'}
        (city / 'store' / f'{stem}.receipt.json').write_text(json.dumps(store_receipt, indent=1))
        (graphs / f'{stem}.receipt.json').write_text(json.dumps({
            'complete': True, 'schema': H.GRAPH_SCHEMA, 'stem': stem, 'scenes': n, 'scenes_ok': ok,
            'nodes': len(nodes), 'nodes_existing': sum(r['exists'] for r in nodes), 'edges': len(edges),
            'relations': len(relations), 'atoms_format': 'part_atom_csr_v1', 'part_atom_rows': 86753,
            'part_atom_nnz': 86753, 'words_joined': True, 'version': 'sg_assemble_fast_v1_20260929',
            'seconds': SENTINEL_NUMBER, 'written': '2026-09-30T09:19:00',
            'dependencies': {'code': code, 'fast_assembler': 'e' * 64, 'atoms_format': 'part_atom_csr_v1',
                             'store_sha256': store_receipt['npz_sha256'], 'words_sha256': 'f' * 64,
                             'sidecar_sha256': store_receipt['sidecar_sha256'],
                             'atom_inputs': {'/generated/layout.json': '8' * 64}, 'context': SENTINEL,
                             'vocabulary': {'measured.templated': SENTINEL, 'open.bare': SENTINEL}},
            **{f'{t}_sha256': sha(graphs / f'{stem}.{t}.parquet') for t in H.TABLES},
            'part_atoms_sha256': sha(graphs / f'{stem}.part_atoms.npz')}, indent=1))
        db.execute('INSERT INTO shards VALUES (?,?,?,?)', (stem, store_receipt['sidecar_sha256'],
                                                           sha(city / 'store' / f'{stem}.receipt.json'), n))
        for k, i in enumerate(ids):
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                i, f'uid-{SENTINEL}-{i}', stem + '.pt', i - first, 'k', 'generated', CITY_OF(i), k, status, 'p',
                'e', json.dumps({'ledger': SENTINEL * 20}), 'h', 77, SENTINEL, SENTINEL, 'generated', SENTINEL))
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


NO_EXPECTATION = {k: None for k in H.EXPECTED_FIELDS}


def write_job(root, name='job.json', run='out', **changes):
    root = Path(root)
    ledger = root / 'ledger' / 'identity.sqlite'
    job = {'schema': H.JOB_SCHEMA, 'kind': H.GENERATED, 'profile': 'generated_engineering',
           'city_root': str(root / 'src' / 'city'), 'bank_root': str(root / 'src' / 'bank'),
           'ledger_path': str(ledger), 'ledger_sha256': sha(ledger), 'ledger_bytes': ledger.stat().st_size,
           'run_root': str(root / run), 'limits': {'batch_shards': 2},
           'current_source_sha256': {'scene_graph_pass.py': 'a' * 64, 'scene_graph_assemble_fast.py': '0' * 64},
           'max_attempts': 2, 'expected': NO_EXPECTATION, 'external': None, **changes}
    if job['kind'] == H.ACTUAL and job['external'] is None:
        job['external'] = {'record_folder': str(root / (run + '_external')), 'wall_s': 60, 'rss_bytes': 2 << 30,
                           'rchar_bytes': 4 << 30, 'watchdog_s': 90, 'cleanup_s': 10}
    if isinstance(job['external'], dict):
        job['external'].setdefault('profile_overrides', None)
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
        self.assertEqual(gapped['store']['member_names'],
                         sorted(['cell_depth', 'global_index', 'labels', 'support', *STORE_OTHER_MEMBERS]))
        self.assertEqual(len(gapped['tables']['nodes']['other_column_names']) + 17, len(NODES_TYPES))
        self.assertEqual(gapped['tables']['edges']['projected_missing'], [])
        self.assertEqual(gapped['tables']['nodes']['projected_missing'], [])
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
        self.assertLess(acc['zip_end_bytes'] + acc['zip_directory_bytes'] + acc['zip_local_header_bytes'], stores / 5)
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


class A1r11Adapter(Case):
    """The disabled actual adapter, ZIP64, reservations, artifact verification and the external bound."""

    in_process = DriftAndResume.in_process

    # ---- ZIP64 -------------------------------------------------------------------------------------------
    def test_a1r11_zip64_archives_written_by_the_same_writer_are_read_by_exact_ranges(self):
        plain, big = self.root / 'plain.npz', self.root / 'big.npz'
        arrays = dict(global_index=np.arange(7, dtype=np.int32), support=np.full((7, 137), 0x86, np.uint8),
                      labels=np.full((7, 4, 1089), 86, np.uint8))
        savez(plain, **arrays)
        savez(big, zip64=True, **arrays)
        raw = big.read_bytes()
        self.assertEqual(raw[-42:-38], b'PK\x06\x07')                      # locator present: genuinely ZIP64
        self.assertLess(struct.unpack('<I', raw[-6:-2])[0], 0xFFFFFFFF)      # zipfile marks only above 4 GiB - 1
        marked = raw[:-12] + struct.pack('<HII', 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF) + raw[-2:]   # as above 4 GiB
        marked = marked[:-14] + struct.pack('<H', 0xFFFF) + marked[-12:]
        (self.root / 'marked.npz').write_bytes(marked)
        tally = H.Tally(H.DEFAULT_LIMITS)
        folder = H.Folder(str(self.root), tally, 'tmp')
        self.addCleanup(folder.close)
        facts = {}
        for name in ('plain.npz', 'big.npz', 'marked.npz'):
            held = folder.open(name, 1 << 30)
            facts[name] = H.store_directory(held, H.DEFAULT_LIMITS)
            held.close()
        for key in ('members', 'member_names'):
            self.assertEqual(facts['big.npz'][key], facts['plain.npz'][key])
        self.assertEqual({**facts['marked.npz']}, {**facts['big.npz']})
        for member in ('global_index', 'support'):
            for key in ('shape', 'descr', 'data_bytes'):
                self.assertEqual(facts['big.npz'][member][key], facts['plain.npz'][member][key])
            offset = facts['big.npz'][member]['data_offset']                # the offset really is the array data
            self.assertEqual(raw[offset:offset + facts['big.npz'][member]['data_bytes']], arrays[member].tobytes())
        self.assertEqual(tally['zip_end_bytes'], 22 + 2 * (22 + 20 + 56))
        with zipfile.ZipFile(big) as archive:
            self.assertEqual(facts['big.npz']['directory_bytes'], len(raw) - 98 - archive.start_dir)
        patch = lambda at, fmt, value: raw[:at] + struct.pack(fmt, value) + raw[at + struct.calcsize(fmt):]
        end = len(raw)
        for bad, why in ((patch(end - 42, '<I', 0), 'ZIP64 locator'), (patch(end - 34, '<Q', end - 99), 'directly before'),
                         (patch(end - 26, '<I', 2), 'ZIP64 locator'), (patch(end - 98, '<I', 0), 'unsupported ZIP64'),
                         (patch(end - 94, '<Q', 45), 'unsupported ZIP64'),
                         (marked[:end - 50] + struct.pack('<Q', 5) + marked[end - 42:], 'does not end at the end record'),
                         (patch(end - 98 + 48, '<Q', 5), 'classic and ZIP64 end records disagree'),
                         (patch(end - 98 + 24, '<Q', 2), 'member counts disagree'), (marked[-60:], 'truncated ZIP64'),
                         (patch(end - 98 + 32, '<Q', 2), 'classic and ZIP64 end records disagree')):
            (self.root / 'bad.npz').write_bytes(bad)
            held = folder.open('bad.npz', 1 << 30)
            with self.assertRaisesRegex(H.MalformedError, why):
                H.store_directory(held, H.DEFAULT_LIMITS)
            os.close(held.fd)

    def test_a1r11_whole_census_over_zip64_stores_equals_the_plain_one(self):
        other = self.root / 'z'
        job = make_fixture(other, zip64=True)
        closure = H.run_census(*job)
        self.assertEqual(closure['state'], 'completed', closure['worker_report'].get('error'))
        self.run_census()
        strip = lambda record: {k: v for k, v in record.items() if k not in ('store_receipt', 'graph_receipt')}
        a, b = self.document()['shards'], json.loads((other / 'out' / 'census' / 'census.json').read_text())['shards']
        for stem in a:
            for member in ('global_index', 'support'):
                for key in ('shape', 'descr', 'data_bytes'):
                    self.assertEqual(a[stem]['store'][member][key], b[stem]['store'][member][key])
            self.assertEqual(strip(a[stem])['tables'], strip(b[stem])['tables'])

    # ---- the actual adapter stays disabled ---------------------------------------------------------------
    def actual_fixture(self, **changes):
        other = self.root / 'a'
        if not other.exists():
            make_fixture(other, markers=False)
        return write_job(other, changes.pop('name', 'actual.json'), changes.pop('run', 'out_actual'), kind=H.ACTUAL,
                         profile='actual_admission', max_attempts=1,
                         expected={**NO_EXPECTATION, 'shards': 5, 'observations': 20}, **changes)

    def admit(self, digest):
        self.addCleanup(setattr, H, 'ADMITTED_ACTUAL_JOB_SHA256', None)
        H.ADMITTED_ACTUAL_JOB_SHA256 = digest

    def actual_in_process(self, job):
        path, digest = job
        body = H.validate_job(json.loads(path.read_text()), digest)
        folder = Path(body['run_root']) / 'census'
        folder.mkdir(exist_ok=True)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, fd)
        return H.census(body, digest, fd)

    def test_a1r11_the_switch_is_off_and_every_actual_job_is_refused(self):
        self.assertIsNone(H.ADMITTED_ACTUAL_JOB_SHA256)
        job = self.actual_fixture()
        for call in (lambda: H.run_census(*job), lambda: H.validate_job(json.loads(job[0].read_text()), job[1]),
                     lambda: H.validate_job(json.loads(job[0].read_text())), lambda: H.census_actual(job)):
            with self.assertRaisesRegex(H.CensusRefused, 'not admitted'):
                call()
        self.assertEqual(list((self.root / 'a' / 'out_actual').iterdir()), [])
        self.admit('0' * 64)                                    # another job is admitted, not this one
        with self.assertRaisesRegex(H.CensusRefused, 'not admitted'):
            H.run_census(*job)
        with self.assertRaisesRegex(H.CensusRefused, 'not admitted'):   # a generated job cannot borrow the profile
            self.run_census(write_job(self.root, 'g.json', 'og', profile='actual_admission'))

    def test_a1r11_a_parent_patched_to_admit_still_gets_a_worker_that_refuses(self):
        job = self.actual_fixture()
        self.admit(job[1])
        closure = H.run_census(*job)                             # generated files; the worker runs the real source
        self.assertEqual((closure['state'], closure['exit_code']), ('worker_failed', 5))
        self.assertIn('not admitted', closure['worker_report']['error']['message'])
        self.assertFalse((self.root / 'a' / 'out_actual' / 'census' / 'census.json').exists())
        with self.assertRaisesRegex(ResourceBoundError, 'no automatic replay'):      # one attempt only
            H.run_census(*job)

    def test_a1r11_actual_branch_on_generated_unmarked_sources_in_process(self):
        job = self.actual_fixture()
        self.admit(job[1])
        report = self.actual_in_process(job)
        document = json.loads((self.root / 'a' / 'out_actual' / 'census' / 'census.json').read_text())
        self.assertEqual((document['kind'], document['summary']['shards']), ('actual', 5))
        self.assertEqual(report['planned_files']['opened']['total'] - 2, report['accounting']['files_opened'])  # no markers
        for name, change, why in (
                ('n1', {'expected': {**NO_EXPECTATION, 'shards': 1619}}, 'the job binds 1619'),
                ('n2', {'expected': {**NO_EXPECTATION, 'observations': 243517}}, 'the job binds 243517'),
                ('n3', {'expected': {**NO_EXPECTATION, 'verify_complete_sha256': '1' * 64}}, 'verify_complete.json differs'),
                ('n4', {'expected': {**NO_EXPECTATION, 'bank_layout_sha256': '1' * 64}}, 'bank_layout_sha256 differs'),
                ('n5', {'expected': {**NO_EXPECTATION, 'bank_complete_sha256': '1' * 64}}, 'bank_complete_sha256 differs')):
            other = write_job(self.root / 'a', name + '.json', name, kind=H.ACTUAL, profile='actual_admission',
                              max_attempts=1, **change)
            H.ADMITTED_ACTUAL_JOB_SHA256 = other[1]
            with self.assertRaisesRegex(ChangedInputError, why):
                self.actual_in_process(other)
            self.assertFalse((self.root / 'a' / name / 'census' / 'census.json').exists())
        with self.assertRaisesRegex(ValueError, 'max_attempts must be 1'):
            two = write_job(self.root / 'a', 'two.json', 'two', kind=H.ACTUAL, profile='actual_admission', max_attempts=2)
            H.ADMITTED_ACTUAL_JOB_SHA256 = two[1]
            self.actual_in_process(two)

    def test_a1r11_generated_and_actual_sources_cannot_be_mixed(self):
        marked = write_job(self.root, 'm.json', 'om', kind=H.ACTUAL, profile='actual_admission', max_attempts=1)
        self.admit(marked[1])
        with self.assertRaisesRegex(H.CensusRefused, 'generated-fixture marker but the job is actual'):
            self.actual_in_process(marked)                       # marked roots under an actual job
        for name in ('city', 'bank'):
            (self.root / 'src' / name / H.FIXTURE_MARKER).unlink()
        with self.assertRaisesRegex(H.CensusRefused, 'not admitted'):
            self.actual_in_process(marked)                       # unmarked roots, but a generated ledger
        self.actual_fixture()
        unmarked = write_job(self.root / 'a', 'gen.json', 'og')  # generated job over unmarked sources
        self.failed('not admitted', unmarked)

    # ---- reservations ------------------------------------------------------------------------------------
    def test_a1r11_over_cap_containers_are_refused_before_any_range_is_read(self):
        for limit, needle in (({'max_table_bytes': 100}, 'sidecar.parquet holds'), ({'max_store_bytes': 100}, '.npz holds')):
            run = 'cap_' + next(iter(limit))
            closure = self.failed(needle, write_job(self.root, run + '.json', run, limits={'batch_shards': 2, **limit}))
            self.assertUnpublished(run)
            self.assertEqual(list(self.out(run).glob('batch_*')), [])
            self.assertEqual(closure['state'], 'worker_failed')

    def test_a1r11_read_back_is_debited_from_the_pinned_size_before_reading(self):
        (self.root / 'own').mkdir()
        (self.root / 'own' / 'file').write_bytes(b'x' * 1000)
        fd = os.open(self.root / 'own', os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, fd)
        tally = H.Tally({**H.DEFAULT_LIMITS, 'max_readback_bytes': 999})
        original, reads = os.read, []
        os.read = lambda *a: reads.append(a) or original(*a)
        self.addCleanup(setattr, os, 'read', original)
        with self.assertRaisesRegex(ResourceBoundError, 'max_readback_bytes'):
            H._read_fd(fd, 'file', tally, 'output_bytes_read_back')
        self.assertEqual((reads, tally['output_bytes_read_back']), ([], 0))
        tally = H.Tally({**H.DEFAULT_LIMITS, 'max_readback_bytes': 1000})
        self.assertEqual(len(H._read_fd(fd, 'file', tally, 'output_bytes_read_back')), 1000)
        self.assertEqual(tally['output_bytes_read_back'], 1000)

    def test_a1r11_checkpoints_and_census_share_one_output_reservation(self):
        reference = self.run_census(write_job(self.root, 'ref.json', 'ref'))
        acc = reference['worker_report']['accounting']
        total = acc['checkpoint_bytes_written'] + acc['output_bytes_written']
        exact = self.run_census(write_job(self.root, 'e.json', 'exact', limits={'batch_shards': 2, 'max_output_bytes': total}))
        self.assertEqual(exact['state'], 'completed', exact['worker_report'].get('error'))
        self.failed('together would exceed max_output_bytes',
                    write_job(self.root, 's.json', 'short', limits={'batch_shards': 2, 'max_output_bytes': total - 1}))
        self.assertUnpublished('short')
        self.assertEqual(len(list(self.out('short').glob('batch_*'))), 3)         # checkpoints fit; the census did not
        self.assertEqual(reference['retained_bytes'], sum(
            p.stat().st_size for p in self.out('ref').iterdir() if not p.name.startswith(('closure_', 'final_'))))
        # the complete reservation: records of both permitted attempts and of the outer launcher come first
        reserved = H.reservation({**H.DEFAULT_LIMITS, 'batch_shards': 2}, 2)
        overhead = 2 * reserved['inner_records_per_attempt'] + reserved['outer_records']
        with self.assertRaisesRegex(ResourceBoundError, 'cannot hold the reserved records'):
            self.run_census(write_job(self.root, 'r.json', 'ret', limits={'batch_shards': 2, 'max_retained_bytes': overhead}))
        self.assertEqual(list((self.root / 'ret').iterdir()), [])                 # refused before any write
        fits = self.run_census(write_job(self.root, 'q.json', 'fit', limits={
            'batch_shards': 2, 'max_retained_bytes': overhead + total}))
        self.assertEqual(fits['state'], 'completed', fits['worker_report'].get('error'))
        self.failed('leaves after the reserved records', write_job(self.root, 'p.json', 'sum', limits={
            'batch_shards': 2, 'max_retained_bytes': overhead + total - 1}))
        self.assertUnpublished('sum')

    # ---- artifacts stay present and unchanged through closure ---------------------------------------------
    def tamper_after_closure(self, action):
        original = H.Supervision.write

        def write(pinned, name, data):
            original(pinned, name, data)
            if name.startswith('closure_'):
                action(Path(pinned.path))
        H.Supervision.write = write
        self.addCleanup(setattr, H.Supervision, 'write', original)

    def test_a1r11_artifacts_changed_or_missing_after_the_closure_record_are_never_completed(self):
        for run, action, changed in (
                ('t1', lambda folder: (folder / 'census.json').write_bytes((folder / 'census.json').read_bytes() + b' '),
                 ['census.json']),
                ('t2', lambda folder: (folder / 'batch_0001.json').unlink(), ['batch_0001.json']),
                ('t3', lambda folder: (folder / 'claim_000.json').write_text('{}'), ['claim_000.json']),
                ('t4', lambda folder: (folder / 'closure_000.json').write_text('{}'), ['closure_000.json'])):
            with self.subTest(run):
                self.tamper_after_closure(action)
                result = self.run_census(write_job(self.root, run + '.json', run))
                self.doCleanupsOnlyWrite()
                self.assertEqual((result['state'], result['recorded_state']), ('publication_changed', 'completed'))
                self.assertEqual(result['final']['artifacts_changed'], changed)
                self.assertFalse(result['final']['artifacts_verified'])
        clean = self.run_census()
        self.assertEqual((clean['state'], clean['final']['artifacts_verified'], clean['final']['artifacts_changed']),
                         ('completed', True, []))
        self.assertEqual(sorted(clean['artifacts']), ['batch_0000.json', 'batch_0001.json', 'batch_0002.json',
                                                      'census.json', 'claim_000.json', 'worker_000.json', 'worker_000.log'])
        self.assertEqual(clean['artifacts']['census.json']['sha256'], clean['census_sha256'])
        self.assertGreaterEqual(clean['final']['entry_to_closure_record_durable_s'] + H.COMPONENT_TOLERANCE_S,
                                clean['charged_wall_s'] + clean['final']['closure_record_write_s']
                                + clean['final']['artifact_verification_s'])

    def doCleanupsOnlyWrite(self):
        H.Supervision.write = type(self).plain_write

    plain_write = H.Supervision.write

    # ---- the external whole-process bound ------------------------------------------------------------------
    def bounded(self, run, **limits):
        job = write_job(self.root, run + '.json', run)
        limits = {'wall_s': 60, 'rss_bytes': 2 << 30, 'rchar_bytes': 4 << 30, **limits}
        return job, H.launch_bounded(*job, self.root / (run + '_external'), **limits)

    def test_a1r11_external_bound_covers_the_whole_supervisor_and_allows_one_launch(self):
        started = time.monotonic()
        job, record = self.bounded('x1')
        elapsed = time.monotonic() - started
        self.assertEqual((record['state'], record['exit_code'], record['supervisor_result']['state']), ('exited', 0, 'completed'))
        final = json.loads((self.out('x1') / 'final_000.json').read_text())
        self.assertGreater(record['wall_s'], final['entry_to_closure_record_durable_s'])   # imports and final write inside
        self.assertLessEqual(record['wall_s'], elapsed)
        self.assertGreaterEqual(record['processes_seen'], 2)                              # supervisor and worker
        self.assertGreater(record['peak_aggregate_rss_bytes'], 0)
        self.assertEqual(json.loads((self.root / 'x1_external' / 'external_000.json').read_text()), record)
        with self.assertRaisesRegex(ResourceBoundError, 'one launch only'):
            H.launch_bounded(*job, self.root / 'x1_external', wall_s=60, rss_bytes=2 << 30, rchar_bytes=4 << 30)

    def test_a1r11_external_bound_kills_the_whole_tree_at_each_cap(self):
        for run, limits, state in (('k1', {'wall_s': 0.12}, 'killed_wall'), ('k2', {'rss_bytes': 1 << 20}, 'killed_rss'),
                                   ('k3', {'rchar_bytes': 1000}, 'killed_rchar')):
            with self.subTest(run):
                _, record = self.bounded(run, **limits)
                self.assertEqual(record['state'], state)
                self.assertIsNone(record['supervisor_result'])
                self.assertFalse((self.out(run) / 'census.json').exists())
                self.assertEqual(list(self.out(run).glob('final_*')), [])                # nothing certified it
                time.sleep(0.2)
                pids = [int(p) for p in os.listdir('/proc') if p.isdigit()]
                mine = [p for p in pids if run + '.json' in Path(f'/proc/{p}/cmdline').read_bytes().decode('latin1')]
                self.assertEqual(mine, [])                                              # no survivor of the tree

    def test_a1r11_external_kill_reaches_a_descendant_in_another_session(self):
        note = self.root / 'descendant.pid'
        stand_in = self.root / 'stand_in.sh'                    # stands in for the interpreter: no census runs
        stand_in.write_text(f'#!/bin/sh\nsetsid sleep 30 &\necho $! > {note}\nsleep 30\n')
        stand_in.chmod(0o700)
        job = write_job(self.root, 'd.json', 'd')
        record = H.launch_bounded(*job, self.root / 'd_external', wall_s=0.4, rss_bytes=2 << 30,
                                  rchar_bytes=4 << 30, python=str(stand_in))
        self.assertEqual((record['state'], record['supervisor_result']), ('killed_wall', None))
        self.assertGreaterEqual(record['processes_seen'], 2)
        self.assertLess(record['wall_s'], 5)                   # did not wait for the descendant to end by itself
        time.sleep(0.2)
        pid = int(note.read_text())
        alive = os.path.exists(f'/proc/{pid}') and 'Z' not in Path(f'/proc/{pid}/stat').read_text().split(')')[-1].split()[0]
        if alive:
            os.kill(pid, 9)
        self.assertFalse(alive, 'a descendant in its own session survived the external kill')


class A1r12Repairs(Case):
    """The five contract repairs of the A1r11 review, on generated sources only."""

    def after_worker_report(self, action):
        """Run ``action(folder)`` once, right after the supervisor first read the worker report."""
        original, done = H.Supervision.read, []

        def read(folder, name, limit=H.MAX_RECORD_BYTES):
            data = original(folder, name, limit)
            if name == 'worker_000.json' and not done:
                done.append(1)
                action(self.out())
            return data
        H.Supervision.read = read
        self.addCleanup(setattr, H.Supervision, 'read', original)

    # ---- 1. the worker's live commitment ---------------------------------------------------------------------
    def test_a1r12_every_committed_file_must_survive_until_closure(self):
        for name, action in (
                ('deleted batch', lambda f: (f / 'batch_0001.json').unlink()),
                ('replaced batch', lambda f: (f / 'batch_0001.json').write_text('{}')),
                ('deleted log', lambda f: (f / 'worker_000.log').unlink()),
                ('changed log', lambda f: (f / 'worker_000.log').write_text('x')),
                ('extra batch', lambda f: (f / 'batch_0007.json').write_text('{}')),
                ('changed claim', lambda f: (f / 'claim_000.json').write_text('{}'))):
            with self.subTest(name):
                shutil.rmtree(self.root / 'out')
                (self.root / 'out').mkdir()
                self.after_worker_report(action)
                result = self.run_census()
                self.doCleanups_read()
                self.assertEqual((result['state'], result['recorded_state']), ('worker_failed', 'worker_failed'))
                self.assertNotEqual(result['artifacts'], result['expected_artifacts'])

    def doCleanups_read(self):
        H.Supervision.read = type(self).plain_read

    plain_read = H.Supervision.read

    def test_a1r12_commitment_is_the_workers_and_covers_every_file(self):
        result = self.run_census()
        self.assertEqual(result['state'], 'completed')
        expected = result['expected_artifacts']
        self.assertEqual(sorted(expected), ['batch_0000.json', 'batch_0001.json', 'batch_0002.json', 'census.json',
                                            'claim_000.json', 'worker_000.json', 'worker_000.log'])
        self.assertEqual(result['artifacts'], expected)
        for name, entry in expected.items():
            data = (self.out() / name).read_bytes()
            self.assertEqual(entry, {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
        published = result['worker_report']['published']
        self.assertEqual(sorted(published), ['batch_0000.json', 'batch_0001.json', 'batch_0002.json', 'census.json'])
        self.assertEqual(published, {n: expected[n] for n in published})

    def test_a1r12_a_report_that_disagrees_with_the_commitment_is_not_completed(self):
        # the worker's report is replaced after it committed its digest over the pipe: digest no longer matches
        original = H.Supervision.write

        def write(folder, name, data):
            if name == 'worker_000.log':                       # after the worker exited, before the report is read
                path = self.out() / 'worker_000.json'
                report = json.loads(path.read_text())
                report['published'].pop('batch_0001.json')
                path.write_text(json.dumps(report))
            return original(folder, name, data)
        H.Supervision.write = write
        self.addCleanup(setattr, H.Supervision, 'write', original)
        result = self.run_census()
        self.assertEqual(result['state'], 'worker_failed')

    # ---- 2. the complete retained reservation ----------------------------------------------------------------
    def test_a1r12_records_are_reserved_before_the_first_write(self):
        baseline = self.run_census()
        cap = baseline['retained_bytes'] + 256                 # the review's cap: holds the survivors only
        with self.assertRaisesRegex(ResourceBoundError, 'cannot hold the reserved records'):
            self.run_census(write_job(self.root, 'b.json', 'bounded', limits={'batch_shards': 2, 'max_retained_bytes': cap}))
        self.assertEqual(list((self.root / 'bounded').iterdir()), [])
        with self.assertRaisesRegex(ResourceBoundError, 'cannot hold the reserved records'):
            H.launch_bounded(*write_job(self.root, 'c.json', 'bounded2', limits={
                'batch_shards': 2, 'max_retained_bytes': cap}), self.root / 'bounded2_external', wall_s=60,
                rss_bytes=2 << 30, rchar_bytes=4 << 30)
        self.assertFalse((self.root / 'bounded2_external').exists())

    def test_a1r12_everything_left_behind_is_inside_the_reserved_bounds(self):
        limits = {'batch_shards': 2}
        reserved = H.reservation({**H.DEFAULT_LIMITS, **limits}, 1)
        acc = self.run_census()['worker_report']['accounting']
        cap = reserved['inner_records_per_attempt'] + reserved['outer_records'] + acc['checkpoint_bytes_written'] \
            + acc['output_bytes_written']
        job = write_job(self.root, 'w.json', 'w', max_attempts=1, limits={**limits, 'max_retained_bytes': cap}, external={
            'record_folder': str(self.root / 'w_external'), 'wall_s': 60, 'rss_bytes': 2 << 30,
            'rchar_bytes': 4 << 30, 'watchdog_s': 90, 'cleanup_s': 10})
        done = subprocess.run([sys.executable, '-I', '-B', W.__file__, str(job[0]), job[1]], capture_output=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout)
        sizes = {p.name: p.stat().st_size for folder in (self.out('w'), self.root / 'w_external') for p in folder.iterdir()}
        self.assertEqual(sorted(n for n in sizes if not n.startswith('batch_')), [
            'census.json', 'claim_000.json', 'closure_000.json', 'external_000.json', 'final_000.json',
            'supervisor.log', 'watchdog_000.json', 'worker_000.json', 'worker_000.log'])
        self.assertLessEqual(sum(sizes.values()), cap)
        external = json.loads((self.root / 'w_external' / 'external_000.json').read_text())
        self.assertTrue(external['retained']['within_limit'])
        self.assertGreaterEqual(external['retained']['complete_operation_bound'], sum(sizes.values()))
        closure = json.loads((self.out('w') / 'closure_000.json').read_text())
        final = json.loads((self.out('w') / 'final_000.json').read_text())
        self.assertEqual(final['retained_inner_bytes_with_closure'], sum(
            p.stat().st_size for p in self.out('w').iterdir() if p.name != 'final_000.json'))
        for name, bound in (('claim_000.json', H.CLAIM_MAX), ('worker_000.json', H.REPORT_MAX),
                            ('worker_000.log', H.DEFAULT_LIMITS['max_log_bytes']), ('final_000.json', H.FINAL_MAX),
                            ('closure_000.json', closure['retained_reservation']['closure_record_bound']),
                            ('external_000.json', H.EXTERNAL_MAX), ('watchdog_000.json', H.WATCHDOG_MAX),
                            ('supervisor.log', H.DEFAULT_LIMITS['max_log_bytes'])):
            self.assertLessEqual(sizes[name], bound, name)

    def test_a1r12_reservation_arithmetic_and_log_bound(self):
        limits = {**H.DEFAULT_LIMITS, 'batch_shards': 100}
        r = H.reservation(limits, 1, 1619)
        self.assertEqual(r['closure_record_bound'], 16384 + 256 * (17 + 8))
        self.assertEqual(r['inner_records_per_attempt'], H.CLAIM_MAX + H.REPORT_MAX + limits['max_log_bytes']
                         + r['closure_record_bound'] + H.FINAL_MAX)
        self.assertEqual(r['outer_records'], limits['max_log_bytes'] + H.EXTERNAL_MAX + H.OVERRUN_MAX + H.WATCHDOG_MAX)
        self.assertEqual(r['checkpoints_and_census'], limits['max_output_bytes'])
        tight = H.reservation({**limits, 'max_retained_bytes': r['inner_records_per_attempt'] + r['outer_records'] + 5}, 1, 1619)
        self.assertEqual(tight['checkpoints_and_census'], 5)
        self.assertEqual(H.reservation(limits, 2, 1619)['attempts'], 2)
        # a worker that writes more than the log bound: the excess is counted, never stored
        result = self.run_census(write_job(self.root, 'l.json', 'l', limits={'batch_shards': 2, 'max_log_bytes': 100}),
                                 _fault=['chatter', 5000])
        self.assertEqual((self.out('l') / 'worker_000.log').stat().st_size, 100)
        self.assertEqual(result['retained_reservation']['log_discarded_bytes'], 4900)
        self.assertEqual(result['state'], 'completed')

    # ---- 3. the outer record folder --------------------------------------------------------------------------
    def test_a1r12_nothing_is_created_for_a_refused_or_overlapping_launch(self):
        limits = {'wall_s': 30, 'rss_bytes': 2 << 30, 'rchar_bytes': 4 << 30}
        before = sorted(str(p) for p in self.root.rglob('*'))
        for folder, error, why in (
                (self.root / 'src' / 'city' / 'new_external', H.CensusRefused, 'record_folder and city_root'),
                (self.root / 'src' / 'bank' / 'x', H.CensusRefused, 'record_folder and bank_root'),
                (self.root / 'ledger' / 'x', H.CensusRefused, 'record_folder and ledger_parent'),
                (self.root / 'out' / 'external', H.CensusRefused, 'must be disjoint'),
                (self.root / 'out', H.CensusRefused, 'must be disjoint'),
                (self.root / 'missing' / 'x', H.CensusRefused, 'parent of the outer record folder'),
                (self.root / 'src', H.CensusRefused, 'same tree'),
                (Path('relative'), H.CensusRefused, 'not canonical')):
            with self.subTest(str(folder)), self.assertRaisesRegex(error, why):
                H.launch_bounded(self.job, self.job_sha, folder, **limits)
        with self.assertRaisesRegex(ChangedInputError, ''):
            H.launch_bounded(self.job, '0' * 64, self.root / 'e1', **limits)               # not the bound job
        (self.root / 'link').symlink_to(self.root / 'src' / 'city')
        with self.assertRaisesRegex(H.CensusRefused, 'symbolic link'):
            H.launch_bounded(self.job, self.job_sha, self.root / 'link' / 'x', **limits)
        (self.root / 'link').unlink()
        actual = write_job(self.root, 'actual.json', 'out', kind=H.ACTUAL, profile='actual_admission', max_attempts=1)
        os.rmdir(self.root / 'out') if not any((self.root / 'out').iterdir()) else None
        (self.root / 'out').mkdir(exist_ok=True)
        with self.assertRaisesRegex(H.CensusRefused, 'not admitted'):
            H.launch_bounded(*actual, **limits)                                             # refused job: no folder
        self.assertFalse((self.root / 'out_external').exists())
        actual[0].unlink()
        self.assertEqual(sorted(str(p) for p in self.root.rglob('*')), before)

    def test_a1r12_a_job_that_binds_its_outer_launch_accepts_no_other(self):
        external = {'record_folder': str(self.root / 'bound_external'), 'wall_s': 60, 'rss_bytes': 2 << 30,
                    'rchar_bytes': 4 << 30, 'watchdog_s': 90, 'cleanup_s': 10}
        job = write_job(self.root, 'x.json', 'x', external=external)
        for change in ({'record_folder': self.root / 'elsewhere'}, {'wall_s': 61}, {'rss_bytes': 3 << 30},
                       {'rchar_bytes': 5 << 30}, {'overrides': {'max_attempt_wall_s': 99.0}}):
            with self.subTest(change), self.assertRaisesRegex(H.CensusRefused, 'differ from what the job binds'):
                H.launch_bounded(*job, **change)
        with self.assertRaisesRegex(H.CensusRefused, 'profile overrides differ'):
            self.run_census(job, overrides={'max_attempt_wall_s': 99.0})
        bound = write_job(self.root, 'o.json', 'o', external={**external, 'record_folder': str(self.root / 'o_external'),
                                                              'profile_overrides': {'max_attempt_wall_s': 33.0}})
        self.assertEqual(H.launch_bounded(*bound)['supervisor_result']['state'], 'completed')
        self.assertEqual(json.loads((self.out('o') / 'closure_000.json').read_text())['claim_wall_s'], 33.0)
        direct = write_job(self.root, 'dr.json', 'dr', external={**external, 'record_folder': str(self.root / 'dr_external'),
                                                                 'profile_overrides': {'max_attempt_wall_s': 44.0}})
        self.assertEqual(self.run_census(direct)['claim_wall_s'], 44.0)       # the supervisor applies them on its own
        with self.assertRaisesRegex(ValueError, ''):
            self.run_census(write_job(self.root, 'ob.json', 'ob', external={**external, 'profile_overrides': {'no_such': 1}}))
        self.assertFalse((self.root / 'elsewhere').exists() or (self.root / 'bound_external').exists())
        record = H.launch_bounded(*job)
        self.assertEqual((record['state'], record['record_folder'], record['limits']['wall_s']),
                         ('exited', external['record_folder'], 60))
        for bad in ({**external, 'watchdog_s': 60}, {**external, 'cleanup_s': 0}, {**external, 'extra': 1},
                    {**external, 'record_folder': 'relative'}, {k: v for k, v in external.items() if k != 'cleanup_s'}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'external must bind'):
                self.run_census(write_job(self.root, 'bad.json', 'bad', external=bad))
        with self.assertRaisesRegex(ValueError, 'An actual job must bind'):
            path = self.root / 'unbound.json'
            path.write_text(json.dumps({**json.loads(job[0].read_text()), 'kind': H.ACTUAL, 'external': None,
                                        'profile': 'actual_admission', 'max_attempts': 1}))
            self.addCleanup(setattr, H, 'ADMITTED_ACTUAL_JOB_SHA256', None)
            H.ADMITTED_ACTUAL_JOB_SHA256 = sha(path)           # even an admitted digest cannot be unbound
            H.launch_bounded(path, sha(path), self.root / 'u', wall_s=5, rss_bytes=1 << 30, rchar_bytes=1 << 30)

    # ---- 4. the launcher ceiling and the whole-command watchdog ----------------------------------------------
    def test_a1r12_a_late_external_record_is_an_overrun(self):
        original = H.Supervision.write

        def write(folder, name, data):
            if name == 'external_000.json':
                time.sleep(1.6)
            return original(folder, name, data)
        H.Supervision.write = write
        self.addCleanup(setattr, H.Supervision, 'write', original)
        started = time.monotonic()
        record = H.launch_bounded(self.job, self.job_sha, self.root / 'late', wall_s=1.5, rss_bytes=2 << 30,
                                  rchar_bytes=4 << 30)
        self.assertGreater(time.monotonic() - started, 1.5)
        self.assertEqual((record['state'], record['recorded_state']), ('overrun', 'exited'))
        self.assertGreater(record['entry_to_record_durable_s'], 1.5)
        marker = json.loads((self.root / 'late' / 'external_overrun_000.json').read_text())
        self.assertEqual(marker['external_record_sha256'], sha(self.root / 'late' / 'external_000.json'))
        self.assertLessEqual((self.root / 'late' / 'external_overrun_000.json').stat().st_size, H.OVERRUN_MAX)

    def watchdog(self, run, child=None, **external):
        external = {'record_folder': str(self.root / (run + '_external')), 'wall_s': 60, 'rss_bytes': 2 << 30,
                    'rchar_bytes': 4 << 30, 'watchdog_s': 90, 'cleanup_s': 10, **external}
        job = write_job(self.root, run + '.json', run, max_attempts=1, external=external)
        code = ('import runpy, sys\nmodule = runpy.run_path(sys.argv[1])\n'
                + (f'module["main"].__globals__["CHILD"] = {child!r}\n' if child else '')
                + 'raise SystemExit(module["main"](sys.argv[2:]))\n')
        started = time.monotonic()
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, W.__file__, str(job[0]), job[1]],
                              capture_output=True, timeout=120)
        return done.returncode, json.loads(done.stdout), time.monotonic() - started, Path(external['record_folder'])

    def test_a1r12_watchdog_completes_only_on_a_complete_operation(self):
        code, record, _, folder = self.watchdog('wd')
        self.assertEqual((code, record['verdict'], record['launcher_result']),
                         (0, 'completed', {'state': 'exited', 'supervisor': 'completed', 'last_write_verified': True}))
        self.assertEqual(record['record_folder_ownership'], 'handed over by the launcher')
        self.assertEqual(json.loads((folder / 'watchdog_000.json').read_text()), record)
        self.assertEqual(record['charged_wall_s'], record['elapsed_s'])
        external = json.loads((folder / 'external_000.json').read_text())
        self.assertLess(external['wall_s'], record['elapsed_s'])     # imports and last write are outside the launcher's
        # a second run of the same command is refused by the launcher and is not completed
        code, again, _, _ = self.watchdog('wd')
        self.assertEqual((code, again['verdict']), (7, 'launcher_failed'))
        self.assertTrue(again['record_folder_ownership'].startswith('not established'))
        self.assertEqual(json.loads((folder / 'watchdog_000.json').read_text()), record)   # the refused run left it alone
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ['external_000.json', 'supervisor.log', 'watchdog_000.json'])
        self.assertGreaterEqual(again['charged_wall_s'], 90)
        # the launcher's own ceiling reached: failed, charged at least the full watchdog time
        code, record, _, _ = self.watchdog('wk', wall_s=0.2, watchdog_s=30)
        self.assertEqual((code, record['verdict'], record['launcher_result']['state']), (7, 'launcher_failed', 'killed_wall'))
        self.assertEqual(record['charged_wall_s'], 30)
        # A fast worker may publish before the 0.2 s launcher kill; the failed outer verdict is decisive.
        self.assertNotEqual(record['launcher_result']['state'], 'exited')
        # not the bound job, or a job without an outer binding: refused, nothing launched or written
        job = write_job(self.root, 'n.json', 'n')
        bound = write_job(self.root, 'nb.json', 'nb', max_attempts=1, external={
            'record_folder': str(self.root / 'nb_external'), 'wall_s': 60, 'rss_bytes': 2 << 30, 'rchar_bytes': 4 << 30,
            'watchdog_s': 90, 'cleanup_s': 10})
        for arguments in ([str(job[0]), job[1]], [str(bound[0]), '0' * 64]):
            done = subprocess.run([sys.executable, '-I', '-B', W.__file__, *arguments], capture_output=True, timeout=60)
            self.assertEqual((done.returncode, json.loads(done.stdout)['verdict']), (7, 'refused'))
        self.assertEqual(list((self.root / 'n').iterdir()), [])

    def test_a1r12_watchdog_ends_a_command_blocked_in_imports_or_in_its_last_write(self):
        marker = self.root / 'pids'
        blocked_import = f'import os, time\nopen({str(marker)!r}, "a").write(str(os.getpid()) + "\\n")\ntime.sleep(300)\n'
        code, record, elapsed, folder = self.watchdog('wi', child=blocked_import, wall_s=1, watchdog_s=1.5, cleanup_s=5)
        self.assertEqual((code, record['verdict'], record['launcher_result']), (7, 'killed_watchdog', None))
        self.assertLess(elapsed, 10)
        self.assertFalse(folder.exists())                             # nothing was created; no record is forged
        # the launcher finishes the whole census, then blocks after its record: still not completed
        nap = f'300.{os.getpid()}'                                    # unique to this test process
        blocked_end = W.CHILD.replace('print(', f'import os, subprocess, time\n'
                                      f'subprocess.Popen(["/bin/sleep", "{nap}"], start_new_session=True)\n'
                                      f'open({str(marker)!r}, "a").write(str(os.getpid()) + "\\n")\ntime.sleep(300)\nprint(', 1)
        code, record, elapsed, folder = self.watchdog('wl', child=blocked_end, wall_s=20, watchdog_s=25, cleanup_s=5)
        self.assertEqual((code, record['verdict']), (7, 'killed_watchdog'))
        self.assertGreaterEqual(record['charged_wall_s'], 25)
        self.assertLess(elapsed, 40)
        self.assertEqual(json.loads((folder / 'external_000.json').read_text())['state'], 'exited')
        self.assertEqual(json.loads((folder / 'watchdog_000.json').read_text())['verdict'], 'killed_watchdog')
        time.sleep(0.2)
        for pid in marker.read_text().split():
            self.assertFalse(os.path.exists(f'/proc/{pid}') and 'Z' not in open(f'/proc/{pid}/stat').read().split()[2])
        sleepers = subprocess.run(['pgrep', '-f', f'^/bin/sleep {nap}$'], capture_output=True).stdout.split()
        self.assertEqual(sleepers, [], 'a descendant in its own session survived the watchdog')

    # ---- 5. source identity stops; structure is recorded -----------------------------------------------------
    def test_a1r12_source_identity_contradictions_publish_nothing(self):
        stem = sorted(SHARDS)[0]
        receipt = self.root / 'src' / 'city' / 'store' / f'{stem}.receipt.json'
        original = receipt.read_bytes()
        receipt.write_bytes(original + b' ')
        self.failed('store receipt is not the one the ledger binds', write_job(self.root, 'i1.json', 'i1'))
        self.assertUnpublished('i1')
        receipt.write_bytes(original)
        # the receipt the ledger binds commits another sidecar than the ledger does
        ledger = self.root / 'ledger' / 'identity.sqlite'
        with sqlite3.connect(ledger) as connection:
            connection.execute('UPDATE shards SET sidecar_sha=? WHERE stem=?', ('5' * 64, stem))
        self.failed('commits another sidecar than the ledger binds', write_job(self.root, 'i2.json', 'i2'))
        self.assertUnpublished('i2')

    def test_a1r12_layout_not_bound_by_its_completion_receipt_publishes_nothing(self):
        layout = self.root / 'src' / 'bank' / 'layout.json'
        layout.write_bytes(layout.read_bytes() + b' ')
        self.failed('layout.json is not the file its completion receipt binds', write_job(self.root, 'i3.json', 'i3'))
        self.assertUnpublished('i3')
        self.assertEqual(list(self.out('i3').glob('batch_*')), [])       # the bank is checked before any shard

    def test_a1r12_several_row_groups_are_recorded_and_qualify_nothing(self):
        stem = sorted(SHARDS)[0]
        path = next((self.root / 'src' / 'city').rglob(f'*{stem}*nodes*.parquet'))
        table = pq.read_table(path)
        pq.write_table(table, path, row_group_size=max(1, table.num_rows // 4))
        result = self.run_census()
        self.assertEqual(result['state'], 'completed', result['worker_report'].get('error'))
        document = self.document()
        groups = len(document['shards'][stem]['tables']['nodes']['row_groups'])
        self.assertGreater(groups, 1)
        self.assertEqual(document['summary']['tables_with_more_than_one_row_group'], 1)
        self.assertTrue(document['source_qualification'].startswith('none.'))
        self.assertIn('several row groups', document['source_qualification'])
        clean = json.loads((self.out() / 'census.json').read_text())['shards'][sorted(SHARDS)[1]]
        self.assertEqual(len(clean['tables']['nodes']['row_groups']), 1)


class A1r13Repairs(A1r12Repairs):
    """R1 (watchdog output ownership) and R2 (closure through the last write) of the A1r12 review."""
    test_a1r12_every_committed_file_must_survive_until_closure = None      # inherited helpers only; the A1r12 tests run once
    locals().update({n: None for n in dir(A1r12Repairs) if n.startswith('test_')})

    # ---- R1 --------------------------------------------------------------------------------------------------
    def test_a1r13_watchdog_never_touches_a_folder_the_launcher_did_not_hand_over(self):
        source = self.root / 'src' / 'city'
        external = {'record_folder': str(source), 'wall_s': 3, 'watchdog_s': 5, 'cleanup_s': 1, 'rss_bytes': 2 << 30,
                    'rchar_bytes': 4 << 30, 'profile_overrides': None}
        for kind, changes in (('generated job, record folder is a source', {}),
                              ('unadmitted actual job, record folder is a source',
                               dict(kind=H.ACTUAL, profile='actual_admission', max_attempts=1))):
            with self.subTest(kind):
                raw = {**json.loads(self.job.read_text()), 'external': external, **changes}
                path = self.root / 'r1.json'
                path.write_text(json.dumps(raw))
                before = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in source.iterdir()}
                done = subprocess.run([sys.executable, '-I', '-B', W.__file__, str(path), sha(path)], capture_output=True, timeout=30)
                record = json.loads(done.stdout)
                self.assertEqual((done.returncode, record['verdict']), (7, 'launcher_failed'))
                self.assertTrue(record['record_folder_ownership'].startswith('not established'))
                self.assertEqual({p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in source.iterdir()}, before)
                self.assertLessEqual(len(done.stdout), 4096)
                self.assertFalse((self.root / 'out' / 'census').exists())
        # an existing, unrelated, non-empty directory named as record folder: refused by the launcher, left alone
        other = self.root / 'occupied'
        other.mkdir()
        (other / 'keep.txt').write_text('x')
        code, record, _, _ = self.watchdog('occ', record_folder=str(other))
        self.assertEqual((code, record['verdict']), (7, 'launcher_failed'))
        self.assertEqual([p.name for p in other.iterdir()], ['keep.txt'])

    def test_a1r13_handoff_is_bound_to_the_directory_the_launcher_pinned(self):
        # the launcher completes; then the path is given to another directory before the watchdog looks
        swapped = W.CHILD.replace('print(', 'import os\nfolder = record["record_folder"]\nos.rename(folder, folder + "_moved")\n'
                                  'os.mkdir(folder)\nprint(', 1)
        code, record, _, folder = self.watchdog('sw', child=swapped)
        self.assertEqual((code, record['verdict']), (7, 'launcher_failed'))
        self.assertTrue(record['record_folder_ownership'].startswith('not established'))
        self.assertEqual(list(folder.iterdir()), [])                               # the impostor directory is untouched
        self.assertEqual(sorted(p.name for p in Path(str(folder) + '_moved').iterdir()), ['external_000.json', 'supervisor.log'])
        # a handoff line for another job or folder is no handoff
        for name, forged in (('f1', 'import os\nos.write(int(sys.argv[4]), b\'{"job_sha256": "0", "record_folder": "/", "st_dev": 0, "st_ino": 0}\\n\')\n'),
                             ('f2', 'import os\nos.write(int(sys.argv[4]), b"not json\\n")\n')):
            target = self.root / (name + '_external')
            target.mkdir()
            code, record, _, _ = self.watchdog(name, child='import sys\n' + forged + 'print("{}")\n')
            self.assertEqual((code, record['verdict'], list(target.iterdir())), (7, 'launcher_failed', []))

    def test_a1r13_watchdog_needs_the_supervisors_last_write_check(self):
        unverified = W.CHILD.replace('inner.get("last_write_verified")', 'False')
        self.assertNotEqual(unverified, W.CHILD)
        code, record, _, folder = self.watchdog('lw', child=unverified)
        self.assertEqual((code, record['verdict']), (7, 'launcher_failed'))
        self.assertEqual(json.loads((folder / 'watchdog_000.json').read_text()), record)   # owned: the failure is recorded there

    # ---- R2 --------------------------------------------------------------------------------------------------
    def at_final_write(self, before=None, after=None):
        original, fired = H.Supervision.write, []

        def write(folder, name, data):
            if name == 'final_000.json' and before:
                fired.append(1)
                before(Path(folder.path))
            result = original(folder, name, data)
            if name == 'final_000.json' and after:
                fired.append(1)
                after(Path(folder.path))
            return result
        H.Supervision.write = write
        self.addCleanup(setattr, H.Supervision, 'write', original)
        return fired, original

    def test_a1r13_nothing_committed_may_change_through_the_last_write(self):
        for name, kind, action, changed in (
                ('batch deleted during the final write', 'before', lambda f: (f / 'batch_0001.json').unlink(), ['batch_0001.json']),
                ('batch replaced during the final write', 'before', lambda f: (f / 'batch_0001.json').write_text('{}'), ['batch_0001.json']),
                ('same bytes rewritten', 'before', lambda f: (f / 'census.json').write_bytes((f / 'census.json').read_bytes()), ['census.json']),
                ('closure record replaced', 'before', lambda f: (f / 'closure_000.json').write_text('{}'), ['closure_000.json']),
                ('worker log removed', 'before', lambda f: (f / 'worker_000.log').unlink(), ['worker_000.log']),
                ('uncommitted batch added', 'before', lambda f: (f / 'batch_0009.json').write_text('{}'), ['batch_0009.json']),
                ('final record deleted after its write', 'after', lambda f: (f / 'final_000.json').unlink(), ['final_000.json']),
                ('final record replaced after its write', 'after', lambda f: (f / 'final_000.json').write_text('{}'), ['final_000.json'])):
            with self.subTest(name):
                shutil.rmtree(self.root / 'out')
                (self.root / 'out').mkdir()
                fired, original = self.at_final_write(**{kind: action})
                result = self.run_census()
                H.Supervision.write = original
                self.assertTrue(fired)
                self.assertEqual((result['state'], result['recorded_state']), ('publication_changed', 'completed'))
                self.assertEqual((result['last_write_check']['verified'], result['last_write_check']['changed']), (False, changed))

    def test_a1r13_clean_and_failed_runs_keep_their_states(self):
        clean = self.run_census()
        check = clean['last_write_check']
        self.assertEqual((clean['state'], check['verified'], check['changed'], check['files_restatted']), ('completed', True, [], 8))
        self.assertEqual(check['final_record_sha256'], sha(self.out() / 'final_000.json'))
        self.assertEqual(check['final_record_bytes'], (self.out() / 'final_000.json').stat().st_size)
        self.assertLess(check['seconds'], 1.0)
        with self.assertRaisesRegex(ResourceBoundError, 'already published'):
            self.run_census()                                                      # replay of a published census: unchanged
        # an interrupted attempt stays worker_failed, its replay completes and is checked the same way
        job = write_job(self.root, 'i.json', 'i')
        first = self.run_census(job, _fault=['exit_after_batches', 1])
        self.assertEqual((first['state'], first['last_write_check']['verified']), ('worker_failed', True))
        second = self.run_census(job)
        self.assertEqual((second['state'], second['last_write_check']['verified'], second['worker_report']['batches_resumed']),
                         ('completed', True, 1))
        # a failed attempt whose files change during the final write is still failed, and the change is reported
        job = write_job(self.root, 'j.json', 'j')
        original = H.Supervision.write

        def write(folder, name, data):
            if name == 'final_000.json':
                (Path(folder.path) / 'batch_0000.json').write_text('{}')
            return original(folder, name, data)
        H.Supervision.write = write
        self.addCleanup(setattr, H.Supervision, 'write', original)
        failed = self.run_census(job, _fault=['exit_after_batches', 1])
        self.assertEqual((failed['state'], failed['last_write_check']['changed']), ('worker_failed', ['batch_0000.json']))

    def test_a1r13_launcher_reports_the_last_write_check(self):
        record = H.launch_bounded(self.job, self.job_sha, self.root / 'lr', wall_s=60, rss_bytes=2 << 30, rchar_bytes=4 << 30)
        inner = record['supervisor_result']
        self.assertEqual((inner['state'], inner['last_write_verified']), ('completed', True))
        self.assertEqual(inner['final_record_sha256'], sha(self.out() / 'final_000.json'))


if __name__ == '__main__':
    unittest.main()
