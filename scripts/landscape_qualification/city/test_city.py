"""Synthetic known-answer and failure battery for the city instrument (CPU only).

    OMP_NUM_THREADS=1 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -B -m unittest \
        scripts.landscape_qualification.city.test_city

Expected values come from the planted synthetic model, from hand arithmetic, from
the historical producer's own algebra, or from an independent property (a second
labelling, a second run, a ledger rule), never from the functions under test.
Tolerances on margins are test margins for a fixed synthetic seed, not scientific
thresholds. Tests named ``test_review_*`` are regressions for the findings of the
independent A1 review.
"""
import ast
import hashlib
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

from . import contract as contract_module
from . import evaluate, features
import os
import sys
import types

from . import adapter as adapter_module
from . import receipts as receipts_module
from .adapter import CityStream, IdentityError, ProtectedRowError, SelectiveCatalogueSource, module_hashes
from .contract import APPROVED, Approval, Contract, ContractError
from .design import (ESTIMAND, UNIMPLEMENTED_CONTROLS, ContentTransform, DenseTransform, ResourceBoundError, Roster,
                     RosterError, Unsupported, stratum_donors)
from .receipts import ChangedInputError, OperationTimer, RunDirectory, WriterBusyError
from .synthetic import World, copy_header

SMALL = dict(content_rank=4, min_test_triplets=8, min_test_units=3)
REPO = Path(__file__).resolve().parents[3]


def contrasts(summary, city, layer, group='out_of_fold'):
    block = summary['cities'][city]['layers'][f'L{layer}']['summaries'][group]
    return {(c['arm'], c['kind']): c for c in block['contrasts']}


class Runs:
    """Each distinct synthetic run is executed once and shared by the tests that read it."""
    _made = {}

    @classmethod
    def get(cls, name):
        if name not in cls._made:
            folder = tempfile.TemporaryDirectory(prefix=f'city_{name}_')
            signal = {'structure': {12: {'attention_correspondence': 2.0}, 18: {'relation_correspondence': 2.0}},
                      'marginal': {12: {'attention_marginal': 1.0}}}[name]
            world = World(seed=1, signal=signal)
            timer = OperationTimer('synthetic')
            admission = world.admission()
            roster = Roster(content_rank=8)
            summary = evaluate.run(world.source(), admission, roster, folder.name, timer=timer)
            cls._made[name] = dict(world=world, admission=admission, contract=admission.contract, roster=roster,
                                   summary=summary, timer=timer, folder=folder)
        return cls._made[name]


def development(contract):
    return [u for u, r in contract.images.items() if r['role'] == 'development']


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.world = World(seed=3, places_per_city=24)
        self.header = copy_header(self.world.header)
        self.rows = {r['image_uid']: r for r in self.header['images']}

    def refuse(self, pattern):
        with self.assertRaisesRegex(ContractError, pattern):
            Contract(self.header)

    def test_review_real_rows_are_refused_until_c0_defines_approval(self):
        self.header['qualification_state'] = APPROVED
        self.header['authority'] = {'owner': 'codex', 'approval_receipt_sha256': 'a' * 64}   # the old tautology
        self.refuse('C0 approval schema is not defined')
        self.header['qualification_state'] = 'draft'
        self.refuse('does not admit any rows')
        with self.assertRaisesRegex(ContractError, 'absent'):
            Contract.load('/nonexistent/contract.json')
        # even with the switch forced, a stand-in approval cannot admit a contract that claims real rows
        with patch.object(contract_module, 'REAL_ROWS_ENABLED', True):
            self.header['qualification_state'] = APPROVED
            real = Contract(self.header)
            data, sha = self.world.approval(real)
            with self.assertRaisesRegex(ContractError, 'cannot be combined'):
                Approval(data, sha).admit(real, self.world.reader.binding(), ('development',))

    def test_review_approval_is_bound_to_content_roles_images_policy_and_source(self):
        contract = Contract(self.header)
        data, sha = self.world.approval(contract)
        binding = self.world.reader.binding()
        admission = Approval(data, sha).admit(contract, binding, ('development',))
        self.assertEqual(admission.uids, frozenset(development(contract)))
        with self.assertRaisesRegex(ContractError, 'independently expected digest'):
            Approval(data, 'b' * 64)                                  # digest held out of band does not match
        with self.assertRaisesRegex(ContractError, 'independently expected digest'):
            Approval(data.replace(b'development_qualification', b'development_qualificatioN'), sha)
        # Root reproduction: a protected row turned into development, presented with the same approval.
        other = copy_header(self.header)
        protected = next(r for r in other['images'] if r['role'] == 'protected_outer_test')
        for row in other['images']:
            if row['dependence_unit'] == protected['dependence_unit']:
                row.update(role='development', fold=0)
        changed = Contract(other)
        self.assertNotEqual(changed.content_sha256, contract.content_sha256)
        with self.assertRaisesRegex(ContractError, 'different contract content'):
            Approval(data, sha).admit(changed, binding, ('development',))
        with self.assertRaisesRegex(ContractError, 'exceed the approval'):
            Approval(data, sha).admit(contract, binding, ('development', 'evaluation'))
        for key, value in (('catalogue_sha256', 'c' * 64), ('dictionary_sha256', 'd' * 64), ('dictionary_size', 7),
                           ('generation', 'other')):
            with self.subTest(source=key), self.assertRaisesRegex(ContractError, f'Source {key}'):
                Approval(data, sha).admit(contract, {**binding, key: value}, ('development',))
        cases = {'Approved image set differs': dict(allowed_uid_count=3),
                 'different protection policies': dict(protection_policy={'id': 'x', 'sha256': 'e' * 64}),
                 'not one this instrument serves': dict(purpose='final_evaluation'),
                 'cannot be combined': dict(authority='someone else')}
        for pattern, change in cases.items():
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ContractError, pattern):
                Approval(*self.world.approval(contract, **change)).admit(contract, binding, ('development',))
        with self.assertRaises(ProtectedRowError):
            CityStream(self.world.source(), contract)                 # a bare contract is not an admission
        with self.assertRaises(AttributeError):
            admission.roles = ('evaluation',)

    def test_review_validated_contract_cannot_be_mutated(self):
        contract = Contract(self.header)
        before, protected = contract.digest, next(u for u, r in self.rows.items() if r['role'] == 'protected_outer_test')
        self.rows[protected]['role'] = 'development'                  # original header, after validation
        self.header['triplets'].clear()
        self.header['fold_scheme']['n_folds'] = 99
        self.assertEqual(contract.images[protected]['role'], 'protected_outer_test')
        self.assertEqual((contract.digest, contract.n_folds), (before, 3))
        self.assertGreater(len(contract.usable), 0)
        for mutate in (lambda: contract.images[protected].__setitem__('role', 'development'),
                       lambda: contract.images.__setitem__('x', {}),
                       lambda: contract.header['fold_scheme'].__setitem__('n_folds', 2),
                       lambda: contract.usable[0]['matching']['differences'].__setitem__('capture', {}),
                       lambda: contract.triplets.append({})):
            with self.assertRaises((TypeError, AttributeError)):
                mutate()
        with self.assertRaises(AttributeError):
            contract.images = {}
        admission = Approval(*self.world.approval(contract)).admit(contract, self.world.reader.binding(), ('development',))
        stream = CityStream(self.world.source(), admission)
        with self.assertRaises(ProtectedRowError):
            stream.read([protected])
        # forced replacement of the private snapshot is detected before any lookup
        forged = contract_module.thaw(contract._document)
        next(r for r in forged['images'] if r['image_uid'] == protected)['role'] = 'development'
        object.__setattr__(contract, '_document', contract_module.freeze(forged))
        with self.assertRaisesRegex(ContractError, 'changed after validation'):
            stream.read(development(contract)[:1])
        self.assertEqual(self.world.reader.metadata_reads, [])

    def test_identities_are_separate_and_cannot_conflict(self):
        first, second = self.header['images'][0], self.header['images'][1]
        for field, pattern in (('global_index', 'global row'), ('array_row', 'compact row'),
                               ('row_index_in_file', 'local row'), ('image_uid', 'duplicate image_uid')):
            header = copy_header(self.header)
            header['images'][1][field] = first[field]
            with self.subTest(field=field), self.assertRaisesRegex(ContractError, pattern):
                Contract(header)
        self.assertNotEqual(second['array_row'], second['row_index_in_file'])      # fixture keeps them distinct
        self.header['images'][0]['generation'] = 'another_generation'
        self.refuse('another generation')

    def test_review_capture_place_and_unit_purity_is_unconditional(self):
        a = next(r for r in self.header['images'] if r['fold'] == 0)
        b = next(r for r in self.header['images'] if r['fold'] == 1 and r['city'] == a['city'])
        # Root reproduction: one capture in two folds under distinct dependence units.
        b['capture_id'] = a['capture_id']
        self.refuse('Fold leakage: capture_id')
        self.header['fold_scheme']['grouping_keys'] = ['dependence_unit']       # cannot be relaxed by the header
        self.refuse('grouping keys must be exactly')
        self.header = copy_header(self.world.header)
        next(r for r in self.header['images'] if r['fold'] == 0)['fold'] = 1
        self.refuse('Fold leakage')
        self.header = copy_header(self.world.header)
        rows = [r for r in self.header['images'] if r['fold'] == 0][:2]
        rows[1]['place_id'] = rows[0]['place_id']
        rows[1]['dependence_unit'] = rows[0]['dependence_unit'] + '-other'
        self.refuse('lies in two dependence units')
        self.header = copy_header(self.world.header)
        closed = next(r for r in self.header['images'] if r['role'] == 'protected_outer_test')
        closed['capture_id'] = next(r for r in self.header['images'] if r['city'] == closed['city'])['capture_id']
        self.refuse('Protection leakage')

    def test_triplet_rules(self):
        protected = next(r for r in self.header['images'] if r['role'] == 'protected_outer_test')
        cases = {
            'protected or excluded': lambda t, im: t.update(control=protected['image_uid']),
            'not a distinct capture': lambda t, im: im[t['repeat']].update(capture_id=im[t['anchor']]['capture_id']),
            'unknown place/capture/dependence': lambda t, im: im[t['control']].update(place_id='unknown', fold=None),
            'unknown image identity': lambda t, im: t.update(anchor='f' * 40),
            'matching evidence fields differ': lambda t, im: t['matching'].pop('independent_acquisition'),
        }
        for pattern, corrupt in cases.items():
            self.header = copy_header(self.world.header)
            corrupt(self.header['triplets'][0], {r['image_uid']: r for r in self.header['images']})
            with self.subTest(pattern=pattern):
                self.refuse(pattern)

    def test_review_pairwise_matching_evidence_calipers_and_balance(self):
        base = Contract(self.header)
        self.assertEqual(len(base.unsupported), 0)
        triplet = self.header['triplets'][0]
        # unknown orientation or acquisition leaves the triplet unsupported, counted, never guessed
        for change, reason in ((lambda m: m['differences']['orientation'].update(anchor_control='unknown'),
                                'unknown_matching:orientation'),
                               (lambda m: m.update(independent_acquisition='unknown'), 'independent_acquisition_unknown'),
                               (lambda m: m.update(independent_acquisition=False), 'independent_acquisition_not_qualified'),
                               (lambda m: m['content_distance'].update(anchor_repeat='unknown'),
                                'unknown_matching:content_distance')):
            self.header = copy_header(self.world.header)
            change(self.header['triplets'][0]['matching'])
            contract = Contract(self.header)
            with self.subTest(reason=reason):
                self.assertEqual([dict(u) for u in contract.unsupported],
                                 [{'triplet_id': triplet['triplet_id'], 'city': triplet['city'], 'reason': reason}])
                self.assertEqual(len(contract.usable), len(base.usable) - 1)
                self.assertEqual(contract.population()[triplet['city']]['triplets_unsupported'], {reason: 1})
        # a stated value outside the declared caliper, or unlike relations, contradicts the ledger: error
        breaches = {'content_distance difference between the two pairs exceeds':
                    lambda m: m['content_distance'].update(anchor_control=m['content_distance']['anchor_repeat'] + 0.051),
                    'support difference between the two pairs exceeds':
                    lambda m: m['differences']['support'].update(anchor_control=m['differences']['support']['anchor_repeat'] + 10.5),
                    'differ in their source relation': lambda m: m['differences']['source'].update(anchor_control='same'),
                    'must be a finite magnitude': lambda m: m['differences']['orientation'].update(anchor_repeat=-1.0)}
        for pattern, change in breaches.items():
            self.header = copy_header(self.world.header)
            change(self.header['triplets'][0]['matching'])
            with self.subTest(pattern=pattern):
                self.refuse(pattern)
        # every pair inside the caliper, yet a systematic shift beyond the declared balance tolerance
        self.header = copy_header(self.world.header)
        for t in self.header['triplets']:
            t['matching']['content_distance']['anchor_control'] = t['matching']['content_distance']['anchor_repeat'] - 0.03
        self.refuse('Pair balance of content_distance')
        hand = sum(t['matching']['differences']['orientation']['anchor_repeat']
                   - t['matching']['differences']['orientation']['anchor_control']
                   for t in self.world.header['triplets'] if t['city'] == 'biel')
        count = sum(t['city'] == 'biel' for t in self.world.header['triplets'])
        self.assertAlmostEqual(base.balance['biel']['orientation']['mean_repeat_minus_control'], hand / count)
        # the design itself must be declared with finite calipers, tolerances and bound evidence
        for path, value in ((('content_distance', 'caliper'), None), (('content_distance', 'balance_tolerance'), float('inf')),
                            (('difference_tolerances', 'orientation'), {}), (('evidence_sha256',), 'see spreadsheet')):
            self.header = copy_header(self.world.header)
            target = self.header['pair_matching']
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises((ContractError, ValueError)):
                Contract(self.header)

    def test_file_bound_tables_are_hash_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ('images', 'triplets'):
                rows = self.header[name]
                data = ''.join(json.dumps(r) + '\n' for r in rows).encode()
                (folder / f'{name}.jsonl').write_bytes(data)
                self.header[name] = {'path': f'{name}.jsonl', 'sha256': hashlib.sha256(data).hexdigest(), 'rows': len(rows)}
            (folder / 'contract.json').write_text(json.dumps(self.header))
            self.assertEqual(Contract.load(folder / 'contract.json').content_sha256,
                             Contract(self.world.header).content_sha256)
            with (folder / 'images.jsonl').open('ab') as handle:
                handle.write(b'\n')
            with self.assertRaisesRegex(ContractError, 'recorded SHA-256'):
                Contract.load(folder / 'contract.json')


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.world = World(seed=4, places_per_city=24)
        self.admission = self.world.admission()
        self.contract = self.admission.contract
        self.stream = CityStream(self.world.source(), self.admission, batch_rows=7)
        self.uids = self.stream.triplet_images()

    def test_bounded_batches_read_each_image_once_in_order_and_only_declared_families(self):
        seen = []
        for batch in self.stream.batches(self.uids):
            self.assertLessEqual(len(batch), 7)
            seen += [image['identity']['image_uid'] for image in batch]
        self.assertEqual(seen, self.uids)
        self.assertEqual(self.world.reader.reads, self.uids)
        self.assertEqual(self.world.reader.families_requested, {'region_sparse', 'graph'})
        self.assertEqual(self.stream.max_held, 7)
        self.assertEqual(self.stream.access, {'boundary_checks': 2 + -(-len(self.uids) // 7),   # open, batches(), reads
                                              'metadata_lookups': len(self.uids), 'refused_before_metadata': 0,
                                              'refused_before_payload': 0,
                                              'payload_reads': {'region_sparse': len(self.uids), 'graph': len(self.uids)}})
        for bad in (0, 1025, 7.0):
            with self.assertRaises(ValueError):
                CityStream(self.world.source(), self.admission, batch_rows=bad)

    def test_protected_rows_are_refused_before_any_lookup(self):
        protected = next(u for u, r in self.contract.images.items() if r['role'] == 'protected_outer_test')
        with self.assertRaises(ProtectedRowError):
            list(self.stream.batches(self.uids[:10] + [protected]))
        self.assertEqual((self.world.reader.metadata_reads, self.world.reader.reads), ([], []))
        self.assertEqual(self.stream.access['refused_before_metadata'], 1)

    def test_review_mismatched_metadata_is_refused_with_zero_payload_reads(self):
        uid = self.uids[0]
        row = self.contract.images[uid]
        cases = {'array_row': row['row_index_in_file'],              # compact row is not the local row
                 'global_index': row['global_index'] + 1, 'row_index_in_file': row['array_row'],
                 'embedding_file': 'synthetic_9999.pt', 'support_patches': row['support_patches'] + 1,
                 'image_uid': self.uids[1], 'status': 'failed'}
        for field, value in cases.items():
            self.world.reader.alter_metadata = {uid: lambda record, f=field, v=value: {**record, f: v}}
            with self.subTest(field=field), self.assertRaises(IdentityError):
                self.stream.read([uid])
        self.assertEqual(self.world.reader.reads, [])                 # no measured payload was touched
        self.assertEqual(self.stream.access['payload_reads'], {'region_sparse': 0, 'graph': 0})
        self.assertEqual(self.stream.access['refused_before_payload'], len(cases))
        self.world.reader.alter_metadata = {}
        with self.assertRaisesRegex(IdentityError, 'unknown to the contract'):
            self.stream.read(['0' * 40])

    def test_payload_identity_and_support_conflicts_stop_the_stream(self):
        uid = self.uids[0]

        def nested(record):
            record['graph']['identity']['array_row'] += 1
            return record

        def support(record):
            record['graph']['arrays']['retained']['values'][0] ^= True
            return record

        def extra(record):
            return {**record, 'scene_dense': {}}
        for alter in (nested, support, extra):
            self.world.reader.alter = {uid: alter}
            with self.subTest(alter=alter.__name__), self.assertRaises(IdentityError):
                self.stream.read([uid])

    def test_source_must_be_the_one_the_approval_names(self):
        class Rebound:
            def __init__(self, reader, change):
                self.reader, self.change = reader, change

            def binding(self):
                return {**self.reader.binding(), **self.change}
        for change in ({'generation': 'scene_graph_cities_U8E8_20260929'}, {'catalogue_sha256': 'f' * 64},
                       {'dictionary_size': 32768}):
            with self.subTest(change=change), self.assertRaises(IdentityError):
                CityStream(Rebound(self.world.reader, change), self.admission)

    def test_availability_is_reported_not_zero_filled(self):
        uid = self.uids[0]
        self.world.reader.alter = {uid: lambda r: {'region_sparse': {'status': 'access_budget_exceeded', 'arrays': {}}}}
        image = self.stream.read([uid])[0]
        self.assertEqual(image['availability'], {'spatial': 'missing', 'content': 'access_budget_exceeded'})
        blocks = features.image_blocks(image)
        self.assertIsNone(blocks['content'])
        self.assertTrue(all(v is None for layer in blocks['layers'].values() for v in layer.values()))
        self.assertEqual(blocks['status']['L12/attention'], 'missing')

    def test_review_selective_source_reads_only_declared_families_and_binds_real_identity(self):
        calls = []
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'cities.sqlite').write_bytes(b'catalogue bytes')
            (folder / 'params.pt').write_bytes(b'dictionary bytes!')
            bank = {'status': 'available', 'arrays': {}}

            def forbidden(*a, **k):
                raise AssertionError('the generic all-family reader must not be called')

            def open_shard(*a, **k):
                raise AssertionError('not opened by this test')
            reader = SimpleNamespace(
                read_image=forbidden, _open_shard=open_shard,
                catalog=SimpleNamespace(path=folder / 'cities.sqlite', source=Path('/x/scene_graph_cities_U8E8_20260929'),
                                        resolve=lambda image_uid: {'image_uid': image_uid, 'global_index': 5,
                                                                   'embedding_file': 's.pt', 'row_index_in_file': 2}),
                banks=SimpleNamespace(config={'region_dictionary': str(folder / 'params.pt'), 'dictionary_size': 32768},
                                      _region_sparse=lambda *a: calls.append(('region', a)) or bank,
                                      _scene_dense=forbidden, _scene_sparse=forbidden, _region_dense=forbidden))
            source = SelectiveCatalogueSource(
                reader, modules=(__name__,), verify_regional_codes=lambda row, b: calls.append(('verify', b is bank)),
                read_spatial=lambda *a, **k: calls.append(('graph', a, k)) or {'identity': {}})
            binding = source.binding()
            self.assertEqual(binding['catalogue_sha256'], hashlib.sha256(b'catalogue bytes').hexdigest())
            self.assertEqual(binding['dictionary_sha256'], hashlib.sha256(b'dictionary bytes!').hexdigest())
            self.assertEqual((binding['generation'], binding['dictionary_size'], binding['synthetic']),
                             ('scene_graph_cities_U8E8_20260929', 32768, False))
            self.assertEqual(binding['reader_code'], {__name__: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
            self.assertEqual((source.accounting['container_hash_bytes'], source.accounting['container_hash_files']),
                             (15 + 17, 2))                             # opaque bytes, not observations
            metadata = source.metadata('a' * 40)
            self.assertEqual(calls, [])                               # metadata touches no measured family
            self.assertEqual(set(source.read(metadata, ('region_sparse',))), {'region_sparse'})
            self.assertEqual(calls, [('region', (5, 's.pt', 2)), ('verify', True)])
            source.read(metadata, ('graph',))
            self.assertEqual(calls[-1], ('graph', (Path('/x/scene_graph_cities_U8E8_20260929'), 's.pt', 5, 'a' * 40),
                                         {'reader_factory': open_shard}))
            (folder / 'cities.sqlite').write_bytes(b'catalogue bytes changed')
            with self.assertRaisesRegex(IdentityError, 'changed during the run'):
                source.binding()
        with self.assertRaisesRegex(IdentityError, 'cannot be bound'):
            module_hashes(['not.an.imported.module'])

    def test_real_reader_modules_can_be_bound_by_source_hash(self):
        try:
            import importlib
            for name in SelectiveCatalogueSource.READER_MODULES:      # source only; opens no data
                importlib.import_module(name)
        except Exception as error:                                    # pragma: no cover
            self.skipTest(f'historical reader modules are not importable here: {error}')
        hashes = module_hashes(SelectiveCatalogueSource.READER_MODULES)
        self.assertEqual(hashes['scripts.representation_catalog.reader'],
                         hashlib.sha256((REPO / 'scripts/representation_catalog/reader.py').read_bytes()).hexdigest())
        self.assertEqual(len(hashes), 6)


def tiny_spatial(labels=(7, 8, 9)):
    """Three parts with hand-checkable values. Part P is the lowest and nearest; Q and R are above it."""
    P, Q, R = labels
    part = {P: dict(area_share=0.5, centroid_row=24.0, centroid_col=8.0, nonE=0.1, cls=0.6),
            Q: dict(area_share=0.3, centroid_row=8.0, centroid_col=16.0, nonE=0.2, cls=0.3),
            R: dict(area_share=0.2, centroid_row=16.0, centroid_col=24.0, nonE=0.3, cls=0.1)}
    nodes = [{'layer': 12, 'heap_id': h, 'exists': True, 'area_share': v['area_share'], 'patches': 10,
              'centroid_row': v['centroid_row'], 'centroid_col': v['centroid_col'], 'row_min': 0, 'row_max': 32,
              'col_min': 0, 'col_max': 32, 'pieces': 1, 'largest_piece_share': 1.0, 'boundary_share': 0.0,
              'nonE_attention_share': v['nonE'], 'cls_attention_heads': [v['cls']] * 16} for h, v in part.items()]
    # directed attention x->y, touching, nearer part, in terms of the parts themselves
    facts = {(P, Q): dict(w=(0.30, 0.10), touch=True, nearer=P, boundary=6.0, semcos=0.8),
             (P, R): dict(w=(0.20, 0.20), touch=False, nearer=R, boundary=0.0, semcos=0.2),
             (Q, R): dict(w=(0.10, 0.30), touch=True, nearer=None, boundary=2.0, semcos=0.4)}
    edges = []
    for (x, y), f in facts.items():
        a, b = min(x, y), max(x, y)
        w = f['w'] if a == x else f['w'][::-1]
        edges.append({'layer': 12, 'node_a': a, 'node_b': b, 'both_exist': True, 'touches': f['touch'],
                      'shared_boundary_4c': f['boundary'], 'semantic_cos': f['semcos'],
                      'relative_depth': None if f['nearer'] is None else ('a_nearer' if f['nearer'] == a else 'b_nearer'),
                      'occludes': None, 'a_above_b_in_image': part[a]['centroid_row'] < part[b]['centroid_row'],
                      'a_left_of_b': part[a]['centroid_col'] < part[b]['centroid_col'],
                      'attention_a_to_b': w[0], 'attention_b_to_a': w[1],       # head SD belongs to the direction x->y
                      'attention_a_to_b_head_sd': 0.01 if a == x else 0.03,
                      'attention_b_to_a_head_sd': 0.03 if a == x else 0.01})
    triples = [{'layer': 12, 'node_middle': P, 'node_a': min(Q, R), 'node_b': max(Q, R), 'depth_between': True},
               {'layer': 12, 'node_middle': Q, 'node_a': min(P, R), 'node_b': max(P, R), 'depth_between': False},
               {'layer': 12, 'node_middle': R, 'node_a': min(P, Q), 'node_b': max(P, Q), 'depth_between': None}]
    return {'nodes': nodes, 'edges': edges, 'relations': triples}


def layer_blocks(spatial, seed=13):
    """True blocks and fixed-seed within-image controls of a layer-12 graph, as named dicts."""
    graph = features.LayerGraph(spatial, 12)
    a, r = features.attention_inputs(graph), features.relation_inputs(graph)
    return {'position': features.position(graph), 'attention': features.attention(graph, a, r),
            'relation': features.relation(graph, r),
            'attention@structure': features.attention(graph, features.reassign_attention(a, np.random.default_rng(seed)), r),
            'relation@structure': features.relation(graph, features.reassign_relations(r, np.random.default_rng(seed)))}


def historical(name, path, namespace):
    """One pure function of a historical producer, extracted by AST: no module import, no archive, no data."""
    tree = ast.parse((REPO / path).read_text())
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign))
                and (getattr(n, 'name', None) == name or any(getattr(t, 'id', None) == name for t in getattr(n, 'targets', []))))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


class FeatureTests(unittest.TestCase):
    def blocks(self, spatial):
        out = layer_blocks(spatial)
        return (dict(zip(features.POSITION, out['position'])), dict(zip(features.ATTENTION, out['attention'])),
                dict(zip(features.RELATION, out['relation'])))

    def test_hand_computed_values(self):
        position, attention, relation = self.blocks(tiny_spatial())
        self.assertAlmostEqual(position['pos_row_mean'], (0.5 * 24 + 0.3 * 8 + 0.2 * 16) / 32)
        self.assertAlmostEqual(position['area_max_share'], 0.5)
        # |0.3-0.1| + |0.2-0.2| + |0.1-0.3| over 0.4 + 0.4 + 0.4
        self.assertAlmostEqual(attention['asymmetry'], 0.4 / 1.2)
        # mass on the two touching pairs (0.4 + 0.4) of 1.2; area expectation (0.15 + 0.06) / (0.15 + 0.10 + 0.06)
        self.assertAlmostEqual(attention['attn_on_touching_share'], 0.8 / 1.2)
        self.assertAlmostEqual(attention['attn_touching_excess'], 0.8 / 1.2 - 0.21 / 0.31)
        # P->Q 0.30 is near-to-far, Q->P 0.10 far-to-near; R nearer than P: R->P 0.20, P->R 0.20
        self.assertAlmostEqual(attention['attn_near_to_far_share'], 0.5 / 0.8)
        # self share = 1 - nonE - outgoing: P 0.4, Q 0.6, R 0.2
        self.assertAlmostEqual(attention['self_share_area'], 0.5 * 0.4 + 0.3 * 0.6 + 0.2 * 0.2)
        self.assertAlmostEqual(attention['cls_minus_area_l1'], 0.1 + 0.0 + 0.1)
        self.assertAlmostEqual(attention['head_sd_mean'], 0.02)
        self.assertEqual(relation['pairs_existing'], 3)
        self.assertAlmostEqual(relation['touching_share'], 2 / 3)
        self.assertAlmostEqual(relation['boundary_length_mean_touching'], 4.0)
        self.assertAlmostEqual(relation['semcos_touch_minus_nontouch'], 0.6 - 0.2)
        self.assertEqual(relation['depth_order_eligible_pairs'], 2)
        # P (lowest) nearer than Q: lower is nearer. R nearer than P although P is lower: not.
        self.assertAlmostEqual(relation['lower_part_nearer_share'], 0.5)
        # P is left of Q and nearer: yes. R is right of P and nearer: no.
        self.assertAlmostEqual(relation['left_part_nearer_share'], 0.5)
        self.assertEqual(relation['occlusion_eligible_pairs'], 0)
        self.assertTrue(np.isnan(relation['occlusion_determined_share']))      # undefined, not zero
        self.assertAlmostEqual(relation['depth_between_share'], 0.5)

    def test_hand_values_do_not_depend_on_part_labels(self):
        reference = self.blocks(tiny_spatial())
        for labels in ((9, 7, 8), (14, 11, 7), (8, 9, 7)):
            for expected, got in zip(reference, self.blocks(tiny_spatial(labels))):
                np.testing.assert_array_equal(list(expected.values()), list(got.values()))

    def test_review_equal_coordinates_are_handled_identically_under_every_relabelling(self):
        """Scientific review finding 5. Determined pairs: P nearer than Q; R nearer than P."""
        def shares(labels, rows=None, cols=None, stored=None):
            spatial = tiny_spatial(labels)
            for node, row, col in zip(sorted(spatial['nodes'], key=lambda n: labels.index(n['heap_id'])),
                                      rows or (24.0, 8.0, 16.0), cols or (8.0, 16.0, 24.0)):
                node.update(centroid_row=row, centroid_col=col)
            for edge in spatial['edges']:                 # whatever the store says, including the reviewer's False
                edge.update(a_above_b_in_image=stored, a_left_of_b=stored)
            relation = dict(zip(features.RELATION, layer_blocks(spatial)['relation']))
            return relation['lower_part_nearer_share'], relation['left_part_nearer_share']
        cases = {
            # all rows equal: both determined pairs are ties and count one half each; columns as in the fixture
            'rows tied': (dict(rows=(16.0, 16.0, 16.0)), (0.5, 0.5)),
            # all columns equal; rows as in the fixture (P lowest: P nearer than Q yes, R nearer than P no)
            'cols tied': (dict(cols=(16.0, 16.0, 16.0)), (0.5, 0.5)),
            # P and Q share a row (tie, one half); R is above P yet nearer (zero): (0.5 + 0) / 2
            'one row tie': (dict(rows=(24.0, 24.0, 16.0)), (0.25, 0.5)),
            # P and R share a column (tie, one half); P is left of Q and nearer (one): (1 + 0.5) / 2
            'one col tie': (dict(cols=(8.0, 16.0, 8.0)), (0.5, 0.75)),
        }
        for name, (geometry, expected) in cases.items():
            for labels in itertools.permutations((7, 8, 9)):
                for stored in (False, True, None):
                    with self.subTest(case=name, labels=labels, stored=stored):
                        self.assertEqual(shares(labels, stored=stored, **geometry), expected)

    def test_review_fully_tied_parts_give_order_independent_blocks_and_controls(self):
        """Scientific review finding 6: equal canonical keys must not let source row order decide a control."""
        def tied(labels, reverse, automorphic=False):
            spatial = tiny_spatial(labels)
            for node in spatial['nodes']:
                node.update(area_share=1 / 3, centroid_row=16.0, centroid_col=16.0, patches=10,
                            nonE_attention_share=0.2, cls_attention_heads=[0.3] * 16)
            if automorphic:                               # every pair identical: any order is an automorphism
                for edge in spatial['edges']:
                    edge.update(attention_a_to_b=0.2, attention_b_to_a=0.2, attention_a_to_b_head_sd=0.01,
                                attention_b_to_a_head_sd=0.01, touches=True, shared_boundary_4c=3.0, semantic_cos=0.5,
                                relative_depth='indeterminate')
            if reverse:
                spatial = {k: v[::-1] for k, v in spatial.items()}
            return layer_blocks(spatial)
        for automorphic in (False, True):
            reference = tied((7, 8, 9), False, automorphic)
            for labels in itertools.permutations((7, 8, 9)):
                for reverse in (False, True):
                    for name, value in tied(labels, reverse, automorphic).items():
                        np.testing.assert_array_equal(value, reference[name], err_msg=f'{name} {labels} {reverse}')
        # the non-automorphic tie is a real, distinguishable graph: its control differs from its true block
        spatial = tiny_spatial()
        for node in spatial['nodes']:
            node.update(area_share=1 / 3, centroid_row=16.0, centroid_col=16.0, patches=10, nonE_attention_share=0.2)
        self.assertTrue(any(not np.array_equal(layer_blocks(spatial, seed)['attention'],
                                               layer_blocks(spatial, seed)['attention@structure'], equal_nan=True)
                            for seed in range(8)))

    def test_review_eight_tied_parts_are_canonicalised_without_enumerating_all_orders(self):
        world = World(seed=5, places_per_city=6)
        uid = development(Contract(world.header))[0]

        def tied(labelling):
            spatial = world.reader.spatial(uid, labelling_seed=labelling, shuffle=True)
            for node in spatial['nodes']:
                if node['exists']:
                    node.update(area_share=0.1, centroid_row=10.0, centroid_col=10.0, patches=20, row_min=5, row_max=15,
                                col_min=5, col_max=15, pieces=1, largest_piece_share=1.0, boundary_share=0.1,
                                nonE_attention_share=0.15, cls_attention_heads=[0.1] * 16)
            return layer_blocks(spatial)
        reference = tied(0)
        for labelling in (1, 2, 3):
            for name, value in tied(labelling).items():
                np.testing.assert_array_equal(value, reference[name], err_msg=name)
        relation = dict(zip(features.RELATION, reference['relation']))
        self.assertEqual(relation['lower_part_nearer_share'], 0.5)   # every determined pair is a positional tie

    def test_fully_symmetric_eight_part_graph_is_bounded_and_counted_not_guessed(self):
        world = World(seed=5, places_per_city=6)
        admission = world.admission()
        uid = development(admission.contract)[0]
        image = CityStream(world.source(), admission).read([uid])[0]
        for node in image['spatial']['nodes']:
            if node['exists']:
                node.update(area_share=0.1, centroid_row=10.0, centroid_col=10.0, patches=20, row_min=5, row_max=15,
                            col_min=5, col_max=15, pieces=1, largest_piece_share=1.0, boundary_share=0.1,
                            nonE_attention_share=0.15, cls_attention_heads=[0.1] * 16)
        for edge in image['spatial']['edges']:
            if edge['both_exist']:
                edge.update(attention_a_to_b=0.05, attention_b_to_a=0.05, attention_a_to_b_head_sd=0.01,
                            attention_b_to_a_head_sd=0.01, touches=True, shared_boundary_4c=3.0, semantic_cos=0.5,
                            relative_depth='indeterminate', occludes='none')
        for triple in image['spatial']['relations']:
            triple['depth_between'] = None
        sizes = {layer: sum(n['exists'] for n in image['spatial']['nodes'] if n['layer'] == layer) for layer in (12, 18)}
        blocks = features.image_blocks(image)
        for layer, size in sizes.items():
            if math.factorial(size) > features.MAX_TIE_ORDERS:
                self.assertEqual(blocks['status'][f'L{layer}/attention'], 'unresolved_part_order_tie')
                self.assertIsNone(blocks['layers'][layer]['attention'])
        self.assertTrue(any(math.factorial(size) > features.MAX_TIE_ORDERS for size in sizes.values()))

    def test_review_content_reproduces_the_historical_producer(self):
        """Scientific review finding 7: coefficients are weighted by retained 33-grid support area."""
        n_atoms = 48
        producer = historical('part_atom_matrices', 'graph_pipeline/attention_lane/scene_graph_assemble_fast.py',
                              {'np': np, 'sparse': sparse, 'N_ATOMS': n_atoms, 'CE_AREA': (518 / 8) ** 2,
                               'LAYERS': [6, 12, 18, 24]})
        edges = historical('EDGES', 'graph_pipeline/attention_lane/corpus_pass.py', {'np': np, 'G': 33, 'CROP': 518})
        with patch.dict('sys.modules', {'corpus_pass': SimpleNamespace(EDGES=edges)}):
            W, A = historical('overlap_matrix', 'graph_pipeline/attention_lane/scene_graph_pass.py',
                              {'np': np, 'G': 33, 'NP': 1089, 'CROP': 518})()
        np.testing.assert_allclose(W * A[:, None], features.OVERLAP, rtol=0, atol=1e-9)
        rng = np.random.default_rng(0)
        supports = {'checkerboard': np.array([(r + c) % 2 == 0 for r in range(8) for c in range(8)]),
                    'left half': np.array([c < 4 for r in range(8) for c in range(8)]),
                    'ragged': rng.random(64) < 0.4, 'full': np.ones(64, bool)}
        for name, cells in supports.items():
            retained = W[:, cells].sum(1) >= 0.5                       # the producer's support rule
            labels = np.full((4, 1089), 255)
            labels[:, retained] = rng.integers(0, 8, (4, int(retained.sum())))
            indptr, indices, values, by_cell = [0], [], [], {}
            for cell in range(64):
                ids = np.sort(rng.choice(n_atoms, int(rng.integers(0, 6)), replace=False))
                acts = rng.gamma(2.0, 1.0, len(ids))
                indices += ids.tolist()
                values += acts.tolist()                                # codes exist for non-retained cells too
                indptr.append(len(indices))
                if cells[cell] and len(ids):
                    by_cell[cell] = (ids, acts)                        # AtomArchive.cells: retained firing cells only
            layers, _ = producer(by_cell, labels, W, A)
            atoms, got = features.content_vector({'indptr': np.array(indptr), 'indices': np.array(indices),
                                                  'values': np.array(values), 'cells': cells, 'retained': retained})
            dense = np.zeros(n_atoms)
            dense[atoms] = got
            for layer in range(4):                                     # the composition is the same for every layer
                expected = np.asarray(layers[layer][0].sum(0)).ravel()
                with self.subTest(support=name, layer=layer):
                    np.testing.assert_allclose(dense, expected, rtol=1e-12, atol=1e-12)
                    self.assertEqual(set(atoms), set(np.flatnonzero(expected)))
        # single atom firing 1.0 on every checkerboard cell: covered firing area over total firing area
        cells = supports['checkerboard']
        retained = W[:, cells].sum(1) >= 0.5
        oracle = float((W[retained][:, cells] * A[retained, None]).sum() / (cells.sum() * (518 / 8) ** 2))
        indptr = np.cumsum(np.r_[0, np.ones(64, int)])
        _, value = features.content_vector({'indptr': indptr, 'indices': np.zeros(64, int), 'values': np.ones(64),
                                            'cells': cells, 'retained': retained})
        self.assertAlmostEqual(float(value[0]), oracle, places=12)
        self.assertAlmostEqual(oracle, 0.9178828580, places=9)        # the reviewer's independent integration
        self.assertGreater(abs(1.0 - oracle), 0.05)                    # the unweighted mean would have been 1.0

    def test_content_without_retained_area_is_measured_zero_not_missing(self):
        indptr = np.cumsum(np.r_[0, np.ones(64, int)])
        cells = np.zeros(64, bool)
        cells[0] = True
        atoms, values = features.content_vector({'indptr': indptr, 'indices': np.arange(64), 'values': np.ones(64),
                                                 'cells': cells, 'retained': np.zeros(1089, bool)})
        self.assertEqual((len(atoms), len(values)), (0, 0))

    def test_missing_measurement_makes_the_block_unavailable(self):
        spatial = tiny_spatial()
        spatial['edges'][0]['attention_a_to_b'] = None
        graph = features.LayerGraph(spatial, 12)
        with self.assertRaisesRegex(features.BlockUnavailable, 'missing_attention_a_to_b'):
            features.attention_inputs(graph)
        features.relation(graph, features.relation_inputs(graph))             # the other family is unaffected
        spatial = tiny_spatial()
        spatial['edges'] = spatial['edges'][:2]
        with self.assertRaisesRegex(features.BlockUnavailable, 'missing_pair_rows'):
            features.LayerGraph(spatial, 12)

    def test_renumbering_and_row_order_leave_every_block_and_control_unchanged(self):
        world = World(seed=5, places_per_city=6)
        admission = world.admission()
        stream = CityStream(world.source(), admission)
        changed = 0
        for uid in development(admission.contract)[:12]:
            image = stream.read([uid])[0]
            reference = features.image_blocks(image, seed=9)
            for labelling in (1, 2):
                image['spatial'] = world.reader.spatial(uid, labelling_seed=labelling, shuffle=True)
                other = features.image_blocks(image, seed=9)
                for layer in features.PRIMARY_LAYERS:
                    for name, value in reference['layers'][layer].items():
                        np.testing.assert_array_equal(value, other['layers'][layer][name], err_msg=f'{name} L{layer}')
            heaps = lambda s: [(n['layer'], n['heap_id'], n['area_share']) for n in s['nodes'] if n['exists']]
            changed += sorted(heaps(world.reader.spatial(uid, 1))) != sorted(heaps(world.reader.spatial(uid, 2)))
        self.assertGreater(changed, 8)                    # the labellings really differ

    def test_within_image_reassignment_keeps_declared_marginals_and_counts(self):
        world = World(seed=6, places_per_city=10, signal={12: {'attention_correspondence': 2.0,
                                                               'relation_correspondence': 2.0}})
        admission = world.admission()
        stream = CityStream(world.source(), admission)
        kept = {'attention': ('self_share_area', 'offdiag_mass_area', 'nonE_share_area', 'head_sd_mean',
                              'row_entropy_area', 'cls_entropy', 'cls_max_share'),
                'relation': ('pairs_existing', 'touching_share', 'boundary_length_total', 'boundary_length_mean_touching',
                             'depth_order_eligible_pairs', 'depth_order_determined_share', 'occlusion_eligible_pairs',
                             'occlusion_determined_share', 'depth_between_share')}
        moved = {'attention': ('attn_on_touching_share', 'cls_minus_area_l1'), 'relation': ('lower_part_nearer_share',)}
        differences = {name: 0 for family in moved.values() for name in family}
        images = stream.read(development(admission.contract)[:40])
        self.assertEqual(len(images), 40)
        for image in images:
            graph = features.LayerGraph(image['spatial'], 12)
            a, r = features.attention_inputs(graph), features.relation_inputs(graph)
            rng = np.random.default_rng(0)
            a2, r2 = features.reassign_attention(a, rng), features.reassign_relations(r, rng)
            for sender in range(graph.k):                 # each sender keeps its (weight, head SD) pairs
                pairs = lambda x: sorted((x['A'][sender, j], x['SD'][sender, j]) for j in range(graph.k) if j != sender)
                self.assertEqual(pairs(a), pairs(a2))
            self.assertEqual(sorted(a['cls']), sorted(a2['cls']))
            np.testing.assert_array_equal(a['nonE'], a2['nonE'])
            for key in ('depth', 'occlusion'):            # eligibility stays on the same pairs; label counts are kept
                self.assertEqual([v is None for v in r[key]], [v is None for v in r2[key]])
                self.assertEqual(sorted(v for v in r[key] if v is not None), sorted(v for v in r2[key] if v is not None))
            self.assertEqual(sorted(zip(r['touch'], r['boundary'])), sorted(zip(r2['touch'], r2['boundary'])))
            blocks = features.image_blocks(image)['layers'][12]
            for family, names in kept.items():
                true = dict(zip(features.BLOCKS[family], blocks[family]))
                control = dict(zip(features.BLOCKS[family], blocks[family + features.STRUCTURE]))
                for name in names:
                    np.testing.assert_allclose(control[name], true[name], rtol=0, atol=1e-12, err_msg=name)
                for name in moved[family]:
                    differences[name] += not np.isclose(control[name], true[name], equal_nan=True)
        for name, count in differences.items():           # correspondence statistics really are disturbed
            self.assertGreater(count, len(images) // 2, name)


def ledger(rows):
    """Minimal contract stand-in for donor tests: rows are (unit, place, stratum[, fold])."""
    images = {f'{i:040x}': {'city': 'biel', 'role': 'development', 'fold': (row[3] if len(row) > 3 else 0),
                            'stratum': row[2], 'dependence_unit': row[0], 'place_id': f'{row[0]}/{row[1]}'}
              for i, row in enumerate(rows)}
    return SimpleNamespace(images=images), list(images)


class DesignTests(unittest.TestCase):
    def test_dense_transform_uses_training_rows_only(self):
        names = features.RELATION
        column = names.index('lower_part_nearer_share')
        train = np.ones((4, len(names)))
        train[:, column] = [1.0, 2.0, 3.0, np.nan]
        transform = DenseTransform('relation').fit(train)
        test = np.ones((2, len(names)))
        test[:, column] = [1000.0, np.nan]
        out = transform.apply(test)
        sd = np.sqrt(2 / 3)
        indicator = len(names) + features.NULLABLE['relation'].index('lower_part_nearer_share')
        self.assertAlmostEqual(out[0, column], (1000 - 2) / sd)               # test rows never recentre the scale
        self.assertEqual((out[1, column], out[1, indicator], out[0, indicator]), (0.0, 1.0, 0.0))
        self.assertEqual(out.shape[1], len(names) + len(features.NULLABLE['relation']))
        self.assertTrue((out[:, names.index('pairs_existing')] == 0).all())   # no training variance: no information
        broken = test.copy()
        broken[0, names.index('pairs_existing')] = np.nan                     # required input missing
        with self.assertRaisesRegex(ValueError, 'Missing required'):
            transform.apply(broken)

    def test_content_transform_is_fitted_on_training_rows_and_refuses_thin_support(self):
        rng = np.random.default_rng(0)
        train = sparse.random(40, 64, 0.2, random_state=1, format='csr')
        a = ContentTransform(3).fit(train)
        b = ContentTransform(3).fit(train)
        probe = sparse.csr_matrix(rng.random((5, 64)))
        np.testing.assert_array_equal(a.apply(probe), b.apply(probe))
        np.testing.assert_allclose(a.apply(train).mean(0), 0, atol=1e-9)
        np.testing.assert_allclose(a.apply(probe * 7.0), a.apply(probe), atol=1e-9)   # row scale is not content
        with self.assertRaises(Unsupported):
            ContentTransform(3).fit(train[:3])

    def check_exchange(self, contract, uids, donor):
        """The independent-donor rules, stated from the ledger alone."""
        row = lambda i: contract.images[uids[i]]
        served = np.flatnonzero(donor >= 0)
        self.assertEqual(sorted(donor[served]), sorted(served))               # bijection: every block used once
        received = {}
        for i in served:
            self.assertEqual([row(i)[k] for k in ('city', 'role', 'fold', 'stratum')],
                             [row(donor[i])[k] for k in ('city', 'role', 'fold', 'stratum')])
            self.assertNotEqual(row(i)['dependence_unit'], row(donor[i])['dependence_unit'])
            received.setdefault(row(i)['place_id'], []).append(row(donor[i])['dependence_unit'])
        for place, donors in received.items():             # captures of a place never draw from one donor unit
            self.assertEqual(len(donors), len(set(donors)), place)
        return served

    def test_review_same_place_captures_cannot_exchange_as_an_independent_null(self):
        """Scientific review finding 8 (the reviewer's two-capture fixture)."""
        contract, uids = ledger([('one_block', 'one_place', 'same'), ('one_block', 'one_place', 'same')])
        donor, reasons = stratum_donors(contract, uids, np.ones(2, bool), 7, 'L12')
        self.assertEqual((donor.tolist(), reasons), ([-1, -1], ['infeasible_stratum:no_independent_exchange'] * 2))
        # two units of two captures each: a swap of whole places would keep the repeat signal; it is refused too
        contract, uids = ledger([('u1', 'p', 's'), ('u1', 'p', 's'), ('u2', 'p', 's'), ('u2', 'p', 's')])
        donor, reasons = stratum_donors(contract, uids, np.ones(4, bool), 7, 'L12')
        self.assertEqual(set(reasons), {'infeasible_stratum:no_independent_exchange'})
        # three units of two: feasible, and each unit's two captures draw from two different units
        contract, uids = ledger([(f'u{i // 2}', 'p', 's') for i in range(6)])
        donor, reasons = stratum_donors(contract, uids, np.ones(6, bool), 7, 'L12')
        self.assertEqual(len(self.check_exchange(contract, uids, donor)), 6)

    def test_review_shared_unit_designs_keep_marginals_or_are_reported_infeasible(self):
        # a unit of two places with two captures each, a place with three captures, plain repeat pairs, a single
        # capture; then a second stratum, a second fold, a singleton and a stratum-less image
        rows = ([('big', 'p1', 's')] * 2 + [('big', 'p2', 's')] * 2 + [('mid', 'p', 's')] * 3 + [('a', 'p', 's')] * 2
                + [('b', 'p', 's')] * 2 + [('c', 'p', 's')] * 2 + [('d', 'p', 's')]
                + [('a', 'p', 't'), ('b', 'p', 't'), ('c', 'p', 't')]
                + [('e', 'p', 's', 1), ('f', 'p', 's', 1), ('g', 'p', 's', 1)]
                + [('lonely', 'p', 'only')] + [('a', 'p', None)]
                # one place with three captures but only two other units to draw from
                + [('major', 'p', 'm')] * 3 + [('minor1', 'p', 'm'), ('minor2', 'p', 'm')])
        contract, uids = ledger(rows)
        qualified = np.ones(len(uids), bool)
        qualified[0] = False
        donor, reasons = stratum_donors(contract, uids, qualified, seed=1, tag='L12')
        served = self.check_exchange(contract, uids, donor)
        strata = lambda idx: sorted(contract.images[uids[i]]['stratum'] or '' for i in idx)
        self.assertEqual(reasons[0], 'block_unavailable')
        self.assertEqual(reasons[-6], 'no_ledger_stratum')
        self.assertEqual(reasons[-7], 'singleton_stratum')
        self.assertEqual(reasons[-5:], ['infeasible_stratum:no_independent_exchange'] * 5)   # whole stratum, not a part
        self.assertEqual(strata(served), ['s'] * 16 + ['t'] * 3)             # 13 of fold 0 (one unavailable), 3 of fold 1
        order = np.random.default_rng(0).permutation(len(uids))               # stream order does not matter
        donor2, _ = stratum_donors(contract, [uids[i] for i in order], qualified[order], seed=1, tag='L12')
        by_uid = {uids[i]: uids[d] for i, d in enumerate(donor) if d >= 0}
        self.assertEqual(by_uid, {uids[order[i]]: uids[order[d]] for i, d in enumerate(donor2) if d >= 0})

    def test_stratum_exchange_on_a_full_synthetic_ledger_and_infeasibility_is_real(self):
        world = World(seed=7, places_per_city=40)
        contract = Contract(world.header)
        uids = development(contract)
        donor, reasons = stratum_donors(contract, uids, np.ones(len(uids), bool), seed=1, tag='L12')
        served = self.check_exchange(contract, uids, donor)
        self.assertEqual(len(served) + sum(r is not None for r in reasons), len(uids))
        self.assertGreater(len(served), 40)
        # every small group reported infeasible is checked exhaustively: no admissible exchange exists at all
        groups, checked = {}, 0
        for i, uid in enumerate(uids):
            row = contract.images[uid]
            groups.setdefault((row['city'], row['fold'], row['stratum']), []).append(i)
        for members in groups.values():
            if reasons[members[0]] is None or len(members) > 8:
                continue
            unit = [contract.images[uids[i]]['dependence_unit'] for i in members]
            place = [contract.images[uids[i]]['place_id'] for i in members]
            for perm in itertools.permutations(range(len(members))):
                taken = {}
                ok = all(unit[d] != unit[i] and unit[d] not in taken.setdefault(place[i], set())
                         and not taken[place[i]].add(unit[d]) for i, d in enumerate(perm))
                self.assertFalse(ok, 'a feasible stratum was reported infeasible')
            checked += 1
        self.assertGreater(checked, 5)

    def test_roster_is_finite_provisional_and_capacity_matched(self):
        roster = Roster()
        arms = roster.arms()
        self.assertEqual(len(arms), 6 + 3 * 2)
        for contrast in roster.contrasts():
            same = roster.capacity(contrast['arm']) == roster.capacity(contrast['reference'])
            self.assertEqual(same, 'reassigned' in contrast['reference'])
            if same:                                       # a control differs from its arm only in the added family
                pairs = list(zip(arms[contrast['arm']], arms[contrast['reference']]))
                self.assertTrue(all(a[0] == b[0] for a, b in pairs))
                self.assertEqual({a[0] for a, b in pairs if a != b} - {'attention', 'relation'}, set())
        for bad in (dict(state='frozen'), dict(layers=(24,)), dict(layers=(12, 18, 24)), dict(control_kinds=()),
                    dict(l2=0.0), dict(max_images=0)):
            with self.subTest(bad=bad), self.assertRaises(RosterError):
                Roster(**bad)
        declared = roster.as_dict()
        self.assertIn('proposed', declared['estimand']['status'])
        self.assertEqual(set(declared['unimplemented_controls']), {'position_grid_control', 'depth_availability_control'})
        self.assertNotIn('n_boot', declared)


def unit_files(folder, prefix=''):
    return {p.stem: json.loads(p.read_text()) for p in (Path(folder) / 'units').glob(f'{prefix}*.json')
            if not p.name.endswith('.receipt.json')}


class EstimandTests(unittest.TestCase):
    def test_review_standardised_margin_by_hand(self):
        """Scientific review finding 1. Training scores: same-place {1, 3}, other-place {0, 4}.
        Population variances 1 and 4, so tau = sqrt((1 + 4) / 2) = sqrt(2.5)."""
        margins, tau = evaluate.standardised_margins([1.0, 3.0], [0.0, 4.0], [2.0, 5.0, 1.0], [1.0, 0.0, 1.5])
        self.assertAlmostEqual(tau, 2.5 ** 0.5)
        np.testing.assert_allclose(margins, [1 / 2.5 ** 0.5, 5 / 2.5 ** 0.5, -0.5 / 2.5 ** 0.5])
        # comparable scale: a readout that reports every score ten times larger has the same margins
        scaled, _ = evaluate.standardised_margins([10.0, 30.0], [0.0, 40.0], [20.0, 50.0, 10.0], [10.0, 0.0, 15.0])
        np.testing.assert_allclose(scaled, margins)
        # magnitude is kept, unlike a win indicator: both triplets are wins, their margins differ fivefold
        self.assertAlmostEqual(margins[1] / margins[0], 5.0)
        with self.assertRaisesRegex(Unsupported, 'degenerate_training_score_scale'):
            evaluate.standardised_margins([2.0, 2.0], [1.0, 1.0], [2.0], [1.0])

    def test_review_summaries_report_the_margin_estimand_and_no_interval(self):
        run = Runs.get('structure')
        summary, units = run['summary'], unit_files(run['folder'].name, 'biel__L12__')
        self.assertEqual(summary['estimand'], ESTIMAND)
        self.assertEqual(summary['uncertainty']['status'], 'withheld')
        text = json.dumps(summary)
        for forbidden in ('"low"', '"high"', 'replicates', 'p_value', 'win_rate_difference": {'):
            self.assertNotIn(forbidden, text)
        block = summary['cities']['biel']['layers']['L12']['summaries']['out_of_fold']
        # independent recomputation from the stored unit files, fold by fold
        def margins(arm):
            out = []
            for fold in range(3):
                unit = units[f'biel__L12__fold_{fold}__{arm}']
                recomputed = np.array(unit['raw_logit_margins']) / unit['training_score_scale']
                np.testing.assert_allclose(recomputed, unit['standardised_margins'], rtol=1e-12)
                out.append(recomputed)
            return np.concatenate(out)
        arm, reference = margins('attention_addition'), margins('attention_addition__structure_reassigned')
        self.assertAlmostEqual(block['arms']['attention_addition']['standardised_margin_mean'], arm.mean())
        contrast = contrasts(summary, 'biel', 12)[('attention_addition', 'over_structure_reassigned_control')]
        self.assertAlmostEqual(contrast['standardised_margin_difference'], (arm - reference).mean())
        self.assertEqual(contrast['uncertainty']['status'], 'withheld')
        self.assertEqual(set(contrast['secondary_diagnostics']), {'win_rate_difference'})
        self.assertEqual(set(block['arms']['attention_addition']['secondary_diagnostics']),
                         {'win_rate', 'raw_logit_margin_mean'})
        for control in UNIMPLEMENTED_CONTROLS:                       # required by R3, visibly not built
            self.assertEqual(block['arms'][control]['status'], 'unimplemented')
            self.assertNotIn('standardised_margin_mean', block['arms'][control])

    def test_review_nonconverged_fits_yield_no_effect(self):
        """Scientific review finding 4: a one-step fit must not become a completed effect."""
        X = np.abs(np.random.default_rng(0).normal(0, 1, (60, 3)))
        _, info = evaluate.fit_readout(X, np.r_[np.ones(30), np.zeros(30)], l2=1.0, max_iter=1)
        self.assertFalse(info['converged'])
        world = World(seed=13, places_per_city=30, strata=1)
        with tempfile.TemporaryDirectory() as out:
            summary = evaluate.run(world.source(), world.admission(), Roster(**SMALL, max_iter=1), out)
            units = unit_files(out)
        self.assertEqual({u['status'] for u in units.values()}, {'unsupported'})
        self.assertEqual({u['reason'] for u in units.values()}, {'readout_not_converged'})
        for unit in units.values():
            self.assertFalse({'standardised_margins', 'raw_logit_margins', 'training_score_scale'} & set(unit))
        for city in summary['cities'].values():
            for layer in city['layers'].values():
                for block in layer['summaries'].values():
                    self.assertTrue(all(a['status'] in ('unsupported', 'unimplemented') for a in block['arms'].values()))
                    self.assertTrue(all(c['status'] == 'unsupported' and 'standardised_margin_difference' not in c
                                        for c in block['contrasts']))
        reasons = summary['cities']['biel']['layers']['L12']['summaries']['out_of_fold']['arms']['content']['reasons']
        self.assertEqual(reasons, [f'fold_{k}:readout_not_converged' for k in range(3)])

    def test_readout_orders_pairs_by_the_informative_difference_only(self):
        rng = np.random.default_rng(0)
        n = 400
        y = np.r_[np.ones(n), np.zeros(n)]
        X = np.abs(rng.normal(0, 1, (2 * n, 3)))
        X[:n, 0] *= 0.2                                    # same-place pairs differ less in feature 0 only
        w, info = evaluate.fit_readout(X, y, l2=0.01, max_iter=100)
        self.assertTrue(info['converged'])
        self.assertLess(w[0], -1.0)
        self.assertLess(max(abs(w[1]), abs(w[2])), 0.3)


class DependenceTests(unittest.TestCase):
    """Scientific review finding 2: shared endpoints. Old anchor-only resampling is reproduced here, independently."""

    @staticmethod
    def anchor_only_interval(values, anchors, rng, n_boot=200):
        names, index = np.unique(anchors, return_inverse=True)
        total, count = np.bincount(index, values), np.bincount(index).astype(float)
        draws = rng.integers(0, len(names), (n_boot, len(names)))
        return np.percentile(total[draws].sum(1) / count[draws].sum(1), [2.5, 97.5])

    def test_components_by_hand(self):
        sets = [{'a', 'x'}, {'b', 'x'}, {'c', 'y'}, {'d'}, {'y', 'e'}, {'f', 'g'}, {'g', 'a'}]
        # x joins 0,1; y joins 2,4; g joins 5,6; a joins 6 with 0  ->  {0,1,5,6}, {2,4}, {3}
        self.assertEqual(evaluate.dependence_components(sets).tolist(), [0, 0, 1, 2, 1, 0, 0])

    def test_shared_control_breaks_anchor_only_resampling_and_the_proposal_declines(self):
        rng, covered, n = np.random.default_rng(0), 0, 40
        for _ in range(200):                               # true mean margin 0; one control shared by all triplets
            values = rng.normal(0, 0.3, n) - rng.normal(0, 1.0)
            low, high = self.anchor_only_interval(values, np.arange(n), rng)
            covered += low <= 0 <= high
        self.assertLess(covered / 200, 0.5)                # nominal 95 % interval, far below nominal coverage
        components = evaluate.dependence_components([{f'anchor{i}', 'shared-control'} for i in range(n)])
        self.assertEqual(len(set(components)), 1)
        declined = evaluate.component_interval(values, components, 200, 1)
        self.assertEqual((declined['status'], declined['components']), ('unresolved', 1))
        self.assertNotIn('low', declined)

    def test_shared_repeats_and_donors_in_blocks_are_covered_only_by_component_resampling(self):
        rng, anchor_cover, component_cover, blocks, per = np.random.default_rng(1), 0, 0, 40, 5
        unit_sets = [{f'anchor{b}-{i}', f'control{b}', f'donor{b}'} for b in range(blocks) for i in range(per)]
        components = evaluate.dependence_components(unit_sets)
        self.assertEqual(len(set(components)), blocks)
        for world in range(200):                           # each block shares one control and one donor effect
            values = (rng.normal(0, 0.3, blocks * per) - np.repeat(rng.normal(0, 1.0, blocks), per)
                      + np.repeat(rng.normal(0, 0.5, blocks), per))
            low, high = self.anchor_only_interval(values, np.arange(blocks * per), rng)
            anchor_cover += low <= 0 <= high
            proposal = evaluate.component_interval(values, components, 200, world)
            self.assertEqual(proposal['status'], 'proposal_only')
            component_cover += proposal['low'] <= 0 <= proposal['high']
        self.assertLess(anchor_cover / 200, 0.75)
        self.assertGreater(component_cover / 200, 0.88)

    def test_run_audits_dependence_instead_of_claiming_independent_units(self):
        run = Runs.get('structure')
        for city in ('biel', 'zurich'):
            for layer in (12, 18):
                found = contrasts(run['summary'], city, layer)
                structure = found[('attention_addition', 'over_structure_reassigned_control')]['dependence_audit']
                stratum = found[('attention_addition', 'over_stratum_reassigned_control')]['dependence_audit']
                self.assertLess(structure['independent_components'], structure['dependence_units_touched'])
                self.assertLess(structure['dependence_units_touched'], structure['triplets'])
                # donors add shared units: they can only join components, never split them
                self.assertLessEqual(stratum['independent_components'], structure['independent_components'])
                self.assertGreaterEqual(stratum['dependence_units_touched'], structure['dependence_units_touched'])


class EndToEndTests(unittest.TestCase):
    def test_planted_structure_is_recovered_in_the_right_layer_only(self):
        run = Runs.get('structure')
        planted, null = [], []
        for city in ('biel', 'zurich'):
            for layer, family in ((12, 'attention'), (18, 'relation')):
                for (arm, kind), c in contrasts(run['summary'], city, layer).items():
                    self.assertEqual(c['status'], 'completed')
                    self.assertEqual(c['identical_capacity'], 'control' in kind)
                    other = 'relation' if family == 'attention' else 'attention'
                    (null if arm == other + '_addition' else planted).append(c['standardised_margin_difference'])
        self.assertGreater(min(planted), 0.5)
        self.assertLess(max(map(abs, null)), 0.3)
        self.assertLess(np.mean(np.abs(null)), 0.15)

    def test_marginal_signal_separates_the_two_control_kinds(self):
        run = Runs.get('marginal')
        for city in ('biel', 'zurich'):
            c = contrasts(run['summary'], city, 12)
            value = lambda kind: c[('attention_addition', kind)]['standardised_margin_difference']
            self.assertGreater(value('increment_over_content_position'), 1.0)
            self.assertGreater(value('over_stratum_reassigned_control'), 1.0)
            # the marginal survives within-image reassignment, so that control must not credit correspondence
            self.assertLess(abs(value('over_structure_reassigned_control')), 0.15)

    def test_transfer_is_reported_per_direction_and_cities_stay_separate(self):
        summary = Runs.get('structure')['summary']
        self.assertEqual(set(summary['cities']), {'biel', 'zurich'})
        self.assertNotIn('pooled', json.dumps(summary))
        for city, other in (('biel', 'zurich'), ('zurich', 'biel')):
            c = contrasts(summary, city, 12, f'transfer_to_{other}')
            self.assertGreater(c[('attention_addition', 'over_structure_reassigned_control')]
                               ['standardised_margin_difference'], 0.5)

    def test_review_every_declared_operation_equals_the_executed_count(self):
        """Scientific review finding 9: the ledger must not undercount."""
        run = Runs.get('structure')
        declared = run['roster'].operations(run['contract'])
        timing = json.loads((Path(run['folder'].name) / 'timing' / 'invocation_000.json').read_text())
        executed = {name: stage['calls'] for name, stage in run['timer'].report()['stages'].items()}
        self.assertEqual(executed, declared['stages'])                 # every stage, exactly, none undeclared
        written = {name: stage['calls'] for name, stage in timing['stages'].items()}
        self.assertEqual(written, {k: v for k, v in declared['stages'].items()
                                   if k not in timing['stages_still_open_when_written']})
        self.assertEqual(timing['access']['boundary_checks'], declared['stream_boundary_checks'])
        io = timing['run_directory_io_before_publication']
        self.assertEqual((io['checkpoint_reads'], io['writes']),
                         (declared['run_directory']['checkpoint_reads'],
                          declared['run_directory']['files_written_before_publication']))
        self.assertEqual({k: timing['source_accounting'][k] for k in timing['source_operations_declared']
                          if k != 'scope'},
                         {k: v for k, v in timing['source_operations_declared'].items() if k != 'scope'})
        self.assertEqual(timing['source_operations_declared']['nested_hash_calls'], 10 * declared['images'])
        self.assertEqual(timing['access']['payload_reads'], declared['payload_reads'])
        self.assertEqual(timing['access']['metadata_lookups'], declared['images'])
        self.assertEqual(timing['drift_checks'], declared['drift_checks'])
        self.assertEqual(len(unit_files(run['folder'].name)), declared['units'])
        self.assertEqual((declared['uncertainty_operations'], declared['refits'], declared['calibrations']), (0, 0, 0))
        self.assertEqual(run['summary']['operations_declared'], declared)
        self.assertEqual(timing['max_catalogue_images_held'], run['roster'].batch_rows)
        self.assertLess(timing['max_catalogue_images_held'], declared['images'])
        with self.assertRaisesRegex(ValueError, 'cannot forecast production'):
            run['timer'].forecast({'readout_fit': 10})

    def test_unsupported_units_perform_no_fit_and_are_subtracted_from_the_declared_count(self):
        world = World(seed=11, places_per_city=30, strata=1)
        header = copy_header(world.header)
        zurich = [t for t in header['triplets'] if t['city'] == 'zurich']
        header['triplets'] = [t for t in header['triplets'] if t['city'] == 'biel'] + zurich[:12]
        admission, roster, timer = world.admission(header), Roster(**SMALL), OperationTimer('synthetic')
        with tempfile.TemporaryDirectory() as out:
            summary = evaluate.run(world.source(), admission, roster, out, timer=timer)
            units = unit_files(out)
        declared = roster.operations(admission.contract)
        unsupported = sum(u['status'] == 'unsupported' for u in units.values())
        self.assertGreater(unsupported, 0)
        self.assertEqual(timer.report()['stages']['readout_fit']['calls'], declared['stages']['readout_fit'] - unsupported)
        block = summary['cities']['zurich']['layers']['L12']['summaries']
        for arm in roster.arms():
            self.assertEqual(block['out_of_fold']['arms'][arm]['status'], 'unsupported')
            self.assertNotIn('standardised_margin_mean', block['out_of_fold']['arms'][arm])
        self.assertTrue(all(c['status'] == 'unsupported' and 'standardised_margin_difference' not in c
                            for c in block['out_of_fold']['contrasts']))
        self.assertIn('too_few', json.dumps(block['out_of_fold']['arms']['content']['reasons']))
        self.assertEqual(block['transfer_to_biel']['arms']['content']['status'], 'unsupported')   # 12 training triplets
        biel = summary['cities']['biel']['layers']['L12']['summaries']
        self.assertEqual(biel['out_of_fold']['arms']['content']['status'], 'completed')

    def test_declared_resource_bounds_fail_before_any_lookup(self):
        world = World(seed=12, places_per_city=24)
        admission = world.admission()
        with tempfile.TemporaryDirectory() as out:
            for bound in (dict(max_images=10), dict(max_triplets=5)):
                with self.subTest(bound=bound), self.assertRaisesRegex(ResourceBoundError, 'repartition, do not sample'):
                    evaluate.run(world.source(), admission, Roster(**SMALL, **bound), out)
            self.assertEqual((world.reader.metadata_reads, list(Path(out).iterdir())), ([], []))
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(ResourceBoundError, 'Content nonzeros'):
                evaluate.run(world.source(), admission, Roster(**SMALL, max_content_nnz=500), out)
        with tempfile.TemporaryDirectory() as out:
            world.reader.metadata_reads = []
            with patch.object(evaluate.resource, 'getrusage', return_value=SimpleNamespace(ru_maxrss=9 << 20)):
                with self.assertRaisesRegex(ResourceBoundError, 'Planned peak'):        # preflight sees current RSS
                    evaluate.run(world.source(), admission, Roster(**SMALL), out)
            self.assertEqual(world.reader.metadata_reads, [])
            real, calls = evaluate.resource.getrusage, []

            def grows(who):                                 # fine at preflight, above the allowance afterwards
                calls.append(who)
                return real(who) if len(calls) == 1 else SimpleNamespace(ru_maxrss=9 << 20)
            with patch.object(evaluate.resource, 'getrusage', side_effect=grows):
                with self.assertRaisesRegex(ResourceBoundError, 'Peak resident memory'):
                    evaluate.run(world.source(), admission, Roster(**SMALL), out)

    def test_interrupted_run_resumes_without_rereading_and_matches_the_uninterrupted_result(self):
        reference = Runs.get('structure')
        world = World(seed=1, signal=reference['world'].signal)
        admission, roster = world.admission(), reference['roster']
        total = len(reference['world'].reader.reads)
        with tempfile.TemporaryDirectory() as out:
            world.reader.fail_after = 150
            with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                evaluate.run(world.source(), admission, roster, out)
            completed = (150 // roster.batch_rows) * roster.batch_rows
            world.reader.fail_after, world.reader.reads = None, []
            with patch.object(evaluate, '_evaluate_arm', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):                    # second interruption, during the fits
                    evaluate.run(world.source(), admission, roster, out)
            self.assertEqual(len(world.reader.reads), total - completed)      # only unfinished batches were read
            world.reader.reads = []
            resumed = evaluate.run(world.source(), admission, roster, out)    # the lock of a dead writer is free
            self.assertEqual(world.reader.reads, [])
            self.assertEqual(resumed, reference['summary'])
            again = OperationTimer('synthetic')
            self.assertEqual(evaluate.run(world.source(), admission, roster, out, timer=again), reference['summary'])
            self.assertNotIn('readout_fit', again.report()['stages'])         # completed units are not refitted

    def test_review_source_drift_stops_at_a_checkpoint_and_the_run_resumes_when_restored(self):
        """Root review condition 4: drift refusal with interrupted-resume evidence."""
        clean = World(seed=8, places_per_city=30, strata=1)
        with tempfile.TemporaryDirectory() as out:
            expected = evaluate.run(clean.source(), clean.admission(), Roster(**SMALL), out)
        world = World(seed=8, places_per_city=30, strata=1)
        admission, roster = world.admission(), Roster(**SMALL)
        original = world.binding['catalogue_sha256']
        stream = CityStream(world.source(), admission)
        victim = sorted(stream.triplet_images(), key=lambda u: (admission.contract.images[u]['embedding_file'],
                                                                admission.contract.images[u]['array_row']))[70]

        def drift(record):                                 # the bound catalogue changes while batch 1 is being read
            world.binding['catalogue_sha256'] = 'f' * 64
            return record
        world.reader.alter = {victim: drift}
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(ChangedInputError, r'drifted during the run \(source\)'):
                evaluate.run(world.source(), admission, roster, out)
            stored = sorted(p.name for p in (Path(out) / 'features').glob('*.npz'))
            self.assertEqual(stored, ['batch_000000.npz'])                    # nothing was written after the drift
            with self.assertRaises(IdentityError):                            # still drifted: refused before reading
                evaluate.run(world.source(), admission, roster, out)
            world.binding['catalogue_sha256'], world.reader.alter, world.reader.reads = original, {}, []
            self.assertEqual(evaluate.run(world.source(), admission, roster, out), expected)
            self.assertEqual(len(world.reader.reads), len(stream.triplet_images()) - roster.batch_rows)
        with tempfile.TemporaryDirectory() as out, patch.object(evaluate, 'code_hashes', side_effect=[
                {'features.py': 'as bound'}, {'features.py': 'edited mid-run'}, {'features.py': 'edited mid-run'}]):
            with self.assertRaisesRegex(ChangedInputError, r'drifted during the run \(code\)'):
                evaluate.run(clean.source(), clean.admission(), roster, out)

    def test_review_run_receipt_body_writer_lock_and_changed_inputs(self):
        """Root review finding 4 and the A1 changed-input cases."""
        world = World(seed=8, places_per_city=30, strata=1)
        admission, roster = world.admission(), Roster(**SMALL)
        with tempfile.TemporaryDirectory() as out:
            evaluate.run(world.source(), admission, roster, out)
            receipt = Path(out) / 'run_receipt.json'
            original = receipt.read_text()
            # Root reproduction: binding altered, digest field untouched.
            record = json.loads(original)
            record['binding']['roster']['l2'] = 5.0
            receipt.write_text(json.dumps(record))
            with self.assertRaisesRegex(ChangedInputError, 'does not match its own digest'):
                evaluate.run(world.source(), admission, roster, out)
            record['binding_sha256'] = contract_module.digest(record['binding'])    # consistently forged
            receipt.write_text(json.dumps(record))
            with self.assertRaisesRegex(ChangedInputError, 'bound to different inputs'):
                evaluate.run(world.source(), admission, roster, out)
            receipt.write_text(original)
            # one writer at a time
            binding = json.loads(original)['binding']
            with RunDirectory(out, binding) as first:
                with self.assertRaises(WriterBusyError):
                    RunDirectory(out, binding)
                with self.assertRaises(WriterBusyError):
                    evaluate.run(world.source(), admission, roster, out)
                self.assertIsNotNone(first.load_json('summary', 'summary', {'roster': roster.digest}))
            evaluate.run(world.source(), admission, roster, out)              # released on close
            # changed inputs
            header = copy_header(world.header)
            header['triplets'].pop()
            other_world = World(seed=8, places_per_city=30, content_signal=0.3, strata=1)
            cases = {'roster': (world.source(), admission, Roster(**{**SMALL, 'l2': 2.0})),
                     'admission': (world.source(), world.admission(header), roster),
                     'source': (other_world.source(), other_world.admission(), roster)}
            for field, arguments in cases.items():
                with self.subTest(field=field), self.assertRaisesRegex(ChangedInputError, field):
                    evaluate.run(*arguments, out)
            with patch.object(evaluate, 'code_hashes', return_value={'features.py': 'edited'}):
                with self.assertRaisesRegex(ChangedInputError, 'code'):
                    evaluate.run(world.source(), admission, roster, out)
            with patch.object(evaluate, 'runtime', return_value={'python': '0', 'numpy': '0', 'scipy': '0'}):
                with self.assertRaisesRegex(ChangedInputError, 'runtime'):
                    evaluate.run(world.source(), admission, roster, out)
            unit = sorted((Path(out) / 'units').glob('*attention_addition.json'))[0]
            unit.write_text(unit.read_text().replace('"completed"', '"completed" '))
            with self.assertRaisesRegex(ChangedInputError, 'does not match its receipt'):
                evaluate.run(world.source(), admission, roster, out)
        with tempfile.TemporaryDirectory() as out:
            (Path(out) / 'stray.txt').write_text('x')
            with self.assertRaisesRegex(ChangedInputError, 'non-empty'):
                evaluate.run(world.source(), admission, roster, out)

    def test_test_fold_rows_cannot_influence_fitted_transforms_or_readouts(self):
        base = World(seed=9, places_per_city=30, strata=1)
        admission, roster = base.admission(), Roster(**SMALL)
        held = {uid for t in admission.contract.usable if t['city'] == 'biel' and t['fold'] == 0
                for uid in (t['anchor'], t['repeat'], t['control'])}

        def distort(record):
            for node in record['graph']['nodes']:
                if node['exists']:
                    node['centroid_row'] = 32.0 - node['centroid_row']
                    node['nonE_attention_share'] *= 3.0
            for edge in record['graph']['edges']:
                if edge['both_exist']:
                    edge['touches'] = not edge['touches']
            arrays = record['region_sparse']['arrays']
            arrays['indices'] = (arrays['indices'][::-1] + 17) % base.n_atoms
            return record

        def units(world):
            with tempfile.TemporaryDirectory() as out:
                evaluate.run(world.source(), world.admission(), roster, out)
                return unit_files(out, 'biel__')

        clean = units(base)
        altered_world = World(seed=9, places_per_city=30, strata=1)
        altered_world.reader.alter = {uid: distort for uid in held}
        altered = units(altered_world)
        tested = [k for k in clean if '__fold_0__' in k]
        self.assertEqual(len(tested), 2 * len(roster.arms()))
        for key in tested:                                 # fold 0 is test-only here: fits and scale identical
            self.assertEqual(clean[key]['readout_sha256'], altered[key]['readout_sha256'], key)
            self.assertEqual(clean[key]['training_score_scale'], altered[key]['training_score_scale'], key)
        self.assertTrue(any(clean[k]['standardised_margins'] != altered[k]['standardised_margins'] for k in tested))
        trained = [k for k in clean if '__fold_1__' in k and 'content_position' in k]
        self.assertTrue(all(clean[k]['readout_sha256'] != altered[k]['readout_sha256'] for k in trained))

    def test_missing_inputs_are_excluded_from_every_arm_and_counted(self):
        world = World(seed=10, places_per_city=30, strata=1)
        admission, roster = world.admission(), Roster(**SMALL)
        biel = [t for t in admission.contract.usable if t['city'] == 'biel']
        no_attention, no_content = biel[0]['anchor'], biel[-1]['control']

        def drop_attention(record):
            edge = next(e for e in record['graph']['edges'] if e['layer'] == 12 and e['both_exist'])
            edge['attention_b_to_a'] = None
            return record

        def drop_content(record):
            record['region_sparse'] = {'status': 'missing', 'arrays': {}}
            return record
        world.reader.alter = {no_attention: drop_attention, no_content: drop_content}
        with tempfile.TemporaryDirectory() as out:
            summary = evaluate.run(world.source(), admission, roster, out)
        for layer in (12, 18):
            support = summary['cities']['biel']['layers'][f'L{layer}']['support']
            reasons = support['triplets_excluded']
            gone = {no_content} | ({no_attention} if layer == 12 else set())
            direct = [t for t in biel if gone & {t['anchor'], t['repeat'], t['control']}]
            named = sum(v for k, v in reasons.items() if not k.startswith('stratum_control:'))
            self.assertEqual(named, len(direct))                              # every direct loss has its own reason
            self.assertEqual(support['triplets_on_common_support'] + sum(reasons.values()), len(biel))
            arms = summary['cities']['biel']['layers'][f'L{layer}']['summaries']['out_of_fold']['arms']
            counts = {a['triplets'] for name, a in arms.items() if name in roster.arms()}
            self.assertEqual(counts, {support['triplets_on_common_support']})  # identical triplets for every arm
        reasons = summary['cities']['biel']['layers']['L12']['support']['triplets_excluded']
        self.assertIn('attention:missing_attention_b_to_a', reasons)
        self.assertIn('content:missing', reasons)
        self.assertNotIn('attention:missing_attention_b_to_a',
                         summary['cities']['biel']['layers']['L18']['support']['triplets_excluded'])

    def test_held_out_roles_are_closed_to_a_provisional_roster(self):
        world = World(seed=12, places_per_city=8)
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(PermissionError, 'frozen roster'):
                evaluate.run(world.source(), world.admission(roles=('evaluation',)), Roster(), out)
            with self.assertRaisesRegex(PermissionError, 'Admission'):
                evaluate.run(world.source(), Contract(world.header), Roster(), out)
            self.assertEqual((world.reader.metadata_reads, list(Path(out).iterdir())), ([], []))


def generated_reader(folder, meta=None):
    """A fake reader over generated files. Its call targets are functions of this test module."""
    folder = Path(folder)
    (folder / 'cities.sqlite').write_bytes(b'generated-one')
    (folder / 'params.pt').write_bytes(b'generated-two')

    def resolve(image_uid):
        return {'image_uid': image_uid, 'global_index': 5, 'embedding_file': 's.pt', 'row_index_in_file': 2}

    def region_sparse(*a):
        return {'status': 'available', 'arrays': {}}

    def open_shard(*a, **k):
        raise AssertionError('not opened')
    catalog = SimpleNamespace(path=folder / 'cities.sqlite', source=folder / 'generation_x', resolve=resolve)
    if meta is not None:
        catalog.meta = meta
    return SimpleNamespace(catalog=catalog, _open_shard=open_shard,
                           banks=SimpleNamespace(config={'region_dictionary': str(folder / 'params.pt'),
                                                         'dictionary_size': 32}, _region_sparse=region_sparse))


def spatial_stub(*a, **k):
    return {'identity': {}}


def verify_stub(*a):
    return None


def selective(reader, **keywords):
    return SelectiveCatalogueSource(reader, read_spatial=spatial_stub, verify_regional_codes=verify_stub,
                                    **{'modules': (__name__,), **keywords})


class EngineeringReviewTests(unittest.TestCase):
    """Regressions for the independent A1r2 engineering review (E1-E4 and the bounded-worker gaps).

    Each test goes through the bypass the reviewer used, not through the intended interface.
    """

    def setUp(self):
        self.world = World(seed=13, places_per_city=12, strata=1)
        self.admission = self.world.admission()
        self.contract = self.admission.contract
        self.protected = next(u for u, r in self.contract.images.items() if r['role'] == 'protected_outer_test')
        self.development = development(self.contract)

    def untouched(self):
        self.assertEqual((self.world.reader.metadata_reads, self.world.reader.reads), ([], []))

    # ------------------------------------------------------------------ E1
    def test_e1_direct_admission_construction_validates_and_cannot_name_its_own_images(self):
        approval, binding = self.admission.approval, self.world.reader.binding()
        with self.assertRaises(ContractError):               # the reviewer's exact call: roles and a UID set
            contract_module.Admission(self.contract, approval, ('protected_outer_test',), frozenset([self.protected]))
        with self.assertRaisesRegex(ContractError, 'exceed the approval'):
            contract_module.Admission(self.contract, approval, binding, ('protected_outer_test',))
        with self.assertRaises(TypeError):                   # there is no parameter through which to pass images
            contract_module.Admission(self.contract, approval, binding, ('development',), frozenset([self.protected]))
        for bad in ((None, approval, binding, ('development',)), (self.contract, None, binding, ('development',)),
                    (self.contract, approval, None, ('development',)), (self.contract, approval, binding, 'development'),
                    (self.contract, approval, binding, ())):
            with self.assertRaises(ContractError):
                contract_module.Admission(*bad)
        direct = contract_module.Admission(self.contract, approval, binding, ('development',))
        self.assertEqual(direct.binding(), self.admission.binding())          # valid direct use is the checked path
        self.assertNotIn(self.protected, direct.uids)
        with self.assertRaises(ProtectedRowError):
            CityStream(self.world.source(), direct).read([self.protected])
        self.untouched()

    def test_e1_forced_admission_state_is_caught_at_the_stream_and_run_boundary(self):
        for name, value in (('_uids', self.admission.uids | {self.protected}), ('_roles', ('protected_outer_test',)),
                            ('_source', contract_module.freeze({**self.world.reader.binding(), 'synthetic': False}))):
            admission = self.world.admission()
            stream = CityStream(self.world.source(), admission)
            object.__setattr__(admission, name, value)
            with self.subTest(field=name):
                with self.assertRaises((ContractError, IdentityError)):
                    stream.read([self.protected])
                with self.assertRaises((ContractError, IdentityError)):
                    CityStream(self.world.source(), admission)
                with tempfile.TemporaryDirectory() as out, self.assertRaises((ContractError, IdentityError)):
                    evaluate.run(self.world.source(), admission, Roster(**SMALL), out)
        self.untouched()
        for mutate in (lambda a: setattr(a, 'uids', frozenset()), lambda a: setattr(a, '_uids', frozenset()),
                       lambda a: delattr(a, '_seal')):
            with self.assertRaises(AttributeError):
                mutate(self.admission)

    def test_e1_source_classification_is_enforced_at_the_stream_boundary(self):
        source = self.world.source()
        original = source.binding
        source.binding = lambda: {**original(), 'synthetic': False}           # the reviewer's reproduction
        with self.assertRaisesRegex(IdentityError, 'contradicts the declared kind'):
            CityStream(source, self.admission)
        for flag in (1, None, 'true'):                       # the flag is a strict boolean
            source.binding = lambda flag=flag: {**original(), 'synthetic': flag}
            with self.assertRaises(IdentityError):
                CityStream(source, self.admission)
        del source.binding

        class Undeclared:
            binding = staticmethod(original)

        class Actual(Undeclared):
            SOURCE_KIND = 'actual'
            binding = staticmethod(lambda: {**original(), 'synthetic': False})
        with self.assertRaisesRegex(IdentityError, 'does not declare'):
            CityStream(Undeclared(), self.admission)
        self.assertFalse(contract_module.REAL_ROWS_ENABLED)
        with self.assertRaisesRegex(ProtectedRowError, 'Actual sources are refused'):
            CityStream(Actual(), self.admission)
        with patch.object(contract_module, 'REAL_ROWS_ENABLED', True):        # even then: synthetic admission
            with self.assertRaisesRegex(IdentityError, 'cannot be mixed'):
                CityStream(Actual(), self.admission)
        # a classification that changes after the stream was opened stops the next read before any lookup
        stream = CityStream(source, self.admission)
        source.binding = lambda: {**original(), 'synthetic': False}
        with self.assertRaises(IdentityError):
            stream.read(self.development[:1])
        with self.assertRaises(IdentityError):
            list(stream.batches(self.development[:3]))
        self.untouched()

    def test_e1_actual_selective_source_is_refused_before_any_call(self):
        with tempfile.TemporaryDirectory() as folder:
            source = selective(generated_reader(folder))
            with self.assertRaisesRegex(ProtectedRowError, 'Actual sources are refused'):
                CityStream(source, self.admission)
            with tempfile.TemporaryDirectory() as out, self.assertRaises(ProtectedRowError):
                evaluate.run(source, self.admission, Roster(**SMALL), out)
            self.assertEqual((source.accounting['metadata_calls'], source.accounting['graph_calls']), (0, 0))

    # ------------------------------------------------------------------ E2
    def test_e2_approval_cannot_be_reassigned_and_stays_bound_to_its_bytes(self):
        approval, before = self.admission.approval, self.admission.binding()
        forged = contract_module.thaw(approval.body)
        forged['purpose'] = 'unapproved_purpose'
        for name in ('body', 'sha256', '_body', '_data', '_sha256', 'anything'):
            with self.subTest(public=name), self.assertRaises(AttributeError):
                setattr(approval, name, contract_module.freeze(forged))     # the reviewer's assignment
        with self.assertRaises(AttributeError):
            del approval._body
        with self.assertRaises(TypeError):
            approval.body['purpose'] = 'unapproved_purpose'
        with self.assertRaises(TypeError):
            approval.body['source']['generation'] = 'x'
        self.assertEqual(self.admission.binding(), before)
        with self.assertRaises(ContractError):
            Approval(bytearray(b'{}'), 'a' * 64)             # mutable bytes are not an artifact
        # forced replacement of the private body: every later use re-derives it from the verified bytes
        stream = CityStream(self.world.source(), self.admission)
        object.__setattr__(approval, '_body', contract_module.freeze(forged))
        for use in (lambda: approval.body, lambda: approval.sha256, self.admission.binding, self.admission.verify,
                    lambda: stream.read(self.development[:1]), lambda: CityStream(self.world.source(), self.admission),
                    lambda: approval.admit(self.contract, self.world.reader.binding(), ('development',))):
            with self.assertRaisesRegex(ContractError, 'no longer corresponds to its verified artifact'):
                use()
        self.untouched()

    # ------------------------------------------------------------------ E3
    def test_e3_ownership_is_the_directory_not_a_replaceable_lock_file(self):
        with tempfile.TemporaryDirectory() as folder:
            one = RunDirectory(folder, {'source': 'generated'})
            try:
                self.assertFalse((Path(folder) / 'writer.lock').exists())     # nothing inside to rename or replace
                (Path(folder) / 'writer.lock').write_text('decoy')
                (Path(folder) / 'writer.lock').rename(Path(folder) / 'original.lock')
                with self.assertRaises(WriterBusyError):
                    RunDirectory(folder, {'source': 'generated'})
                one.store_json('units', 'same', {}, {'writer': 1})
                self.assertEqual(one.load_json('units', 'same', {}), {'writer': 1})
            finally:
                one.close()
            two = RunDirectory(folder, {'source': 'generated'})                # free once the owner closed
            self.assertEqual(two.load_json('units', 'same', {}), {'writer': 1})
            two.close()

    def test_e3_a_replaced_or_moved_directory_is_never_written_or_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'run'
            one = RunDirectory(path, {'source': 'generated'})
            one.store_json('units', 'kept', {}, {'generated': True})
            before = sorted(str(p.relative_to(path)) for p in path.rglob('*') if p.is_file())
            path.rename(path.with_name('old'))
            path.mkdir()
            for act in (lambda: one.store_json('units', 'x', {}, {'generated': True}),
                        lambda: one.load_json('units', 'kept', {}), lambda: one.check_drift(),
                        lambda: one.publish_timing({})):
                with self.assertRaisesRegex(ChangedInputError, 'moved or replaced'):
                    act()
            self.assertEqual(list(path.iterdir()), [])                         # the replacement stays empty
            old = path.with_name('old')
            self.assertEqual(sorted(str(p.relative_to(old)) for p in old.rglob('*') if p.is_file()), before)
            path.rmdir()                                                        # moved away, nothing at the path
            with self.assertRaisesRegex(ChangedInputError, 'moved or replaced'):
                one.store_json('units', 'x', {}, {})
            one.close()
            # a replaced checkpoint folder inside an owned directory
            run = RunDirectory(Path(folder) / 'second', {'source': 'generated'})
            run.store_json('units', 'kept', {}, {'generated': True})
            (run.path / 'units').rename(run.path / 'units_old')
            (run.path / 'units').mkdir()
            with self.assertRaisesRegex(ChangedInputError, 'was replaced'):
                run.store_json('units', 'x', {}, {})
            with self.assertRaisesRegex(ChangedInputError, 'was replaced'):
                run.load_json('units', 'kept', {})
            self.assertEqual(list((run.path / 'units').iterdir()), [])
            run.close()

    def test_e3_reads_create_nothing_and_nothing_works_after_close(self):
        with tempfile.TemporaryDirectory() as folder:
            run = RunDirectory(folder, {'generated': True})
            listing = lambda: sorted(str(p.relative_to(folder)) for p in Path(folder).rglob('*'))
            before = listing()
            self.assertIsNone(run.load_json('units', 'absent', {}))            # open: a read creates no folder
            self.assertIsNone(run.load_arrays('features', 'absent', {}))
            self.assertEqual(listing(), before)
            run.close()
            run.close()                                                         # idempotent
            for act in (lambda: run.load_json('units', 'unit', {}), lambda: run.load_json('summary', 'unit', {}),
                        lambda: run.store_json('units', 'unit', {}, {}), lambda: run.check_drift(),
                        lambda: run.publish_timing({})):
                with self.assertRaisesRegex(WriterBusyError, 'closed'):
                    act()
            self.assertEqual(listing(), before)

    def test_e3_paths_are_confined_to_declared_kinds_safe_keys_and_real_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            run = RunDirectory(Path(folder) / 'run', {'generated': True})
            for kind, key in (('new_folder', 'unit'), ('../escape', 'unit'), ('units', '../escape'), ('units', 'a/b'),
                              ('units', ''), ('units', '.hidden'), ('units', 'x' * 201)):
                with self.subTest(kind=kind, key=key):
                    with self.assertRaises(ValueError):
                        run.load_json(kind, key, {})
                    with self.assertRaises(ValueError):
                        run.store_json(kind, key, {}, {})
            self.assertEqual(sorted(p.name for p in run.path.iterdir()), ['invocations', 'run_receipt.json'])
            self.assertFalse((Path(folder) / 'escape.json').exists())
            # a symbolic link in place of a checkpoint folder or of a checkpoint is not followed
            (Path(folder) / 'elsewhere').mkdir()
            (run.path / 'units').symlink_to(Path(folder) / 'elsewhere')
            with self.assertRaises(OSError):
                run.store_json('units', 'unit', {}, {})
            self.assertEqual(list((Path(folder) / 'elsewhere').iterdir()), [])
            run.close()
            (Path(folder) / 'link').symlink_to(Path(folder) / 'elsewhere')
            with self.assertRaises(OSError):
                RunDirectory(Path(folder) / 'link', {'generated': True})
            self.assertEqual(list((Path(folder) / 'elsewhere').iterdir()), [])

    # ------------------------------------------------------------------ bounded worker: bytes, volume, time, replays
    def test_bounds_receipt_and_checkpoint_sizes_are_checked_before_reading(self):
        with tempfile.TemporaryDirectory() as folder:
            run = RunDirectory(folder, {'generated': True}, limits={'max_checkpoint_bytes': 2048})
            run.store_json('units', 'unit', {}, {'value': 1})
            with self.assertRaisesRegex(ResourceBoundError, 'above the checkpoint bound'):
                run.store_json('units', 'large', {}, {'value': 'x' * 4096})
            self.assertFalse((Path(folder) / 'units' / 'large.json').exists())
            self.assertEqual([p.name for p in (Path(folder) / 'units').iterdir() if p.name.startswith('.')], [])
            reads = dict(run.io)
            receipt = Path(folder) / 'units' / 'unit.receipt.json'
            original = receipt.read_text()
            receipt.write_text(original + ' ' * 8192)                           # a receipt above its 4096-byte bound
            with self.assertRaisesRegex(ResourceBoundError, 'above its bound of 4096'):
                run.load_json('units', 'unit', {})
            record = json.loads(original)
            receipt.write_text(json.dumps({**record, 'bytes': 10 ** 12}))       # a receipt asking for a huge read
            with self.assertRaisesRegex(ChangedInputError, 'no admissible recorded size'):
                run.load_json('units', 'unit', {})
            receipt.write_text(original)
            (Path(folder) / 'units' / 'unit.json').write_bytes(b'x' * 10 ** 6)  # data larger than its receipt says
            with self.assertRaisesRegex(ChangedInputError, 'does not match its receipt'):
                run.load_json('units', 'unit', {})
            self.assertEqual(run.io['checkpoint_bytes_read'], reads['checkpoint_bytes_read'])   # none of it was read
            self.assertEqual(run.io['receipt_bytes_read'] - reads['receipt_bytes_read'],
                             len(json.dumps({**record, 'bytes': 10 ** 12})) + len(original))
            run.close()
            (Path(folder) / 'run_receipt.json').write_bytes(b' ' * ((1 << 20) + 1))
            with self.assertRaisesRegex(ResourceBoundError, 'above its bound of 1048576'):
                RunDirectory(folder, {'generated': True})
        with self.assertRaisesRegex(ValueError, 'Unknown run limits'):
            RunDirectory(folder, {}, limits={'max_bytes': 1})

    def test_bounds_output_allocation_and_volume_floor(self):
        with tempfile.TemporaryDirectory() as folder:
            run = RunDirectory(Path(folder) / 'a', {'generated': True}, limits={'max_output_bytes': 600})
            with self.assertRaisesRegex(ResourceBoundError, 'Output allocation'):
                for index in range(50):
                    run.store_json('units', f'unit_{index}', {}, {'value': index})
            self.assertLessEqual(run.io['bytes_written'], 600)
            run.close()
            free = os.statvfs(folder).f_bavail * os.statvfs(folder).f_frsize
            with self.assertRaisesRegex(ResourceBoundError, 'free-space floor'):          # floor above what is free
                RunDirectory(Path(folder) / 'b', {'generated': True}, limits={'min_free_bytes': free * 2})
            self.assertEqual(list((Path(folder) / 'b').iterdir()), [])
            with self.assertRaisesRegex(ResourceBoundError, 'free-space floor'):          # planned output does not fit
                RunDirectory(Path(folder) / 'c', {'generated': True},
                             limits={'min_free_bytes': 0, 'planned_output_bytes': free * 2,
                                     'max_output_bytes': free * 4})
            self.assertEqual(os.statvfs(folder).f_fsid, os.fstatvfs(os.open(folder, os.O_RDONLY)).f_fsid)

    def test_bounds_duration_and_replays_are_finite_and_cumulative(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'positive'):               # A1r5: zero is outside the domain
                RunDirectory(Path(folder) / 'a', {'generated': True}, limits={'max_wall_s': 0.0})
            self.assertFalse((Path(folder) / 'a').exists())
            run = RunDirectory(Path(folder) / 'a', {'generated': True}, limits={'max_wall_s': 1e-9})
            with self.assertRaisesRegex(ResourceBoundError, 'duration limit'):
                run.store_json('units', 'unit', {}, {})
            self.assertFalse((run.path / 'units').exists())
            run.close()
            limits = {'max_invocations': 3}
            for expected in range(3):
                with RunDirectory(Path(folder) / 'b', {'generated': True}, limits=limits) as run:
                    self.assertEqual(run.invocation, expected)
            with self.assertRaisesRegex(ResourceBoundError, 'Replay limit of 3'):
                RunDirectory(Path(folder) / 'b', {'generated': True}, limits=limits)
            # an invocation that never records its end is charged its whole limit; a finished one its real time
            limits = {'max_wall_s': 10.0, 'max_cumulative_wall_s': 15.0}
            with RunDirectory(Path(folder) / 'c', {'generated': True}, limits=limits) as run:
                run.publish_timing({'generated': True})
            with RunDirectory(Path(folder) / 'c', {'generated': True}, limits=limits) as run:
                self.assertLess(run.prior_wall_s, 1.0)                          # finished: real time
            with RunDirectory(Path(folder) / 'c', {'generated': True}, limits=limits) as run:
                self.assertGreaterEqual(run.prior_wall_s, 10.0)                 # the unfinished one: 10 s
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):
                RunDirectory(Path(folder) / 'c', {'generated': True}, limits=limits)

    def test_bounds_combined_preflight_host_floor_payload_duration_and_replay_in_a_run(self):
        roster = Roster(**SMALL)
        plan = roster.preflight(100, 200, units=96)
        parts = [v for k, v in plan.items() if k.endswith(('_bytes', '_bytes_max', '_bytes_declared'))
                 and k not in ('planned_peak_bytes', 'current_rss_bytes', 'rss_allowance_bytes', 'planned_output_bytes',
                               'host_available_bytes')]
        self.assertEqual(plan['planned_peak_bytes'], sum(parts))               # the peak is the sum, compared as one
        self.assertEqual(len(parts), 11)
        with self.assertRaisesRegex(ResourceBoundError, 'Planned peak'):
            roster.preflight(100, 200, current_rss_bytes=plan['rss_allowance_bytes'] - plan['planned_peak_bytes'] + 1)
        roster.preflight(100, 200, current_rss_bytes=plan['rss_allowance_bytes'] - plan['planned_peak_bytes'])
        with self.assertRaisesRegex(ResourceBoundError, 'available-memory floor'):
            roster.preflight(100, 200, host_available_bytes=plan['planned_peak_bytes'] + (2 << 30) - 1)
        cases = {'Planned peak': dict(max_rss_gib=0.5), 'available-memory floor': dict(min_host_available_gib=1e6),
                 'Planned output': dict(max_output_gib=1e-6)}
        for pattern, change in cases.items():
            with self.subTest(pattern=pattern), tempfile.TemporaryDirectory() as out:
                with self.assertRaisesRegex(ResourceBoundError, pattern):
                    evaluate.run(self.world.source(), self.admission, Roster(**SMALL, **change), out)
                self.assertEqual(list(Path(out).iterdir()), [])
        self.untouched()
        for bad in (dict(max_wall_s=float('inf')), dict(max_invocations=0), dict(max_output_gib=0),
                    dict(min_host_available_gib=-1), dict(max_cumulative_wall_s=float('nan'))):
            with self.subTest(bad=bad), self.assertRaises(RosterError):
                Roster(**bad)
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(ResourceBoundError, 'Payload of one image'):
                evaluate.run(self.world.source(), self.admission, Roster(**SMALL, max_payload_mib_per_image=0.001), out)
            self.assertEqual(len(self.world.reader.reads), 1)                   # detected after the first read
        with tempfile.TemporaryDirectory() as out:
            with patch.object(evaluate, 'host_available_bytes', side_effect=[64 << 30, 1 << 30]):
                with self.assertRaisesRegex(ResourceBoundError, 'fell below the declared floor'):
                    evaluate.run(self.world.source(), self.admission, Roster(**SMALL), out)
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(ResourceBoundError, 'duration limit'):
                evaluate.run(self.world.source(), self.admission, Roster(**SMALL, max_wall_s=1e-9), out)
            self.assertFalse((Path(out) / 'features').exists())
        with tempfile.TemporaryDirectory() as out:
            roster = Roster(**SMALL, max_invocations=2)
            first = evaluate.run(self.world.source(), self.admission, roster, out)
            self.assertEqual(evaluate.run(self.world.source(), self.admission, roster, out), first)
            with self.assertRaisesRegex(ResourceBoundError, 'Replay limit of 2'):
                evaluate.run(self.world.source(), self.admission, roster, out)

    def test_cost_a_replay_is_counted_work_and_reports_whole_process_totals(self):
        world = World(seed=13, places_per_city=30, strata=1)
        admission, roster = world.admission(), Roster(**SMALL)
        with tempfile.TemporaryDirectory() as out:
            first = evaluate.run(world.source(), admission, roster, out)
            world.reader.reads, world.reader.metadata_reads = [], []
            timer = OperationTimer('synthetic')
            self.assertEqual(evaluate.run(world.source(), admission, roster, out, timer=timer), first)
            report = json.loads((Path(out) / 'timing' / 'invocation_001.json').read_text())
            ends = sorted(p.name for p in (Path(out) / 'invocations').iterdir())
        declared = roster.operations(admission.contract, replay=True)
        executed = {name: stage['calls'] for name, stage in timer.report()['stages'].items()}
        self.assertEqual(executed, {k: v for k, v in declared['stages'].items() if v})   # exactly, zeros absent
        self.assertEqual((world.reader.reads, world.reader.metadata_reads), ([], []))
        self.assertGreater(declared['stages']['unit_read'], 0)                 # a replay is not free
        self.assertGreater(declared['stages']['read_back'], 0)
        io = report['run_directory_io_before_publication']
        self.assertEqual((io['checkpoint_reads'], io['writes'], report['drift_checks']),
                         (declared['run_directory']['checkpoint_reads'],
                          declared['run_directory']['files_written_before_publication'], declared['drift_checks']))
        self.assertGreater(io['checkpoint_bytes_read'], 0)
        self.assertEqual((report['invocation'], report['prior_invocations']), (1, 1))
        self.assertEqual(ends, ['finished_000.json', 'finished_001.json', 'started_000.json', 'started_001.json'])
        whole = report['since_timer_start']
        staged = sum(stage['wall_s'] for stage in report['stages'].values())
        self.assertGreaterEqual(whole['wall_s'] + 1e-6, staged)                # stages are a subset of the total
        self.assertAlmostEqual(whole['wall_s_outside_named_stages'], whole['wall_s'] - staged, places=6)
        self.assertIn('wchar', whole['process_io_bytes'])
        self.assertGreater(whole['process_io_bytes']['wchar'], 0)
        self.assertGreater(report['peak_rss_kib'], 0)
        self.assertGreater(report['process_lifetime']['user_cpu_s'], 0)
        self.assertEqual(report['scope'], 'synthetic')
        self.assertIn('source construction unless the source accounts for it', report['outside_this_report'])

    # ------------------------------------------------------------------ E4
    def test_e4_same_length_change_with_restored_mtime_and_other_container_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            source = selective(generated_reader(folder))
            catalogue = Path(folder) / 'cities.sqlite'
            before, status = source.binding(), catalogue.stat()
            catalogue.write_bytes(b'generated-new')                             # same 13 bytes, other content
            os.utime(catalogue, ns=(status.st_atime_ns, status.st_mtime_ns))
            self.assertEqual((catalogue.stat().st_size, catalogue.stat().st_mtime_ns),
                             (status.st_size, status.st_mtime_ns))
            self.assertNotEqual(hashlib.sha256(catalogue.read_bytes()).hexdigest(), before['catalogue_sha256'])
            with self.assertRaisesRegex(IdentityError, 'container changed during the run: catalogue'):
                source.binding()
        with tempfile.TemporaryDirectory() as folder:
            source = selective(generated_reader(folder))
            dictionary = Path(folder) / 'params.pt'
            (Path(folder) / 'copy').write_bytes(dictionary.read_bytes())        # identical bytes, another inode
            os.replace(Path(folder) / 'copy', dictionary)
            with self.assertRaisesRegex(IdentityError, 'container changed during the run: dictionary'):
                source.binding()
        with tempfile.TemporaryDirectory() as folder:
            source = selective(generated_reader(folder))
            (Path(folder) / 'cities.sqlite').unlink()
            with self.assertRaises(IdentityError):
                source.binding()
        for suffix in ('-wal', '-journal'):                  # snapshot policy of a live SQLite file is unqualified
            with tempfile.TemporaryDirectory() as folder:
                reader = generated_reader(folder)
                source = selective(reader)
                (Path(folder) / ('cities.sqlite' + suffix)).write_bytes(b'')
                with self.assertRaisesRegex(IdentityError, 'not a single bound file'):
                    source.binding()
                with self.assertRaisesRegex(IdentityError, 'not a single bound file'):
                    selective(reader)

    def test_e4_initial_hash_requires_the_same_file_before_during_and_after(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'container'
            target.write_bytes(b'generated bytes')
            counter = {}
            digest, identity = adapter_module.file_sha256(target, counter, with_identity=True)
            self.assertEqual(digest, hashlib.sha256(b'generated bytes').hexdigest())
            status = target.stat()
            self.assertEqual(identity, (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns,
                                        status.st_ctime_ns))
            self.assertEqual(counter, {'container_hash_bytes': 15, 'container_hash_files': 1})
            real = adapter_module._file_identity
            for changed_at in (1, 2, 3):                     # on open, after hashing (descriptor), after hashing (path)
                calls = []

                def identity_of(status, changed_at=changed_at):
                    calls.append(1)
                    value = real(status)
                    return value if len(calls) - 1 != changed_at else (*value[:-1], value[-1] + 1)
                with self.subTest(changed_at=changed_at), patch.object(adapter_module, '_file_identity', identity_of):
                    with self.assertRaisesRegex(IdentityError, 'changed while it was being hashed'):
                        adapter_module.file_sha256(target)
            # a real replacement between the path stat and the open is seen as well
            real_open = Path.open

            def swapping_open(path, *a, **k):
                if path == target:
                    (Path(folder) / 'other').write_bytes(b'generated other')
                    os.replace(Path(folder) / 'other', target)
                return real_open(path, *a, **k)
            with patch.object(Path, 'open', swapping_open):
                with self.assertRaisesRegex(IdentityError, 'changed while it was being hashed'):
                    adapter_module.file_sha256(target)

    def test_e4_reader_source_drift_and_unbound_or_replaced_call_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            code = Path(folder) / 'generated_reader_module.py'
            code.write_text('def resolve(image_uid):\n    return {"image_uid": image_uid}\n')
            module = types.ModuleType('generated_a1r4_reader')
            module.__file__ = str(code)
            exec(compile(code.read_text(), str(code), 'exec'), module.__dict__)
            sys.modules[module.__name__] = module
            self.addCleanup(sys.modules.pop, module.__name__, None)
            reader = generated_reader(folder)
            reader.catalog.resolve = module.resolve
            modules = (__name__, module.__name__)
            source = selective(reader, modules=modules)
            before = source.binding()
            self.assertEqual(before['reader_code'][module.__name__], hashlib.sha256(code.read_bytes()).hexdigest())
            hashed = source.accounting['code_hash_files']
            source.binding()
            self.assertEqual(source.accounting['code_hash_files'], hashed + 2)   # sources are re-read at every check
            code.write_text('def resolve(image_uid):\n    return {"image_uid": "other"}\n')
            with self.assertRaisesRegex(IdentityError, 'Reader source changed during the run'):   # reviewer's probe
                source.binding()
            # a call target that no bound module defines cannot be bound at all
            with self.assertRaisesRegex(IdentityError, 'catalog.resolve is not defined in a bound reader module'):
                selective(reader, modules=(__name__,))
            with self.assertRaisesRegex(IdentityError, 'read_spatial is not defined in a bound reader module'):
                SelectiveCatalogueSource(generated_reader(folder), read_spatial=json.dumps,
                                         verify_regional_codes=verify_stub, modules=(__name__,))
            with self.assertRaisesRegex(IdentityError, 'not imported and cannot be bound'):
                selective(generated_reader(folder), modules=('not.an.imported.module',))
            # a call target swapped after construction for code from another file
            other = selective(generated_reader(folder))
            other.binding()
            other._reader.catalog.resolve = module.resolve
            with self.assertRaisesRegex(IdentityError, 'call targets were replaced'):
                other.binding()

    def test_e4_generation_is_the_one_the_catalogue_records(self):
        with tempfile.TemporaryDirectory() as folder:
            recorded = selective(generated_reader(folder, meta={'source': str(Path(folder) / 'generation_x')}))
            self.assertEqual((recorded.binding()['generation'], recorded.binding()['generation_recorded_by_catalogue']),
                             ('generation_x', True))
            self.assertFalse(selective(generated_reader(folder)).binding()['generation_recorded_by_catalogue'])
            with self.assertRaisesRegex(IdentityError, 'not using the generation its catalogue records'):
                selective(generated_reader(folder, meta={'source': str(Path(folder) / 'generation_y')}))

    def test_cost_selective_source_accounts_for_init_checks_and_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            source = selective(generated_reader(folder))
            accounting = source.accounting
            self.assertEqual((accounting['container_hash_files'], accounting['container_hash_bytes']), (2, 26))
            self.assertEqual(accounting['code_hash_files'], 1)
            self.assertGreaterEqual(accounting['init_wall_s'], 0)
            self.assertGreaterEqual(accounting['init_read_bytes'], 26 + Path(__file__).stat().st_size)
            metadata = source.metadata('a' * 40)
            source.read(metadata, ('region_sparse', 'graph'))
            source.read(metadata, ('graph',))
            source.binding()
            self.assertEqual([accounting[k] for k in ('metadata_calls', 'region_sparse_calls', 'graph_calls',
                                                      'binding_checks')], [1, 1, 2, 1])
            self.assertIn('not separable', accounting['nested_hashing'])       # stated, not silently zero


# ---------------------------------------------------------------------------------------------------------
# A1r5: cumulative accounting repair, bounded producer-shaped reader, external supervision.
# Everything below runs on generated files written by ``producer_fixture``; no measured array is opened.
from . import shards as shards_module                                                      # noqa: E402
from . import supervisor as supervisor_module                                              # noqa: E402
from .producer_fixture import write_fixture, write_job                                     # noqa: E402
from .shards import BoundedShardSource, GeneratedShardSource, Limits, npz_directory, plan  # noqa: E402
from .supervisor import (ACTUAL_FLOORS, entry_check, running_breach, supervise, validate_job,   # noqa: E402
                         validate_profile)

GENERATED = {'fixture': 'generated'}


class AccountingRepairTests(unittest.TestCase):
    """Regressions for the three probes of the A1r4 review and the validation it asked for."""
    LIMITS = {'max_wall_s': 10.0, 'max_cumulative_wall_s': 10.0, 'max_invocations': 8, 'min_free_bytes': 0}

    def test_a1r5_remaining_cumulative_allowance_binds_during_the_invocation_and_at_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'run'
            with RunDirectory(path, GENERATED, limits=self.LIMITS) as run:
                self.assertEqual(run.allowance_s, 10.0)
                run._started -= 9.0                                    # the reviewer's simulated 9 s
                run.publish_timing(GENERATED)
            first = json.loads((path / 'invocations/finished_000.json').read_text())
            self.assertEqual(first['state'], 'published')
            with RunDirectory(path, GENERATED, limits=self.LIMITS) as run:
                self.assertAlmostEqual(run.allowance_s, 10.0 - first['wall_s'])   # what is left, not 10 s
                run.check_deadline()                                   # inside the allowance: fine
                run._started -= 2.0
                with self.assertRaisesRegex(ResourceBoundError, 'remaining cumulative allowance'):
                    run.check_deadline()
                with self.assertRaisesRegex(ResourceBoundError, 'duration limit'):
                    run.store_json('units', 'unit', {}, {})
                with self.assertRaisesRegex(ResourceBoundError, 'duration limit'):
                    run.publish_timing(GENERATED)
            second = json.loads((path / 'invocations/finished_001.json').read_text())
            self.assertEqual(second['state'], 'overrun')               # recorded with its real duration,
            self.assertGreaterEqual(second['wall_s'], 2.0)
            self.assertFalse((path / 'timing/invocation_001.json').exists())   # and not published
            self.assertFalse((path / 'units').exists())
            published = [first['wall_s']]
            self.assertLessEqual(sum(published), 10.0)                 # nothing over the cap was accepted
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):
                RunDirectory(path, GENERATED, limits=self.LIMITS)

    def test_a1r5_allowance_is_rechecked_after_the_timing_report_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            run = RunDirectory(Path(folder) / 'run', GENERATED, limits=self.LIMITS)
            original = run._write

            def slow(target, name, data, exclusive=False):
                original(target, name, data, exclusive)
                if name.startswith('invocation_'):
                    run._started -= 11.0                               # the report write itself overran
            run._write = slow
            with self.assertRaisesRegex(ResourceBoundError, 'duration limit'):
                run.publish_timing(GENERATED)
            run.close()
            self.assertEqual(json.loads((Path(folder) / 'run/invocations/finished_000.json').read_text())['state'],
                             'overrun')

    def test_a1r5_an_unfinished_invocation_keeps_the_finite_charge_of_its_claim(self):
        limits = {'max_wall_s': 10.0, 'max_cumulative_wall_s': 15.0, 'min_free_bytes': 0}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'run'
            RunDirectory(path, GENERATED, limits=limits).close()        # no end record: like a crash
            claim = json.loads((path / 'invocations/started_000.json').read_text())
            self.assertEqual(claim['claim_wall_s'], 10.0)
            self.assertFalse((path / 'invocations/finished_000.json').exists())
            (path / 'invocations/.started_001.json.99.tmp').write_bytes(b'partial')   # a killed writer's leftover
            with RunDirectory(path, GENERATED, limits=limits) as run:
                self.assertEqual((run.prior_wall_s, run.allowance_s), (10.0, 5.0))
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):
                RunDirectory(path, GENERATED, limits=limits)

    def test_a1r5_retained_claim_and_end_records_are_validated_completely(self):
        schema = receipts_module.INVOCATION_SCHEMA
        good_end = {'schema': schema, 'invocation': 0, 'wall_s': 1.0, 'state': 'published'}
        good_claim = {'schema': schema, 'invocation': 0, 'pid': 7, 'claim_wall_s': 10.0}
        bad_ends = ['{"schema": "%s", "invocation": 0, "state": "published", "wall_s": NaN}' % schema,
                    '{"schema": "%s", "invocation": 0, "state": "published", "wall_s": Infinity}' % schema,
                    'not json', '[]', '']
        bad_ends += [json.dumps({**good_end, **change}) for change in (
            {'wall_s': -100.0}, {'wall_s': '1.0'}, {'wall_s': True}, {'wall_s': None}, {'wall_s': 2e9},
            {'invocation': 1}, {'invocation': 0.0}, {'invocation': False}, {'schema': 'other'}, {'state': 'done'},
            {'extra': 1})]
        bad_ends += [json.dumps({k: v for k, v in good_end.items() if k != drop}) for drop in good_end]
        bad_ends.append(json.dumps({'invocation': 0, 'wall_s': 1.0}))               # the A1r4 record shape
        bad_claims = [json.dumps({**good_claim, **change}) for change in (
            {'claim_wall_s': -1.0}, {'claim_wall_s': 0.0}, {'claim_wall_s': None}, {'pid': 0}, {'pid': 'x'},
            {'invocation': 3}, {'extra': 1})]
        bad_claims.append('{"schema": "%s", "invocation": 0, "pid": 7, "claim_wall_s": NaN}' % schema)
        cases = [('finished_000.json', text) for text in bad_ends] + [('started_000.json', text) for text in bad_claims]
        cases += [('stray.json', '{}'), ('finished_004.json', json.dumps({**good_end, 'invocation': 4})),
                  ('started_002.json', json.dumps({**good_claim, 'invocation': 2}))]   # gap in the sequence
        for name, text in cases:
            with self.subTest(name=name, text=text[:60]), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'run'
                with RunDirectory(path, GENERATED, limits=self.LIMITS) as run:
                    run.publish_timing({})
                (path / 'invocations' / name).write_text(text)
                with self.assertRaises(ChangedInputError):
                    RunDirectory(path, GENERATED, limits=self.LIMITS)
                self.assertFalse((path / 'invocations/started_001.json').exists())   # refused before a new claim

    def test_a1r5_limit_domains_are_validated_at_the_directory_boundary(self):
        bad = [math.nan, math.inf, -math.inf, -1, -0.5, True, '5', None, [1]]
        with tempfile.TemporaryDirectory() as folder:
            for name in receipts_module.DEFAULT_LIMITS:
                values = bad + ([1.5] if name not in ('max_wall_s', 'max_cumulative_wall_s') else [0, 0.0, 1e12])
                values += [0] if name in ('max_checkpoint_bytes', 'max_output_bytes', 'max_invocations') else []
                for value in values:
                    with self.subTest(name=name, value=value):
                        with self.assertRaises(ValueError):
                            RunDirectory(Path(folder) / 'run', GENERATED, limits={name: value})
            self.assertFalse((Path(folder) / 'run').exists())           # refused before anything is created
            with self.assertRaisesRegex(ValueError, 'Unknown run limits'):
                RunDirectory(Path(folder) / 'run', GENERATED, limits={'max_bytes': 1})


class Fixtures:
    """One generated producer-shaped world per layout, shared by the tests that only read it."""
    _made = {}

    @classmethod
    def get(cls, per_group=1, protected=3):
        key = (per_group, protected)
        if key not in cls._made:
            folder = tempfile.TemporaryDirectory(prefix='city_fixture_')
            world = World(seed=5, places_per_city=24, protected=protected)
            fixture = write_fixture(world, Path(folder.name) / 'source', images_per_row_group=per_group)
            contract = Contract(fixture['header'])
            rows = sorted(r['global_index'] for r in contract.images.values() if r['role'] == 'development')
            cls._made[key] = SimpleNamespace(folder=folder, world=world, contract=contract, rows=rows, **fixture)
        return cls._made[key]

    @staticmethod
    def source(fx, kind=GeneratedShardSource, **limits):
        lineage, sha, _ = plan(fx.graph_root, fx.bank_root, fx.shards, Limits(**limits), expect_fixture=True)
        return kind(fx.graph_root, fx.bank_root, lineage, sha, admitted_rows=fx.rows)

    @staticmethod
    def admission(fx, source):
        binding = source.binding()
        data, sha = fx.world.approval(fx.contract, ('development',), source={
            k: binding[k] for k in ('generation', 'catalogue_sha256', 'dictionary_sha256', 'dictionary_size')})
        return Approval(data, sha).admit(fx.contract, binding, ('development',))


def copied_fixture(fx, folder):
    """A private writable copy of a shared fixture, for tests that damage files."""
    import shutil
    target = Path(folder) / 'source'
    shutil.copytree(fx.graph_root.parent, target)
    return SimpleNamespace(world=fx.world, contract=fx.contract, rows=fx.rows, shards=fx.shards,
                           graph_root=target / fx.graph_root.name, bank_root=target / fx.bank_root.name)


class BoundedShardReaderTests(unittest.TestCase):
    def row(self, fx, role='development', position=0):
        return dict([r for r in fx.contract.images.values() if r['role'] == role][position])

    def test_a1r5_plan_is_metadata_only_deterministic_and_names_the_whole_lineage(self):
        fx = Fixtures.get()
        lineage, sha, _ = plan(fx.graph_root, fx.bank_root, fx.shards, expect_fixture=True)
        again, sha_again, _ = plan(fx.graph_root, fx.bank_root, fx.shards, expect_fixture=True)
        self.assertEqual((sha, lineage), (sha_again, again))
        self.assertEqual((lineage['plan_cost']['hash_bytes'], lineage['plan_cost']['materialised_bytes']), (0, 0))
        self.assertTrue(lineage['generated_fixture'])
        total = sum((fx.graph_root / c['path']).stat().st_size for s in lineage['shards'].values()
                    for c in s['containers'].values())
        self.assertLess(lineage['plan_cost']['metadata_bytes'], total)     # footers and headers, not the files
        for stem, shard in lineage['shards'].items():
            self.assertEqual(set(shard['containers']), {'sidecar', 'store', 'scenes', 'nodes', 'edges', 'relations'})
            self.assertEqual(shard['part_atoms']['opened'], False)
            self.assertEqual(shard['containers']['store']['members_not_read'], ['cell_depth', 'labels'])
            for container in shard['containers'].values():
                self.assertRegex(container['sha256_committed'], '^[0-9a-f]{64}$')
                self.assertEqual(len(container['identity']), 5)
        bank = sum(c['bytes'] for c in lineage['bank']['containers'].values())
        self.assertEqual(lineage['ceilings']['hash_bytes'], total + bank)  # known before anything is hashed
        self.assertEqual(lineage['ceilings']['containers'], 6 * len(fx.shards) + 3)

    def test_a1r5_reader_matches_the_in_memory_stand_in_and_keeps_stored_precision(self):
        fx = Fixtures.get()
        with Fixtures.source(fx) as source:
            row = self.row(fx)
            metadata = source.metadata_for(row)
            self.assertEqual((source.accounting['hash_bytes'] > 0, source.accounting['store_rows_read']), (True, 0))
            payload = source.read(metadata, ('region_sparse', 'graph'))
            arrays, expected = payload['region_sparse']['arrays'], fx.world.reader.content(row['image_uid'])
            self.assertEqual((arrays['indices'].dtype, arrays['values'].dtype), (np.dtype('<u2'), np.dtype('<f2')))
            self.assertEqual(arrays['values'].tobytes(), expected['values'].tobytes())      # bit-identical float16
            self.assertEqual(arrays['indices'].tolist(), expected['indices'].tolist())
            self.assertEqual(arrays['indptr'].tolist(), expected['indptr'].tolist())
            self.assertEqual(payload['graph']['arrays']['retained']['values'],
                             fx.world.reader.cells(row['image_uid'])[1].tolist())
            self.assertEqual([len(payload['graph'][k]) for k in ('nodes', 'edges', 'relations')], [32, 112, 672])
            expected_nodes = {(n['layer'], n['heap_id']): n for n in fx.world.reader.spatial(row['image_uid'])['nodes']}
            for node in payload['graph']['nodes']:
                for key, value in expected_nodes[node['layer'], node['heap_id']].items():
                    self.assertEqual(node[key], value)                                     # float64 round trip
            self.assertEqual(source.accounting['rows_decoded_not_requested'], 0)
            self.assertEqual(source.accounting['store_rows_read'], 1)

    def test_a1r5_complete_run_equals_the_stand_in_run_with_separated_counters(self):
        fx = Fixtures.get()
        roster = Roster(**SMALL)
        with tempfile.TemporaryDirectory() as out, Fixtures.source(fx) as source:
            summary = evaluate.run(source, Fixtures.admission(fx, source), roster, out)
            accounting = dict(source.accounting)
            timing = json.loads((Path(out) / 'timing/invocation_000.json').read_text())
        with tempfile.TemporaryDirectory() as out:
            world = World(seed=5, places_per_city=24, protected=3)
            reference = evaluate.run(world.source(), world.admission(), roster, out)
        self.assertEqual(json.dumps(summary['cities'], sort_keys=True), json.dumps(reference['cities'], sort_keys=True))
        images = accounting['metadata_calls']
        self.assertEqual((accounting['graph_calls'], accounting['region_sparse_calls'], accounting['store_rows_read'],
                          accounting['bank_images_read']), (images,) * 4)
        self.assertEqual(accounting['rows_returned'], images * (1 + 1 + 32 + 112 + 672))
        self.assertEqual(accounting['rows_decoded_not_requested'], 0)
        self.assertEqual(accounting['shards_opened'], len(fx.shards))      # each shard opened and hashed once
        self.assertEqual(accounting['containers_hashed'], source.plan['ceilings']['containers'])
        self.assertEqual(accounting['hash_bytes'], source.plan['ceilings']['hash_bytes'])   # the planned ceiling
        declared = timing['source_operations_declared']
        self.assertEqual((declared['hash_bytes_max'], declared['rows_returned']),
                         (accounting['hash_bytes'], accounting['rows_returned']))
        self.assertGreater(accounting['materialised_bytes'], 0)
        self.assertLessEqual(accounting['max_decoded_bytes'], source.plan['ceilings']['largest_row_group_decoded_bytes'])
        self.assertLessEqual(accounting['decoded_bytes'], accounting['decoded_bytes_charged'])
        self.assertLessEqual(accounting['decoded_bytes_charged'], declared['table_decoded_bytes_max'])
        self.assertLessEqual(accounting['row_groups_decoded'], declared['row_group_decodes_max'])
        self.assertEqual(declared['row_groups_per_lookup_max'], 1)          # one image per row group here

    def test_a1r5_non_admitted_rows_are_refused_before_any_decode(self):
        fx = Fixtures.get(per_group=4)
        protected = self.row(fx, 'protected_outer_test')
        with self.assertRaisesRegex(ProtectedRowError, 'needs the admitted native rows'):
            lineage, sha, _ = plan(fx.graph_root, fx.bank_root, fx.shards, expect_fixture=True)
            GeneratedShardSource(fx.graph_root, fx.bank_root, lineage, sha)
        with Fixtures.source(fx) as source:
            with self.assertRaisesRegex(ProtectedRowError, 'not among the admitted rows'):
                source.metadata_for(protected)
            with self.assertRaisesRegex(ProtectedRowError, 'not among the admitted rows'):
                source.read({**protected}, ('graph',))
            self.assertEqual((source.accounting['row_groups_decoded'], source.accounting['hash_bytes']), (0, 0))
            # a development row that shares its row group with a protected row: the group is not decoded
            mixed = [r for r in fx.contract.images.values() if r['role'] == 'development'
                     and any((r['global_index'] // 4) * 4 + k not in fx.rows for k in range(4))]
            self.assertTrue(mixed)
            with self.assertRaisesRegex(ProtectedRowError, 'may hold rows that are not admitted'):
                source.metadata_for(dict(mixed[0]))
            self.assertEqual(source.accounting['row_groups_decoded'], 0)
        with Fixtures.source(fx, unrequested_decode='count') as source:    # the other, explicitly chosen policy
            metadata = source.metadata_for(dict(mixed[0]))
            source.read(metadata, ('graph',))
            self.assertGreater(source.accounting['rows_decoded_not_requested'], 0)

    def test_a1r5_declared_limits_fail_before_the_operation_they_bound(self):
        fx = Fixtures.get()
        for limits, message in (({'max_container_bytes': 1000}, 'above its bound'),
                                ({'max_row_group_decoded_bytes': 64}, 'above the declared bound'),
                                ({'max_hash_bytes': 4096}, 'above the declared bound'),
                                ({'max_json_bytes': 16}, 'above its bound'),
                                ({'max_variable_cell_bytes': 10_000_000}, 'above the declared bound'),
                                ({'max_images_per_shard': 2}, 'more images'), ({'max_shards': 1}, 'Too many')):
            with self.subTest(limits=limits), self.assertRaisesRegex(ResourceBoundError, message):
                plan(fx.graph_root, fx.bank_root, fx.shards, Limits(**limits), expect_fixture=True)
        for limits in ({'max_shards': 0}, {'max_hash_bytes': math.inf}, {'hash_bank': 1}, {'unknown': 1},
                       {'unrequested_decode': 'ignore'}, {'max_json_bytes': True}):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                Limits(**limits)
        with Fixtures.source(fx, max_image_code_values=10) as source:
            metadata = source.metadata_for(self.row(fx))
            before = source.accounting['materialised_bytes']
            with self.assertRaisesRegex(ResourceBoundError, 'code values'):
                source.read(metadata, ('region_sparse',))
            self.assertEqual(source.accounting['materialised_bytes'] - before, 65 * 8)   # pointers only
        with Fixtures.source(fx, max_materialised_bytes=600) as source:
            with self.assertRaisesRegex(ResourceBoundError, 'materialised byte budget'):
                source.read(source.metadata_for(self.row(fx)), ('graph', 'region_sparse'))
        with Fixtures.source(fx, hash_bank=False) as source:               # optional, and priced in the plan
            source.read(source.metadata_for(self.row(fx)), ('region_sparse',))
            bank = sum(c['bytes'] for c in source.plan['bank']['containers'].values())
            self.assertEqual(source.plan['ceilings']['hash_bytes'] + bank,
                             Fixtures.source(fx).plan['ceilings']['hash_bytes'])

    def test_a1r5_changed_substituted_or_mislabelled_sources_are_refused(self):
        shared = Fixtures.get()
        stem = shared.shards[0]

        def flip(path, offset):
            data = bytearray(path.read_bytes())
            data[offset] ^= 0xFF
            path.write_bytes(bytes(data))
        with tempfile.TemporaryDirectory() as folder:                       # content differs from the receipt
            fx = copied_fixture(shared, folder)
            flip(fx.graph_root / 'graphs' / f'{stem}.nodes.parquet', 40)
            with Fixtures.source(fx) as source:
                with self.assertRaisesRegex(IdentityError, 'does not match the digest its receipt commits'):
                    source.metadata_for(self.row(fx))
                self.assertEqual(source.accounting['rows_returned'], 0)
        with tempfile.TemporaryDirectory() as folder:                       # bank content differs from the scene graph
            fx = copied_fixture(shared, folder)
            flip(fx.bank_root / 'indices_uint16.mmap', 0)
            with Fixtures.source(fx) as source:
                with self.assertRaisesRegex(IdentityError, 'differ from the digest the scene graph commits|Invalid'):
                    source.read(source.metadata_for(self.row(fx)), ('region_sparse',))
        with tempfile.TemporaryDirectory() as folder:                       # replaced after the plan was admitted
            fx = copied_fixture(shared, folder)
            lineage, sha, _ = plan(fx.graph_root, fx.bank_root, fx.shards, expect_fixture=True)
            with self.assertRaisesRegex(IdentityError, 'expected plan digest'):
                GeneratedShardSource(fx.graph_root, fx.bank_root, {**lineage, 'generation': 'other'}, sha,
                                     admitted_rows=fx.rows)
            target = fx.graph_root / 'store' / f'{stem}.npz'
            target.write_bytes(target.read_bytes())                         # same bytes, new generation of the file
            with self.assertRaisesRegex(IdentityError, 'no longer reproduces the planned lineage'):
                GeneratedShardSource(fx.graph_root, fx.bank_root, lineage, sha, admitted_rows=fx.rows)
        with tempfile.TemporaryDirectory() as folder:                       # replaced while the run is open
            fx = copied_fixture(shared, folder)
            with Fixtures.source(fx) as source:
                source.metadata_for(self.row(fx))
                target = fx.graph_root / 'graphs' / f'{fx.shards[-1]}.edges.parquet'
                target.write_bytes(target.read_bytes())
                with self.assertRaisesRegex(IdentityError, 'changed during the run'):
                    source.binding()
        with tempfile.TemporaryDirectory() as folder:                       # fixture and actual are not mixed
            fx = copied_fixture(shared, folder)
            lineage, sha, _ = plan(fx.graph_root, fx.bank_root, fx.shards, expect_fixture=True)
            with self.assertRaisesRegex(IdentityError, 'marker contradicts'):
                BoundedShardSource(fx.graph_root, fx.bank_root, lineage, sha, admitted_rows=fx.rows)
            (fx.graph_root / shards_module.FIXTURE_MARKER).unlink()
            with self.assertRaisesRegex(IdentityError, 'marker contradicts'):
                plan(fx.graph_root, fx.bank_root, fx.shards, expect_fixture=True)
            unmarked, unmarked_sha, _ = plan(fx.graph_root, fx.bank_root, fx.shards)
            self.assertFalse(unmarked['generated_fixture'])
            actual = BoundedShardSource(fx.graph_root, fx.bank_root, unmarked, unmarked_sha, admitted_rows=fx.rows)
            self.assertFalse(contract_module.REAL_ROWS_ENABLED)
            with self.assertRaisesRegex(ProtectedRowError, 'Actual sources are refused'):
                CityStream(actual, Fixtures.admission(shared, Fixtures.source(shared)))
            self.assertEqual((actual.accounting['hash_bytes'], actual.accounting['materialised_bytes']), (0, 0))
            actual.close()

    def test_a1r5_compressed_or_malformed_stores_are_refused_from_their_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            account = shards_module.Account(Limits())
            path = Path(folder) / 'compressed.npz'
            np.savez_compressed(path, global_index=np.arange(4), support=np.zeros((4, 137), np.uint8))
            pinned = shards_module.Pinned(path, account, 1 << 20)
            with self.assertRaisesRegex(IdentityError, 'uncompressed'):
                npz_directory(pinned)
            pinned.close()
            path = Path(folder) / 'objects.npz'
            np.savez(path, global_index=np.array([{'a': 1}], dtype=object))
            pinned = shards_module.Pinned(path, account, 1 << 20)
            with self.assertRaisesRegex(IdentityError, 'Unsafe dtype'):
                npz_directory(pinned)
            self.assertEqual(account['materialised_bytes'], 0)
            with self.assertRaisesRegex(IdentityError, 'Range outside'):
                pinned.read(pinned.size - 1, 2, 'metadata')
            pinned.close()
            link = Path(folder) / 'link.npz'
            link.symlink_to(path)
            with self.assertRaises(OSError):
                shards_module.Pinned(link, account, 1 << 20)

    # ------------------------------------------------------------------ A1r6: R1 repeated row-group decodes
    def interleaved(self, folder):
        """The review's layout: every relation row group holds rows of every image of the shard."""
        import pyarrow.parquet as pq
        fx = write_fixture(World(seed=5, places_per_city=4, protected=0), Path(folder) / 'source')
        stem = fx['shards'][0]
        path = fx['graph_root'] / 'graphs' / f'{stem}.relations.parquet'
        table = pq.read_table(path)
        ids = table['global_index'].to_numpy()
        table = table.take(np.lexsort((ids, np.arange(len(ids)) % 672)))
        pq.write_table(table, path, row_group_size=256, compression='zstd', write_statistics=True)
        receipt_path = fx['graph_root'] / 'graphs' / f'{stem}.receipt.json'
        receipt = json.loads(receipt_path.read_text())
        receipt['relations_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        receipt_path.write_text(json.dumps(receipt, sort_keys=True))
        expected = {int(i): sorted(map(tuple, zip(*(table.filter(table['global_index'].to_numpy() == i)[c].to_pylist()
                                                    for c in ('layer', 'node_middle', 'node_a', 'node_b', 'depth_between')))),
                                   key=lambda t: t[:4]) for i in set(ids.tolist())}
        return fx, stem, [r['global_index'] for r in fx['header']['images']], expected

    def test_a1r6_r1_repeated_row_group_decodes_are_priced_for_any_traversal_and_budgeted(self):
        with tempfile.TemporaryDirectory() as folder:
            fx, stem, admitted, expected = self.interleaved(folder)
            lineage, sha, _ = plan(fx['graph_root'], fx['bank_root'], [stem], expect_fixture=True)
            groups = lineage['shards'][stem]['containers']['relations']['table']['row_groups']
            self.assertEqual((len(admitted), len(groups)), (16, 42))
            once = lineage['ceilings']['table_decoded_bytes_each_row_group_once']
            self.assertNotIn('table_decoded_bytes_all_row_groups', lineage['ceilings'])   # no longer called a maximum
            with GeneratedShardSource(fx['graph_root'], fx['bank_root'], lineage, sha, admitted_rows=admitted) as source:
                declared = source.source_operations(len(admitted))
                self.assertEqual(declared['row_groups_per_lookup_max'], 42)
                relation_ceiling = len(admitted) * sum(g['decoded_bytes'] for g in groups)
                self.assertGreaterEqual(declared['table_decoded_bytes_max'], relation_ceiling)
                self.assertGreater(declared['table_decoded_bytes_max'], once)
                source._session(stem)
                returned = 0
                for index in sorted(admitted, reverse=True):                # the evaluator's array_row order
                    rows = source._rows('relations', index)
                    returned += len(rows)
                    got = sorted(((r['layer'], r['node_middle'], r['node_a'], r['node_b'], r['depth_between'])
                                  for r in rows), key=lambda t: t[:4])
                    self.assertEqual(got, expected[index])                  # every row, unchanged values
                accounting = dict(source.accounting)
                self.assertEqual((returned, accounting['row_groups_decoded']), (16 * 672, 16 * 42))
                self.assertGreater(accounting['decoded_bytes'], once)        # what the review observed
                self.assertLessEqual(accounting['decoded_bytes'], accounting['decoded_bytes_charged'])
                self.assertLessEqual(accounting['decoded_bytes_charged'], relation_ceiling)
                self.assertLessEqual(accounting['decoded_bytes'], declared['table_decoded_bytes_max'])
                self.assertLessEqual(accounting['row_groups_decoded'], declared['row_group_decodes_max'])
                # lookups beyond one per row and table are outside the priced traversal: the budget stops them
                with self.assertRaisesRegex(ResourceBoundError, 'decode budget'):
                    for _ in range(100):
                        for index in admitted:
                            source._rows('relations', index)
                self.assertLessEqual(source.accounting['decoded_bytes_charged'], declared['table_decoded_bytes_max'])
            # the same layout against a declared total it cannot meet: refused before any hash or read
            small, small_sha, _ = plan(fx['graph_root'], fx['bank_root'], [stem],
                                       Limits(max_table_decoded_bytes_total=once), expect_fixture=True)
            with self.assertRaisesRegex(ResourceBoundError, r'may decode \d+ bytes of row groups \(\d+ decodes, up to 42'):
                GeneratedShardSource(fx['graph_root'], fx['bank_root'], small, small_sha, admitted_rows=admitted)
            # a complete run over the interleaved layout still gives every row and stays inside the declaration
            contract = Contract(fx['header'])
            world = World(seed=5, places_per_city=4, protected=0)
            with GeneratedShardSource(fx['graph_root'], fx['bank_root'], lineage, sha, admitted_rows=admitted) as source:
                stream = CityStream(source, Fixtures.admission(SimpleNamespace(world=world, contract=contract), source),
                                    batch_rows=4)
                uids = sorted(contract.images, key=lambda u: -contract.images[u]['global_index'])
                seen = sum(len(batch) for batch in stream.batches(uids))
                self.assertEqual(seen, 16)
                self.assertLessEqual(source.accounting['decoded_bytes'], source.accounting['decoded_bytes_charged'])
                self.assertLessEqual(source.accounting['decoded_bytes_charged'],
                                     source.source_operations(16)['table_decoded_bytes_max'])
                self.assertEqual(source.accounting['rows_returned'], 16 * (1 + 1 + 32 + 112 + 672))

    def test_a1r5_reader_imports_no_historical_reader_and_calls_no_unbounded_one(self):
        source = (Path(__file__).parent / 'shards.py').read_text()
        imported = {node.module or '' for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)}
        imported |= {a.name for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Import) for a in node.names}
        self.assertFalse([m for m in imported if 'representation_catalog' in m or 'graph_pipeline' in m
                          or m in ('sqlite3', 'torch')])
        names = {n.attr for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Attribute)}
        self.assertFalse(names & {'read_table', 'to_table', 'memmap', 'load', 'read_bytes', 'read_text'})


class SupervisionTests(unittest.TestCase):
    QUICK = dict(SMALL)

    def job(self, folder, **keywords):
        world = World(seed=5, places_per_city=24, protected=3)
        return write_job(world, Path(folder), roster=self.QUICK, **keywords)

    def records(self, folder, attempt):
        base = Path(folder) / 'operation/supervision'
        return (json.loads((base / f'attempt_{attempt:03d}.json').read_text()),
                json.loads((base / f'closure_{attempt:03d}.json').read_text()),
                (base / f'attempt_{attempt:03d}.json').read_bytes())

    def test_a1r5_supervised_run_interruption_replay_and_complete_durable_cost(self):
        with tempfile.TemporaryDirectory() as folder:
            job, sha = self.job(folder)
            base = Path(folder) / 'operation'
            # attempt 0: killed from outside at its wall deadline, in the middle of the run
            killed = supervise(job, sha, overrides={'max_attempt_wall_s': 2.2, 'closure_reserve_s': 0.4})
            self.assertEqual((killed['state'], killed['exit_code']), ('killed_wall', -9))
            self.assertLessEqual(killed['charged_wall_s'], killed['claim_wall_s'])
            self.assertIsNone(killed['worker_report'])                  # the worker had no chance to say anything
            self.assertGreater(killed['worker_kernel_accounting']['user_cpu_s'], 0)   # the kernel still accounts
            self.assertTrue((base / 'run/invocations/started_000.json').exists())
            self.assertFalse((base / 'run/invocations/finished_000.json').exists())   # charged its claim
            self.assertFalse((base / 'run/summary/summary.json').exists())
            # attempt 1: finite replay from the completed checkpoints
            done = supervise(job, sha)
            self.assertEqual((done['state'], done['exit_code'], done['attempt']), ('completed', 0, 1))
            self.assertEqual(done['prior_charged_wall_s'], killed['closure']['entry_to_attempt_record_durable_s'])
            self.assertGreaterEqual(done['prior_charged_wall_s'], killed['charged_wall_s'])   # the durable total
            report = done['worker_report']
            self.assertEqual(report['code_origin'], 'verified bundle')
            self.assertEqual(report['code'], done['code']['files'])     # executed bytes are the bundled bytes
            self.assertEqual(report['code'], supervisor_module.code_bundle()[2])
            receipt = json.loads((base / 'run/run_receipt.json').read_text())
            self.assertIn(done['code']['files']['shards.py'], json.dumps(receipt))
            stages = report['stages']['stages']
            self.assertGreater(stages['publication']['wall_s'], 0)
            self.assertGreater(stages['closure']['wall_s'], 0)          # absent from the run directory's own file
            own = json.loads((base / 'run/timing/invocation_001.json').read_text())
            self.assertNotIn('closure', own['stages'])
            self.assertEqual(report['source_accounting']['rows_decoded_not_requested'], 0)
            self.assertGreaterEqual(report['source_accounting']['plan_metadata_bytes'], 1)
            kernel = done['worker_kernel_accounting']
            self.assertGreater(kernel['peak_rss_bytes'], 0)
            self.assertLessEqual(kernel['peak_rss_bytes'], done['profile']['max_worker_rss_bytes'])
            self.assertGreaterEqual(done['charged_wall_s'], done['supervisor_phases_s']['launch_to_reaped_s'])
            self.assertEqual(done['profile']['resource_evidence'], 'generated test limits; not actual resource evidence')
            record, closure, raw = self.records(folder, 1)
            returned = {k: v for k, v in done.items() if k not in ('closure', 'recorded_state')}
            self.assertEqual(record, json.loads(json.dumps(returned)))
            self.assertEqual((closure, done['recorded_state']), (json.loads(json.dumps(done['closure'])), 'completed'))
            self.assertEqual(set(record), supervisor_module.ATTEMPT_FIELDS)
            self.assertEqual(set(closure), supervisor_module.CLOSURE_FIELDS)
            self.assertEqual(closure['final_state'], 'completed')
            self.assertGreaterEqual(closure['entry_to_attempt_record_durable_s'],
                                    done['charged_wall_s'] + closure['attempt_record_write_s'] - 1e-6)
            self.assertEqual(closure['attempt_record_sha256'], hashlib.sha256(raw).hexdigest())
            self.assertGreater(closure['attempt_record_write_s'], 0)
            self.assertEqual(done['summary_file_sha256'],
                             hashlib.sha256((base / 'run/summary/summary.json').read_bytes()).hexdigest())
            # the interrupted and replayed operation gives the result of an uninterrupted in-memory run
            with tempfile.TemporaryDirectory() as out:
                world = World(seed=5, places_per_city=24, protected=3)
                reference = evaluate.run(world.source(), world.admission(), Roster(**self.QUICK), out)
            summary = json.loads((base / 'run/summary/summary.json').read_text())
            summary = summary.get('value', summary)
            self.assertEqual(json.dumps(summary['cities'], sort_keys=True),
                             json.dumps(reference['cities'], sort_keys=True))
            # attempt 2: a verifying replay reads no payload and reproduces the summary bytes
            again = supervise(job, sha)
            self.assertEqual((again['state'], again['summary_file_sha256']), ('completed', done['summary_file_sha256']))
            self.assertEqual(again['worker_report']['source_accounting']['graph_calls'], 0)
            self.assertAlmostEqual(again['prior_charged_wall_s'], done['closure']['cumulative_durable_wall_s'])
            # the ledger is finite in attempts and in cumulative time
            with self.assertRaisesRegex(ResourceBoundError, 'Attempt limit of 3'):
                supervise(job, sha, overrides={'max_attempts': 3})
            spent = again['closure']['cumulative_durable_wall_s']
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):
                supervise(job, sha, overrides={'max_cumulative_wall_s': spent + 1.0})
            self.assertFalse((base / 'supervision/claim_003.json').exists())   # refusals charge nothing
            # one supervisor at a time
            lock = os.open(base / 'supervision', os.O_RDONLY)
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ResourceBoundError, 'Another supervisor'):
                supervise(job, sha)
            os.close(lock)
            # retained supervision records are validated like the run directory's
            target = base / 'supervision/attempt_002.json'
            good = target.read_text()
            for text in (good.replace('"charged_wall_s": ', '"charged_wall_s": -'),
                         good.replace(f'"charged_wall_s": {again["charged_wall_s"]!r}', '"charged_wall_s": NaN'),
                         good.replace('"attempt": 2', '"attempt": 7'), 'not json'):
                self.assertNotEqual(text, good)
                target.write_text(text)
                with self.assertRaises(ChangedInputError):
                    supervise(job, sha)
            target.write_text(good)
            (base / 'supervision/stray.txt').write_text('x')
            with self.assertRaisesRegex(ChangedInputError, 'unexpected records'):
                supervise(job, sha)
            self.assertFalse((base / 'supervision/claim_003.json').exists())

    def test_a1r5_kernel_limits_stop_a_worker_and_the_attempt_is_still_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            job, sha = self.job(folder)
            record = supervise(job, sha, overrides={'max_worker_address_space_bytes': 160 << 20})
            self.assertEqual(record['state'], 'worker_failed')
            self.assertNotEqual(record['exit_code'], 0)
            self.assertIsNone(record['summary_file_sha256'])
            self.assertTrue((Path(folder) / 'operation/supervision/closure_000.json').exists())
            self.assertEqual(record['worker_report'] is None or record['worker_report']['state'] == 'failed', True)

    def test_a1r5_changed_documents_and_code_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            job, sha = self.job(folder)
            with self.assertRaises(ChangedInputError):
                supervise(job, '0' * 64)
            self.assertFalse((Path(folder) / 'operation').exists())
            approval = Path(folder) / 'approval.json'
            approval.write_bytes(approval.read_bytes() + b' ')
            record = supervise(job, sha)                                 # the worker refuses, the attempt is recorded
            self.assertEqual((record['state'], record['exit_code']), ('worker_failed', 3))
            self.assertEqual(record['worker_report']['source_accounting'] if 'source_accounting' in
                             record['worker_report'] else None, None)   # refused before the source was built
            self.assertFalse((Path(folder) / 'operation/run').exists())
        import subprocess
        with tempfile.TemporaryFile() as bundle:                         # a bundle that is not the digest it claims
            bundle.write(supervisor_module.code_bundle()[0] + b' ')
            bundle.seek(0)
            result = subprocess.run([sys.executable, '-I', '-B', '-c', supervisor_module.BOOTSTRAP,
                                     str(bundle.fileno()), supervisor_module.code_bundle()[1]],
                                    pass_fds=(bundle.fileno(),), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('differs from its digest', result.stderr)

    def test_a1r5_actual_jobs_are_closed_and_purpose_admission_is_separate_from_fixture_class(self):
        with tempfile.TemporaryDirectory() as folder:
            job, _ = self.job(folder)
            good = json.loads(job.read_text())
        validate_job(dict(good))
        nowhere = {**good, 'graph_root': '/nonexistent/a', 'bank_root': '/nonexistent/b'}
        for change in ({'kind': 'actual'}, {'kind': 'actual', 'profile': 'actual_admission'},
                       {'purpose_admission': {'purpose': 'anything'}},
                       {'kind': 'actual', 'purpose_admission': {'purpose': 'anything'}}):
            with self.subTest(change=change), self.assertRaisesRegex(PermissionError, 'closed in this package'):
                validate_job({**nowhere, **change})
        self.assertFalse(supervisor_module.ACTUAL_ADMISSION['open'])
        for change, error in (({'roles': ['protected_outer_test']}, PermissionError),
                              ({'roles': ['development', 'protected_outer_test']}, PermissionError),
                              ({'profile': 'actual_admission'}, ValueError), ({'extra': 1}, ValueError),
                              ({'run_root': 'relative'}, ValueError), ({'roster': {'state': 'frozen'}}, ValueError),
                              ({'roster': {'layers': [12]}}, ValueError), ({'schema': 'x'}, ValueError)):
            with self.subTest(change=change), self.assertRaises(error):
                validate_job({**good, **change})

    # ------------------------------------------------------------------ A1r6: S1 ledger schemas and links
    JOB, CODE = 'a' * 64, 'b' * 64

    def triple(self, attempt=0, prior=0.0, grant=10.0, charged=1.0, durable=1.25, state='completed'):
        """Exact claim, end and closure records of one attempt, as bytes."""
        schema = supervisor_module.ATTEMPT_SCHEMA
        claim = {'schema': schema, 'attempt': attempt, 'claim_wall_s': grant, 'supervisor_pid': 7,
                 'job_sha256': self.JOB, 'code_bundle_sha256': self.CODE, 'prior_charged_wall_s': prior}
        end = dict.fromkeys(supervisor_module.ATTEMPT_FIELDS)
        end.update(schema=schema, attempt=attempt, state=state, charged_wall_s=charged, claim_wall_s=grant,
                   prior_charged_wall_s=prior, cumulative_charged_wall_s=prior + charged, job_sha256=self.JOB,
                   code={'bundle_sha256': self.CODE}, exit_code=0 if state == 'completed' else -9,
                   summary_file_sha256='c' * 64 if state == 'completed' else None)
        raw = json.dumps(end, sort_keys=True).encode()
        closure = {'schema': schema, 'attempt': attempt, 'attempt_record_sha256': hashlib.sha256(raw).hexdigest(),
                   'attempt_record_bytes': len(raw), 'attempt_record_write_s': 0.2,
                   'entry_to_attempt_record_durable_s': durable, 'claim_wall_s': grant, 'recorded_state': state,
                   'final_state': 'overrun' if durable > grant else state, 'prior_charged_wall_s': prior,
                   'cumulative_durable_wall_s': prior + durable, 'unmeasured_residual': 'closure write'}
        return claim, end, closure

    def put(self, folder, attempt, claim=None, end=None, closure=None):
        for kind, body in (('claim', claim), ('attempt', end), ('closure', closure)):
            if body is not None:
                data = body if isinstance(body, (bytes, str)) else json.dumps(body, sort_keys=True)
                (Path(folder) / f'{kind}_{attempt:03d}.json').write_bytes(data if isinstance(data, bytes) else data.encode())

    def reclose(self, end, closure):
        raw = json.dumps(end, sort_keys=True).encode()
        return {**closure, 'attempt_record_sha256': hashlib.sha256(raw).hexdigest(), 'attempt_record_bytes': len(raw)}

    def book(self, folder, profile):
        return supervisor_module.ledger(folder, profile, self.JOB, self.CODE)

    def test_a1r6_s1_charges_follow_the_durable_total_and_interrupted_attempts_stay_conservative(self):
        profile = validate_profile('generated_engineering', {'max_cumulative_wall_s': 100.0, 'max_attempts': 3})
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.book(folder, profile), (0, 0.0))
            claim, end, closure = self.triple(grant=60.0, charged=7.5, durable=9.0)
            self.put(folder, 0, claim)
            (Path(folder) / '.claim_001.json.5.tmp').write_text('partial')
            self.assertEqual(self.book(folder, profile), (1, 60.0))            # no end record: the grant
            self.put(folder, 0, end=end)
            self.assertEqual(self.book(folder, profile), (1, 60.0))            # end without closure: still the grant
            self.put(folder, 0, closure=closure)
            self.assertEqual(self.book(folder, profile), (1, 9.0))             # closed: durable total, not 7.5
            second = self.triple(attempt=1, prior=9.0, grant=91.0, charged=95.0, durable=96.0, state='overrun')
            self.put(folder, 1, second[0], second[1])
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):
                self.book(folder, profile)                                     # max(grant 91, charged 95) + 9 > 100
        with tempfile.TemporaryDirectory() as folder:                          # the three-attempt chain adds up
            total = 0.0
            for attempt in range(2):
                self.put(folder, attempt, *self.triple(attempt=attempt, prior=total, durable=1.25))
                total += 1.25
            self.assertEqual(self.book(folder, profile), (2, 2.5))
            self.put(folder, 2, *self.triple(attempt=2, prior=2.5))
            with self.assertRaisesRegex(ResourceBoundError, 'Attempt limit of 3'):
                self.book(folder, profile)

    def test_a1r6_s1_every_retained_record_is_exact_and_agrees_with_its_neighbours(self):
        profile = validate_profile('generated_engineering', {'max_attempt_wall_s': 10.0, 'max_cumulative_wall_s': 10.0,
                                                             'closure_reserve_s': 1.0})
        schema = supervisor_module.ATTEMPT_SCHEMA
        claim, end, closure = self.triple()
        with tempfile.TemporaryDirectory() as folder:                          # the valid triple is accepted
            self.put(folder, 0, claim, end, closure)
            self.assertEqual(self.book(folder, profile), (1, 1.25))
            with self.assertRaises(ChangedInputError):                         # by another job or code: refused
                supervisor_module.ledger(folder, profile, 'd' * 64, self.CODE)
            with self.assertRaises(ChangedInputError):
                supervisor_module.ledger(folder, profile, self.JOB, 'd' * 64)
        minimal = lambda **fields: {'schema': schema, 'attempt': 0, **fields}
        cases = {     # the four records of the independent A1r5 review, verbatim shapes
            'review_minimal_foreign_state': (minimal(claim_wall_s=10.0), minimal(charged_wall_s=0.0, state='foreign'), None),
            'review_closure_elapsed_12': (minimal(claim_wall_s=10.0), minimal(charged_wall_s=1.0, state='completed'),
                                          minimal(entry_to_attempt_record_durable_s=12.0)),
            'review_end_without_closure': (minimal(claim_wall_s=10.0), minimal(charged_wall_s=1.0, state='completed'), None),
            'review_foreign_job_claim': (minimal(claim_wall_s=10.0, job_sha256='0' * 64, code_bundle_sha256='0' * 64),
                                         minimal(charged_wall_s=1.0, state='completed'), None)}

        def with_end(**change):
            changed = {**end, **change}
            return claim, changed, self.reclose(changed, closure)
        cases.update({
            'exact_foreign_state': with_end(state='foreign'),
            # the same defects with every neighbouring record made to agree, so only the named rule can refuse
            'foreign_state_agreed_by_closure': (claim, {**end, 'state': 'foreign'}, self.reclose(
                {**end, 'state': 'foreign'}, {**closure, 'recorded_state': 'foreign', 'final_state': 'foreign'})),
            'foreign_state_without_closure': (claim, {**end, 'state': 'foreign'}, None),
            'prior_charge_agreed_by_all_three_but_no_earlier_attempt': self.triple(prior=3.0),
            'charge_above_grant_called_completed_agreed_by_closure': self.triple(charged=11.0, durable=12.0),
            'charge_above_grant_called_completed_without_closure': self.triple(charged=11.0, durable=12.0)[:2] + (None,),
            'exact_foreign_job_claim': ({**claim, 'job_sha256': '0' * 64}, end, closure),
            'exact_foreign_code_claim': ({**claim, 'code_bundle_sha256': '0' * 64}, end, closure),
            'claim_extra_field': ({**claim, 'extra': 1}, end, closure),
            'claim_missing_field': ({k: v for k, v in claim.items() if k != 'supervisor_pid'}, end, closure),
            'claim_bad_pid': ({**claim, 'supervisor_pid': True}, end, closure),
            'claim_prior_not_zero': ({**claim, 'prior_charged_wall_s': 3.0}, end, closure),
            'claim_grant_negative': ({**claim, 'claim_wall_s': -1.0}, end, closure),
            'claim_grant_nan': (json.dumps(claim).replace('"claim_wall_s": 10.0', '"claim_wall_s": NaN'), end, closure),
            'end_extra_field': with_end(extra=1),
            'end_missing_field': (claim, {k: v for k, v in end.items() if k != 'sampled'}, closure),
            'end_other_job': with_end(job_sha256='0' * 64),
            'end_other_code': with_end(code={'bundle_sha256': '0' * 64}),
            'end_other_grant': with_end(claim_wall_s=11.0),
            'end_other_prior': with_end(prior_charged_wall_s=0.5),
            'end_cumulative_wrong': with_end(cumulative_charged_wall_s=0.0),
            'end_negative_charge': with_end(charged_wall_s=-1.0, cumulative_charged_wall_s=-1.0),
            'end_completed_without_summary': with_end(summary_file_sha256=None),
            'end_completed_nonzero_exit': with_end(exit_code=3),
            'end_charge_above_grant_not_overrun': with_end(charged_wall_s=11.0, cumulative_charged_wall_s=11.0),
            'end_exit_code_text': with_end(exit_code='0'),
            'closure_other_digest': (claim, end, {**closure, 'attempt_record_sha256': '0' * 64}),
            'closure_other_length': (claim, end, {**closure, 'attempt_record_bytes': 1}),
            'closure_durable_below_charge': (claim, end, {**closure, 'entry_to_attempt_record_durable_s': 0.5,
                                                         'cumulative_durable_wall_s': 0.5}),
            'closure_durable_nan': (claim, end, json.dumps(closure).replace('1.25', 'NaN')),
            'closure_write_above_durable': (claim, end, {**closure, 'attempt_record_write_s': 5.0}),
            # A1r7: each part fits on its own (1.0 <= 1.1 and 0.2 <= 1.1) but their sum, 1.2 s, does not
            'closure_durable_below_prewrite_plus_write': (claim, end, {**closure, 'entry_to_attempt_record_durable_s': 1.1,
                                                                      'cumulative_durable_wall_s': 1.1}),
            'closure_durable_short_by_two_microseconds': (claim, end, {
                **closure, 'entry_to_attempt_record_durable_s': 1.2 - 2e-6, 'cumulative_durable_wall_s': 1.2 - 2e-6}),
            'closure_write_inflated_past_the_total': (claim, end, {**closure, 'attempt_record_write_s': 0.26}),
            'closure_cumulative_wrong': (claim, end, {**closure, 'cumulative_durable_wall_s': 0.0}),
            'closure_final_state_hides_overrun': (claim, end, {**closure, 'entry_to_attempt_record_durable_s': 12.0,
                                                              'cumulative_durable_wall_s': 12.0}),
            'closure_final_state_foreign': (claim, end, {**closure, 'final_state': 'foreign'}),
            'closure_recorded_state_differs': (claim, end, {**closure, 'recorded_state': 'killed_wall'}),
            'closure_other_grant': (claim, end, {**closure, 'claim_wall_s': 9.0}),
            'closure_extra_field': (claim, end, {**closure, 'extra': 1}),
            'closure_wrong_attempt': (claim, end, {**closure, 'attempt': 1}),
            'closure_without_end': (claim, None, closure),
            'end_edited_after_closure': (claim, json.dumps(end, sort_keys=True) + ' ', closure)})
        for label, records in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as folder:
                self.put(folder, 0, *records)
                with self.assertRaises(ChangedInputError):
                    self.book(folder, profile)
        # A1r7 boundary: a total equal to the sum of its parts, or short by less than the stated tolerance
        # (double rounding of clock differences), is consistent and is charged as recorded
        self.assertEqual(supervisor_module.COMPONENT_TOLERANCE_S, 1e-6)
        for durable in (1.0 + 0.2, 1.2 - 5e-7, 1.2 + 1e-9, 1.25):
            with self.subTest(durable=durable), tempfile.TemporaryDirectory() as folder:
                self.put(folder, 0, claim, end, {**closure, 'entry_to_attempt_record_durable_s': durable,
                                                 'cumulative_durable_wall_s': durable})
                self.assertEqual(self.book(folder, profile), (1, durable))
        # the review's closure and missing-closure situations in the exact shapes are charged, not ignored
        with tempfile.TemporaryDirectory() as folder:
            self.put(folder, 0, *self.triple(charged=1.0, durable=12.0))       # 12 s durable against a 10 s cap
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):
                self.book(folder, profile)
        with tempfile.TemporaryDirectory() as folder:
            self.put(folder, 0, claim, end)                                    # charged 1 s, grant 10 s, no closure
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):
                self.book(folder, profile)

    # ------------------------------------------------------------------ A1r6: S2 durable total decides
    def test_a1r6_s2_a_slow_end_record_write_is_charged_and_decides_the_overrun(self):
        import time
        overrides = {'max_attempt_wall_s': .8, 'max_cumulative_wall_s': 1.5, 'closure_reserve_s': .2,
                     'sample_interval_s': .01}                                   # the review's unchanged profile
        with tempfile.TemporaryDirectory() as folder:
            job, sha = self.job(folder)
            original = supervisor_module._write_exclusive

            def delayed(target, name, data):
                if name.startswith('attempt_'):
                    time.sleep(1.2)
                return original(target, name, data)
            with patch.object(supervisor_module, '_write_exclusive', delayed):
                done = supervise(job, sha, overrides=overrides)
            base = Path(folder) / 'operation/supervision'
            closure = json.loads((base / 'closure_000.json').read_text())
            durable = closure['entry_to_attempt_record_durable_s']
            self.assertLess(done['charged_wall_s'], done['claim_wall_s'])       # measured before the write
            self.assertGreater(durable, done['claim_wall_s'])                   # the durable total is over
            self.assertGreaterEqual(durable, done['charged_wall_s'] + 1.2)
            self.assertEqual((done['state'], closure['final_state'], closure['recorded_state']),
                             ('overrun', 'overrun', done['recorded_state']))
            self.assertNotEqual(done['recorded_state'], 'overrun')
            self.assertEqual(closure['cumulative_durable_wall_s'], durable)
            profile = validate_profile('generated_engineering', overrides)
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):      # durable 1.8 s > 1.5 s
                supervisor_module.ledger(base, profile, sha, supervisor_module.code_bundle()[1])
            with self.assertRaisesRegex(ResourceBoundError, 'Cumulative duration'):
                supervise(job, sha, overrides=overrides)
            self.assertFalse((base / 'claim_001.json').exists())
            # A1r7, on these real retained records: the review's alteration. Only the closure's durable and
            # cumulative totals are lowered to 1.25 s, under the 1.5 s cap; digest, shapes and states still agree.
            self.assertGreaterEqual(durable + supervisor_module.COMPONENT_TOLERANCE_S,
                                    done['charged_wall_s'] + closure['attempt_record_write_s'])   # original: coherent
            self.assertGreater(done['charged_wall_s'] + closure['attempt_record_write_s'], 1.25)
            original_bytes = (base / 'closure_000.json').read_bytes()
            (base / 'closure_000.json').write_text(json.dumps(
                {**closure, 'entry_to_attempt_record_durable_s': 1.25, 'cumulative_durable_wall_s': 1.25}, sort_keys=True))
            with self.assertRaisesRegex(ChangedInputError, 'does not agree with the end record'):
                supervisor_module.ledger(base, profile, sha, supervisor_module.code_bundle()[1])
            with self.assertRaises(ChangedInputError):
                supervise(job, sha, overrides=overrides)
            self.assertFalse((base / 'claim_001.json').exists())
            (base / 'closure_000.json').write_bytes(original_bytes)
            roomy = validate_profile('generated_engineering', {**overrides, 'max_cumulative_wall_s': 100.0})
            self.assertEqual(supervisor_module.ledger(base, roomy, sha, supervisor_module.code_bundle()[1]),
                             (1, durable))                                       # the replay sees the durable total

    # ------------------------------------------------------------------ A1r6: S3 pinned directory
    def test_a1r6_s3_a_replaced_supervision_directory_is_refused_at_every_stage(self):
        quick = {'max_attempt_wall_s': 30.0, 'closure_reserve_s': .4, 'sample_interval_s': .01}
        for stage, target, expected_original in (
                ('after_entry_checks', 'entry_check', []),                       # the review's reproduction
                ('while_the_worker_runs', '_proc', ['claim_000.json', 'worker_000.log']),
                ('before_the_end_record', '_inventory', ['claim_000.json', 'worker_000.json', 'worker_000.log'])):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                job, sha = self.job(folder)
                base = Path(folder) / 'operation'
                original, moved, state = getattr(supervisor_module, target), base / 'supervision_old', {}

                def replace(*args, **keywords):
                    result = original(*args, **keywords)
                    if not state:
                        state['pid'] = args[0] if target == '_proc' else None
                        (base / 'supervision').rename(moved)
                        (base / 'supervision').mkdir()
                    return result
                with patch.object(supervisor_module, target, replace):
                    with self.assertRaisesRegex(ChangedInputError, 'renamed, replaced or removed'):
                        supervise(job, sha, overrides=quick)
                self.assertEqual(sorted(p.name for p in (base / 'supervision').iterdir()), [])   # nothing landed there
                self.assertEqual(sorted(p.name for p in moved.iterdir()), expected_original)
                if state.get('pid'):
                    self.assertFalse(Path(f"/proc/{state['pid']}").exists())     # the worker was not left running
        with tempfile.TemporaryDirectory() as folder:                            # removed, or a symlink at the path
            job, sha = self.job(folder)
            base = Path(folder) / 'operation'
            (base / 'elsewhere').mkdir(parents=True)
            (base / 'supervision').symlink_to(base / 'elsewhere')
            with self.assertRaises(OSError):
                supervise(job, sha, overrides=quick)
            self.assertEqual(list((base / 'elsewhere').iterdir()), [])
            (base / 'supervision').unlink()
            (base / 'supervision').mkdir()
            pinned = supervisor_module.Supervision(base / 'supervision')
            (base / 'supervision').rmdir()
            for call in (pinned.names, lambda: pinned.read('claim_000.json'), lambda: pinned.write('claim_000.json', b'{}')):
                with self.assertRaises(ChangedInputError):
                    call()
            pinned.close()

    def test_a1r5_profiles_keep_the_actual_floors_and_every_running_bound_is_decided_purely(self):
        gib = 1 << 30
        self.assertEqual(ACTUAL_FLOORS, {'min_volume_free_bytes': 40 * gib, 'min_host_available_running_bytes': 24 * gib,
                                         'min_host_available_entry_bytes': 28 * gib})
        actual = validate_profile('actual_admission')
        self.assertEqual({k: actual[k] for k in ACTUAL_FLOORS}, ACTUAL_FLOORS)
        self.assertIn('unexercised', actual['resource_evidence'])
        for key in ACTUAL_FLOORS:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_profile('actual_admission', {key: ACTUAL_FLOORS[key] - 1})
        raised = validate_profile('actual_admission', {k: v + 20 * gib for k, v in ACTUAL_FLOORS.items()})
        self.assertEqual(raised['min_host_available_entry_bytes'], 48 * gib)             # raising is allowed
        for overrides in ({'max_attempts': 0}, {'max_attempt_wall_s': math.nan}, {'max_attempt_wall_s': math.inf},
                          {'max_cpu_s': 1.5}, {'unknown': 1}, {'max_attempts': True}, {'closure_reserve_s': 400.0},
                          {'min_host_available_entry_bytes': gib}, {'sample_interval_s': 0}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_profile('generated_engineering', overrides)
        with self.assertRaises(ValueError):
            validate_profile('production')
        entry_check(actual, 28 * gib, 40 * gib)
        for host, volume in ((28 * gib - 1, 40 * gib), (None, 40 * gib), (28 * gib, 40 * gib - 1)):
            with self.subTest(host=host, volume=volume), self.assertRaises(ResourceBoundError):
                entry_check(actual, host, volume)
        ok = dict(elapsed=1.0, deadline=2.0, rss=gib, host_available=24 * gib, volume_free=40 * gib)
        self.assertIsNone(running_breach(actual, **ok))
        for change, state in (({'elapsed': 2.1}, 'killed_wall'), ({'rss': 8 * gib + 1}, 'killed_rss'),
                              ({'host_available': 24 * gib - 1}, 'killed_host_memory'),
                              ({'volume_free': 40 * gib - 1}, 'killed_volume')):
            self.assertEqual(running_breach(actual, **{**ok, **change}), state)


if __name__ == '__main__':
    unittest.main()
