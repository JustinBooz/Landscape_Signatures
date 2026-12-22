"""Unseen-photo contracts with frozen-model weight loading replaced by tiny fixtures.

These checks exercise real image decoding, operational exterior masking and
identity/cache handling. They do not certify CPU/GPU numerical parity or load
the visual backbone, dictionary, or national fitted state.
"""
from __future__ import annotations
import importlib.util
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse

MODULE = Path(__file__).resolve().parents[1] / 'unseen.py'


def module():
    if not MODULE.is_file():
        raise unittest.SkipTest('Unseen-photo encoder is not yet available')
    spec = importlib.util.spec_from_file_location('independent_unseen_target', MODULE)
    target = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = target
    spec.loader.exec_module(target)
    return target


def image_bytes(array, format='PNG', **kwargs):
    output = io.BytesIO()
    Image.fromarray(array).save(output, format=format, **kwargs)
    return output.getvalue()


def sibling_module(name):
    # Loading code only: no constructor reads live profiles or model weights.
    root = MODULE.parents[2]
    sys.path.insert(0, str(root / 'scripts/one_off'))
    sys.path.insert(0, str(MODULE.parent))
    spec = importlib.util.spec_from_file_location(f'independent_{name}_target', MODULE.with_name(name + '.py'))
    target = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = target
    spec.loader.exec_module(target)
    return target


class UnseenImageContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = module()

    def test_already_canonical_rgb_pixels_are_not_reframed(self):
        array = np.zeros((518, 518, 3), np.uint8)
        array[:, :259, 0] = 237
        array[100:200, 300:400, 1] = 173
        chw, geometry = self.target.crop_image(image_bytes(array))
        np.testing.assert_array_equal(chw, array.transpose(2, 0, 1))
        self.assertEqual(chw.dtype, np.uint8)
        self.assertTrue(chw.flags.c_contiguous)
        self.assertEqual(geometry['crop_box_resized_pixels'], [0, 0, 518, 518])
        self.assertEqual(geometry['lattice'], [8, 8])
        self.assertEqual(geometry['rgb_sha256'], hashlib.sha256(chw.tobytes()).hexdigest())

    def test_pinned_decoder_rejects_runtime_binding_mismatch(self):
        # Decode-only subprocess, no backbone or frozen fitted state. A
        # decoder-library change must fail before producing model pixels.
        binding = dict(self.target.DECODER_BINDING, pillow='not-the-frozen-version')
        with patch.object(self.target, 'DECODER_BINDING', binding):
            with self.assertRaisesRegex(ValueError, 'Pinned national image decoder'):
                self.target.crop_image(image_bytes(np.zeros((40, 40, 3), np.uint8)))

    def test_rectangular_crop_and_exif_follow_declared_historical_geometry(self):
        array = np.zeros((518, 1036, 3), np.uint8)
        array[:, :, 0] = np.arange(1036, dtype=np.uint16)[None, :] % 256
        array[:, :, 1] = np.arange(518, dtype=np.uint16)[:, None] % 256
        exif = Image.Exif()
        exif[274] = 6
        chw, geometry = self.target.crop_image(image_bytes(array, exif=exif))
        np.testing.assert_array_equal(chw, array[:, 259:777].transpose(2, 0, 1))
        self.assertEqual(geometry['exif_orientation'], 6)
        self.assertIs(geometry['exif_transform_applied'], False)
        self.assertIn('orientation_notice', geometry)
        self.assertEqual(geometry['crop_box_original_pixels'], [259., 0., 777., 518.])

    def test_image_byte_pixel_and_frame_limits_precede_inference(self):
        with patch.object(self.target, 'MAX_BYTES', 10):
            with self.assertRaises(ValueError):
                self.target.crop_image(b'x' * 11)
        fake = SimpleNamespace(format='PNG', n_frames=1, size=(40_000_001, 1))
        class Opened:
            def __enter__(self): return fake
            def __exit__(self, *args): pass
        with patch('PIL.Image.open', return_value=Opened()):
            with self.assertRaises(ValueError):
                self.target.crop_image(b'not-decoded')
        frame_a = Image.new('RGB', (4, 4), 'red')
        frame_b = Image.new('RGB', (4, 4), 'blue')
        output = io.BytesIO()
        frame_a.save(output, format='PNG', save_all=True, append_images=[frame_b], duration=100)
        with self.assertRaises(ValueError):
            self.target.crop_image(output.getvalue())
        with self.assertRaises((ValueError, OSError)):
            self.target.crop_image(b'<svg xmlns="http://www.w3.org/2000/svg"><script>bad()</script></svg>')

    def test_extreme_aspect_ratio_cannot_explode_intermediate_resize(self):
        # No large image is constructed. An ordinary input-pixel bound does
        # not protect shortest-edge resizing of a 40,000×1 photograph.
        fake = SimpleNamespace(format='PNG', n_frames=1, size=(40_000, 1), getexif=lambda: {})
        class Opened:
            def __enter__(self): return fake
            def __exit__(self, *args): pass
        import extract_vitl_patch_stream
        with patch('PIL.Image.open', return_value=Opened()), patch.object(extract_vitl_patch_stream, '_decode') as decoder:
            with self.assertRaises(ValueError):
                self.target.crop_image(b'safe-fixture')
            decoder.assert_not_called()

    def roles(self):
        return pd.DataFrame({'atom': np.arange(32768), 'corrected_role': ['landscape-consistent'] * 32768})

    def test_zero_support_has_no_fabricated_profile_and_never_loads_state(self):
        import torch
        code = sparse.csr_matrix((64, 32768), dtype=np.float32)
        with patch('pandas.read_parquet', return_value=self.roles()), patch.object(torch, 'load', side_effect=AssertionError('A zero-support image must not load a state')):
            result = self.target.score_codes(code, np.ones(64, np.float16),
                                             {'roles': {'path': '/unused'}, 'atom_terms': {'path': '/unused', 'digest': 'fixture'}})
        self.assertEqual(result['status'], 'unsupported')
        self.assertEqual(result['n_usable'], 0)
        self.assertEqual(result['usable_bits_hex'], '0000000000000000')
        self.assertNotIn('scores', result)
        self.assertEqual(result['atoms'], [])
        self.assertTrue(all(s == 'invalid' for s in result['support']['cell_status']))

    def test_nonzero_support_is_exact_uint64_and_visual_solve_has_no_geography(self):
        import torch
        from explanatory_axes.multilevel import model as M
        code = sparse.csr_matrix((np.array([2., 3.], np.float32),
                                  (np.array([0, 63]), np.array([0, 0]))), shape=(64, 32768))
        seen = []
        def view_solve(batch, state, gemm):
            self.assertIsNone(batch.coords)
            self.assertEqual(batch.bits.dtype, np.dtype(np.uint64))
            self.assertEqual(int(batch.bits[0]), (1 << 63) | 1)
            self.assertEqual(batch.n_cells.tolist(), [2])
            self.assertEqual(batch.tok_cell.tolist(), [0, 63])
            np.testing.assert_array_equal(batch.val, [1., 1.])
            seen.append(True)
            return torch.tensor([[.25]], dtype=torch.float64)
        with tempfile.TemporaryDirectory(prefix='unseen-solve-fixture-') as directory:
            axes = Path(directory) / 'axes.npz'
            np.savez(axes, scene_V=np.ones((1, 2112)), scene_mean=np.array([.1]))
            thresholds = Path(directory) / 'thresholds.npy'
            np.save(thresholds, np.ones((2, 2, 2112), np.float64))
            atom_terms = Path(directory) / 'atom_terms.json'
            atom_terms.write_text(json.dumps({'atoms': 1, 'records': [{'atom': 0,
                'terms': [{'term': 'guardrail', 'lift': 5.1, 'ci_lo': 2.1, 'ci_hi': 8.2, 'n_fire': 21}]}]}))
            bound = {'roles': {'path': '/unused'}, 'state': {'path': '/no-real-state'},
                     'axes': {'path': str(axes)},
                     'thresholds': {'path': str(thresholds)},
                     'atom_terms': {'path': str(atom_terms), 'digest': 'fixture'}}
            state = SimpleNamespace(D=32768, H=2048, Q=64)
            blob = {'extra': {'trial_hash': self.target.MODEL}, 'state': {}}
            def fake_directions(batch, state, V, mean, score, threshold, usable):
                self.assertEqual(threshold.shape, (2, 2112))
                self.assertEqual(int(usable.sum()), 2)
                return [dict(axis=a, axis_number=a + 1, score=float(score[a]),
                             relative_magnitude=.15, offset=0.,
                             cell_contributions=[.15 if c == 0 else 0. if c == 63 else None for c in range(64)],
                             sum_cells=.15, reconstructed_score=.15, additive_error=0.,
                             support_bits_hex='8000000000000001', n_usable=2)
                        for a in range(8)]
            with patch('pandas.read_parquet', return_value=self.roles()), patch.object(torch, 'load', return_value=blob), patch.object(M, 'state_from_dict', return_value=state), patch.object(M, 'view_solve', side_effect=view_solve), patch.object(self.target, 'build_cell_directions', side_effect=fake_directions):
                result = self.target.score_codes(code, np.ones(64, np.float16), bound)
        self.assertEqual(len(seen), 1)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['n_usable'], 2)
        self.assertEqual(result['usable_bits_hex'], '8000000000000001')
        self.assertTrue(result['low_support'])  # disclosed, not silently excluded
        self.assertEqual(len(result['atoms']), 1)
        self.assertEqual(result['atoms'][0]['id'], 'a0')
        self.assertEqual(result['atoms'][0]['active_cells'], 2)
        self.assertEqual(result['atoms'][0]['activation_sum'], 5.)
        self.assertEqual(result['atoms'][0]['terms'][0]['term'], 'guardrail')
        self.assertEqual([r['cell'] for r in result['atoms'][0]['top_cells']], [63, 0])
        self.assertEqual(len(result['atoms'][0]['cell_activations']), 64)
        self.assertEqual(result['atoms'][0]['cell_activations'][0], 2.)
        self.assertEqual(result['atoms'][0]['cell_activations'][63], 3.)
        self.assertIsNone(result['atoms'][0]['cell_activations'][1])
        self.assertIn('exact 518×518 scored crop', result['atom_source']['cell_grid'])
        np.testing.assert_allclose(result['scores'], np.full(2112, .15))
        self.assertIn('no GPS input', result['score_kind'])
        self.assertEqual(len(result['cell_directions']), 8)
        valid = dict(result, model=self.target.MODEL,
                     provenance={'contract': self.target.CONTRACT})
        self.target.validate_result(valid)
        missing = copy.deepcopy(valid)
        del missing['cell_directions']
        with self.assertRaisesRegex(ValueError, 'lacks required cell directions'):
            self.target.validate_result(missing)
        filled = copy.deepcopy(valid)
        filled['cell_directions'][0]['cell_contributions'][1] = 0.
        with self.assertRaisesRegex(ValueError, 'excluded cell'):
            self.target.validate_result(filled)
        changed = copy.deepcopy(valid)
        changed['cell_directions'][0]['cell_contributions'][0] *= -1
        with self.assertRaisesRegex(ValueError, 'reconciliation'):
            self.target.validate_result(changed)

    def test_atom_payload_uses_only_retained_sparse_codes(self):
        code = sparse.csr_matrix((np.array([.3, .7, .9, 4.], np.float32),
                                  (np.array([0, 8, 63, 27]), np.array([4, 4, 7, 8]))),
                                 shape=(64, 32768))
        usable = np.zeros(64, bool)
        usable[[0, 1, 8, 63]] = True
        with tempfile.TemporaryDirectory(prefix='atom-terms-fixture-') as directory:
            path = Path(directory) / 'terms.json'
            path.write_text(json.dumps({'atoms': 1, 'records': [{'atom': 4,
                'terms': [{'term': 'snow', 'lift': 4., 'ci_lo': 2., 'ci_hi': 6., 'n_fire': 30}]}]}))
            found = self.target.describe_atoms(code, usable, self.roles(), {'path': str(path)})
        self.assertEqual([item['id'] for item in found], ['a4', 'a7'])
        self.assertEqual(found[0]['activation_sum'], 1.)
        self.assertEqual(found[0]['terms'][0]['term'], 'snow')
        self.assertEqual(found[1]['terms_status'], 'not_in_measured_window_panel')
        self.assertNotIn('a8', [item['id'] for item in found])
        self.assertEqual(len(found[0]['cell_activations']), 64)
        self.assertAlmostEqual(found[0]['cell_activations'][0], .3)
        self.assertEqual(found[0]['cell_activations'][1], 0.)
        self.assertAlmostEqual(found[0]['cell_activations'][8], .7)
        self.assertIsNone(found[0]['cell_activations'][27])
        self.assertEqual(found[1]['cell_activations'][63], found[1]['activation_max'])
        bits = sum(1 << int(i) for i in np.flatnonzero(usable))
        result = dict(model=self.target.MODEL, status='complete', scores=[0.] * 2112,
                      support={'n_usable': 4, 'usable_bits_hex': f'{bits:016x}',
                               'cell_status': ['retained' if u else 'unresolved' for u in usable]},
                      n_usable=4, usable_bits_hex=f'{bits:016x}', atoms=found)
        self.target.validate_result(result)
        changed = copy.deepcopy(result)
        changed['atoms'][0]['cell_activations'][27] = 0.
        with self.assertRaisesRegex(ValueError, 'excluded cell'):
            self.target.validate_result(changed)

    def test_cache_identity_depends_on_input_bytes_and_frozen_generation(self):
        # Mock only expensive model work and asset provenance. The real image
        # crop, input hashing, result publication and cache guards still run.
        prov = dict(contract='fixture', model=self.target.MODEL, assets={}, generation='A')
        solved = dict(status='complete', scores=[0.] * 2112,
                      support={'n_usable': 1, 'usable_bits_hex': '0000000000000001',
                               'cell_status': ['retained'] + ['invalid'] * 63},
                      n_usable=1, usable_bits_hex='0000000000000001')
        with tempfile.TemporaryDirectory(prefix='unseen-cache-fixture-') as directory:
            source = Path(directory) / 'input.png'
            target = Path(directory) / 'result'
            source.write_bytes(image_bytes(np.full((518, 518, 3), 73, np.uint8)))
            with patch.object(self.target, 'provenance', side_effect=lambda: dict(prov)), patch.object(self.target, '_rgb_to_codes', return_value=(None, None, {})) as rgb, patch.object(self.target, 'score_codes', side_effect=lambda *args: copy.deepcopy(solved)):
                first = self.target.encode(source, target)
                second = self.target.encode(source, target)
                self.assertFalse(first['cache_hit'])
                self.assertTrue(second['cache_hit'])
                self.assertEqual(first['compatibility'], self.target.COMPATIBILITY)
                self.assertEqual(first['compatibility']['pattern_memberships'], 'provisional')
                self.assertEqual(first['crop']['decoder']['pillow'], self.target.DECODER_BINDING['pillow'])
                self.assertEqual(rgb.call_count, 1)
                source.write_bytes(image_bytes(np.full((518, 518, 3), 74, np.uint8)))
                changed_image = self.target.encode(source, target)
                self.assertNotEqual(first['input_sha256'], changed_image['input_sha256'])
                self.assertEqual(rgb.call_count, 2)
                prov['generation'] = 'B'
                changed_model = self.target.encode(source, target)
                self.assertFalse(changed_model['cache_hit'])
                self.assertEqual(rgb.call_count, 3)
                self.assertIs(changed_model['original_archive_identity'], False)
                self.assertEqual(json.loads((target / 'result.json').read_text())['provenance']['generation'], 'B')
                (target / 'preview.jpg').write_bytes(b'wrong photo')
                repaired = self.target.encode(source, target)
                self.assertFalse(repaired['cache_hit'])
                self.assertEqual(rgb.call_count, 4)
                self.assertEqual(self.target.sha(target / 'preview.jpg'), repaired['crop_sha256'])

    def test_cached_result_requires_exact_cell_support_and_finite_profile(self):
        valid = dict(model=self.target.MODEL, status='complete', scores=[0.] * 2112,
                     support={'n_usable': 1, 'usable_bits_hex': '0000000000000001',
                              'cell_status': ['retained'] + ['invalid'] * 63},
                     n_usable=1, usable_bits_hex='0000000000000001')
        self.target.validate_result(valid)
        changed = copy.deepcopy(valid)
        changed['support']['cell_status'] = ['invalid'] * 63 + ['retained']
        with self.assertRaises(ValueError):
            self.target.validate_result(changed)
        changed = copy.deepcopy(valid)
        changed['scores'][2111] = float('nan')
        with self.assertRaises(ValueError):
            self.target.validate_result(changed)
        changed = copy.deepcopy(valid)
        changed['model'] = 'unrelated model'
        with self.assertRaises(ValueError):
            self.target.validate_result(changed)

    def test_cell_directions_reconcile_signed_terms_and_excluded_cells(self):
        import torch
        from explanatory_axes.multilevel import model as M, synth_engine as SE
        from upload_cell_directions import build_cell_directions
        batch = SE.make_batch(seed=713, n_captures=1, max_views=1,
                              D=16, sizes=[7], coords=False)
        state = SE.make_state([batch], H=4, Q=2)
        V = torch.linalg.qr(torch.arange(36, dtype=torch.float64).reshape(6, 6)
                            + torch.eye(6, dtype=torch.float64))[0]
        mean = torch.linspace(-.3, .7, 6, dtype=torch.float64)
        with torch.inference_mode():
            scores = ((M.view_solve(batch, state, gemm=torch.float64) - mean) @ V)[0].numpy()
        thresholds = np.ones((2, 6), np.float64)
        thresholds[:, 2] = .01  # Selection uses the frozen threshold scale.
        usable = np.asarray([(int(batch.bits[0]) >> c) & 1 for c in range(64)], bool)
        rows = build_cell_directions(batch, state, V, mean, scores, thresholds, usable,
                                     limit=6)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]['axis'], 2)
        self.assertEqual({r['axis'] for r in rows}, set(range(6)))
        values = []
        for row in rows:
            self.assertEqual(len(row['cell_contributions']), 64)
            self.assertEqual([v is not None for v in row['cell_contributions']], usable.tolist())
            self.assertAlmostEqual(row['sum_cells'] + row['offset'], row['score'], places=7)
            self.assertLessEqual(abs(row['additive_error']), 1e-7)
            values.extend(v for v in row['cell_contributions'] if v is not None)
        self.assertTrue(any(v < 0 for v in values))
        self.assertTrue(any(v > 0 for v in values))
        bad = thresholds.copy()
        bad[0, 0] = float('nan')
        with self.assertRaises(ValueError):
            build_cell_directions(batch, state, V, mean, scores, bad, usable)


class UploadQueueContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = sibling_module('uploads')

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='upload-queue-fixture-')
        self.addCleanup(self.directory.cleanup)
        self.thread = patch.object(self.target.threading, 'Thread')
        self.thread.start()
        self.addCleanup(self.thread.stop)
        self.disk = patch.object(self.target.shutil, 'disk_usage', return_value=SimpleNamespace(free=100 * 2**30))
        self.disk.start()
        self.addCleanup(self.disk.stop)
        self.index = SimpleNamespace(cache=Path(self.directory.name))

    def test_invalid_inputs_are_rejected_before_queue_or_storage(self):
        manager = self.target.UploadManager(self.index)
        for blob in (b'', b'<svg><script/></svg>', image_bytes(np.zeros((32, 40, 3), np.uint8))):
            with self.subTest(size=len(blob)):
                with self.assertRaises(ValueError):
                    manager.submit(blob)
        self.assertEqual(manager.queue.qsize(), 0)
        self.assertEqual(list(manager.root.iterdir()), [])

    def test_queue_deduplicates_exact_bytes_and_is_bounded(self):
        manager = self.target.UploadManager(self.index)
        blobs = [image_bytes(np.full((40, 40, 3), i, np.uint8)) for i in range(5)]
        first = manager.submit(blobs[0])
        duplicate = manager.submit(blobs[0])
        self.assertEqual(first['id'], duplicate['id'])
        self.assertEqual(manager.queue.qsize(), 1)
        self.assertEqual((manager.directory(first['id']) / 'input.image').read_bytes(), blobs[0])
        for blob in blobs[1:4]:
            self.assertEqual(manager.submit(blob)['status'], 'queued')
        with self.assertRaises(ValueError):
            manager.submit(blobs[4])
        self.assertEqual(manager.queue.qsize(), 4)
        self.assertEqual(len(list(manager.root.iterdir())), 4)

    def test_restart_and_path_identity_cannot_create_duplicate_running_work(self):
        manager = self.target.UploadManager(self.index)
        submitted = manager.submit(image_bytes(np.zeros((40, 40, 3), np.uint8)))
        root = manager.directory(submitted['id'])
        second = self.target.UploadManager(self.index)
        self.assertEqual(second.state(submitted['id'])['status'], 'interrupted')
        self.assertEqual(second.queue.qsize(), 0)
        self.assertTrue((root / 'input.image').is_file())
        for key in ('../input.image', '/etc/passwd', 'a' * 31, 'G' * 32):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    second.directory(key)
        alias = 'f' * 32
        (second.root / alias).symlink_to(root, target_is_directory=True)
        with self.assertRaises(KeyError):
            second.directory(alias)

    def test_cached_response_binds_input_preview_support_and_frozen_assets(self):
        import hashlib
        import unseen
        manager = self.target.UploadManager(self.index)
        input_bytes = image_bytes(np.zeros((40, 40, 3), np.uint8))
        submitted = manager.submit(input_bytes)
        directory = manager.directory(submitted['id'])
        preview = image_bytes(np.full((40, 40, 3), 77, np.uint8))
        (directory / 'preview.jpg').write_bytes(preview)
        asset = directory / 'tiny-frozen-fixture'
        asset.write_bytes(b'bound')
        stat = asset.stat()
        result = dict(model=unseen.MODEL, status='complete', scores=[0.] * 2112,
                      support=dict(n_usable=1, usable_bits_hex='0000000000000001',
                                   cell_status=['retained'] + ['invalid'] * 63),
                      n_usable=1, usable_bits_hex='0000000000000001',
                      input_sha256=hashlib.sha256(input_bytes).hexdigest(),
                      crop_sha256=hashlib.sha256(preview).hexdigest(),
                      provenance=dict(assets={'fixture': dict(path=str(asset), signature=[stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns])}, source_modules={}))
        self.target.save(directory / 'response.json', result)
        self.target.save(directory / 'status.json', dict(id=submitted['id'], status='complete'))
        self.assertEqual(manager.state(submitted['id'])['result']['input_sha256'], result['input_sha256'])
        self.assertTrue(manager.current(result))
        asset.write_bytes(b'different generation')
        self.assertFalse(manager.current(result))
        for filename, wrong in [('preview.jpg', b'wrong preview'), ('input.image', b'wrong source')]:
            original = (directory / filename).read_bytes()
            (directory / filename).write_bytes(wrong)
            with self.subTest(filename=filename):
                with self.assertRaises(ValueError):
                    manager.state(submitted['id'])
            (directory / filename).write_bytes(original)
        changed = copy.deepcopy(result)
        changed['scores'][0] = float('inf')
        self.assertFalse(manager.current(changed))
        changed = copy.deepcopy(result)
        changed['support']['cell_status'] = ['invalid'] * 63 + ['retained']
        self.target.save(directory / 'response.json', changed)
        with self.assertRaises(ValueError):
            manager.state(submitted['id'])


class ReferenceRelationshipContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = sibling_module('relationships')

    def search(self):
        # A rotated fixture puts configuration in the first 64 displayed
        # coordinates. Treating displayed blocks as native blocks must fail.
        search = self.target.ReferenceSearch.__new__(self.target.ReferenceSearch)
        search.ids = np.array([30, 10, 20, 40, 50], np.int64)
        search.x = np.zeros((5, 2112), np.float64)
        search.x[0, 0] = 3
        search.x[1, 2111] = 2
        search.x[2, [0, 2111]] = 1
        search.x[4, 2111] = 2
        block = np.zeros((64, 2112), np.float64)
        block[np.arange(64), np.arange(64)] = 1
        class Basis:
            def __getitem__(self, key):
                if key != (slice(2048, None), slice(None)):
                    raise AssertionError('Expected original configuration block')
                return block
        search.V = Basis()
        search.configuration = search.x[:, :64].copy()
        search.provenance = {'model': 'fixture', 'reference_captures': 5}
        search.meta = pd.DataFrame({'capture_id': search.ids,
                                    'capture_e': [2600000.] * 5, 'capture_n': [1200000.] * 5,
                                    'source_code': [0, 1, 2, 3, 4],
                                    'n_supported_views': [4, 2, 1, 4, 1],
                                    'support_fraction': [.5, .75, 1., .25, 1.]})
        return search

    def test_exact_block_distances_rank_by_measure_with_capture_id_ties(self):
        result = self.search().search(np.zeros(2112), limit=5)
        wanted = {'joint': [40, 20, 10, 50, 30],
                  'content': [30, 40, 20, 10, 50],
                  'configuration': [10, 40, 50, 20, 30]}
        for measure, ids in wanted.items():
            self.assertEqual([r['capture_id'] for r in result['neighbors'][measure]], ids)
        row = next(r for r in result['neighbors']['joint'] if r['capture_id'] == 20)
        self.assertAlmostEqual(row['joint_distance'], np.sqrt(2))
        self.assertEqual(row['content_distance'], 1.)
        self.assertEqual(row['configuration_distance'], 1.)
        self.assertEqual(row['supported_views'], 1)
        self.assertEqual(row['source'], 'mapillary')
        self.assertIn('average supported views per capture', result['scope'])
        self.assertIn('not all national photographs', result['scope'])

    def test_bad_query_cannot_enter_distance_scan(self):
        search = self.search()
        for query, limit in [(np.zeros(2111), 5), (np.full(2112, np.nan), 5), (np.zeros(2112), 0), (np.zeros(2112), 51)]:
            with self.subTest(shape=query.shape, limit=limit):
                with patch.object(self.target, 'block_distances', side_effect=AssertionError('Distance scan must not run')):
                    with self.assertRaises(ValueError):
                        search.search(query, limit)

    def test_region_is_exact_eligibility_not_changed_visual_distance(self):
        search = self.search()
        search.meta['capture_e'] = [2600000.,2600001.,2600002.,2600003.,2600004.]
        query=np.zeros(2112)
        national=search.search(query,limit=5)
        with patch.object(self.target,'block_distances',side_effect=AssertionError('Region changes must reuse existing query distances')):
            regional=search.search(query,limit=5,bbox=[2600001.,1200000.,2600003.,1200001.])
            empty=search.search(query,bbox=[2700000.,1200000.,2700001.,1200001.])
        self.assertEqual(regional['geographic_scope']['reference_captures'],2)
        self.assertEqual(sum(regional['geographic_scope']['source_counts'].values()),2)
        for measure in ('joint','content','configuration'):
            expected=[r for r in national['neighbors'][measure] if r['capture_id'] in (10,20)]
            self.assertEqual(regional['neighbors'][measure],expected)
            self.assertEqual(empty['neighbors'][measure],[])
        self.assertEqual(empty['geographic_scope']['reference_captures'],0)
        for bbox in ([0,0,0,1],[0,0,float('nan'),1],[0,1,2]):
            with self.assertRaises(ValueError):search.search(query,bbox=bbox)


if __name__ == '__main__':
    unittest.main(verbosity=2)
