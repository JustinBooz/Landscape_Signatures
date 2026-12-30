"""Generated-row contract checks; no archived image or fixture is opened."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_from_saved_measurements as A
import run_saved_graph_qualification as R


PIXEL = 'a' * 64


def row():
    arrays = {k: np.zeros(shape, dtype) for k, (shape, dtype) in A.REQUIRED.items()}
    arrays['labels'][:] = 255
    arrays['labels'][1, 0] = 0
    arrays['support33'][0] = 1
    arrays['cell_depth'][:] = np.nan
    arrays['node_dist'][:] = np.nan
    return arrays


def meta(status='measured'):
    return dict(observation_id='apple:test:face1', pixel_sha256=PIXEL,
                status=status, camera=dict(source='apple', gravity_up=[0, -1, 0]))


def operators(calls):
    def derive(res):
        calls.append('derive')
        return {k: np.zeros(1) for k in A.DERIVED}
    def worker(res, der):
        calls.append('worker')
        return res
    def build(t, text, terms, edges):
        calls.append(('build', text, terms, edges))
        return {'contract': 'bvg-graph-v1', 'counts': {'components': 1, 'retained_cells': 1}, '_private': 1}
    def public(g):
        calls.append('public')
        return {k: v for k, v in g.items() if not k.startswith('_')}
    def components(slot, retained):
        calls.append('components')
        return None, [(0, 0, np.array([0]))]
    return derive, worker, build, public, components


class AdapterTests(unittest.TestCase):
    def test_original_operator_order_and_public_contract(self):
        calls = []
        with patch.object(A, '_operators', return_value=operators(calls)):
            result = A.graph_from_saved_measurements(row(), meta())
        self.assertEqual(calls, ['components', 'derive', 'worker', ('build', None, None, 'display'), 'public'])
        self.assertEqual(result['graph']['contract'], 'bvg-graph-v1')
        self.assertNotIn('_private', result['graph'])

    def test_bad_identity_and_dtype_shape(self):
        with self.assertRaisesRegex(ValueError, 'pixel_sha256'):
            A.graph_from_saved_measurements(row(), {**meta(), 'pixel_sha256': 'A' * 64})
        a = row(); a['al_q'] = a['al_q'].astype(np.float32)
        with self.assertRaisesRegex(ValueError, 'al_q shape/dtype'):
            A.graph_from_saved_measurements(a, meta())
        a = row(); a['labels'] = a['labels'][:, :-1]
        with self.assertRaisesRegex(ValueError, 'labels shape/dtype'):
            A.graph_from_saved_measurements(a, meta())

    def test_missing_measured_field_and_no_fabrication(self):
        a = row(); del a['cell_normals']
        with self.assertRaisesRegex(ValueError, 'cell_normals'):
            A.graph_from_saved_measurements(a, meta())

    def test_excluded_row_does_not_load_operators(self):
        with patch.object(A, '_operators', side_effect=AssertionError('operators called')):
            result = A.graph_from_saved_measurements({}, meta('mask_excluded'))
        self.assertIsNone(result['graph'])
        self.assertIn('mask_excluded', result['graph_status'])

    def test_component_cap_precedes_build(self):
        ops = list(operators([]))
        ops[-1] = lambda slot, retained: (None, [None] * 1001)
        with patch.object(A, '_operators', return_value=tuple(ops)):
            with self.assertRaisesRegex(ValueError, 'over 1000 components'):
                A.graph_from_saved_measurements(row(), meta())


class RunnerTests(unittest.TestCase):
    def _input(self, root):
        inp = root / 'input'; inp.mkdir()
        np.savez_compressed(inp / 'arrays.npz', **row())
        (inp / 'metadata.json').write_text(json.dumps(meta()))
        (inp / 'summary.json').write_text('{}')
        hashes = {name: R.sha256(inp / name) for name in ('arrays.npz', 'metadata.json', 'summary.json')}
        receipt = dict(schema='resource_route_row_v1', writer='lossless_npz_closed_file_readback',
                       source_status='measured', array_count=len(A.REQUIRED), files_sha256=hashes)
        (inp / 'completion.json').write_text(json.dumps(receipt))
        return inp, R.sha256(inp / 'completion.json')

    def test_receipt_pin_and_input_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); inp, pin = self._input(root)
            with self.assertRaisesRegex(ValueError, 'pinned value'):
                R.run(inp, root / 'out', '0' * 64)
            (inp / 'metadata.json').write_text(json.dumps({**meta(), 'observation_id': 'changed'}))
            with self.assertRaisesRegex(ValueError, 'input integrity'):
                R.run(inp, root / 'out', pin)

    def test_required_members_only_and_output_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); inp, pin = self._input(root)
            seen = []
            def graph_fn(arrays, metadata):
                seen.append(set(arrays))
                return dict(observation_id=metadata['observation_id'], pixel_sha256=metadata['pixel_sha256'],
                            teacher_status='measured', graph_status='measured_public_graph',
                            graph={'contract': 'bvg-graph-v1', 'counts': {'components': 1, 'retained_cells': 1}})
            with patch.object(R, '_dependencies', return_value={'test': 'b' * 64}):
                receipt = R.run(inp, root / 'out', pin, graph_fn=graph_fn)
            self.assertEqual(seen, [set(A.REQUIRED)])
            self.assertEqual(receipt['graph_sha256'], R.sha256(root / 'out/public_graph.json'))
            self.assertEqual(receipt['words'], 'absent: no bound term vectors supplied')
            with patch.object(R, '_dependencies', return_value={'test': 'b' * 64}):
                with patch.object(R.np, 'load', side_effect=AssertionError('recomputed')):
                    self.assertEqual(R.run(inp, root / 'out', pin, graph_fn=graph_fn), receipt)


if __name__ == '__main__':
    unittest.main()
