"""CPU-only contract tests for the bounded transfer adapter."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ar_transfer_extract as ar


class TransferContractTest(unittest.TestCase):
    def test_index_keeps_two_layouts_and_four_view_contexts(self):
        rows = []
        for provider, key in [('apple', 'apple:fixture'), ('google', 'google:fixture')]:
            for layout, phases in ar.LAYOUT_PHASES.items():
                for phase in phases:
                    for slot in range(4):
                        rows.append({'capture_key': key, 'provider': provider, 'area_id': 'fixture-area',
                                     'layout': layout, 'phase_deg': phase, 'slot': slot,
                                     'yaw_deg': phase + 90 * slot,
                                     'path': '/tmp/synthetic.png', 'sha256': '0' * 64,
                                     'rgb_sha256': '1' * 64, 'png_bytes': 12})
        with tempfile.TemporaryDirectory() as td, patch.object(ar, 'OUT', Path(td)):
            index = ar.make_index(rows)
        self.assertEqual(index['unit_count'], 8)
        self.assertEqual(index['face_count'], ar.FACES)  # declared population, not fixture length
        self.assertEqual({len(unit['faces']) for unit in index['units']}, {4})
        self.assertEqual({ar.phase_name(unit['phase_deg']) for unit in index['units']},
                         {'p0000', 'p0225', 'p0450', 'p0675'})
        self.assertTrue(all(unit['faces'][0]['graph_path'].endswith('/f0/graph.json')
                            for unit in index['units']))

    def test_write_new_is_immutable_and_exact(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'receipt.json'
            raw = ar.canonical({'source': 'fixture', 'value': 1})
            ar.write_new(path, raw)
            ar.write_new(path, raw)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), ar.digest(raw))
            with self.assertRaises(RuntimeError):
                ar.write_new(path, ar.canonical({'source': 'changed'}))

    def test_pilot_selection_includes_both_providers_and_all_contexts(self):
        units = [{'capture_key': key, 'provider': provider, 'layout': layout,
                  'phase_deg': phase}
                 for key, provider in [('apple:1', 'apple'), ('apple:2', 'apple'),
                                       ('google:1', 'google'), ('google:2', 'google')]
                 for layout, phases in ar.LAYOUT_PHASES.items() for phase in phases]
        selected = ar.select_units({'pilot_capture_keys': ['apple:1', 'google:1']},
                                   {'units': units}, True)
        self.assertEqual(len(selected), 8)
        self.assertEqual({u['capture_key'] for u in selected}, {'apple:1', 'google:1'})
        with self.assertRaises(ValueError):
            ar.select_units({'pilot_capture_keys': ['apple:1', 'google:2']},
                            {'units': units[:-4]}, True)


if __name__ == '__main__':
    unittest.main()
