import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import numpy as np
from scripts.representation_catalog.reader import RepresentationReader, verify_regional_codes


class ExportTests(unittest.TestCase):
    def test_failed_bank_initialization_closes_catalog(self):
        catalog = Mock()
        with patch('scripts.representation_catalog.reader.Catalog', return_value=catalog), \
             patch('scripts.representation_catalog.banks.RepresentationBanks', side_effect=ValueError('bad config')):
            with self.assertRaisesRegex(ValueError, 'bad config'):
                RepresentationReader('unused.sqlite')
        catalog.close.assert_called_once_with()

    def test_failed_resource_close_still_closes_remaining_resources(self):
        for failed in ('archive', 'banks'):
            with self.subTest(failed=failed):
                reader = object.__new__(RepresentationReader)
                reader._stack = Mock()
                reader.banks = Mock()
                reader.catalog = Mock()
                resource = reader._stack if failed == 'archive' else reader.banks
                resource.close.side_effect = ValueError(failed)
                with self.assertRaisesRegex(ValueError, failed):
                    reader.close()
                reader.banks.close.assert_called_once_with()
                reader.catalog.close.assert_called_once_with()
                self.assertIsNone(reader._packed)

    def test_graph_checks_actual_coefficients_on_the_original_mask(self):
        from graph_pipeline.attention_lane.scene_graph_contract import digest
        codes = dict(indptr=np.arange(65), indices=np.arange(64, dtype=np.uint16),
                     values=np.full(64, 0.125, dtype=np.float16))
        bank = {"status":"available", "arrays":codes}
        row = {"E_bits_hex":"8000000000000002",
               "atom_codes_sha256":digest({"1":[[1],[0.125]],"63":[[63],[0.125]]})}
        verify_regional_codes(row, bank)
        codes["values"][0] = 1
        verify_regional_codes(row, bank)
        codes["values"][63] = 1
        with self.assertRaisesRegex(ValueError, "Regional coefficients"):
            verify_regional_codes(row, bank)

    def test_single_verified_shard_is_shared_and_closed(self):
        from contextlib import ExitStack
        from .catalog import sha256
        reader = object.__new__(RepresentationReader)
        reader._stack = ExitStack()
        reader._active_key = None
        reader.banks = SimpleNamespace(close=lambda: None)
        reader.catalog = SimpleNamespace(close=lambda: None)
        with tempfile.TemporaryDirectory() as tmp, reader:
            path = Path(tmp)/"example.npz"
            np.savez(path, values=np.array([2]))
            fingerprint = sha256(path)
            with reader._open_shard(path,sha256=fingerprint) as a:
                self.assertEqual(a["values"][0],2)
            with reader._open_shard(path,sha256=fingerprint) as b:
                self.assertIs(a,b)
        with self.assertRaises(ValueError):
            len(a)

    def test_export_resume_checks_sources_and_numeric_roundtrip(self):
        identity={'global_index':57,'image_uid':'test_uid'}
        reader=object.__new__(RepresentationReader)
        reader.catalog=SimpleNamespace(resolve=lambda **kwargs:dict(identity))
        reader.banks=SimpleNamespace(config={})
        version=[1]
        measurements=np.arange(7,dtype=np.float16)
        calls=[]
        def read(**kwargs):
            calls.append(kwargs)
            return {'identity':identity,'banks':{'scene_dense':{'status':'available',
                    'arrays':{'embedding':measurements},
                    'provenance':{'source_version':version[0]}}}}
        reader.read_image=read
        with tempfile.TemporaryDirectory() as temporary, patch('scripts.representation_catalog.reader.storage_check'):
            out=Path(temporary)
            a=reader.export([57],out)
            b=reader.export([57],out)
            self.assertEqual(a,b)
            self.assertEqual(len(calls),2)
            with np.load(out/'57.npz',allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays['banks/scene_dense/arrays/embedding'],np.arange(7,dtype=np.float16))
            measurements[1]=10
            with self.assertRaises(ValueError):reader.export([57],out)
            measurements[1]=1
            version[0]=2
            with self.assertRaises(ValueError):reader.export([57],out)
            self.assertEqual(json.loads((out/'57.receipt.json').read_text())['binding']['sources']['banks']['scene_dense']['provenance']['source_version'],1)


if __name__=='__main__':unittest.main()
