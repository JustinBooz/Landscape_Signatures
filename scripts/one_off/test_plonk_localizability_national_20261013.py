"""Focused known-answer checks for Swiss conditional-density integration."""
import math
import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from shapely.geometry import box, mapping

from bidirectional_model.model import MDNParams
from scripts.one_off.plonk_localizability_national_20261013 import (
    integrate, take, run, sha, state_sha, ConditionalDensity, MODEL)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gaussian_entropy_physical_units_and_negative_entropy_definition(self):
        # Unit scale maps normalized metres directly to metres, so this normal
        # has sigma=1 km and H = log(2*pi*e) nats with density per square km.
        p = MDNParams(torch.zeros(1, 1), torch.zeros(1, 1, 2),
                      torch.eye(2).reshape(1, 1, 2, 2) * 1000.)
        got = integrate(p, [7], box(-100000, -100000, 100000, 100000),
                        center=[0, 0], scale=1, count=4096)
        self.assertLess(abs(got['entropy_bits'][0] - math.log2(2*math.pi*math.e)), .02)
        self.assertEqual(got['localizability_bits'][0], -got['entropy_bits'][0])
        self.assertGreater(got['concentration_relative_uniform_bits'][0], 0)

    def test_swiss_conditioning_half_plane_entropy(self):
        p = MDNParams(torch.zeros(1, 1), torch.zeros(1, 1, 2),
                      torch.eye(2).reshape(1, 1, 2, 2) * 1000.)
        got = integrate(p, [9], box(0, -100000, 100000, 100000),
                        center=[0, 0], scale=1, count=4096)
        self.assertLess(abs(got['inside_fraction'][0] - .5), .002)
        self.assertLess(abs(got['entropy_bits'][0] - (math.log2(2*math.pi*math.e)-1)), .03)

    def test_disjoint_modes_and_partition_invariance(self):
        means = torch.tensor([[[-20000., 0.], [20000., 0.]]]).expand(3, -1, -1)
        p = MDNParams(torch.zeros(3, 2), means,
                      (torch.eye(2) * 1000).reshape(1, 1, 2, 2).expand(3, 2, -1, -1))
        poly = box(-100000, -100000, 100000, 100000)
        ids = np.array([1, 2, 3])
        allrows = integrate(p, ids, poly, center=[0, 0], scale=1, count=4096)
        self.assertLess(abs(allrows['entropy_bits'][0] - (math.log2(2*math.pi*math.e)+1)), .03)
        one = integrate(take(p, [1]), ids[1:2], poly, center=[0, 0], scale=1, count=4096)
        for key in allrows:
            np.testing.assert_allclose(one[key], allrows[key][1:2], rtol=1e-6, atol=1e-7)

    def test_resumable_manifest_retains_domain_exclusions_and_binds_model(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); fit = base / 'fit'; fit.mkdir()
            checkpoint = fit / 'models/conditional_1/best.pt'
            checkpoint.parent.mkdir(parents=True)
            model = ConditionalDensity(torch.zeros(2112), 1., n_components=1, hidden_dims=(), initial_scale=.05)
            with torch.no_grad():
                model.output.weight.zero_()
                model.output.bias[1:3].zero_()
            torch.save({'model': model.state_dict()}, checkpoint)
            (fit / 'FROZEN_CHOICES.json').write_text(json.dumps(dict(
                choices={'conditional': {'components': 1, 'temperature': 1.}},
                chosen_model_state_sha256={'conditional': state_sha(model)})))
            (fit / 'FIT_PLAN.json').write_text(json.dumps(dict(config=dict(
                hidden_dims=[], min_scale=1e-5, initial_scale=.05))))
            (fit / 'swiss_support.geojson').write_text(json.dumps(dict(type='Feature',
                properties={}, geometry=mapping(box(2560000, 1090000, 2760000, 1290000)))))
            ids = np.array([1, 2, 3], np.int64)
            shard = base / 'ids.npz'; np.savez(shard, capture_id=ids)
            mean = base / 'means.npy'; np.save(mean, np.zeros((3, 2112), np.float32))
            receipt = base / 'means.json'; receipt.write_text(json.dumps(dict(sha256=sha(mean))))
            metadata = base / 'meta.parquet'
            pd.DataFrame(dict(capture_id=ids, capture_e=[2660000., 2660000., 3000000.],
                capture_n=[1190000.]*3, capture_track=[0, 1, 2], group_id=ids,
                independent_support_eligible=[True]*3, source_code=[0]*3)).to_parquet(metadata)
            def identity(path):
                s = path.stat(); return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)
            plan = base / 'PLAN.json'
            plan.write_text(json.dumps(dict(binding_sha256='fixture', binding=dict(model=MODEL,
                axes=2112, mode='observed', metadata=str(metadata), metadata_identity=identity(metadata),
                metadata_sha256=sha(metadata), shards=[dict(shard=str(shard), shard_identity=identity(shard),
                    shard_sha256=sha(shard), rows=3, mean=str(mean), mean_identity=identity(mean),
                    mean_sha256=sha(mean), receipt=str(receipt), receipt_sha256=sha(receipt))]))))
            args = SimpleNamespace(fit=fit, plan=plan, output=base/'out', threads=2,
                base_count=32, max_count=128, replicates=4, target_se_bits=.3,
                min_accepted=32, pilot_safety_factor=2., seed=41, part_rows=2,
                batch_size=2, reference_rows=1, reference_count=128,
                start_shard=0, stop_shard=None, worker_count=1, worker_index=0)
            run(args)
            manifest = json.loads((args.output / 'NATIONAL.json').read_text())
            self.assertTrue(manifest['complete'])
            self.assertEqual(manifest['captures'], 3)
            self.assertEqual(manifest['in_domain_captures'], 2)
            self.assertEqual(manifest['status_counts']['truth_outside_swiss_domain'], 1)
            before = [f['sha256'] for f in manifest['files']]
            run(args)
            self.assertEqual(before, [f['sha256'] for f in json.loads((args.output / 'NATIONAL.json').read_text())['files']])
            with torch.no_grad():
                model.output.bias.add_(.01)
            torch.save({'model': model.state_dict()}, checkpoint)
            with self.assertRaisesRegex(ValueError, 'Frozen model-state hash differs'):
                run(args)


if __name__ == '__main__':
    unittest.main()
