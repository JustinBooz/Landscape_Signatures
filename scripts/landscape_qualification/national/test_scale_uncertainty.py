"""Small generated observation oracle for conditional geographic-block draws."""
import unittest

import numpy as np

from scale_moments import Moments, cell_key
from scale_uncertainty import bootstrap_block_partitions


class BlockBootstrapTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(21)
        rows = []
        # Two global blocks enter the same 1 km cell; one block enters a
        # different cell. Provider keys must merge within cell × block.
        specs = [((0,0,'apple','west'),3), ((0,0,'google','west'),2),
                 ((1,0,'google','east'),4), ((1,0,'apple','east'),2),
                 ((3,0,'apple','north'),5), ((3,0,'google','north'),2)]
        for key,count in specs:
            rows.append((key,(rng.normal(size=(count,8))+key[0]*2+len(rows)).astype(np.float64)))
        return rows

    def direct(self, rows, blocks, counts, scale, columns):
        repeated = []
        labels = []
        count_by_block = dict(zip(blocks,counts))
        for key,x in rows:
            copies = int(count_by_block[key[3]])
            if copies:
                repeated.append(np.repeat(x,copies,axis=0))
                labels.extend([cell_key(key,scale)]*(len(x)*copies))
        x = np.vstack(repeated)[:,columns]
        mean = x.mean(axis=0)
        total = float(np.sum((x-mean)**2))
        within = 0.0
        for cell in set(labels):
            part = x[[v==cell for v in labels]]
            within += float(np.sum((part-part.mean(axis=0))**2))
        return within,total-within,total,len(x)

    def test_exact_replication_oracle_all_scales_and_zero_block_draws(self):
        rows = self.fixture()
        base = {key:Moments.from_batch(x) for key,x in rows}
        result = bootstrap_block_partitions(base,{'H':slice(0,3),'Q':slice(3,8)})
        self.assertEqual(result['replicates'],199)
        self.assertEqual(result['block_count'],3)
        self.assertEqual(len(result['draw_counts']),199)
        self.assertTrue(any(0 in draw for draw in result['draw_counts']))
        blocks = [b.strip("'") for b in result['block_ids']]
        for scale in (500,1000,2000,5000):
            for family,columns in [('H',slice(0,3)),('Q',slice(3,8))]:
                record = result['families'][scale][family]
                observed = self.direct(rows,blocks,[1]*len(blocks),scale,columns)
                for label,expected in [('within_trace',observed[0]),('between_trace',observed[1]),
                                       ('total_trace',observed[2]),('weighted_capture_mass',observed[3])]:
                    self.assertAlmostEqual(record['observed'][label],expected,places=10)
                for i in range(199):
                    direct = self.direct(rows,blocks,result['draw_counts'][i],scale,columns)
                    expected_ratio = direct[0]/direct[2] if direct[2] else None
                    actual = record['replicate_within_over_total'][i]
                    if expected_ratio is None:
                        self.assertIsNone(actual)
                    else:
                        self.assertAlmostEqual(actual,expected_ratio,places=10)
                self.assertEqual(record['valid_ratio_replicates'],199)
                self.assertLess(record['max_abs_total_trace_difference_from_chan_merge'],1e-9)
        # At 1 km, block boundaries cross inside a cell and generate pair terms.
        self.assertGreater(result['families'][1000]['H']['within_cell_block_pair_count'],0)

    def test_large_offset_centered_total_and_deterministic_draws(self):
        rng = np.random.default_rng(8)
        rows = [((i,0,'google',f'b{i}'),(1e10+rng.normal(size=(4,8))*.02)) for i in range(3)]
        base = {key:Moments.from_batch(x.astype(np.float64)) for key,x in rows}
        one = bootstrap_block_partitions(base,{'H':slice(0,8)},replicates=199,seed=20261231)
        two = bootstrap_block_partitions(base,{'H':slice(0,8)},replicates=199,seed=20261231)
        self.assertEqual(one['draw_counts'],two['draw_counts'])
        self.assertEqual(one['families'][500]['H']['replicate_within_over_total'],
                         two['families'][500]['H']['replicate_within_over_total'])
        self.assertTrue(np.isfinite(one['families'][500]['H']['observed']['total_trace']))

    def test_refuses_invalid_block_component_geometry(self):
        base = {}
        for i in range(5):
            base[(i,0,'google',f'block{i}')] = Moments.from_batch(np.array([[float(i),1.]],np.float64))
        with self.assertRaises(ValueError):
            bootstrap_block_partitions(base,{'H':slice(0,2)},scales=(5000,))


if __name__ == '__main__':
    unittest.main()
