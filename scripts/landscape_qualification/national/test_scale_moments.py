"""Generated-data arithmetic oracle for the Step 13 pure scale-moment core."""
import unittest

import numpy as np

from scale_moments import (Moments, X0, Y0, base_key, cell_key,
                           equal_base_cell_mass, equal_provider_base_support,
                           equal_provider_common_cells, merge_groups,
                           provider_partitions, update_groups, variance_partition)


class ScaleMomentsTests(unittest.TestCase):
    def test_large_offset_small_variance_and_arbitrary_merge_order(self):
        rng = np.random.default_rng(31)
        x = 1e10 + rng.normal(size=(211,8))*0.02
        direct = Moments.from_batch(x)
        for sizes in ([1]*211,[37,19,51,104],[100,100,11]):
            parts = []
            at = 0
            for size in sizes:
                parts.append(Moments.from_batch(x[at:at+size]))
                at += size
            self.assertEqual(at,len(x))
            rng.shuffle(parts)
            merged = parts[0]
            for part in parts[1:]:
                merged = merged.merge(part)
            self.assertEqual(merged.n,len(x))
            np.testing.assert_allclose(merged.mean,direct.mean,rtol=0,atol=5e-5)
            np.testing.assert_allclose(merged.m2,direct.m2,rtol=5e-4,atol=1e-7)

    def test_grouped_partition_matches_direct_centered_oracle(self):
        rng = np.random.default_rng(9)
        x = 100 + rng.normal(size=(127,8))
        labels = [(i%3,i%5,'A' if i%2 else 'B',i%7) for i in range(len(x))]
        groups = {}
        for cut in (slice(0,11),slice(11,73),slice(73,None)):
            update_groups(groups,labels[cut],x[cut])
        cells = merge_groups(groups,1000)
        result = variance_partition(cells,slice(2,6))
        direct_total = np.sum((x[:,2:6]-x[:,2:6].mean(axis=0))**2)
        direct_within = 0.0
        for key in cells:
            selected = x[[cell_key(k,1000)==key for k in labels],2:6]
            direct_within += np.sum((selected-selected.mean(axis=0))**2)
        self.assertEqual(result['mass'],len(x))
        self.assertEqual(result['group_count'],len(cells))
        self.assertAlmostEqual(result['within_trace'],direct_within,places=9)
        self.assertAlmostEqual(result['between_trace'],direct_total-direct_within,places=9)
        self.assertAlmostEqual(result['within_over_total']+result['between_over_total'],1,places=12)

    def test_geography_anchor_and_block_crossing(self):
        a = base_key(X0+999,Y0+1999,'A','block-west')
        b = base_key(X0+1001,Y0+2001,'A','block-east')
        self.assertEqual(a[:2],(1,3))
        self.assertEqual(b[:2],(2,4))
        self.assertEqual(cell_key(a,1000),(0,1))
        self.assertEqual(cell_key(b,1000),(1,2))
        self.assertEqual(cell_key(a,5000),cell_key(b,5000))
        # Base keys keep blocks distinct even when the coarser cell joins them.
        base = {a:Moments.from_batch(np.array([[1.,2.]],dtype=np.float64)),
                b:Moments.from_batch(np.array([[3.,4.]],dtype=np.float64))}
        merged = merge_groups(base,5000)
        self.assertEqual(len(base),2)
        self.assertEqual(len(merged),1)
        self.assertEqual(next(iter(merged.values())).n,2)
        c = base_key(X0-1,Y0-1,'A','block-negative')
        self.assertEqual(c[:2],(-1,-1))

    def test_weighted_base_aggregation_matches_direct_rows(self):
        a = base_key(X0+10,Y0+10,'A','g1')
        b = base_key(X0+20,Y0+20,'B','g2')
        c = base_key(X0+1010,Y0+10,'A','g1')
        data = {a:np.array([[1.,4.],[3.,6.]],np.float64),
                b:np.array([[8.,2.]],np.float64),
                c:np.array([[10.,5.],[12.,7.]],np.float64)}
        base = {key:Moments.from_batch(value) for key,value in data.items()}
        weights = {a:2.,b:.5,c:3.}
        groups = merge_groups(base,1000,weights)
        x = np.vstack(list(data.values()))
        w = np.array([2.,2.,.5,3.,3.])
        direct_mean = np.average(x,axis=0,weights=w)
        direct_total = np.sum(w[:,None]*(x-direct_mean)**2)
        result = variance_partition(groups,slice(0,2))
        self.assertAlmostEqual(result['mass'],w.sum())
        self.assertAlmostEqual(result['total_trace'],direct_total,places=12)
        with self.assertRaises(ValueError):
            merge_groups(base,1000,{a:1.})

    def test_provider_stratified_and_equal_provider_common_support(self):
        rows = [
            (base_key(X0+10,Y0+10,'A','g1'),np.array([[0.,1.],[2.,3.],[4.,5.]],np.float64)),
            (base_key(X0+10,Y0+10,'B','g1'),np.array([[20.,21.]],np.float64)),
            (base_key(X0+1100,Y0+10,'A','g2'),np.array([[10.,11.]],np.float64)),
            (base_key(X0+1100,Y0+10,'B','g2'),np.array([[12.,13.],[14.,15.]],np.float64)),
            (base_key(X0+2100,Y0+10,'A','g2'),np.array([[100.,101.]],np.float64)),
        ]
        base = {key:Moments.from_batch(values) for key,values in rows}
        by_source = provider_partitions(base,1000,slice(0,2))
        self.assertEqual(by_source['A']['mass'],5)
        self.assertEqual(by_source['B']['mass'],3)
        with self.assertRaises(ValueError):
            equal_provider_common_cells(base,1000,slice(0,2),('A','B'))
        balanced = equal_provider_common_cells(base,1000,slice(0,2),('A','B'),1)
        self.assertEqual(balanced['base_common_cell_count'],2)
        self.assertEqual(balanced['raw_capture_count'],7)
        self.assertEqual(balanced['raw_captures_by_provider'],{'A':4.0,'B':3.0})
        self.assertEqual(balanced['mass'],7)
        # Direct per-row weights: common-cell mass / (2 * provider cell count).
        x = np.vstack([r[1] for r in rows[:4]])
        weights = np.array([4/6]*3 + [2.] + [1.5] + [0.75]*2)
        mean = np.average(x,axis=0,weights=weights)
        total = np.sum(weights[:,None]*(x-mean)**2)
        within = 0.0
        for sub, subw in ((x[:4],weights[:4]),(x[4:],weights[4:])):
            mu = np.average(sub,axis=0,weights=subw)
            within += np.sum(subw[:,None]*(sub-mu)**2)
        self.assertAlmostEqual(balanced['total_trace'],total,places=10)
        self.assertAlmostEqual(balanced['within_trace'],within,places=10)

    def test_fixed_common_support_and_density_weights_across_scales(self):
        rng = np.random.default_rng(10)
        rows = []
        # Two base cells qualify with >=2 captures of Apple and Google.
        for ix in (0,2):
            for provider,count in (('apple',2+ix),('google',3+ix)):
                key = (ix,0,provider,f'block-{ix}')
                rows.append((key,rng.normal(size=(count,3)).astype(np.float64)))
        # Provider-exclusive base cells would meet at a coarse scale, but must
        # never enter the frozen common-support population.
        rows.append(((4,0,'apple','block-4'),rng.normal(size=(3,3))))
        rows.append(((5,0,'google','block-5'),rng.normal(size=(4,3))))
        base = {key:Moments.from_batch(x) for key,x in rows}
        weighted,support = equal_provider_base_support(base,('apple','google'))
        self.assertEqual(support['base_common_cell_count'],2)
        self.assertEqual(len(weighted),4)
        self.assertEqual(support['raw_capture_count'],14)
        for scale in (500,1000,2000,5000):
            result = equal_provider_common_cells(base,scale,slice(0,3),('apple','google'))
            direct = variance_partition(merge_groups(weighted,scale),slice(0,3))
            self.assertEqual(result['raw_capture_count'],14)
            self.assertEqual(result['base_common_cell_count'],2)
            self.assertEqual(result['mass'],14)
            self.assertAlmostEqual(result['within_trace'],direct['within_trace'])
            self.assertAlmostEqual(result['total_trace'],direct['total_trace'])
        density,denominator = equal_base_cell_mass(base)
        self.assertEqual(denominator['base_cell_count'],4)
        self.assertEqual(denominator['effective_mass'],4)
        for scale in (500,1000,2000,5000):
            self.assertAlmostEqual(variance_partition(merge_groups(density,scale),slice(0,3))['mass'],4)

    def test_large_offset_partition_reports_rounding_drift(self):
        rng = np.random.default_rng(2)
        x = 1e10+rng.normal(size=(911,8))*.02
        groups = {}
        update_groups(groups,[(i%51,0,'A','block') for i in range(len(x))],x)
        result = variance_partition(merge_groups(groups,1000),slice(0,8))
        self.assertGreaterEqual(result['merged_total_conservation_abs_difference'],0)
        self.assertAlmostEqual(result['within_over_total']+result['between_over_total'],1,places=12)

    def test_zero_total_singleton_and_fail_closed_inputs(self):
        one = Moments.from_batch(np.array([[4.,9.]],np.float64))
        result = variance_partition({'only':one},slice(0,2))
        self.assertEqual(result['within_trace'],0)
        self.assertEqual(result['between_trace'],0)
        self.assertIsNone(result['within_over_total'])
        with self.assertRaises(ValueError):
            Moments(1.,np.array([0.]),np.array([-1e-3]))
        with self.assertRaises(ValueError):
            Moments.from_batch(np.array([[np.nan]],np.float64))
        with self.assertRaises(ValueError):
            Moments.from_batch(np.array([[1.]],np.float32))
        with self.assertRaises(ValueError):
            cell_key((1,2),3000)
        with self.assertRaises(ValueError):
            variance_partition({'only':one},slice(0,0))


if __name__ == '__main__':
    unittest.main()
