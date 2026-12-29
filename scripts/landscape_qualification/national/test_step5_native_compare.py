"""Generated checks for native aggregation and fixed-capacity support."""
from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import step5_native_compare as N


class NativeCompareTests(unittest.TestCase):
    def test_equal_views_then_equal_captures_with_permuted_bank_rows(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            bank=d/'tiny.mmap'
            raw=np.array([[10.,0.],[1.,0.],[3.,0.],[2.,0.],[4.,0.]],dtype='<f2')
            raw.tofile(bank)
            contrib=pa.table({'unit_id':[2,2,2,8,8],
                              'capture_id':[10,10,11,12,12],
                              'provider':['A','A','A','B','B'],
                              'season':['unknown','unknown','unknown','winter','winter'],
                              '7b_row_index':[0,1,2,4,3]})
            pq.write_table(contrib,d/'contrib.parquet')
            units=(np.array([2,8]),np.zeros((2,2)),np.array([1,2]),np.array([2,1]))
            out=N.aggregate_bank(d/'contrib.parquet',units,'7b',bank,2,d/'target.npy',
                                 d/'strata.parquet',d/'moments.parquet',batch_size=2,n_rows=5)
            target=np.load(d/'target.npy')
            np.testing.assert_allclose(target,[[4.25,0.],[3,0]])
            self.assertEqual((out['views'],out['units'],out['strata_rows']),(5,2,2))
            moments=pq.read_table(d/'moments.parquet').to_pylist()
            self.assertEqual([r['capture_count'] for r in moments],[2,1])
            np.testing.assert_allclose(np.frombuffer(moments[0]['vector_sum_f64le'],dtype='<f8'),[8.5,0])
            self.assertAlmostEqual(moments[0]['sum_squared_capture_norm'],5.5**2+3**2)
            strata=pq.read_table(d/'strata.parquet').to_pylist()
            self.assertEqual(strata[0]['season'],'unknown')

    def test_sparse_eligible_unit_ids_and_fold_roles(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            unit=pa.table({'unit_id':[0,1,3], 'center_e':[2483001.,2484001.,2485001.],
                           'center_n':[1072001.,1073001.,1074001.],
                           'stl_type':[1,1,2], 'n_captures':[20,4,22],
                           'eligible':[True,False,True]})
            pq.write_table(unit,d/'units.parquet')
            ids,xy,_,_=N.read_units(d/'units.parquet')
            np.testing.assert_array_equal(ids,[0,3])
            np.testing.assert_allclose(xy[:,0],[2483.001,2485.001])

    def test_native_loss_uses_actual_dimension(self):
        y=np.array([[1.,2.,3.],[3.,2.,1.]])
        p=np.zeros_like(y)
        self.assertAlmostEqual(float(N._errors(y,p).sum()/(len(y)*y.shape[1])),14/3)

    def test_recorded_unknown_season_code_is_explicit(self):
        self.assertEqual(N._stratum(4,N.SEASONS),'unknown')
        self.assertEqual(N._stratum(7,N.PROVIDERS),'mapillary_expansion')

    def test_nested_common_edf_marks_unsupported_grid(self):
        rng=np.random.default_rng(17)
        n=360
        ids=np.arange(n,dtype=np.int64)
        xy=np.column_stack((2483+rng.uniform(0,300,n),1072+rng.uniform(0,200,n)))
        cats=rng.integers(0,12,n)
        units=(ids,xy,cats,np.full(n,20))
        folds={}
        for outer in range(3):
            roles=np.full(n,'excluded',dtype='U12')
            roles[ids%3!=outer]='train';roles[ids%3==outer]='evaluation'
            folds[f'outer_{outer}']=roles
            training=ids[ids%3!=outer]
            for inner in range(2):
                sub=np.full(n,'excluded',dtype='U12')
                sub[training[training%2!=inner]]='train'
                sub[training[training%2==inner]]='evaluation'
                folds[f'outer_{outer}_inner_{inner}']=sub
        y=rng.normal(size=(n,2))
        with tempfile.TemporaryDirectory() as d:
            strata=Path(d)/'strata.parquet'
            pq.write_table(pa.Table.from_pylist([{'unit_id':int(i),'provider':'P','season':'unknown',
                'capture_count':20,'vector_sum_f64le':np.asarray(y[i]*20,dtype='<f8').tobytes(),
                'sum_squared_capture_norm':float(20*(y[i]@y[i]))} for i in ids]),strata)
            old=N.BANKS['7b']
            N.BANKS['7b']=(old[0],2)
            try:
                result,errors,stratum_errors=N.compare_native(units,folds,y,'7b',2000,strata)
            finally:
                N.BANKS['7b']=old
        self.assertEqual(len(result['selections']),3)
        self.assertTrue(all(r['common_supported_edf']==[8] for r in result['selections']))
        self.assertEqual(len([r for r in result['scores'] if r['model']=='M1' and r['edf']==16 and r['mse'] is None]),3)
        self.assertEqual(errors.num_rows,3*120*13)
        self.assertEqual(sum(x is None for x in errors['native_mse'].to_pylist()),3*120*8)
        selected={(r['unit_id'],r['model']):r['native_mse'] for r in errors.to_pylist()
                  if r['selected_by_inner']}
        self.assertEqual(stratum_errors.num_rows,n*5)
        for r in stratum_errors.to_pylist():
            self.assertAlmostEqual(r['capture_native_mse'],selected[(r['unit_id'],r['model'])],places=10)


if __name__=='__main__':
    unittest.main()
