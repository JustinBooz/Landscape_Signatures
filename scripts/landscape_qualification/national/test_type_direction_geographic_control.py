"""Generated known-answer checks; no actual E1 target files are opened."""
import unittest

import numpy as np

import e3_feasibility_benchmark as e3
import type_direction_transfer as e1
from type_direction_geographic_control import CAPACITIES, RANKS, _fit, _intersection_support, diagnostic, frozen_regions


def synthetic():
    xy=[];labels=[]
    for bx in range(36):
        for j in range(10):
            xy.append((e3.E0+20*bx+0.5+(j%5),e3.N0+20*(bx%4)+0.5+j//5))
            labels.append(j%2)
    xy=np.array(xy,dtype=np.float64);labels=np.array(labels,dtype=np.int64)
    y=np.zeros((len(xy),e3.D),dtype=np.float64)
    y[:,0]=0.01*xy[:,0]+2*labels
    y[:,1]=0.04*xy[:,1]+(np.arange(len(xy))%7)*0.1
    y[:,2]=np.sin(np.arange(len(xy))*0.1)
    return xy,y,labels


class GeographicControlTest(unittest.TestCase):
    def test_exact_frozen_m2_regions_and_training_only_centers(self):
        train=np.column_stack((np.linspace(2483,2700,100),np.sin(np.arange(100))*50+1100))
        ev=np.array([[2600.,1200.],[2601.,1201.]])
        for capacity in CAPACITIES:
            centers,a,b,seed=frozen_regions(train,ev,1,capacity)
            self.assertEqual(seed,1900+capacity)
            self.assertTrue(np.array_equal(centers,e3._centers(train,capacity,seed)))
            self.assertTrue(np.array_equal(a,np.argmax(e3._features(train,centers,'hard',1.0),axis=1)))
            self.assertTrue(np.array_equal(b,np.argmax(e3._features(ev,centers,'hard',1.0),axis=1)))
            changed=frozen_regions(train,ev+9999,1,capacity)
            self.assertTrue(np.array_equal(centers,changed[0]))
    def test_same_observations_training_type_origin_and_unsupported_cells(self):
        xy,y,labels=synthetic()
        def stub(train,ev,fold,capacity):
            centers=np.zeros((capacity,2),dtype=np.float64)
            return (centers,np.zeros(len(train),dtype=np.int64),
                    np.where(np.arange(len(ev))%5==0,1,0).astype(np.int64),fold*1000+900+capacity)
        # Keep the stub as one tuple expression to make its train-only group
        # assignment and deliberately unseen evaluation group explicit.
        d=diagnostic(xy,y,labels,['A','B'],region_constructor=stub)
        self.assertEqual(len(d['type_fold_rank_records']),3*2*len(RANKS)*len(CAPACITIES))
        self.assertEqual(sum(r['all_test_cells'] for r in d['type_fold_rank_records'] if r['rank']==1 and r['capacity']==39),len(y))
        supported=[r for r in d['type_fold_rank_records'] if r['rank']==1 and r['supported']]
        self.assertTrue(supported)
        self.assertTrue(any(r['unsupported_cells']>0 for r in supported))
        for r in supported:
            fold,c=r['fold'],r['category']
            tr,te=e3.buffered_masks(xy,e3.block_ids(xy),fold)
            eval_indices=np.flatnonzero(te)
            expected=eval_indices[(np.arange(len(eval_indices))%5!=0)&(labels[eval_indices]==c)]
            self.assertEqual(r['supported_cell_indices'],expected.tolist())
            mu=y[tr&(labels==c)].mean(axis=0)
            ix=np.array(r['supported_cell_indices'],dtype=np.int64)
            z=y[ix]-mu
            self.assertAlmostEqual(r['test_energy'],float(np.sum(z*z)),places=9)
            tb,_,_=e1._basis(y[tr&(labels==c)],64)
            pb,_,_=e1._basis(y[tr],64)
            self.assertAlmostEqual(r['type_projection_energy'],e1._energy(y[ix],mu,tb[:,:1]),places=8)
            self.assertAlmostEqual(r['geography_projection_energy'],e1._energy(y[ix],mu,pb[:,:1]),places=8)
            self.assertAlmostEqual(r['pooled_projection_energy'],e1._energy(y[ix],mu,pb[:,:1]),places=8)
            self.assertEqual(r['supported_cells'],len(ix))
            self.assertEqual(r['unsupported_cells'],r['all_test_cells']-len(ix))
            self.assertTrue(all(ix>=0))
        for capacity in CAPACITIES:
            a=next(x for x in d['aggregates'] if x['capacity']==capacity and x['rank']==1)
            self.assertEqual(a['supported_cells'],sum(r['supported_cells'] for r in supported if r['capacity']==capacity))
            self.assertAlmostEqual(a['type_minus_geography_fraction'],
                                   (a['type_projection_energy']-a['geography_projection_energy'])/a['test_energy'])
        self.assertTrue(all(not r['supported'] for r in d['type_fold_rank_records'] if r['rank']==64))
    def test_post_intersection_two_cell_two_block_gate(self):
        xy,y,labels=synthetic()
        def one_block(train,ev,fold,capacity):
            blocks=e1.block_coordinates(ev)
            unique=np.unique(blocks,axis=0)
            first=np.all(blocks==unique[0],axis=1)
            second=np.all(blocks==unique[1],axis=1)
            within=np.arange(len(ev))%10
            chosen=(first&(within%2==0))|(second&(within%2==1))
            return (np.zeros((capacity,2)),np.zeros(len(train),dtype=np.int64),
                    np.where(chosen,0,1).astype(np.int64),fold*1000+900+capacity)
        d=diagnostic(xy,y,labels,['A','B'],region_constructor=one_block)
        one=[r for r in d['type_fold_rank_records'] if r['rank']==1]
        self.assertTrue(any(r['pre_intersection_support_cells']>=2 and
                            r['pre_intersection_support_blocks']==1 and
                            'intersection_test_blocks_below_2' in r['intersection_support_reasons'] for r in one))
        self.assertTrue(all(not r['supported'] for r in one))
        reason,blocks=_intersection_support(np.array([0]),xy)
        self.assertEqual(blocks,1)
        self.assertIn('intersection_test_cells_below_2',reason)
        self.assertIn('intersection_test_blocks_below_2',reason)
    def test_eval_outcome_independence_and_zero_energy(self):
        xy,y,labels=synthetic()
        tr,te=e3.buffered_masks(xy,e3.block_ids(xy),0)
        z=y.copy();z[te]+=123.0
        for capacity in CAPACITIES:
            centers,a,b,seed=frozen_regions(xy[tr],xy[te],0,capacity)
            centers2,a2,b2,seed2=frozen_regions(xy[tr],xy[te],0,capacity)
            self.assertTrue(np.array_equal(centers,centers2))
            self.assertTrue(np.array_equal(a,a2))
            self.assertTrue(np.array_equal(b,b2))
            self.assertTrue(np.array_equal(_fit(y[tr])[0],_fit(z[tr])[0]))
        from type_direction_geographic_control import _common_energies
        common=np.flatnonzero(te)[:3]
        mu=y[common].copy()
        # Exact zero-energy endpoint values require a common training origin.
        same=np.repeat(mu[:1],len(common),axis=0)
        f=np.zeros_like(y);f[common]=same
        basis=np.eye(e3.D)[:,:1]
        e=_common_energies(f,common,np.zeros(len(y),dtype=np.int16),{0:basis},basis,basis,same[0],xy)
        self.assertEqual(e['test_energy'],0.0)
        self.assertEqual(e['type_projection_energy'],0.0)
        self.assertEqual(e['geography_projection_energy'],0.0)
        for c in (0,1):
            z[te&(labels==c)]=y[tr&(labels==c)].mean(axis=0)
        def all_one(train,ev,fold,capacity):
            return (np.zeros((capacity,2)),np.zeros(len(train),dtype=np.int64),
                    np.zeros(len(ev),dtype=np.int64),fold*1000+900+capacity)
        d=diagnostic(xy,z,labels,['A','B'],region_constructor=all_one)
        zero=[r for r in d['type_fold_rank_records'] if r['fold']==0 and r['rank']==1]
        self.assertEqual(len(zero),2*len(CAPACITIES))
        self.assertTrue(all(r.get('reason')==['zero_test_energy'] and not r['supported'] for r in zero))
    def test_all_ranks_required(self):
        xy,y,labels=synthetic()
        with self.assertRaisesRegex(ValueError,'all four'):
            diagnostic(xy,y,labels,['A','B'],ranks=(1,))
    def test_actual_requires_root_admission_before_source_reads(self):
        from type_direction_geographic_control import main
        with self.assertRaisesRegex(SystemExit,'root registration/admission required'):
            main(['--run'])


if __name__=='__main__': unittest.main()
