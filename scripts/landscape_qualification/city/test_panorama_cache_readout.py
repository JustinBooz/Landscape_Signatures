"""Known-answer tests for the cached Step 9 panorama adapter."""
from __future__ import annotations

import unittest

import numpy as np
from scipy import sparse

from scripts.landscape_qualification.city.panorama_cache_readout import (
    DECLARED_AREA, attention_edges, graph_readout, kernel2, kernel3,
    local_rays, moments_dense, moments_sparse, positions,
)


class CacheReadoutTests(unittest.TestCase):
    def test_producer_to_rhs_up_orientation(self):
        phi,lat,_=local_rays(8)
        self.assertGreater(lat[0],0)  # upper raster row is positive up
        self.assertLess(lat[-1],0)
        self.assertGreater(phi[0],0)  # image left is positive descriptor Y
        self.assertLess(phi[7],0)
        u_px=(.5)*518/8-.5
        v_px=(.5)*518/8-.5
        u=(u_px-259)/259
        v=(v_px-259)/259
        self.assertAlmostEqual(phi[0],-np.arctan(u),places=12)
        self.assertAlmostEqual(lat[0],-np.arctan2(v,np.sqrt(1+u*u)),places=12)

    def test_common_band_exact_area(self):
        for n in (1,8,33):
            self.assertAlmostEqual(4*local_rays(n)[2].sum(),DECLARED_AREA,places=11)

    def test_yaw_and_cyclic_relabel(self):
        rng=np.random.default_rng(401)
        field=rng.normal(size=(4*64,3))
        observed=rng.random(4*64)>.2
        base=moments_dense(field,observed,n=8)
        shifted=moments_dense(field,observed,n=8,yaw=.37)
        for m in range(3):
            np.testing.assert_allclose(shifted.values[:,:,m],base.values[:,:,m]*np.exp(-1j*m*.37),atol=1e-12)
        self.assertAlmostEqual(kernel2(base.values,shifted.values),kernel2(base.values,base.values),places=11)
        self.assertAlmostEqual(kernel3(base.values,shifted.values),kernel3(base.values,base.values),places=11)
        order=[1,2,3,0]
        cycled=np.concatenate([field[s*64:(s+1)*64] for s in order])
        mask=np.concatenate([observed[s*64:(s+1)*64] for s in order])
        moved=moments_dense(cycled,mask,n=8,face_order=order)
        np.testing.assert_allclose(moved.values,base.values,atol=1e-12)

    def test_row_permutation_mask_and_sparse(self):
        rng=np.random.default_rng(402)
        field=rng.uniform(size=(256,4))
        field[field<.7]=0
        mask=rng.random(256)>.25
        base=moments_dense(field,mask,n=8)
        sm,cov=moments_sparse(sparse.csr_matrix(field),mask,n=8)
        np.testing.assert_allclose(sm,base.values,atol=1e-12)
        self.assertAlmostEqual(cov,base.coverage)
        phi,lat,weight=positions(8)
        p=rng.permutation(256)
        from scripts.landscape_qualification.national.panorama_geometry import spherical_moments
        moved=spherical_moments(phi[p],lat[p],weight[p],field[p],max_elevation_order=2,
                                max_azimuth_order=2,observed=mask[p],declared_area=4*np.pi)
        np.testing.assert_allclose(moved.values,base.values,atol=1e-12)
        hidden=field.copy();hidden[~mask]=np.nan
        hidden_result=moments_dense(hidden,mask,n=8)
        np.testing.assert_allclose(hidden_result.values,base.values,atol=1e-12)
        self.assertLess(base.coverage,1)

    def test_same_content_rearrangement(self):
        field=np.zeros((256,2))
        field[0:64,0]=1
        field[64:128,1]=1
        changed=field.copy()
        changed[64:128,1]=0
        changed[128:192,1]=1
        a=moments_dense(field,np.ones(256,bool),n=8).values
        b=moments_dense(changed,np.ones(256,bool),n=8).values
        np.testing.assert_allclose(a[:,0,0],b[:,0,0],atol=1e-12)
        self.assertGreater(np.max(abs(a-b)),.01)
        self.assertNotAlmostEqual(kernel2(a,a),kernel2(a,b),places=5)

    def test_implicit_full_cross_oracle(self):
        rng=np.random.default_rng(403)
        a=rng.normal(size=(2,2,3))+1j*rng.normal(size=(2,2,3))
        b=rng.normal(size=(2,2,3))+1j*rng.normal(size=(2,2,3))
        def k2_explicit(x,y):
            return sum(float(np.real(np.vdot(np.outer(x[:,:,m].ravel(),x[:,:,m].ravel().conj()),
                                               np.outer(y[:,:,m].ravel(),y[:,:,m].ravel().conj())))) for m in (1,2))
        def tensor(x):
            u=x[:,:,1].ravel();v=x[:,:,2].ravel()
            return np.einsum('i,j,k->ijk',u,u,v.conj())
        self.assertAlmostEqual(kernel2(a,b),k2_explicit(a,b),places=10)
        self.assertAlmostEqual(kernel3(a,b),float(np.real(np.vdot(tensor(a),tensor(b)))),places=10)
        self.assertGreaterEqual(kernel2(a,a),0)
        self.assertGreaterEqual(kernel3(a,a),0)
        gram=np.array([[kernel2(x,y)+kernel3(x,y) for y in (a,b)] for x in (a,b)])
        self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(),-1e-9)

    def test_cross_channel_and_cross_frequency_phase_controls(self):
        # Independent channel rotations leave per-channel powers unchanged.
        a=np.zeros((2,1,3),np.complex128)
        a[:,0,1]=[1+0j,.7+.2j];a[:,0,2]=[.5+.3j,.8-.1j]
        b=a.copy();b[1,0,1]*=np.exp(.63j);b[1,0,2]*=np.exp(1.26j)
        np.testing.assert_allclose(abs(a)**2,abs(b)**2)
        self.assertNotAlmostEqual(kernel2(a,a),kernel2(a,b),places=5)
        # Frequency-specific common rotations leave K2 unchanged, but the
        # relative m=1,m=2 phase survives in the cubic block.
        c=a.copy();c[:,:,1]*=np.exp(.41j);c[:,:,2]*=np.exp(.13j)
        self.assertAlmostEqual(kernel2(a,a),kernel2(a,c))
        self.assertNotAlmostEqual(kernel3(a,a),kernel3(a,c),places=5)
        # Reflection conjugates the Fourier coefficients; signed relative
        # phases remain distinguishable unless the field is mirror symmetric.
        mirror=a.conjugate()
        self.assertNotAlmostEqual(kernel2(a,a),kernel2(a,mirror),places=5)

    def test_native_part_relabel_and_graph_node_permutation(self):
        labels=np.arange(1089,dtype=np.uint8)%2
        observed=np.ones(1089,bool)
        pp=np.zeros((8,8));pp[0,1]=.3;pp[1,0]=.7
        a=attention_edges(labels,observed,pp)
        perm=labels.copy();perm[labels==0]=1;perm[labels==1]=0
        flip=pp.copy();flip[0,1]=pp[1,0];flip[1,0]=pp[0,1]
        self.assertEqual(a,attention_edges(perm,observed,flip))
        nodes=[{'layer':12,'heap_id':7,'exists':True,'centroid_row':10.,'centroid_col':10.,'area_share':.5},
               {'layer':12,'heap_id':8,'exists':True,'centroid_row':20.,'centroid_col':20.,'area_share':.5}]
        edge={'layer':12,'node_a':7,'node_b':8,'both_exist':True,'attention_a_to_b':.3,
              'attention_b_to_a':.7,'touches':True,'shared_boundary_4c':2.,
              'relative_depth':'a_nearer','occludes':'b_occludes_a'}
        rows={'nodes':nodes,'edges':[edge],'relations':[]}
        first=graph_readout(rows,12)
        changed={'nodes':[dict(n,heap_id=15 if n['heap_id']==7 else 16) for n in reversed(nodes)],
                 'edges':[dict(edge,node_a=16,node_b=15,
                                attention_a_to_b=edge['attention_b_to_a'],
                                attention_b_to_a=edge['attention_a_to_b'],
                                relative_depth='b_nearer',occludes='a_occludes_b')],'relations':[]}
        self.assertEqual(first,graph_readout(changed,12))
        self.assertEqual(first['observed_depth_order_directed'],2)
        neutral=dict(edge,relative_depth='indeterminate',occludes='none')
        neutral_result=graph_readout({'nodes':nodes,'edges':[neutral],'relations':[]},12)
        self.assertEqual(neutral_result['observed_depth_order_directed'],2)
        self.assertEqual(neutral_result['determined_depth_order_directed'],0)
        self.assertEqual(neutral_result['determined_occlusion_directed'],0)


if __name__=='__main__':unittest.main()
