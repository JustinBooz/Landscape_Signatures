"""Tiny resident compact CUDA comparison against independent CPU actions."""
import unittest

import numpy as np

from scripts.landscape_qualification.national.bodily_cell_observation import (
    CellMomentBuilder,CellObservationOperator,pattern_from_endpoint_pairs)
from scripts.landscape_qualification.national.bodily_cell_cuda import ResidentCompactCUDAOperator
from scripts.landscape_qualification.national.test_bodily_q_action import fixture


class ResidentCompactCUDATest(unittest.TestCase):
    def test_all_actions_compact_and_device_uuid(self):
        try:
            import torch
            if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        except ImportError:
            self.skipTest('torch unavailable')
        B,chunk,q,h=fixture()
        nodes=np.unique(np.r_[chunk.u,chunk.v])
        u=np.searchsorted(nodes,chunk.u);v=np.searchsorted(nodes,chunk.v)
        ptr,col=pattern_from_endpoint_pairs(len(nodes),u,v)
        val=np.zeros((len(col),64),np.float64)
        builder=CellMomentBuilder(ptr,col,val,len(q),float(chunk.g.sum()),
                                  source_binding={'fixture':'seed_2481'},global_nodes=nodes)
        builder.add_chunk(chunk);builder.finish()
        cpu=CellObservationOperator(B,ptr,col,val,len(q),source_binding={'fixture':'seed_2481'},
                                    global_nodes=nodes,row_block=2,max_block_nnz=5)
        dev=torch.device('cuda:0')
        uuid=str(torch.cuda.get_device_properties(dev).uuid)
        with self.assertRaisesRegex(RuntimeError,'UUID'):
            ResidentCompactCUDAOperator(B,ptr,col,val,nodes,len(q),source_binding={'fixture':'bad'},
                device='cuda:0',expected_device_uuid='incorrect',max_h_block=5,min_free_bytes=0)
        gpu=ResidentCompactCUDAOperator(B,ptr,col,val,nodes,len(q),
            source_binding={'fixture':'seed_2481'},device='cuda:0',
            expected_device_uuid=uuid,max_h_block=5,min_free_bytes=0)
        qcpu=np.zeros_like(q);hcpu=np.zeros_like(h);backcpu=np.zeros_like(q)
        cpu.action_q(q,qcpu)
        cpu.action_q_to_h_block(q,B,hcpu)
        cpu.action_h_block_to_q(h,B,backcpu)
        qgpu=np.zeros_like(q[nodes]);hgpu=np.zeros_like(h[nodes]);backgpu=np.zeros_like(q[nodes])
        gpu.action_q(q[nodes],qgpu)
        gpu.action_q_to_h_block(q[nodes],B,hgpu)
        gpu.action_h_block_to_q(h[nodes],B,backgpu)
        np.testing.assert_allclose(qgpu,qcpu[nodes],rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(hgpu,hcpu[nodes],rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(backgpu,backcpu[nodes],rtol=2e-12,atol=2e-12)
        self.assertAlmostEqual(float(np.sum(hgpu*h[nodes])),float(np.sum(q[nodes]*backgpu)),places=10)
        # Device arrays remain resident throughout the action and accumulate.
        qdev=torch.as_tensor(q[nodes],dtype=torch.float64,device=dev)
        outdev=torch.zeros_like(qdev)
        gpu.action_q(qdev,outdev)
        np.testing.assert_allclose(outdev.cpu().numpy(),qcpu[nodes],rtol=2e-12,atol=2e-12)
        self.assertEqual(gpu.memory_contract(5)['resident_csr_bytes'],
                         8*(64*len(col)+len(ptr)+len(col)))


if __name__=='__main__':unittest.main()
