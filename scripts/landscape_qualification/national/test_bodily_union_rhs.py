"""Independent two-node biased-weight first-moment RHS and fail-closed fixture."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.bodily_fit_inputs import FullGraphFitInputs
from scripts.landscape_qualification.national.bodily_union_rhs import prepare, run
from scripts.landscape_qualification.national.test_bodily_fit_inputs import FitInputsTest


def write(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True))


class UnionRHSTest(unittest.TestCase):
    def fixture(self,root):
        kw,h,items,g=FitInputsTest().fixture(root)
        kw['nodes']=2
        union=kw['union_root']
        reg=union/'registration.json';d=json.loads(reg.read_text());d['graph_nodes']=2;write(reg,d)
        op=union/'operator/receipt.json';d=json.loads(op.read_text());d['node_count']=2;write(op,d)
        obs=union/'observation/receipt.json';o=json.loads(obs.read_text());o['n_nodes']=2
        mom=union/'moments/complete.json';m=json.loads(mom.read_text())
        for i in range(2):
            p=union/'moments'/f'chunk_{i:05d}.npz'
            with np.load(p) as z:
                payload={key:z[key] for key in z.files}
            payload['u']=np.minimum(payload['u'],1)
            payload['v']=np.minimum(payload['v'],1)
            np.savez(p,**payload)
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            m['output_chunk_sha256'][i]=digest
            o['chunks'][i]['moment_sha256']=digest
            items[i]['u']=payload['u'];items[i]['v']=payload['v']
        write(mom,m);write(obs,o)
        return kw,h,items,g

    def test_two_node_biased_weight_dense_rhs_and_resumable_completion(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);kw,h,items,g=self.fixture(root)
            adapter=FullGraphFitInputs(**kw)
            output=root/'rhs'
            spec=prepare(adapter,output,expected_binding=adapter.binding_sha256,
                         h_column=0,q_first=1,q_width=3)
            self.assertEqual(spec['columns'],[0,1,2,3])
            result=run(adapter,output,expected_binding=adapter.binding_sha256,
                       h_column=0,q_first=1,q_width=3)
            self.assertEqual(result['status'],'complete_both_physical_rhs')
            expected=np.zeros((2,4),np.float64)
            for item in items:
                for row,fit_id in enumerate(item['fitmap']):
                    if fit_id<0:continue
                    for j in range(item['ptr'][row],item['ptr'][row+1]):
                        term=(g[fit_id]/7.5)*np.asarray(h[fit_id],np.float64)
                        expected[item['u'][j]]+=term*item['first'][j,0]
                        expected[item['v'][j]]+=term*item['first'][j,1]
            actual=np.column_stack((np.load(output/'h0.npy'),
                                    np.load(output/'q64.npy')))
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-15)
            self.assertEqual(json.loads((output/'h0.json').read_text())['columns'],[0])
            digest=hashlib.sha256(np.ascontiguousarray(actual[:,1:]).tobytes()).hexdigest()
            self.assertEqual(json.loads((output/'q64.json').read_text())['verification']['payload_sha256'],digest)
            self.assertFalse((output/'q64.npy.tmp').exists())
            again=run(adapter,output,expected_binding=adapter.binding_sha256,
                      h_column=0,q_first=1,q_width=3)
            self.assertEqual(again['status'],'complete_both_physical_rhs')

    def test_binding_and_partial_output_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);kw,_,_,_=self.fixture(root)
            adapter=FullGraphFitInputs(**kw);output=root/'rhs'
            with self.assertRaisesRegex(ValueError,'binding SHA'):
                prepare(adapter,output,expected_binding='0'*64,h_column=0,q_first=1,q_width=3)
            prepare(adapter,output,expected_binding=adapter.binding_sha256,
                    h_column=0,q_first=1,q_width=3)
            (output/'h0.npy.tmp').write_bytes(b'partial')
            with self.assertRaisesRegex(ValueError,'partial/unregistered'):
                run(adapter,output,expected_binding=adapter.binding_sha256,
                    h_column=0,q_first=1,q_width=3)
            self.assertEqual((output/'h0.npy.tmp').read_bytes(),b'partial')


if __name__=='__main__':unittest.main()
