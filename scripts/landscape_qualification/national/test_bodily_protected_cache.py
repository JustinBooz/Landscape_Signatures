"""Tiny guard/identity fixtures; no protected archive is opened."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.landscape_qualification.national import bodily_protected_cache as P


def _write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True))
    return {'path': str(path), 'sha256': P._sha(path)}


class ProtectedCacheFixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.output=self.root/'output'
        self.output.mkdir()
        self.partition=_write(self.root/'part.json',{'status':'complete'})
        self.flat=self.root/'flat.json'
        _write(self.flat,{'layout_sha256':'f'*64})
        self.state=self.root/'state.pt'
        self.state.write_bytes(b'frozen state fixture')
        fit={'identity':{'stream':'fit','owner':'visual-shared',
            'W':'6a7ca6cec27b08cafdb9e561b20b058c1c670579ca5ce71e0d105f21ed77f913',
            'B':'22171bbafe160f9adbb43f8838e6a991a6273286b253eeba4cc08e4bc5a04f61',
            'means':'8a355648bc454d4951a896734adf3e8e7109a7df3b6d3012c2ed3af51d83995d',
            'code':P.H.CACHE_CODE,'lambda_a':0.01,'lambda_q':0.01},
            'meta':{'trial_hash':'9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'}}
        self.fit=self.root/'fit.json'
        _write(self.fit,fit)
        self.graph='g'*64
        reg=_write(self.root/'reg.json',{'status':'registered_before_run','n':23_816_751,
            'H':2048,'Q':64,'fit_binding_sha256':'3def9a88c61ae94263901e11cb89fcfef0219009d3f55edd8513a34f5216982d',
            'kappa':0.001,'lambda_h':110.0,'lambda_q':110.0})
        model=_write(self.root/'model.json',{'status':'complete_original_physical_qualified',
            'registration_sha256':reg['sha256'],
            'physical':{'h_relative':4e-9,'q_relative':5e-9,'global_relative':4.5e-9,
                'worst_relative':5e-9,'rtol':1e-8,'structured_H_blocks':256,
                'q_sha256':'a'*64}})
        baseline=_write(self.root/'baseline.json',{'status':'complete',
            'observation_scope':'train-only original H/Q objective; no selection/test targets',
            'candidates':[{'inverse_kappa_metres':1000,'lambda_float64':110.0,'kappa_float64':0.001}]})
        selected=_write(self.root/'selected.json',{'status':'frozen_before_protected_test',
            'inverse_kappa_metres':1000,'lambda':110.0,'kappa':0.001})
        maps=_write(self.root/'maps.json',{'status':'frozen_before_protected_test',
            'graph_sha256':self.graph,'model_receipt_sha256':model['sha256']})
        self.freeze=self.root/'freeze.json'
        self.freeze_obj={'schema':'bodily_final_validation_freeze/1',
            'status':'frozen_before_protected_test','expected_test_captures':2,
            'graph_sha256':self.graph,'partition_receipt_sha256':self.partition['sha256'],
            'flat_archive_layout_sha256':'f'*64,'output_root':str(self.output),
            'fit_manifest_sha256':P._sha(self.fit),'frozen_state_sha256':P._sha(self.state),
            'model':model,'baseline':baseline,'selected_parameters':selected,
            'map_rules':maps,'model_registration':reg}
        _write(self.freeze,self.freeze_obj)
        for name,value in {'TEST_CAPTURES':2,'FIT_MANIFEST_SHA':P._sha(self.fit),
                           'OCTOBER_STATE_SHA':P._sha(self.state),
                           'GRAPH_SHA':self.graph,'PARTITION_SHA':self.partition['sha256'],
                           'FLAT_LAYOUT_SHA':'f'*64,'PARTITION_RECEIPT':Path(self.partition['path']),
                           'FLAT_COMPLETE':self.flat}.items():
            p=patch.object(P,name,value)
            p.start();self.addCleanup(p.stop)

    def _build(self, **kw):
        return P.build_guarded_cache(SimpleNamespace(gen='fixture',verify=lambda x: {'extra':{}}),
            freeze_path=self.freeze,fit_manifest_path=self.fit,state_path=self.state,
            output_root=self.output,**kw)

    def test_incomplete_freeze_never_opens_protected_source(self):
        item=self.freeze_obj['selected_parameters']
        record=json.loads(Path(item['path']).read_text());record['status']='draft'
        item.update(_write(Path(item['path']),record))
        _write(self.freeze,self.freeze_obj)
        with patch.object(P.RL,'open_confirmation',side_effect=AssertionError('opened')):
            with self.assertRaisesRegex(ValueError,'not accepted'):
                self._build()

    def test_partition_change_never_opens_protected_source(self):
        Path(self.partition['path']).write_text('{}')
        with patch.object(P.RL,'open_confirmation',side_effect=AssertionError('opened')):
            with self.assertRaisesRegex(ValueError,'partition receipt changed'):
                self._build()

    def test_unqualified_physical_model_never_opens_protected_source(self):
        item=self.freeze_obj['model']
        record=json.loads(Path(item['path']).read_text())
        record['physical']['q_relative']=1.1e-8
        item.update(_write(Path(item['path']),record))
        _write(self.freeze,self.freeze_obj)
        with patch.object(P.RL,'open_confirmation',side_effect=AssertionError('opened')):
            with self.assertRaisesRegex(ValueError,'original physical residual'):
                self._build()

    def test_guarded_build_and_complete_reuse(self):
        order=[]
        class Column:
            def to_numpy(self, dtype):return np.array([2,1,2],dtype=dtype)
        class Source:
            views={'capture_id':Column()}
            info={'reader':'fixture'}
            def views_sha(self):return 'v'*64
            def batches(self):
                order.append('batches')
                return iter([object()])
        class Builder:
            def __init__(self, state, *, level, capture_ids, path, rule):
                self.path=path
                np.save(path,np.zeros((2,2112),np.float32))
            def add(self,batch):pass
            def finalize(self,meta):
                arrays={'h':np.load(self.path),'capture':np.array([1,2],np.int64),
                    'weight':np.ones(2),'delta':np.ones(2,bool),
                    'coords':np.zeros((2,2)),'d1':np.ones(2),
                    'cells':np.zeros((2,64)),'n_views':np.array([1,2],np.int32)}
                return SimpleNamespace(N=2,K=2112,a=arrays,meta=meta)
        state=SimpleNamespace(W='W',B='B',mu_c='means',pen=SimpleNamespace(lambda_a=0.01,lambda_q=0.01))
        with patch.object(P.F,'_load',return_value=(state,None)), \
             patch.object(P,'_validate_state'), \
             patch.object(P.H,'head_rule',return_value={}), \
             patch.object(P.H,'_gate'), \
             patch.object(P.H,'_tensor_sha',side_effect=lambda x:x), \
             patch.object(P.H,'CacheBuilder',Builder), \
             patch.object(P.RL,'open_confirmation',side_effect=lambda *x:order.append('open')), \
             patch.object(P.E,'stream_source',side_effect=lambda *a,**k:(order.append('source'),Source())[1]) as source:
            result=self._build()
            self.assertEqual(result['capture_count'],2)
            self.assertEqual(order,['open','source','batches'])
            self.assertEqual(source.call_args.kwargs['stage'],'final_test')
            self.assertEqual(source.call_args.kwargs['block'],'capture_track_test')
            with patch.object(P.H,'CacheBuilder',side_effect=AssertionError('rebuilt')):
                result2=self._build()
            self.assertEqual(result2['files'],result['files'])
            directory=Path(result['files']['h']['path']).parent
            (directory/'manifest.json').unlink()
            (directory/'cells.npy.tmp').write_bytes(b'interrupted output')
            resumed=self._build()
            self.assertEqual(resumed['capture_count'],2)
            self.assertEqual(json.loads((directory/'progress.json').read_text())['attempt'],2)
            target=Path(result['files']['h']['path'])
            target.write_bytes(target.read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError,'output changed'):
                self._build()


if __name__=='__main__':
    unittest.main()
