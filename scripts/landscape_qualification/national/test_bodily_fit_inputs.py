"""Tiny full-graph attachment/RHS fixture with independent dense first moments."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.landscape_qualification.national.bodily_fit_inputs import FullGraphFitInputs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True))


class FitInputsTest(unittest.TestCase):
    def fixture(self, root):
        union, fit, stage = root/'union', root/'fit', root/'stage'
        graph, state = root/'graph.json', root/'frozen_B.pt'
        graph.write_text('{"graph":"tiny-full-union"}')
        state.write_bytes(b'frozen-state-fixture')
        graph_id = dict(path=str(graph.resolve()), bytes=graph.stat().st_size,
                        mtime_ns=graph.stat().st_mtime_ns)
        domain_binding = dict(graph_manifest=graph_id, schema='tiny-domain')
        cells = np.zeros((3,64), np.float64)
        cells[np.arange(3),[0,1,2]] = 1.0
        weight = np.array([2.,3.,4.]); delta = np.array([1.,.5,1.])
        h = np.array([[1.,2.,3.,4.],[5.,6.,7.,8.],[9.,10.,11.,12.]],np.float32)
        fit.mkdir()
        for name, value in [('cells',cells),('weight',weight),('delta',delta),('h',h)]:
            np.save(fit/f'{name}.npy',value)
        (fit/'d1.npy').write_bytes(b'protected-d1-unused')
        write_json(fit/'manifest.json',{'meta':{'K':4,'B_sha256':'a'*64}})
        stage.mkdir()
        target=np.lib.format.open_memmap(stage/'h_columns.npy',mode='w+',
                        dtype='float32',shape=h.shape,fortran_order=True)
        target[:]=h;target.flush();del target
        source=fit/'h.npy'
        write_json(stage/'tiles.json', dict(status='complete',target_order='F',
            target=str((stage/'h_columns.npy').resolve()),
            binding=dict(source_shape=[3,4],source_dtype='float32',
                         source=str(source.resolve()),source_size=source.stat().st_size,
                         source_mtime_ns=source.stat().st_mtime_ns),
            logical_sha256=hashlib.sha256(h.tobytes()).hexdigest()))
        write_json(union/'registration.json',dict(graph_manifest_sha256=digest(graph),
                                                 graph_nodes=3,population=4))
        write_json(union/'domain/complete.json',dict(status='complete',rows=4,chunks=2,
                                                    binding=domain_binding))
        write_json(union/'operator/receipt.json',dict(status='complete',node_count=3))
        chunks = [
            dict(fitmap=np.array([0,-1],np.int64),ptr=np.array([0,1,2]),
                 u=np.array([0,2]),v=np.array([1,2]),
                 first=np.array([[.25,.75],[.5,.5]])),
            dict(fitmap=np.array([1,2],np.int64),ptr=np.array([0,1,2]),
                 u=np.array([1,0]),v=np.array([2,2]),
                 first=np.array([[.5,.5],[1.,0.]]))]
        moment_hashes=[]; observation_chunks=[]
        for i,item in enumerate(chunks):
            mp=union/'moments'/f'chunk_{i:05d}.npz'
            rp=union/'observation'/f'fit_rows_{i:05d}.npy'
            mp.parent.mkdir(parents=True,exist_ok=True)
            rp.parent.mkdir(parents=True,exist_ok=True)
            a,b=item['first'][:,0],item['first'][:,1]
            second=np.column_stack((a*a,a*b,b*b))
            np.savez(mp,candidate_ptr=item['ptr'],u=item['u'],v=item['v'],
                     first=item['first'],second=second)
            np.save(rp,item['fitmap'])
            moment_hashes.append(digest(mp))
            observation_chunks.append(dict(chunk=i,moment_sha256=digest(mp),
                                           mapping_sha256=digest(rp)))
        write_json(union/'moments/complete.json',dict(status='complete',rows=4,
            chunks=2,domain_binding=domain_binding,graph_manifest=graph_id,
            output_chunk_sha256=moment_hashes))
        write_json(union/'observation/receipt.json',dict(
            status='complete_full_observation_system',n_nodes=3,
            original_fit_rows=3,unresolved_fit_rows=0,unresolved_G=0.0,
            original_G=7.5,binding=dict(chunks=2,graph_manifest=graph_id),
            fit_metadata_bindings={name:dict(bytes=(fit/f'{name}.npy').stat().st_size,
                                              path=str((fit/f'{name}.npy').resolve()))
                                   for name in ('weight','delta')},
            chunks=observation_chunks))
        return dict(union_root=union,fit_root=fit,stage_root=stage,
                    graph_manifest=graph,frozen_B_state=state,
                    expected_graph_sha256=digest(graph),fit_rows=3,release_rows=4,
                    nodes=3,width=4,chunks=2,max_rhs_columns=2), h, chunks, weight*delta

    def test_all_original_fit_chunks_and_streamed_rhs(self):
        with tempfile.TemporaryDirectory() as d:
            kw,h,moments,g=self.fixture(Path(d))
            original_load=np.load
            def guarded_load(file,*args,**kwargs):
                if Path(file).name in ('h_columns.npy','h.npy','d1.npy'):
                    raise AssertionError('outcome opened during construction')
                return original_load(file,*args,**kwargs)
            with mock.patch('scripts.landscape_qualification.national.bodily_fit_inputs.np.load',
                            side_effect=guarded_load):
                adapter=FullGraphFitInputs(**kw)
            self.assertEqual(adapter.G,7.5)
            self.assertEqual(len(adapter.binding_sha256),64)
            with mock.patch('scripts.landscape_qualification.national.bodily_fit_inputs._sha',
                            side_effect=AssertionError('rehash on action')):
                chunks=list(adapter.chunks_factory())
            self.assertEqual(len(chunks),2)
            np.testing.assert_array_equal(chunks[0].g,[2.])
            np.testing.assert_array_equal(chunks[1].g,[1.5,4.])
            self.assertEqual(sum(map(lambda c:len(c.g),chunks)),3)
            self.assertEqual([len(c.u) for c in chunks],[1,2])
            expected=np.zeros((3,4),np.float64)
            for i,items in enumerate(moments):
                for row,fit_id in enumerate(items['fitmap']):
                    if fit_id<0:continue
                    for j in range(items['ptr'][row],items['ptr'][row+1]):
                        w=g[fit_id]/7.5
                        h64=np.asarray(h[fit_id],np.float64)
                        expected[items['u'][j]]+=w*items['first'][j,0]*h64
                        expected[items['v'][j]]+=w*items['first'][j,1]*h64
            actual=np.empty_like(expected)
            adapter.fill_rhs_block(actual[:,:2],0,candidate_tile=1)
            adapter.fill_rhs_block(actual[:,2:],2,candidate_tile=1)
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-15)
            self.assertEqual(adapter.binding_sha256,FullGraphFitInputs(**kw).binding_sha256)

    def test_bad_graph_or_stage_refused_before_outcome_open(self):
        with tempfile.TemporaryDirectory() as d:
            kw,_,_,_=self.fixture(Path(d))
            bad=dict(kw,expected_graph_sha256='0'*64)
            with self.assertRaisesRegex(ValueError,'graph manifest SHA'):
                FullGraphFitInputs(**bad)
            receipt=kw['stage_root']/'tiles.json'
            obj=json.loads(receipt.read_text());obj['status']='partial'
            write_json(receipt,obj)
            with self.assertRaisesRegex(ValueError,'complete bound full-column'):
                FullGraphFitInputs(**kw)

    def test_changed_bound_fit_metadata_refuses_repeated_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            kw,_,_,_=self.fixture(Path(d))
            adapter=FullGraphFitInputs(**kw)
            list(adapter.chunks_factory())
            weight=kw['fit_root']/'weight.npy';st=weight.stat()
            os.utime(weight,ns=(st.st_atime_ns,st.st_mtime_ns+1))
            with self.assertRaisesRegex(ValueError,'bound input changed: weight'):
                list(adapter.chunks_factory())


if __name__ == '__main__':
    unittest.main()
