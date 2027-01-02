"""Tiny original-ID P1, support-interval and streamed-map fixtures."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .bodily_field_map import FieldBank
from .national_network_graph import NODE_DTYPE,SEGMENT_DTYPE


def _put(path,obj):path.write_text(json.dumps(obj,sort_keys=True)+'\n')
def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class FieldMapFixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        p=Path(self.tmp.name);self.bank=p/'bank';self.graph=p/'graph';self.support=p/'support'
        for d in (self.bank/'h_blocks',self.graph,self.support):d.mkdir(parents=True)
        nodes=np.zeros(4,NODE_DTYPE)
        nodes['node_id']=[100,101,102,999];nodes['x']=[0,10,110,300]
        nodes['y']=[0,0,0,100]
        seg=np.zeros(3,SEGMENT_DTYPE)
        seg['way_id']=[7,8,9];seg['ordinal']=[0,0,0]
        seg['u']=[0,0,1];seg['v']=[1,1,2]
        seg['u_id']=[100,100,101];seg['v_id']=[101,101,102]
        seg['x0']=[0,0,10];seg['x1']=[10,10,110]
        seg['length_m']=[10,10,100]
        seg['access']=[4,1,2];seg['direction']=[1,2,0]
        seg['bridge']=[b'yes',b'no',b'no'];seg['layer']=[b'1',b'0',b'0']
        np.save(self.graph/'nodes.npy',nodes)
        np.save(self.graph/'segments.npy',seg)
        _put(self.graph/'manifest.json',dict(status='complete',nodes=4,segments=3,
            node_accounting=dict(old_nodes=3),segment_accounting=dict(old_segments=2),
            outputs={name:dict(sha256=_sha(self.graph/name)) for name in
                     ('nodes.npy','segments.npy')}))
        h=np.zeros((4,8),np.float64);h[:,0]=[10,1,2,20]
        hpath=self.bank/'h_blocks/h_0000_0008.npy';np.save(hpath,h)
        q=np.zeros((4,64),np.float64);q[:,0]=[5,1,2,7]
        mm=np.memmap(self.bank/'q_structured.dat',mode='w+',dtype='<f8',shape=(4,64));mm[:]=q;mm.flush();del mm
        np.save(self.bank/'component_roots.npy',np.array([0,3],np.int32))
        np.save(self.bank/'component_labels.npy',np.array([0,0,0,1],np.int32))
        q_sha=_sha(self.bank/'q_structured.dat')
        _put(self.bank/'h_candidate_manifest.json',dict(status='accepted',
            registration_sha256='registration-fixture',q_sha256=q_sha,blocks={
            'h_0000_0008.npy':dict(shape=[4,8],sha256=_sha(hpath))}))
        _put(self.bank/'production_receipt.json',dict(status='complete_original_physical_qualified',
            registration_sha256='registration-fixture',
            q_structured=dict(path=str(self.bank/'q_structured.dat'),shape=[4,64],
                              dtype='float64',sha256=q_sha),
            h_candidate_manifest=str(self.bank/'h_candidate_manifest.json'),
            component_coordinates=dict(roots_sha256=_sha(self.bank/'component_roots.npy'),
                                       labels_sha256=_sha(self.bank/'component_labels.npy'))))
        intervals=np.zeros(1,dtype=[('segment_row','<i4'),('t0','<f8'),('t1','<f8')])
        intervals['segment_row']=2;intervals['t0']=.4;intervals['t1']=.6
        np.save(self.support/'support_intervals.npy',intervals)
        np.save(self.support/'support_ptr.npy',np.array([0,0,0,1],np.int64))
        np.save(self.support/'node_distance_m.npy',np.array([50,40,40,np.inf]))
        _put(self.support/'complete.json',dict(status='complete',
            registration=dict(graph_sha256=_sha(self.graph/'manifest.json'),nodes=4,segments=3),
            output_files={name:str(self.support/name) for name in
                ('support_intervals.npy','support_ptr.npy','node_distance_m.npy')},
            output_sha256={name:_sha(self.support/name) for name in
                ('support_intervals.npy','support_ptr.npy','node_distance_m.npy')}))
        B=np.zeros((64,8,64),np.float64);B[0,0,0]=2
        self.B=B
        self.reader=FieldBank(bank_root=self.bank,graph_root=self.graph,support_root=self.support,
            graph_sha256=_sha(self.graph/'manifest.json'),n=4,m=3,h_width=8,q_width=64,
            old_segments=2,frozen_B=B,
            frozen_B_sha256=hashlib.sha256(B.tobytes()).hexdigest(),
            fixture_B_sha256=hashlib.sha256(B.tobytes()).hexdigest())

    def test_nodes_physical_coordinates_and_no_fit_component(self):
        x=self.reader.node(np.array([0,1,2,3]),axes=[0],cell=0)
        np.testing.assert_array_equal(x['original_node_id'],[100,101,102,999])
        np.testing.assert_allclose(x['H'][:,0],[10,11,12,20])
        np.testing.assert_allclose(x['Q'][:,0],[5,6,7,7])
        np.testing.assert_allclose(x['H_plus_BQ'][:,0],[20,23,26,34])
        np.testing.assert_array_equal(x['no_positive_fit_component'],[False,False,False,True])
        np.testing.assert_array_equal(x['graph_domain_extension'],[False,False,False,True])

    def test_parallel_edges_long_interval_and_signed_difference(self):
        a=self.reader.edge(np.array([0,1,2]),np.array([.5,.5,.5]),axes=[0],cell=0)
        np.testing.assert_array_equal(a['way_id'],[7,8,9])
        np.testing.assert_allclose(a['H'][:,0],[10.5,10.5,11.5])
        np.testing.assert_allclose(a['H_along_edge_change_per_m'][:,0],[.1,.1,.01])
        np.testing.assert_allclose(a['Q_along_edge_change_per_m'][:,0],[.1,.1,.01])
        np.testing.assert_allclose(a['H_plus_BQ_along_edge_change_per_m'][:,0],[.3,.3,.03])
        np.testing.assert_allclose(a['fit_support_distance_m'],[45,45,0])
        self.assertEqual(a['access'][0],4)  # Prohibited still has a field.
        self.assertEqual(a['graph_boundary_status'],'unresolved_until_final_domain_certificate')

    def test_parquet_map_crs_and_fail_closed_bank(self):
        self.reader.admit_export_integrity()
        target=Path(self.tmp.name)/'map.parquet'
        result=self.reader.export_edge_parquet(target,axes=[0],q_axes=[0],cell=0,chunk_rows=2)
        table=pq.read_table(target)
        self.assertEqual(result['segments'],3)
        self.assertEqual(table.schema.metadata[b'crs'],b'EPSG:2056')
        self.assertEqual(table.num_rows,3)
        self.assertEqual(table['H_change_per_m_0000'].to_pylist(),[.1,.1,.01])
        self.assertEqual(table['Q_change_per_m_00'].to_pylist(),[.1,.1,.01])
        np.testing.assert_allclose(table['H_plus_BQ_cell_00_change_per_m_0000'].to_pylist(),
                                   [.3,.3,.03])
        self.assertEqual(json.loads((Path(str(target)+'.json')).read_text())['status'],
                         'complete_source_bound')
        np.testing.assert_allclose(table['Q_00'].to_pylist(),[5.5,5.5,6.5])
        node_target=Path(self.tmp.name)/'nodes.parquet'
        node_result=self.reader.export_node_parquet(node_target,axes=[0],q_axes=[0],cell=0,chunk_rows=2)
        self.assertEqual(node_result['nodes'],4)
        node_table=pq.read_table(node_target)
        self.assertEqual(node_table.num_rows,4)
        self.assertEqual(node_table.schema.metadata[b'crs'],b'EPSG:2056')
        rec=json.loads((self.bank/'production_receipt.json').read_text())
        rec['status']='pcg_running';_put(self.bank/'production_receipt.json',rec)
        with self.assertRaisesRegex(ValueError,'accepted original-physical'):
            FieldBank(bank_root=self.bank,graph_root=self.graph,support_root=self.support,
                graph_sha256=_sha(self.graph/'manifest.json'),n=4,m=3,h_width=8,q_width=64,
                old_segments=2)

    def test_rejects_wrong_B_even_with_matching_caller_hash(self):
        altered=self.B.copy();altered[0,0,0]=3.
        with self.assertRaisesRegex(ValueError,'frozen original B'):
            FieldBank(bank_root=self.bank,graph_root=self.graph,support_root=self.support,
                graph_sha256=_sha(self.graph/'manifest.json'),n=4,m=3,h_width=8,q_width=64,
                old_segments=2,frozen_B=altered,
                frozen_B_sha256=hashlib.sha256(altered.tobytes()).hexdigest(),
                fixture_B_sha256=hashlib.sha256(self.B.tobytes()).hexdigest())

    def test_integrity_and_interrupted_export_fail_closed(self):
        self.reader.admit_export_integrity()
        roots=self.bank/'component_roots.npy'
        saved=roots.read_bytes()
        with roots.open('r+b') as stream:
            stream.seek(-1,2);stream.write(bytes([saved[-1]^1]))
        with self.assertRaisesRegex(ValueError,'admitted map source changed'):
            self.reader.export_node_parquet(Path(self.tmp.name)/'altered.parquet',axes=[0])
        roots.write_bytes(saved)
        # The first tile is written, then a later failure must not publish a
        # complete-looking final file or sidecar.
        self.reader=FieldBank(bank_root=self.bank,graph_root=self.graph,support_root=self.support,
            graph_sha256=_sha(self.graph/'manifest.json'),n=4,m=3,h_width=8,q_width=64,
            old_segments=2,frozen_B=self.B,
            frozen_B_sha256=hashlib.sha256(self.B.tobytes()).hexdigest(),
            fixture_B_sha256=hashlib.sha256(self.B.tobytes()).hexdigest())
        self.reader.admit_export_integrity()
        original=self.reader.iter_edge_map
        def interrupted(**kwargs):
            yield next(original(**kwargs))
            raise RuntimeError('injected later tile failure')
        self.reader.iter_edge_map=interrupted
        target=Path(self.tmp.name)/'interrupted.parquet'
        with self.assertRaisesRegex(RuntimeError,'later tile'):
            self.reader.export_edge_parquet(target,axes=[0],chunk_rows=2)
        self.assertFalse(target.exists())
        self.assertFalse(Path(str(target)+'.json').exists())
        self.assertFalse(Path(str(target)+'.partial').exists())

    def test_missing_old_segment_cutoff_rejected(self):
        manifest=json.loads((self.graph/'manifest.json').read_text())
        del manifest['segment_accounting']
        _put(self.graph/'manifest.json',manifest)
        with self.assertRaisesRegex(ValueError,'original graph prefix'):
            FieldBank(bank_root=self.bank,graph_root=self.graph,support_root=self.support,
                graph_sha256=_sha(self.graph/'manifest.json'),n=4,m=3,h_width=8,q_width=64,
                old_segments=2)

    def test_same_size_Q_corruption_rejected_at_admission(self):
        qpath=self.bank/'q_structured.dat'
        with qpath.open('r+b') as stream:
            first=stream.read(1)
            stream.seek(0)
            stream.write(bytes([first[0]^1]))
        with self.assertRaisesRegex(ValueError,'accepted map source bytes'):
            self.reader.admit_export_integrity()


if __name__=='__main__':unittest.main()
