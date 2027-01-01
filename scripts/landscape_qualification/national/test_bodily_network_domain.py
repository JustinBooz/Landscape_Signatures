"""Small known-answer checks for all-road geometry attachment."""
import unittest
import tempfile
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .bodily_network_domain import AllRoadIndex, STATUS, run_chunks
except ImportError:
    from bodily_network_domain import AllRoadIndex, STATUS, run_chunks


class DomainAttachmentTests(unittest.TestCase):
    def index(self, segments):
        obj=AllRoadIndex.__new__(AllRoadIndex)
        obj.manifest={'cell_size_m':100.}
        obj.segments=segments
        # Every synthetic segment lies in the single indexed 100 m cell.
        obj.keys=np.array([0],np.int64)
        obj.ptr=np.array([0,len(segments)],np.int64)
        obj.edges=np.arange(len(segments),dtype=np.int32)
        return obj

    def segments(self,ys,bridges=None):
        dtype=[('x0','<f8'),('y0','<f8'),('x1','<f8'),('y1','<f8'),
               ('length_m','<f8'),('way_id','<i8'),('ordinal','<i4'),
               ('access','u1'),('direction','u1'),('bridge','S32'),
               ('tunnel','S32'),('layer','S32')]
        a=np.zeros(len(ys),dtype=dtype)
        a['x0']=0;a['x1']=20;a['y0']=ys;a['y1']=ys
        a['length_m']=20;a['way_id']=np.arange(len(ys))+1
        a['access']=4  # OSM foot-prohibited, still retained by body proxy
        a['direction']=1  # vehicle one-way, still retained bidirectionally
        if bridges:
            a['bridge']=bridges
        return a

    def test_near_alternatives_include_layer_conflict_and_policy_tags(self):
        a=self.segments([9.8,10.4],[b'',b'yes'])
        out=self.index(a).project(np.array([[10.,0.]]))
        self.assertEqual(int(out['status'][0]),STATUS['vertical_ambiguous'])
        self.assertEqual(out['candidate_edge_index'].tolist(),[0,1])
        self.assertEqual(out['candidate_ptr'].tolist(),[0,2])
        self.assertAlmostEqual(float(out['offset_m'][0]),9.8)

    def test_equivalent_default_vertical_tags_are_not_a_conflict(self):
        a=self.segments([1.,2.],[b'',b'no'])
        a['tunnel']=[b'',b'no']
        a['layer']=[b'',b'0']
        out=self.index(a).project(np.array([[10.,0.]]))
        self.assertEqual(int(out['status'][0]),STATUS['multiple'])
        self.assertEqual(out['candidate_edge_index'].tolist(),[0,1])
        self.assertEqual(out['candidate_offset_m'].dtype,np.dtype('float64'))
        self.assertEqual(out['candidate_measure_m'].dtype,np.dtype('float64'))

    def test_expansion_preserves_unresolved_and_nonfinite(self):
        a=self.segments([0.])
        out=self.index(a).project(np.array([[10.,200.],[1e6,1e6],[np.nan,0.]]))
        self.assertEqual(int(out['status'][0]),STATUS['unique'])
        self.assertEqual(float(out['radius_used_m'][0]),500.)
        self.assertEqual(int(out['status'][1]),STATUS['latent_connector'])
        self.assertEqual(int(out['status'][2]),STATUS['nonfinite_coordinate'])
        self.assertEqual(out['candidate_ptr'].tolist(),[0,1,1,1])

    def test_chunk_resume_and_complete_row_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);graph=base/'graph';graph.mkdir()
            seg=self.segments([0.])
            np.save(graph/'segments.npy',seg)
            np.save(graph/'cell_keys.npy',np.array([0],np.int64))
            np.save(graph/'cell_ptr.npy',np.array([0,1],np.int64))
            np.save(graph/'cell_edges.npy',np.array([0],np.int32))
            (graph/'manifest.json').write_text(json.dumps({'cell_size_m':100.,'segments':1}))
            source=base/'capture.parquet'
            pq.write_table(pa.table(dict(capture_id=pa.array([1,2,3,4,5],pa.int64()),
                                         capture_e=pa.array([1.,2.,3.,4.,5.]),
                                         capture_n=pa.array([0.,0.,0.,0.,0.]),
                                         capture_track=pa.array([0,1,2,3,0],pa.int8()),
                                         group_id=pa.array([1,2,3,4,5],pa.int64()),
                                         source_code=pa.array([0,0,1,1,2],pa.int8()))),source)
            out=base/'out'
            run_chunks(source,graph,out,chunk_rows=2,workers=2)
            first=[(out/f'chunk_{i:05d}.npz').stat().st_size for i in range(3)]
            run_chunks(source,graph,out,chunk_rows=2,workers=2)
            self.assertEqual(first,[(out/f'chunk_{i:05d}.npz').stat().st_size for i in range(3)])
            complete=json.loads((out/'complete.json').read_text())
            self.assertEqual(complete['rows'],5)
            self.assertEqual(sum(complete['status_counts'].values()),5)
            with np.load(out/'chunk_00000.npz') as z:
                self.assertEqual(z['capture_id'].tolist(),[1,2])
                self.assertEqual(z['candidate_ptr'].tolist(),[0,1,2])


if __name__=='__main__':unittest.main()
