"""Small exact-node topology and directional routing controls."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .national_network_graph import (ACCESS,BARRIER,CompactNetwork,NODE_DTYPE,
                                          build_index,foot_class,foot_direction,barrier_status)
except ImportError:
    from national_network_graph import (ACCESS,BARRIER,CompactNetwork,NODE_DTYPE,
                                        build_index,foot_class,foot_direction,barrier_status)


class CompactGraphTests(unittest.TestCase):
    def test_policy_reuse(self):
        self.assertEqual(foot_class({'highway':'footway'})[0],'explicit')
        self.assertEqual(foot_class({'highway':'residential'})[0],'inferred')
        self.assertEqual(foot_class({'highway':'footway','foot':'private'})[0],'prohibited')
        self.assertEqual(foot_direction({'highway':'path','oneway':'yes'}),'unknown')
        self.assertEqual(barrier_status({'barrier':'gate'}),'unknown')

    def test_original_nodes_direction_barrier_and_attachment(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            points=[(0,0,0),(1,10,0),(2,20,0),(3,5,-5),(4,5,5),(5,30,0),(6,10,10),
                    (7,0,50),(8,10,50),(9,0,51),(10,10,51),(11,20,20),(12,30,20)]
            nodes=np.lib.format.open_memmap(root/'nodes.npy',mode='w+',dtype=NODE_DTYPE,shape=(len(points),))
            for i,(node_id,x,y) in enumerate(points):
                nodes[i]=(node_id,x,y,BARRIER['blocked'] if node_id==2 else BARRIER['none'])
            nodes.flush();del nodes
            def edge(way,ordinal,u,v,x0,y0,x1,y1,classification='explicit',direction='both',bridge='',tunnel='',layer=''):
                return dict(way_id=way,ordinal=ordinal,u_id=u,v_id=v,x0=x0,y0=y0,x1=x1,y1=y1,
                            length_m=float(np.hypot(x1-x0,y1-y0)),classification=classification,
                            foot_direction=direction,bridge=bridge,tunnel=tunnel,layer=layer)
            rows=[edge(1,0,0,1,0,0,10,0),
                  edge(1,1,1,2,10,0,20,0,direction='forward'),
                  edge(2,0,3,4,5,-5,5,5), # geometric crossing, no shared ID
                  edge(3,0,2,5,20,0,30,0),
                  edge(4,0,1,6,10,0,10,10,classification='conditional'),
                  edge(5,0,7,8,0,50,10,50),
                  edge(6,0,9,10,0,51,10,51,bridge='yes',layer='1'),
                  edge(7,0,11,12,20,20,30,20,classification='prohibited')]
            pq.write_table(pa.Table.from_pylist(rows),root/'segments.parquet')
            stage=dict(binding={'test':'fixture'},segments=len(rows),nodes=len(points),
                       counts={},foot_turn_restriction_ids_sample=[],elapsed_seconds=0)
            build_index(root,stage)
            graph=CompactNetwork(root)
            projected=graph.project_many([[2,0],[15,0],[25,0],[2,2],[10,8]],max_offset_m=0.1)
            self.assertEqual(projected['status'][0],'matched')
            self.assertEqual(projected['edge_index'][0],0)
            self.assertEqual(projected['status'][3],'unmatched')
            self.assertEqual(projected['status'][4],'unknown') # conditional in PUBLIC
            conditional=graph.project_many([[10,8]],mode='permissive',max_offset_m=0.1)
            self.assertEqual(conditional['status'][0],'matched')
            self.assertEqual(graph.project_many([[5,50]],max_offset_m=2)['status'][0],'vertical_ambiguous')
            self.assertEqual(graph.project_many([[25,20]],max_offset_m=2)['status'][0],'prohibited')
            self.assertAlmostEqual(graph.distance_to_positions(0,5,[1],[5],30)[0],10)
            self.assertTrue(np.isinf(graph.distance_to_positions(1,5,[0],[5],100)[0]))
            self.assertTrue(np.isinf(graph.distance_to_positions(1,5,[3],[5],100)[0])) # blocked node 2
            self.assertTrue(np.isinf(graph.distance_to_positions(0,5,[2],[5],100)[0])) # crossing only
            self.assertEqual(graph.distance_to_positions(0,5,[2],[5],100,return_status=True)['status'][0],'disconnected')
            self.assertEqual(graph.distance_to_positions(0,5,[1],[5],5,return_status=True)['status'][0],'radius_censored')
            self.assertAlmostEqual(graph.distance_to_positions(1,0,[0],[5],100)[0],5) # one-way start junction
            with self.assertRaises(ValueError):graph.neighbors(-1,0,10)
            with self.assertRaises(ValueError):graph.neighbors(0,float('nan'),10)
            with self.assertRaises(ValueError):graph.distance_to_positions(0,0,[-1],[0],10)
            self.assertEqual(graph.manifest['csr']['public']['edges'],6)
            self.assertEqual(graph.manifest['csr']['permissive']['edges'],7)


if __name__=='__main__':unittest.main()
