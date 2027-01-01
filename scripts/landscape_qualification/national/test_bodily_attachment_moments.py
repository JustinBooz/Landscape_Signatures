"""Small geometry and loss-moment checks; no national data or visual targets."""
import unittest
import json
import hashlib

import numpy as np
import pytest

from bodily_attachment_moments import (
    KIND_ATOMIC, KIND_INTERVAL, KIND_TANGENT, basis_moments, build_chunk,
    clipped_interval, write_one_chunk,
)


DTYPE = np.dtype([('u', '<i4'), ('v', '<i4'), ('x0', '<f8'), ('y0', '<f8'),
                  ('x1', '<f8'), ('y1', '<f8'), ('length_m', '<f8')])


def chunk(segments, xy=(5., 0.), *, offset=0., measure=None, status=2):
    n = len(segments)
    if measure is None:
        measure = np.full(n, 5., np.float64)
    return dict(capture_id=np.array([7]), source_code=np.array([2]),
                capture_track=np.array([3]), group_id=np.array([11]),
                capture_e=np.array([xy[0]]), capture_n=np.array([xy[1]]),
                status=np.array([status], np.uint8), offset_m=np.array([offset]),
                candidate_ptr=np.array([0, n]), candidate_edge_index=np.arange(n),
                candidate_offset_m=np.full(n, offset), candidate_measure_m=np.asarray(measure))


def loss_moment(result, values):
    total = 0.
    for j, (u, v) in enumerate(zip(result['u'], result['v'])):
        a, b = values[u], values[v]
        q0, q1, q2 = result['second'][j]
        total += q0 * a * a + 2 * q1 * a * b + q2 * b * b
    return total


class AttachmentMoments(unittest.TestCase):
    def test_exact_oracle_and_mass(self):
        s = np.array([(0, 1, 0., 0., 20., 0., 20.)], DTYPE)
        out = build_chunk(chunk(s, xy=(10., 0.), measure=[10.]), s, chunk_index=0, row_start=4, n_nodes=2)
        self.assertEqual(out['source_row'][0], 4)
        self.assertEqual((out['t0'][0], out['t1'][0]), (0., 1.))
        self.assertAlmostEqual(out['z_m'][0], 20.)
        np.testing.assert_allclose(out['first'][0], [0.5, 0.5])
        np.testing.assert_allclose(out['second'][0], [1/3, 1/6, 1/3])
        # Independent numerical integral of (2-3t)^2 on the whole edge.
        x, w = np.polynomial.legendre.leggauss(16)
        oracle = sum(w * (2 - 3 * (x + 1) / 2) ** 2) / 2
        self.assertAlmostEqual(loss_moment(out, np.array([2., -1.])), oracle)

    def test_subdivision_invariance_under_prolongation(self):
        whole = np.array([(0, 1, 0., 0., 20., 0., 20.)], DTYPE)
        split = np.array([(0, 2, 0., 0., 10., 0., 10.),
                          (2, 1, 10., 0., 20., 0., 10.)], DTYPE)
        a = build_chunk(chunk(whole, xy=(8., 4.), offset=4., measure=[8.]), whole,
                        chunk_index=0, row_start=0, n_nodes=3)
        b = build_chunk(chunk(split, xy=(8., 4.), offset=4., measure=[8., 0.]), split,
                        chunk_index=0, row_start=0, n_nodes=3)
        self.assertAlmostEqual(a['z_m'][0], b['z_m'][0])
        self.assertAlmostEqual(loss_moment(a, np.array([2., -1., 0.5])),
                               loss_moment(b, np.array([2., -1., 0.5])), places=13)

    def test_tangent_and_endpoint(self):
        s = np.array([(0, 1, 0., 0., 20., 0., 20.),
                      (2, 3, 0., 10., 20., 10., 20.)], DTYPE)
        out = build_chunk(chunk(s, xy=(10., 0.), measure=[10., 10.]), s,
                          chunk_index=0, row_start=0, n_nodes=4)
        self.assertEqual(out['kind'].tolist(), [KIND_INTERVAL, KIND_TANGENT])
        self.assertEqual(out['second'][1].sum(), 0.)
        self.assertEqual(clipped_interval(0., 0., s[0], 0.), (0., 0.))

    def test_near_ten_radius_includes_one_metre_margin(self):
        s = np.array([(0, 1, 0., 9.5, 20., 9.5, 20.),
                      (2, 3, 0., 10.25, 20., 10.25, 20.)], DTYPE)
        out = build_chunk(chunk(s, xy=(10., 0.), offset=9.5, measure=[10., 10.]), s,
                          chunk_index=0, row_start=0, n_nodes=4)
        self.assertEqual(out['radius_m'][0], 10.5)
        self.assertEqual(out['kind'].tolist(), [KIND_INTERVAL, KIND_INTERVAL])
        self.assertGreater(out['second'][1].sum(), 0.)

    def test_parallel_and_self_loop_identity(self):
        s = np.array([(0, 1, 0., 0., 20., 0., 20.),
                      (0, 1, 0., 0., 20., 0., 20.),
                      (2, 2, 0., 0., 20., 0., 20.)], DTYPE)
        out = build_chunk(chunk(s, xy=(10., 0.), measure=[10., 10., 10.]), s,
                          chunk_index=3, row_start=20, n_nodes=3)
        self.assertEqual(out['source_segment_row'].tolist(), [0, 1, 2])
        self.assertEqual(out['u'].tolist(), [0, 0, 2])
        self.assertEqual(out['v'].tolist(), [1, 1, 2])
        self.assertAlmostEqual(out['z_m'][0], 60.)
        np.testing.assert_allclose(out['first'].sum(axis=1), [1/3]*3)
        self.assertAlmostEqual(loss_moment(out, np.array([0., 0., 4.])), 16/3)

    def test_atomic_and_unresolved_rows(self):
        s = np.array([(0, 1, 0., 0., 20., 0., 20.)], DTYPE)
        # Deliberately inconsistent index projection to exercise roundoff fallback.
        d = chunk(s, xy=(100., 100.), offset=1., measure=[20.])
        out = build_chunk(d, s, chunk_index=0, row_start=0, n_nodes=2)
        self.assertTrue(out['atomic_fallback'][0])
        self.assertEqual(out['kind'][0], KIND_ATOMIC)
        np.testing.assert_allclose(out['first'][0], [0., 1.])
        d = chunk(s[:0], status=4)
        out = build_chunk(d, s, chunk_index=0, row_start=0, n_nodes=2)
        self.assertTrue(out['unresolved_connector'][0])
        self.assertEqual(len(out['source_segment_row']), 0)


def test_new_union_zero_unresolved_gate_preserves_row_without_output(tmp_path):
    graph=tmp_path/'union';graph.mkdir()
    np.save(graph/'nodes.npy',np.zeros(2,dtype=[('node_id','<i8')]))
    np.save(graph/'segments.npy',np.array([(0,1,0.,0.,20.,0.,20.)],DTYPE))
    gp=graph/'manifest.json'
    gp.write_text(json.dumps({'outputs':{name:{'bytes':(graph/name).stat().st_size}
        for name in ('nodes.npy','segments.npy')}}))
    stat=gp.stat();binding={'graph_manifest':{'path':str(gp),'bytes':stat.st_size,
                                             'mtime_ns':stat.st_mtime_ns}}
    domain=tmp_path/'domain';domain.mkdir()
    (domain/'complete.json').write_text(json.dumps({'status':'complete','chunks':1,
        'rows':9_570_939,'binding':binding}))
    data=chunk(np.empty(0,DTYPE),status=4)
    data.update(capture_track=np.array([0]),group_id=np.array([1]))
    source=domain/'chunk_00000.npz';np.savez_compressed(source,**data)
    (domain/'chunk_00000.json').write_text(json.dumps({'binding':binding,'rows':1,
        'row_start':0,'sha256':hashlib.sha256(source.read_bytes()).hexdigest()}))
    out=tmp_path/'moments'
    with pytest.raises(ValueError,match='unresolved connectors'):
        write_one_chunk(domain,graph,out,0,require_zero_unresolved=True)
    assert not (out/'chunk_00000.npz').exists()


if __name__ == '__main__':
    unittest.main()
