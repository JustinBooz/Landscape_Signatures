"""Focused reference, CUDA placement, and unchanged-checkpoint resume checks."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline')
from explanatory_axes.multilevel import geo_large as LG, geo_heads as H
from explanatory_axes.multilevel import synth_engine as SE, config as C, model as M, geo_local as GL
import gpu_schwarz as GS


def problem_of(level, q, device, lengths):
    batch = SE.make_batch(seed=56, n_captures=12, D=16, max_views=3, missing_coord=1)
    host = SE.make_state([batch], H=4, Q=q, device='cpu')
    gen = C.generation(C.GEN_SMOKE, placeholder_amendments=True)
    cache = H.build_cache([batch],host,level=level,capture_ids=batch.capture,dtype=np.float64,gen=gen)
    state = M.State(*(t.to(device) for t in (host.W,host.B,host.mu_c,host.mu,host.pi)),host.pen)
    xy = torch.as_tensor(batch.coords,dtype=torch.float64,device=device)
    om = torch.as_tensor(batch.omega,dtype=torch.float64,device=device)
    known = torch.isfinite(xy).all(1)
    heads = [GL.LocalBuilder(xy[known].cpu().numpy(),l,landmarks=4,pool=8,device=device).head().fit_centring(xy,om)
             for l in lengths]
    return state, cache, H.HeadProblem(cache,state,heads,chunk=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--receipt', required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    dev = torch.device(a.device)
    if dev.type == 'cuda':
        torch.backends.cuda.preferred_linalg_library('magma')
    root = Path(tempfile.mkdtemp(prefix='gpu_schwarz_check_'))
    old = LG.Schwarz
    records = []
    cases = []
    class Pause(Exception): pass
    for q in (0, 2):
        state, cache, p = problem_of('capture', q, device=a.device, lengths=(1000.,))
        cache.meta['identity'] = {'gpu_schwarz_fixture': q}
        hd = p.feats.heads[0]
        kw = dict(route='schwarz', margin=.25, schwarz_store='cpu',
                  block_elems=16384, verify_chunk=2048, log=lambda *a: None)
        _, ref, losses = LG.head_fit(state, cache, cache, hd, [1], .02, root/f'ref{q}', **kw)
        assert ref['solver_converged'] and ref['verification']['passed']
        dest = root/f'resume{q}'
        def stop():
            for f in dest.glob('fit_state.*.pt'):
                z = torch.load(f, weights_only=True, map_location='cpu')
                if z['phase'] == 'stats' and z['cycle'] >= 1:
                    raise Pause()
        try:
            LG.head_fit(state, cache, cache, hd, [1], .02, dest, check=stop, **kw)
        except Pause:
            pass
        else:
            raise AssertionError('fixture did not interrupt')
        source = next(dest.glob('fit_state.*.pt'))
        z = torch.load(source, weights_only=True, map_location='cpu')
        cases.append((q, state, cache, hd, kw, losses, dest, source, z))
    cls = GS.install(LG, reserve_bytes=0, cache_limit=1<<20, chunk_bytes=128)
    assert GS.cache_room(10, 100, 3, reserve=8) == 5
    assert GS.cache_room(2, 100, 0, reserve=8) == 0
    # Actual duplicate indices and multiple padded batches, both storage precisions.
    for dt in (torch.float64, torch.float32):
        torch.manual_seed(5)
        obj = cls.__new__(cls)
        obj.dev, obj.store, obj.sdt = dev, torch.device('cpu'), dt
        obj.Ninv = torch.eye(3, device=dev, dtype=torch.float64)*.7
        obj.log = lambda *a: None
        A = torch.randn(3, 4, 4, dtype=dt)
        R = torch.linalg.cholesky(A@A.mT + torch.eye(4, dtype=dt)*2)
        idx = torch.tensor([[0,1,2,6],[1,2,3,6],[2,3,4,5]])
        obj.buckets = {4:(idx,R)}
        Y = torch.randn(6,3,device=dev,dtype=torch.float64)
        expected = old.__call__(obj,Y)
        tri = torch.linalg.solve_triangular
        def checked(A,B,**kw):
            assert A.device == dev and B.device == dev
            return tri(A,B,**kw)
        torch.linalg.solve_triangular = checked
        try:
            for cap in (0,1<<20,0):
                obj._limit = lambda device, cap=cap: cap
                got = obj.apply_device(Y,dev)
                torch.testing.assert_close(got,expected,rtol=2e-6 if dt==torch.float32 else 1e-12,
                                           atol=2e-7 if dt==torch.float32 else 1e-13)
                assert obj._resident <= cap
            obj.clear_gpu_cache()
            assert not obj._factor_cache and obj._resident==0
        finally:
            torch.linalg.solve_triangular = tri
    for q, state, cache, hd, kw, losses, dest, source, before in cases:
        _, result, got = LG.head_fit(state,cache,cache,hd,[1],.02,dest,**kw)
        assert result['solver_converged'] and result['verification']['passed']
        np.testing.assert_allclose(got, losses, rtol=1e-7, atol=1e-9)
        after = torch.load(source,weights_only=True,map_location='cpu')
        assert before['key'] == after['key'] and before['identity'] == after['identity']
        assert after['attempts'] > before['attempts']
        assert after['gpu_schwarz_execution']['code'] == GS.SHA
        assert result['statistics']['gpu_schwarz_execution']['code'] == GS.SHA
        records.append(dict(Q=q, residual=result['verification']['streamed_residual'],
                            retained_cycle=before['cycle'], final_cycle=after['cycle'],
                            max_loss_difference=float(np.max(np.abs(got-losses)))))
    if dev.type == 'cuda':
        assert GS.RUNTIME['cuda_solves']>0 and GS.RUNTIME['cpu_solves']==0
    Path(a.receipt).write_text(json.dumps(dict(passed=True, device=a.device, code=GS.SHA,
        fits=records, runtime=GS.RUNTIME, checks=['reference','streamed','resident','eviction',
        'float64','float32','unchanged_checkpoint_identity','resume','final_acceptance']),indent=2))
    print(Path(a.receipt).read_text())

if __name__ == '__main__':
    main()
