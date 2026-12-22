"""The local content operator and configuration residuals preserve the substrate."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
import numpy as np
import torch
from explanatory_axes.multilevel import local as L,model as M,synth_engine as SE,evaluate as E
from .test_fit import lab


def test_outside_operator_matches_dense_without_context_centering(tmp_path):
    batch=SE.make_batch(seed=3,n_captures=5,D=16,max_views=2)
    state=SE.make_state([batch],H=4,Q=2)
    tb=M.as_torch(batch)
    source=SimpleNamespace(batches=lambda:iter([batch]),views_sha=lambda:'test')
    X=M._tok_dots(tb,torch.eye(16,dtype=torch.float64),torch.float64,cell=False)
    residual=X-state.mu_c[tb.tok_cell]
    P=torch.eye(16,dtype=torch.float64)-state.W@state.W.T
    weighted=(tb.omega/tb.n_cells)[tb.tok_view]
    gram=P@(residual.T@(weighted[:,None]*residual))@P
    probe=torch.eye(16,dtype=torch.float64)
    torch.testing.assert_close(L.residual_operator(source,state,probe),gram,atol=1e-12,rtol=1e-10)
    fitted,record=L.fit_outside(source,state,4,tmp_path/'local.npz',max_passes=10)
    assert record['converged']
    expected=torch.linalg.eigvalsh(gram).flip(0)[:4]
    np.testing.assert_allclose(record['eigenvalues'],expected.numpy(),atol=1e-10)
    torch.testing.assert_close(state.W.T@fitted,torch.zeros((4,4),dtype=torch.float64),atol=1e-10,rtol=0)


def test_configuration_residual_retains_positions_and_uses_supplied_context_theta():
    batch=SE.make_batch(seed=8,n_captures=4,D=16,max_views=1)
    state=SE.make_state([batch],H=4,Q=2);tb=M.as_torch(batch)
    theta=torch.zeros((tb.V,6),dtype=torch.float64)
    r=L.residual_configuration(tb,state,theta)
    torch.testing.assert_close(r.bits,tb.bits);torch.testing.assert_close(r.tok_cell,tb.tok_cell)
    assert r.T==tb.T and len(r.val)==tb.T*state.H
    expected=M._tok_dots(tb,state.W,torch.float64,cell=False)-(state.mu_c@state.W)[tb.tok_cell]
    torch.testing.assert_close(r.val.reshape(-1,4).double(),expected,atol=1e-7,rtol=1e-5)
    changed=replace(tb,coords=tb.coords+100000)
    torch.testing.assert_close(L.residual_configuration(changed,state,theta).val,r.val,atol=0,rtol=0)


def test_configuration_fit_and_heldout_losses_are_finite(lab):
    state=SE.make_state([lab.dev.batch],H=4,Q=2)
    fitted,record=L.fit_configuration(lab.dev.source,state,1,lab.tmp/'local.pt',max_passes=2)
    assert fitted.Q==1 and record['passes']==2
    losses=L.configuration_losses(lab.sel.source,state,fitted)
    assert np.isfinite(losses.loss.to_numpy()).any()
    assert set(losses.capture_id)==set(lab.sel.views.capture_id)
    # This must be the original full-space S error, not an H-space residual
    # error or the error after fitting an extra residual scene coefficient.
    arrays=[];offset=0
    for b in lab.sel.source.batches():
        tb=M.as_torch(b,state.device)
        qb=lab.sel.source.views.s25_query_bits.to_numpy(np.uint64)[offset:offset+tb.V];offset+=tb.V
        arrays.append(M.S_task_losses(tb,state,qb)['s'].cpu().numpy())
    expected=E.capture_losses(lab.sel.source.views,dict(base=np.concatenate(arrays)),keys=['base'])[0]
    np.testing.assert_allclose(losses.base,expected.base,rtol=1e-7,atol=1e-8,equal_nan=True)
    assert 'mean_adjusted' in losses


def test_fixed_local_fdr_family_counts_unperformed_tests():
    np.testing.assert_allclose(L.fdr([.001,.1]),[.966,1.])
    assert L.fdr([]).size==0


# ---------------------------------------------------------------------------------------------- local_fast engine (2026-10-10)
# The stage entry point local_fast must reproduce local.py's estimands: the same outside-W subspace and eigenvalues, the same
# global view solve, the same configuration residual, configuration fit and held-out losses (user 2026-10-10 15:56).
from explanatory_axes.multilevel import local_fast as LF


def test_fast_outside_fit_matches_stage_and_dense(tmp_path,monkeypatch):
    monkeypatch.setattr(LF,'OVERSAMPLE',LF.OVERSAMPLE)
    batch=SE.make_batch(seed=3,n_captures=5,D=16,max_views=2)
    state=SE.make_state([batch],H=4,Q=2)
    tb=M.as_torch(batch)
    source=SimpleNamespace(batches=lambda:iter([batch]),views_sha=lambda:'test')
    X=M._tok_dots(tb,torch.eye(16,dtype=torch.float64),torch.float64,cell=False)
    residual=X-state.mu_c[tb.tok_cell]
    P=torch.eye(16,dtype=torch.float64)-state.W@state.W.T
    weighted=(tb.omega/tb.n_cells)[tb.tok_view]
    gram=P@(residual.T@(weighted[:,None]*residual))@P
    for rank,over in ((1,24),(3,24),(1,2),(3,2)):
        LF.OVERSAMPLE=over
        fast,rec=LF.fit_outside(source,state,rank,tmp_path/f'fast{rank}_{over}.npz',max_passes=50)
        stage,srec=L.fit_outside(source,state,rank,tmp_path/f'stage{rank}_{over}.npz',max_passes=200)
        assert rec['converged'] and srec['converged'] and rec['identity']==srec['identity']
        expected=torch.linalg.eigvalsh(gram).flip(0)[:rank]
        np.testing.assert_allclose(rec['eigenvalues'],expected.numpy(),rtol=1e-8,atol=1e-12)
        np.testing.assert_allclose(rec['eigenvalues'],srec['eigenvalues'],rtol=1e-8,atol=1e-12)
        overlap=torch.linalg.svdvals(fast.T@stage)
        torch.testing.assert_close(overlap,torch.ones(rank,dtype=torch.float64),atol=1e-6,rtol=0)
        torch.testing.assert_close(state.W.T@fast,torch.zeros((4,rank),dtype=torch.float64),atol=1e-10,rtol=0)
        assert not (tmp_path/f'fast{rank}_{over}.lobpcg.npz').exists() and not (tmp_path/f'fast{rank}_{over}.npz.claim').exists()
        # a converged fit is reused, not refitted
        again,rec2=LF.fit_outside(source,state,rank,tmp_path/f'fast{rank}_{over}.npz',max_passes=50)
        assert rec2==rec and torch.equal(again,fast)


def test_fast_outside_fit_resumes_from_its_checkpoint(tmp_path,monkeypatch):
    monkeypatch.setattr(LF,'OVERSAMPLE',1)   # block narrower than the 12-dim outside space, so the fit needs several passes
    batch=SE.make_batch(seed=5,n_captures=6,D=16,max_views=2)
    state=SE.make_state([batch],H=4,Q=2)
    source=SimpleNamespace(batches=lambda:iter([batch]),views_sha=lambda:'test')
    _,partial=LF.fit_outside(source,state,2,tmp_path/'f.npz',max_passes=2,tol=1e-14)
    assert not partial['converged'] and (tmp_path/'f.lobpcg.npz').exists()
    done,rec=LF.fit_outside(source,state,2,tmp_path/'f.npz',max_passes=60,tol=1e-14)
    full,ref=LF.fit_outside(source,state,2,tmp_path/'g.npz',max_passes=60,tol=1e-14)
    assert rec['trace'][:2]==partial['trace'] and 'resumed' in str(rec['numerical_engine']['initialisation'])
    np.testing.assert_allclose(rec['eigenvalues'],ref['eigenvalues'],rtol=1e-10)


def test_fast_global_solve_and_residual_match_stage():
    batch=SE.make_batch(seed=8,n_captures=4,D=16,max_views=2)
    state=SE.make_state([batch],H=4,Q=2);tb=M.as_torch(batch)
    theta=M.view_solve(tb,state)
    torch.testing.assert_close(LF.global_theta(tb,state),theta,atol=0,rtol=0)
    r=L.residual_configuration(tb,state,theta);f=LF.residual_configuration(tb,state,theta)
    torch.testing.assert_close(f.val,r.val,atol=1e-6,rtol=1e-6)
    for k in ('idx','tok_view','tok_cell','indptr','omega','n_cells','bits'):
        torch.testing.assert_close(getattr(f,k),getattr(r,k),atol=0,rtol=0)


def test_fast_configuration_fit_and_losses_match_stage(lab):
    state=SE.make_state([lab.dev.batch],H=4,Q=2)
    fast,rec=LF.fit_configuration(lab.dev.source,state,1,lab.tmp/'fast.pt',max_passes=3)
    stage,srec=L.fit_configuration(lab.dev.source,state,1,lab.tmp/'stage.pt',max_passes=3)
    assert rec['identity']==srec['identity'] and rec['passes']==srec['passes'] and rec['status']==srec['status']
    torch.testing.assert_close(fast.B,stage.B,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(fast.pi,stage.pi,atol=1e-12,rtol=1e-12)
    lf=LF.configuration_losses(lab.sel.source,state,fast);ls=L.configuration_losses(lab.sel.source,state,stage)
    for k in ('base','loss','mean_adjusted'):
        np.testing.assert_allclose(lf[k],ls[k],rtol=1e-6,atol=1e-9,equal_nan=True)
    assert list(lf.capture_id)==list(ls.capture_id)


def _materialised(source,state):
    out=[]
    for b in source.batches():
        tb=M.as_torch(b,state.device);out.append(L.residual_configuration(tb,state,M.view_solve(tb,state)))
    return out


def _pairs(source,state):
    return lambda:((M.as_torch(b,state.device),LF.theta_plus(M.as_torch(b,state.device),state)) for b in source.batches())


def _local_state(state,pi,Q,seed=0):
    g=torch.Generator().manual_seed(seed);H=state.H
    B=torch.randn(64,H,Q,generator=g,dtype=torch.float64)*(pi>0)[:,None,None]
    return M.State(torch.eye(H,dtype=torch.float64),B,torch.zeros((64,H),dtype=torch.float64),torch.zeros(H,dtype=torch.float64),pi,
                   replace(state.pen,alpha=0.,beta=0.,lambda_f=0.))


def test_implicit_pass_statistics_match_the_engine_on_materialised_residuals(lab,monkeypatch):
    monkeypatch.setattr(LF,'THETA_DIR',lab.tmp/'theta')
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source
    mat=_materialised(src,state);pairs=_pairs(src,state)
    pi_e=M.token_moments(mat,state.H)[0];pi_i=LF.implicit_pi(pairs,state.device)
    torch.testing.assert_close(pi_i,pi_e,atol=1e-14,rtol=1e-12)
    for Q in (1,2):
        ls=_local_state(state,pi_e,Q,seed=Q)
        fe=M.fixed_dense(mat,ls.mu_c,lambda_a=ls.pen.lambda_a)
        fi=LF.implicit_fixed(pairs,lambda:iter(mat),state,ls,src)
        torch.testing.assert_close(fi.S.dense,fe.S.dense,atol=1e-12,rtol=1e-9)
        torch.testing.assert_close(fi.Sb.dense,fe.Sb.dense,atol=1e-9,rtol=1e-5)
        se=M.pass_stats(mat,ls,'kappa',fixed=fe);si=LF.implicit_pass_stats(pairs,state,ls,fi)
        for k in ('dT','Qc','Qt','sq'):
            torch.testing.assert_close(getattr(si,k),getattr(se,k),atol=1e-9,rtol=1e-5)
        for k in ('th','thMth','ridge_a','ridge_q'):
            torch.testing.assert_close(si.terms[k],se.terms[k],atol=1e-9,rtol=1e-5)
        oe=M.objective(se,ls);oi=M.objective(si,ls)
        for k in ('T','F','F_rest','quadB','linear'):
            torch.testing.assert_close(oi[k],oe[k],atol=1e-9,rtol=1e-5)


def test_implicit_initialisation_operator_matches_the_engine(lab):
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source
    mat=_materialised(src,state);pairs=_pairs(src,state)
    pi=M.token_moments(mat,state.H)[0]
    for Q in (0,1):
        ls=_local_state(state,pi,Q,seed=7)
        Om=torch.randn(64,state.H,3,generator=torch.Generator().manual_seed(3),dtype=torch.float64)
        e=M._residual_apply(mat,ls,'kappa',Om,None,M.GEMM);i=LF.implicit_residual_apply(pairs,state,ls,Om)
        torch.testing.assert_close(i,e,atol=1e-9,rtol=1e-5)


def test_implicit_configuration_fit_matches_stage(lab,monkeypatch):
    monkeypatch.setattr(LF,'THETA_DIR',lab.tmp/'theta')
    state=SE.make_state([lab.dev.batch],H=4,Q=2)
    for rank in (1,2):
        fast,rec=LF.fit_configuration_implicit(lab.dev.source,state,rank,lab.tmp/f'imp{rank}.pt',max_passes=4)
        stage,srec=L.fit_configuration(lab.dev.source,state,rank,lab.tmp/f'stg{rank}.pt',max_passes=4)
        assert rec['identity']==srec['identity'] and rec['passes']==srec['passes'] and rec['status']==srec['status']
        assert rec['init']['iterations']==srec['init']['iterations']
        torch.testing.assert_close(fast.B,stage.B,atol=1e-6,rtol=1e-5)
        np.testing.assert_allclose(rec['trace'],srec['trace'],rtol=1e-7)
        again,rec2=LF.fit_configuration_implicit(lab.dev.source,state,rank,lab.tmp/f'imp{rank}.pt',max_passes=4)
        assert torch.equal(again.B,fast.B) and not (lab.tmp/f'imp{rank}.pt.claim').exists()


# ------------------------------------------------------------------------------------------------------------ read-ahead
def test_prefetch_keeps_items_and_order_raises_producer_errors_and_stops_on_close():
    import threading
    assert list(LF._prefetch(lambda:iter(range(500)),3))==list(range(500))
    def broken():
        yield from range(5);raise ValueError('decode failed')
    got=[]
    try:
        for x in LF._prefetch(broken,2):got.append(x)
        raise AssertionError('no error')
    except ValueError as e:
        assert str(e)=='decode failed' and got==[0,1,2,3,4]
    g=LF._prefetch(lambda:iter(range(10**7)),2);assert next(g)==0;g.close()
    assert not any(t.name=='local_fast-prefetch' and t.is_alive() for t in threading.enumerate())


def _streaming(source,times=1):
    """The source re-read from its batches on every pass (no host copy), optionally its batches repeated `times` times."""
    import pandas as pd
    batches=list(source.host)*times
    return replace(source,views=pd.concat([source.views]*times,ignore_index=True),make=lambda:iter(batches),host=None)


def test_row_cache_read_ahead_returns_the_bytes_the_memmap_holds(lab,monkeypatch):
    monkeypatch.setattr(LF,'THETA_DIR',lab.tmp/'theta');monkeypatch.setattr(LF,'THETA_RAM',0);monkeypatch.setattr(LF,'THETA_RESERVE',0)
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=_streaming(lab.dev.source,times=3)
    writer=LF.ThetaCache(src,state,kind='rows');assert writer.writer and not writer.ram
    off=0;first=[]
    for k,(b,pre) in enumerate(writer.ahead(src.batches())):
        assert pre is None;tb=M.as_torch(b);first.append(writer.get(k,off,tb,pre));off+=tb.V
    writer.flush()
    reader=LF.ThetaCache(src,state,kind='rows');assert not reader.writer
    off=0;n=0
    for k,(b,pre) in enumerate(reader.ahead(src.batches(),workers=2)):
        tb=M.as_torch(b);assert pre is not None
        assert torch.equal(reader.get(k,off,tb,pre),reader.get(k,off,tb)) and torch.equal(reader.get(k,off,tb,pre),first[k]);off+=tb.V;n+=1
    assert n==len(first)==6 and all(p is None for _,p in reader.ahead(src.batches(),workers=0))


def test_read_ahead_changes_no_number_in_either_route(lab,monkeypatch):
    monkeypatch.setattr(LF,'THETA_RAM',0);monkeypatch.setattr(LF,'THETA_RESERVE',0)
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=_streaming(lab.dev.source,times=2);sel=_streaming(lab.sel.source)
    out={}
    for on in (True,False):
        monkeypatch.setattr(LF,'PREFETCH',4 if on else 0);monkeypatch.setattr(LF,'ROW_READERS',3 if on else 0)
        monkeypatch.setattr(LF,'THETA_DIR',lab.tmp/f'theta{on}')
        cfg,rec=LF.fit_configuration_implicit(src,state,2,lab.tmp/f'cfg{on}.pt',max_passes=4)
        cnt,crec=LF.fit_outside(src,state,1,lab.tmp/f'cnt{on}.npz',max_passes=30)
        out[on]=(cfg,rec,cnt,crec,LF.configuration_losses(sel,state,cfg),LF.content_losses(sel,state,cnt))
    a,b=out[True],out[False]
    assert torch.equal(a[0].B,b[0].B) and a[1]['trace']==b[1]['trace'] and a[1]['init']==b[1]['init']
    assert torch.equal(a[2],b[2]) and a[3]['trace']==b[3]['trace']
    for x,y in ((a[4],b[4]),(a[5],b[5])):
        assert list(x.columns)==list(y.columns) and x.equals(y)


def _same_batches(xs,ys):
    assert len(xs)==len(ys)
    for x,y in zip(xs,ys):
        assert x.dim==y.dim
        for f in LF._BATCH_FIELDS:
            a,b=getattr(x,f),getattr(y,f)
            assert (a is None and b is None) or (a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b)),f


def test_decoded_batch_file_returns_the_same_batches_and_leaves_nothing_when_interrupted(lab,monkeypatch):
    monkeypatch.setattr(LF,'BATCH_DIR',lab.tmp/'batches');monkeypatch.setattr(LF,'BATCH_RESERVE',0)
    src=_streaming(lab.dev.source,times=3);src.info=dict(batch_views=7)
    ref=list(src.make())
    g=LF.prefetched(src).batches();next(g);g.close()                           # interrupted first pass
    assert not list((lab.tmp/'batches').glob('*.json')) and not list((lab.tmp/'batches').glob('*.bin'))
    first=list(LF.prefetched(src).batches())                                   # complete pass: decoded and written
    bc=LF.BatchCache(src);assert bc.complete()
    second=list(LF.prefetched(src).batches())                                  # read back from the file
    _same_batches(first,ref);_same_batches(second,ref)
    assert not any(a is b for a,b in zip(second,ref))
    other=replace(src,info=dict(batch_views=5));assert LF.BatchCache(other).key!=bc.key


def test_decoded_batch_files_are_evicted_oldest_first_but_never_while_read(lab,monkeypatch):
    monkeypatch.setattr(LF,'BATCH_DIR',lab.tmp/'batches');monkeypatch.setattr(LF,'BATCH_RESERVE',0)
    a=_streaming(lab.dev.source);a.info=dict(batch_views=7);b=_streaming(lab.sel.source);b.info=dict(batch_views=7)
    list(LF.prefetched(a).batches());size=LF.BatchCache(a).bin.stat().st_size
    monkeypatch.setattr(LF,'BATCH_CAP',size+LF.BatchCache(b).n*LF.BATCH_BYTES_PER_VIEW-1)
    held=LF.BatchCache(a).read();next(held)                                   # a reader holds a's file
    list(LF.prefetched(b).batches());assert LF.BatchCache(a).complete() and not LF.BatchCache(b).complete()
    held.close()
    list(LF.prefetched(b).batches());assert LF.BatchCache(b).complete() and not LF.BatchCache(a).complete()


def test_decoded_batch_files_change_no_fit(lab,monkeypatch):
    monkeypatch.setattr(LF,'THETA_RAM',0);monkeypatch.setattr(LF,'THETA_RESERVE',0);monkeypatch.setattr(LF,'BATCH_RESERVE',0)
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=_streaming(lab.dev.source,times=2);src.info=dict(batch_views=5)
    out={}
    for on in (True,False):
        monkeypatch.setattr(LF,'BATCH_CAP',(1<<30) if on else 0);monkeypatch.setattr(LF,'BATCH_DIR',lab.tmp/f'batches{on}')
        monkeypatch.setattr(LF,'THETA_DIR',lab.tmp/f'theta_b{on}')
        cfg,rec=LF.fit_configuration_implicit(src,state,1,lab.tmp/f'bcfg{on}.pt',max_passes=4)
        cnt,crec=LF.fit_outside(src,state,2,lab.tmp/f'bcnt{on}.npz',max_passes=30)
        out[on]=(cfg,rec,cnt,crec)
    assert list((lab.tmp/'batchesTrue').glob('*.json')) and not (lab.tmp/'batchesFalse').exists()
    a,b=out[True],out[False]
    assert torch.equal(a[0].B,b[0].B) and a[1]['trace']==b[1]['trace'] and torch.equal(a[2],b[2]) and a[3]['trace']==b[3]['trace']


def test_archive_read_hints_follow_the_decoders_batches_and_change_nothing(tmp_path,monkeypatch):
    from explanatory_axes.multilevel import archive as A,synth_data as S
    world=S.build(tmp_path/'w');flat=A.open_flat(world.archive,world.mask_dir);views=S.views_frame(world)
    monkeypatch.setattr(LF,'_FLAT',[flat]);monkeypatch.setattr(LF,'BATCH_CAP',0)
    for bv in (1,2,3,8):
        make=lambda bv=bv:A.flat_batches(flat,views,views['omega'].to_numpy(),bv)
        ref=list(make());src=E.StreamSource('fit',views,make,ref[0].dim,info=dict(batch_views=bv))
        _,chunks=LF._warm_rows(src)
        assert [c.tolist() for c in chunks]==[b.rows.tolist() for b in ref]
        _same_batches(list(LF.warmed(src.make,src,lead=2)()),ref)
        _same_batches(list(LF.prefetched(src).batches()),ref)
    sel=E.StreamSource('selection',views,make,ref[0].dim,info=dict(batch_views=2))
    assert LF._warm_rows(sel) is None and LF.warmed(make,sel) is make


# ------------------------------------------------------------------------------------------------------------ Gram route
def test_gram_operator_equals_the_stage_residual_operator(lab,monkeypatch):
    monkeypatch.setattr(LF,'_GRAMS',{})
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source
    entry=LF.source_gram(src,state)
    Y=torch.randn(state.W.shape[0],5,generator=torch.Generator().manual_seed(1),dtype=torch.float64)
    torch.testing.assert_close(LF.gram_apply(entry['G'],state.W,Y),L.residual_operator(src,state,Y),atol=1e-12,rtol=1e-10)
    torch.testing.assert_close(entry['G'],entry['G'].T,atol=1e-16,rtol=1e-12)


def test_gram_route_fit_matches_the_stage_fit_by_lobpcg_and_by_dense_eigh(lab,monkeypatch):
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source
    dim=state.W.shape[0]-state.H
    for eigh_rank in (10**6,0):
        monkeypatch.setattr(LF,'_GRAMS',{});monkeypatch.setattr(LF,'GRAM_EIGH_RANK',eigh_rank)
        for rank in (1,3,dim):
            p=lab.tmp/f'g{eigh_rank}_{rank}.npz'
            fast,rec=LF.fit_outside_gram(src,state,rank,p)
            stage,srec=L.fit_outside(src,state,rank,lab.tmp/f's{eigh_rank}_{rank}.npz',max_passes=400)
            assert rec['converged'] and srec['converged'] and rec['identity']==srec['identity']
            np.testing.assert_allclose(rec['eigenvalues'],srec['eigenvalues'],rtol=1e-8,atol=1e-12)
            torch.testing.assert_close(torch.linalg.svdvals(fast.T@stage),torch.ones(rank,dtype=torch.float64),atol=1e-6,rtol=0)
            torch.testing.assert_close(state.W.T@fast,torch.zeros((4,rank),dtype=torch.float64),atol=1e-10,rtol=0)
            again,rec2=LF.fit_outside_gram(src,state,rank,p);assert rec2==rec and torch.equal(again,fast)
            assert not p.with_suffix('.npz.claim').exists()


def test_content_fits_take_the_gram_route_from_its_minimum_rank(lab,monkeypatch):
    monkeypatch.setattr(LF,'_GRAMS',{});monkeypatch.setattr(LF,'GRAM_MIN_RANK',2)
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source
    _,r1=LF.fit_content(src,state,1,lab.tmp/'c1.npz');_,r2=LF.fit_content(src,state,2,lab.tmp/'c2.npz')
    assert 'Gram route' not in str(r1.get('numerical_engine')) and 'Gram route' in r2['numerical_engine']['solver']


def test_configuration_fit_continues_past_an_earlier_pass_limit(lab,monkeypatch):
    monkeypatch.setattr(LF,'THETA_DIR',lab.tmp/'theta_c')
    state=SE.make_state([lab.dev.batch],H=4,Q=2)
    short,rs=LF.fit_configuration_implicit(lab.dev.source,state,1,lab.tmp/'cont.pt',max_passes=2)
    assert rs['passes']==2 and rs['status']=='unconverged' and rs['numerical_max_passes']==2
    cont,rc=LF.fit_configuration_implicit(lab.dev.source,state,1,lab.tmp/'cont.pt',max_passes=5)
    full,rf=LF.fit_configuration_implicit(lab.dev.source,state,1,lab.tmp/'full.pt',max_passes=5)
    assert rc['passes']==rf['passes'] and rc['status']==rf['status'] and rc['numerical_max_passes']==5
    torch.testing.assert_close(cont.B,full.B,atol=1e-12,rtol=1e-10)
    np.testing.assert_allclose(rc['trace'],rf['trace'],rtol=1e-12)


def test_gram_add_equals_the_moments_accumulator(lab):
    from explanatory_axes.multilevel import moments as MO
    state=SE.make_state([lab.dev.batch],H=4,Q=2);D=state.W.shape[0]
    acc=MO.Accumulator(D,torch.device('cpu'),'capture');G=torch.zeros((D,D),dtype=torch.float64)
    cs=torch.zeros((64,D),dtype=torch.float64);mass=np.zeros(64)
    for b in lab.dev.source.batches():
        acc.add(b);LF.gram_add(G,cs,mass,b,max_entries=7)          # tiny chunks exercise the chunking
    R=acc.host_R().reshape(D,D).copy();MO.symmetrize_blocked(R)
    np.testing.assert_allclose(G.numpy(),R,rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(cs.numpy(),acc.cs.view(64,D).numpy(),rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(mass,acc.mass,rtol=1e-12,atol=1e-15)


def test_dense_spectrum_is_kept_and_reused_and_global_controls_accept_on_the_gram(lab,monkeypatch,tmp_path):
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source;dim=state.W.shape[0]-state.H
    monkeypatch.setattr(LF,'_GRAMS',{});monkeypatch.setattr(LF,'GRAM_EIGH_RANK',0)
    v1,r1=LF.fit_outside_gram(src,state,1,tmp_path/'d1.npz')
    entry=next(iter(LF._GRAMS.values()))
    assert entry['G'] is None and entry['eig']['k']>=4 and 'Householder complement dsyevd' in entry['eig']['how']['method']
    v3,r3=LF.fit_outside_gram(src,state,3,tmp_path/'d3.npz')               # reuses the kept spectrum (no Gram needed)
    s3,_=L.fit_outside(src,state,3,tmp_path/'s3.npz',max_passes=400)
    torch.testing.assert_close(torch.linalg.svdvals(v3.T@s3),torch.ones(3,dtype=torch.float64),atol=1e-6,rtol=0)
    # the global control path: the stored-moments Gram stands in for this source's Gram
    monkeypatch.setattr(LF,'_GRAMS',{});monkeypatch.setattr(LF,'GRAM_EIGH_RANK',10**6);monkeypatch.setattr(LF,'GLOBAL_DATA_CHECK_RANK',1)
    G=LF.source_gram(src,state)['G'].clone();LF._GRAMS.clear()
    monkeypatch.setattr(LF,'_global_gram',lambda st:(G.clone(),dict(kind='test')))
    gsrc=replace(src,name='fit')
    gv,gr=LF.fit_outside_gram(gsrc,state,2,tmp_path/'g2.npz',directory=tmp_path)
    assert gr['converged'] and 'Gram operator' in gr['numerical_engine']['criterion']
    sv,_=L.fit_outside(src,state,2,tmp_path/'gs2.npz',max_passes=400)
    torch.testing.assert_close(torch.linalg.svdvals(gv.T@sv),torch.ones(2,dtype=torch.float64),atol=1e-6,rtol=0)


# ------------------------------------------------------------------------------------------------------------ evaluation and restart costs
def test_fast_content_losses_equal_the_stage_losses(lab,monkeypatch):
    monkeypatch.setattr(LF,'_BASES',{})
    state=SE.make_state([lab.dev.batch],H=4,Q=2)
    v,_=L.fit_outside(lab.dev.source,state,2,lab.tmp/'cl.npz',max_passes=300)
    ref=L.content_losses(lab.sel.source,state,v)
    for _ in range(2):                                                  # second call uses the kept base
        got=LF.content_losses(lab.sel.source,state,v)
        assert list(got.columns)==list(ref.columns) and np.array_equal(got.capture_id,ref.capture_id)
        for c in ('base','loss'):
            np.testing.assert_allclose(got[c],ref[c],rtol=1e-12,atol=1e-15)
    assert len(LF._BASES)==1


def test_loss_tables_are_kept_by_fit_identity(lab,monkeypatch,tmp_path):
    state=SE.make_state([lab.dev.batch],H=4,Q=2)
    v,_=L.fit_outside(lab.dev.source,state,1,tmp_path/'f1.npz',max_passes=300)
    calls=[]
    def loss(src,st,vec):
        calls.append(1);return L.content_losses(src,st,vec)
    a=LF.cached_losses(loss,lab.sel.source,state,v,tmp_path/'f1.npz');b=LF.cached_losses(loss,lab.sel.source,state,v,tmp_path/'f1.npz')
    assert len(calls)==1 and a.equals(b)
    w,_=L.fit_outside(lab.dev.source,state,2,tmp_path/'f2.npz',max_passes=300)
    np.savez(tmp_path/'f1.npz',vectors=w.numpy(),eigenvalues=np.ones(2))   # the fit file changes: recomputed
    LF.cached_losses(loss,lab.sel.source,state,w,tmp_path/'f1.npz');assert len(calls)==2


def test_grams_and_spectra_survive_a_restart(lab,monkeypatch,tmp_path):
    monkeypatch.setattr(LF,'GRAM_DIR',tmp_path/'grams');monkeypatch.setattr(LF,'GRAM_DISK_RESERVE',0);monkeypatch.setattr(LF,'_GRAMS',{})
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source
    e=LF.source_gram(src,state);LF.gram_eigs(e,state.W,3);G=e['G'].clone();V=e['eig']['V'].clone()
    LF._GRAMS.clear()                                                   # a new process
    r=LF.source_gram(src,state)
    assert r['how'].get('reloaded') and torch.equal(r['G'],G) and torch.equal(r['eig']['V'],V) and r['eig']['k']==3
    v,rec=LF.fit_outside_gram(src,state,3,tmp_path/'p3.npz');assert rec['converged']
    monkeypatch.setattr(LF,'GRAM_DISK_CAP',1);LF._GRAMS.clear()       # a cap too small for anything: nothing kept, nothing breaks
    assert LF._gram_room(10)==False


@pytest.fixture(autouse=True)
def _isolated_disk_caches(tmp_path,monkeypatch):
    """No test writes decoded-batch files or kept Grams to the production folders."""
    monkeypatch.setattr(LF,'GRAM_DIR',tmp_path/'grams_default');monkeypatch.setattr(LF,'GRAM_DISK_RESERVE',0)
    monkeypatch.setattr(LF,'BATCH_DIR',tmp_path/'batches_default');monkeypatch.setattr(LF,'BATCH_RESERVE',0)
    monkeypatch.setattr(LF,'CONFIG_B_ITERS',1);monkeypatch.setattr(LF,'CONFIG_B_REL_STOP',0.0)   # equality with the stage's one-step solver
    monkeypatch.setattr(LF,'CONFIG_INIT','stage');monkeypatch.setattr(LF,'THETA_DIR',tmp_path/'theta_default')


def test_sparse_residual_operator_equals_the_stage_operator(lab):
    state=SE.make_state([lab.dev.batch],H=4,Q=2)
    Y=torch.randn(state.W.shape[0],7,generator=torch.Generator().manual_seed(5),dtype=torch.float64)
    for src in (lab.dev.source,lab.sel.source):
        torch.testing.assert_close(LF.residual_operator(src,state,Y),L.residual_operator(src,state,Y),atol=1e-13,rtol=1e-11)


def test_many_field_steps_per_pass_reach_a_lower_objective_in_fewer_passes(lab,monkeypatch):
    monkeypatch.setattr(LF,'THETA_DIR',lab.tmp/'theta_mm')
    state=SE.make_state([lab.dev.batch],H=4,Q=2);out={}
    for iters in (1,50):
        monkeypatch.setattr(LF,'CONFIG_B_ITERS',iters);monkeypatch.setattr(LF,'CONFIG_B_REL_STOP',1e-10 if iters>1 else 0.0)
        fit,rec=LF.fit_configuration_implicit(lab.dev.source,state,2,lab.tmp/f'mm{iters}.pt',max_passes=60)
        F=torch.load(lab.tmp/f'mm{iters}.pt',map_location='cpu',weights_only=False)['extra']['tracker']['series']['F']
        out[iters]=(rec,F)
    assert out[50][0]['passes']<=out[1][0]['passes'] and out[50][1][-1]<=out[1][1][-1]*(1+1e-12)
    assert 'field_steps_per_pass' in out[50][0]['identity'] and 'field_steps_per_pass' not in out[1][0]['identity']
    assert all(b<=a*(1+1e-12) for a,b in zip(out[50][1][:-1],out[50][1][1:]))       # monotone


def test_fast_configuration_setup_matches_the_stage_setup_and_is_shared_across_ranks(lab,monkeypatch):
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source
    pairs=_pairs(src,state);monkeypatch.setattr(LF,'_INITS',{})
    ls=LF.M.State(torch.eye(state.H,dtype=torch.float64),torch.zeros((64,state.H,0),dtype=torch.float64),torch.zeros((64,state.H),dtype=torch.float64),
                  torch.zeros(state.H,dtype=torch.float64),LF.implicit_pi(pairs,state.device),replace(state.pen,alpha=0.,beta=0.,lambda_f=0.))
    for rank in (1,2):
        s_stage,r_stage=LF.implicit_init_B(pairs,state,ls,rank,seed=0)
        s_fast,r_fast=LF.implicit_init_B_fast(pairs,state,ls,rank,src,seed=0)
        np.testing.assert_allclose(r_fast['ritz'][:rank],r_stage['ritz'][:rank],rtol=1e-5)
        Ws=s_stage.B.reshape(-1,rank);Wf=s_fast.B.reshape(-1,rank)
        cos=torch.linalg.svdvals(torch.linalg.qr(Ws)[0].T@torch.linalg.qr(Wf)[0])
        assert float(cos.min())>1-1e-4,cos
        assert r_fast['shared_subspace']['reused']==(rank==2)
    monkeypatch.setattr(LF,'CONFIG_INIT','lobpcg');monkeypatch.setattr(LF,'CONFIG_B_ITERS',50);monkeypatch.setattr(LF,'CONFIG_B_REL_STOP',1e-10)
    fit_fast,rf=LF.fit_configuration_implicit(src,state,2,lab.tmp/'setup_fast.pt',max_passes=60)
    monkeypatch.setattr(LF,'CONFIG_INIT','stage')
    fit_stage,rs=LF.fit_configuration_implicit(src,state,2,lab.tmp/'setup_stage.pt',max_passes=60)
    Ff=torch.load(lab.tmp/'setup_fast.pt',map_location='cpu',weights_only=False)['extra']['tracker']['series']['F'][-1]
    Fs=torch.load(lab.tmp/'setup_stage.pt',map_location='cpu',weights_only=False)['extra']['tracker']['series']['F'][-1]
    assert abs(Ff-Fs)<=1e-6*abs(Fs) and rf['identity']!=rs['identity']


def test_column_blocks_change_no_number(lab,monkeypatch):
    monkeypatch.setattr(LF,'_BASES',{});monkeypatch.setattr(LF,'_GRAMS',{});monkeypatch.setattr(LF,'COLUMN_BLOCK',1)
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source
    v,rec=LF.fit_outside_gram(src,state,3,lab.tmp/'cb3.npz')
    s,srec=L.fit_outside(src,state,3,lab.tmp/'cbs3.npz',max_passes=400)
    assert rec['converged'] and v.device.type=='cpu'
    np.testing.assert_allclose(rec['eigenvalues'],srec['eigenvalues'],rtol=1e-8,atol=1e-12)
    ref=L.content_losses(lab.sel.source,state,s);got=LF.content_losses(lab.sel.source,state,s)
    for c in ('base','loss'):
        np.testing.assert_allclose(got[c],ref[c],rtol=1e-12,atol=1e-15)


def test_ladder_claims_are_exclusive_and_taken_from_dead_holders(tmp_path):
    import json as _j,os as _o,socket as _s
    d=tmp_path/'ctx';d.mkdir()
    assert LF._try_ladder(d) and LF._try_ladder(d)                       # the holder may re-take its own claim
    (d/'ladder.claim').write_text(_j.dumps(dict(pid=_o.getppid(),host=_s.gethostname())))   # a live other process (our parent)
    assert not LF._try_ladder(d)
    (d/'ladder.claim').write_text(_j.dumps(dict(pid=2**22+12345,host=_s.gethostname())))   # a dead one
    assert LF._try_ladder(d);LF._release_ladder(d);assert not (d/'ladder.claim').exists()
    eng=dict(module='m',local_sha256='x')
    (d/'development.json').write_text(_j.dumps(dict(context='ctx',status='complete',engine=eng,rungs=[])))
    assert LF._ladder_done(tmp_path,'ctx',eng) and LF._ladder_done(tmp_path,'ctx',dict(eng,local_sha256='y')) is None
    (d/'development.json').write_text(_j.dumps(dict(context='ctx',status='incomplete',engine=eng,rungs=[])))
    assert LF._ladder_done(tmp_path,'ctx',eng) is None
    e=dict(context='c',family='f',label=1,route='content',rungs=[dict(rank=1,replicated=True,model='m1',comparator='g1'),dict(rank=2,replicated=False)])
    assert LF._claim_of(e)['rank']==1 and LF._claim_of(dict(e,rungs=[])) is None


def test_configuration_warm_start_uses_the_largest_lower_converged_rank_and_converges_as_low(lab,monkeypatch):
    monkeypatch.setattr(LF,'THETA_DIR',lab.tmp/'theta_warm');monkeypatch.setattr(LF,'CONFIG_INIT','lobpcg')
    monkeypatch.setattr(LF,'CONFIG_B_ITERS',50);monkeypatch.setattr(LF,'CONFIG_B_REL_STOP',1e-10)
    state=SE.make_state([lab.dev.batch],H=4,Q=2);src=lab.dev.source;d=lab.tmp/'wl';d.mkdir()
    monkeypatch.setattr(LF,'CONFIG_WARM_MIN_RANK',0)
    LF.fit_configuration_implicit(src,state,1,d/'rank1.pt',max_passes=60)
    cold,rc=LF.fit_configuration_implicit(src,state,2,lab.tmp/'cold2.pt',max_passes=60)
    monkeypatch.setattr(LF,'CONFIG_WARM_MIN_RANK',2)
    warm,rw=LF.fit_configuration_implicit(src,state,2,d/'rank2.pt',max_passes=60)
    assert rw['init']['warm_start']['from_rank']==1 and rw['converged']
    Fw=torch.load(d/'rank2.pt',map_location='cpu',weights_only=False)['extra']['tracker']['series']['F'][-1]
    Fc=torch.load(lab.tmp/'cold2.pt',map_location='cpu',weights_only=False)['extra']['tracker']['series']['F'][-1]
    assert Fw<=Fc*(1+1e-6)
    ident=dict(rw['identity']);assert LF._warm_source(d/'rank4.pt',4,ident)[0].name=='rank2.pt'
    assert LF._warm_source(d/'rank4.pt',4,dict(ident,views='other')) is None
