"""fit.py on CPU with synthetic streams: the trial configuration and its hash; closed-form trials against the eigenproblem
and the engine's token-level objective; the iterative fit with a checkpoint per pass and an exact resume (alpha = 0 and the
joint visual fit); refusal of a foreign trace; the R23 control fitted like its model; failed trials kept; the gates and the
delegation of geographic trials; initial states (extend, reinit, warm start); the meter; reuse, stale code, evaluation
streams and the lock; the store-backed provider on the synth_data world."""
import dataclasses
import fcntl
import hashlib
import json
import os
import time
from types import SimpleNamespace

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import pandas as pd
import pytest
import torch

from explanatory_axes.multilevel import config as C, evaluate as EV, fit as F, model as M, moments as MO, synth_engine as SE
from explanatory_axes.multilevel.store import StageRefused, sha
from .test_evaluate import make_store, make_stream, production_store, dense

torch.set_num_threads(3)
F64 = torch.float64
D = 24


# ------------------------------------------------------------------------------------------------------------ fixtures
def dense_moments(stream):
    """Moments of a synthetic stream in the layout of moments.load_moments (dense float64 Gram)."""
    b = stream.batch
    X, cell, view = dense(b)
    w = (b.omega / b.n_cells)[view]
    cs = np.zeros((64, b.dim))
    np.add.at(cs, cell, X * w[:, None])
    pi = np.bincount(cell, weights=w, minlength=64)
    mu = cs.sum(0)
    mu_c = np.where((pi > 0)[:, None], cs / np.where(pi > 0, pi, 1.0)[:, None], mu[None, :])
    return dict(stream=stream.name, weighting='capture', dim=b.dim, G=X.T @ (X * w[:, None]), pi=pi, mu_c=mu_c, mu=mu, cs=cs,
                trace=float(w @ np.sum(X * X, 1)), n_captures=int(len(np.unique(b.capture))), n_views=int(b.n_views),
                n_tokens=int(b.n_tokens), nnz=int(len(b.idx)), passes=[f'memory:{stream.name}'], atom_map_sha=None)


class MemoryProvider:
    """Streams held in memory, with the three methods fit.StoreProvider offers."""

    def __init__(self, streams, amap=None):
        self.streams, self.amap, self._m = {s.name: s for s in streams}, amap, {}

    def source(self, stream, role='fit'):
        return self.streams[stream].source

    def moments(self, stream):
        if stream not in self._m:
            self._m[stream] = dense_moments(self.streams[stream])
        return self._m[stream]

    def stored_basis(self, stream):
        return None

    def atom_map(self):
        return self.amap


@pytest.fixture
def lab(tmp_path):
    store = make_store(tmp_path, rungs=(2, 4, 8))
    dev = make_stream('dev', 1, n_captures=30)
    fitA = make_stream('fitA', 5, n_captures=20, row0=2000, cap0=300)
    sel = make_stream('selection', 2, n_captures=16, row0=5000, cap0=700)
    return SimpleNamespace(store=store, prov=MemoryProvider([dev, fitA, sel]), dev=dev, fitA=fitA, sel=sel, tmp=tmp_path)


def run(lab, cfg, **kw):
    return F.run_trial(lab.store, cfg, 'cpu', provider=lab.prov, **kw)


def S_dense(m):
    return m['G'] - np.einsum('c,cd,ce->de', m['pi'], m['mu_c'], m['mu_c'])


def cosines(A, B):
    return np.linalg.svd(np.linalg.qr(A)[0].T @ np.linalg.qr(B)[0], compute_uv=False)


# ------------------------------------------------------------------------------------------------------------ configuration
def test_trial_config_hash_validation_and_canonical_form():
    a = F.TrialConfig(stream='dev', H=4)
    b = F.TrialConfig(stream='dev', H=4.0, alpha=0, heads=[], seed=0.0, reassign_positions=0)
    assert a.json() == ('{"H":4,"Q":0,"alpha":0.0,"beta":0.0,"heads":[],"init":"pca","lambda_B":0.01,"lambda_a":0.01,'
                        '"lambda_f":0.0,"lambda_q":0.01,"max_passes":30,"reassign_positions":false,"seed":0,"stream":"dev"}')
    assert a.hash() == b.hash() == hashlib.sha256(a.json().encode()).hexdigest() and len(a.hash()) == 64
    assert a == F.TrialConfig.from_dict(json.loads(a.json())) and a.visual
    for change in (dict(H=5), dict(Q=1), dict(alpha=0.5), dict(lambda_a=0.1), dict(init='closed_form'), dict(seed=1),
                   dict(reassign_positions=True), dict(max_passes=10), dict(stream='fit'), dict(beta=1.0)):
        assert dataclasses.replace(a, **change).hash() != a.hash(), change
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.H = 5
    g = F.TrialConfig(stream='dev', H=4, beta=1.0, heads=[[250.0, 32], [4000.0, 32]])
    assert g.heads == ((250.0, 32), (4000.0, 32)) and not g.visual and g.validate() is g
    for bad in (dict(stream='selection'), dict(stream='test'), dict(H=0), dict(Q=-1), dict(max_passes=0), dict(alpha=-0.1),
                dict(lambda_a=float('nan')), dict(init='closed_form', Q=2), dict(init='warm_r64'), dict(init='reinit:3'),
                dict(init='extend:abc'), dict(init='magic')):
        with pytest.raises(ValueError):
            F.TrialConfig(**{**dict(stream='dev', H=4), **bad}).validate()
    for ok in (dict(alpha=0.5, init='warm_r64', H=64), dict(alpha=0.5, init='reinit:3'), dict(init='extend:' + 'a' * 64),
               dict(alpha=1.0, init='closed_form')):
        F.TrialConfig(**{**dict(stream='dev', H=4), **ok}).validate()
    assert F.parse_init('extend:' + 'f' * 64) == ('extend', 'f' * 64) and F.parse_init('reinit:12') == ('reinit', 12)
    c1 = F.TrialConfig(stream='dev', H=4, lambda_q=0.1, lambda_B=0.0, seed=5).canonical()       # Q = 0 omits q, lambda_q, lambda_B
    c2 = F.TrialConfig(stream='dev', H=4, lambda_q=1.0, init='closed_form', lambda_f=3.0).canonical()
    assert c1 == c2 and c1.init == 'closed_form' and c1.lambda_q == 0.0 and c1.hash() == c2.hash()
    q = F.TrialConfig(stream='dev', H=4, Q=2, lambda_q=0.1, seed=5)
    assert q.canonical() == q and F.is_closed_form(a) and not F.is_closed_form(q)
    assert F.is_closed_form(F.TrialConfig(stream='dev', H=4, alpha=0.5, init='closed_form'))
    assert not F.is_closed_form(F.TrialConfig(stream='dev', H=4, alpha=0.5))


# ------------------------------------------------------------------------------------------------------------ closed forms
def test_closed_form_trials_equal_the_engine_optimum(lab):
    m = lab.prov.moments('dev')
    S = S_dense(m)
    ev, V = np.linalg.eigh(S)
    ev, V = ev[::-1], V[:, ::-1]
    cfg = F.TrialConfig(stream='dev', H=4, init='closed_form')
    r = run(lab, cfg)
    assert r['status'] == 'converged' and r['passes'] == 0 and r['converged'] and r['fit']['closed_form']
    st, extra = F.load_state(lab.store, cfg)
    assert cosines(st.W.numpy(), V[:, :4]).min() > 1 - 1e-10 and st.Q == 0 and st.B.shape == (64, 4, 0)
    J = float(np.trace(S) - ev[:4].sum())
    assert r['fit']['objective']['value'] == pytest.approx(J, rel=1e-10) and r['fit']['objective']['T'] == pytest.approx(J, rel=1e-10)
    assert float(M.objective_direct(lab.dev.batches, st, 'kappa')['T']) == pytest.approx(J, rel=1e-9)
    np.testing.assert_allclose(st.mu_c.numpy(), m['mu_c'], rtol=0, atol=0)
    # 'pca' at alpha = 0, Q = 0 is the same model and state (another label, another hash); a recipe replaces W on disk
    p = run(lab, dataclasses.replace(cfg, init='pca'))
    sp, _ = F.load_state(lab.store, dataclasses.replace(cfg, init='pca'))
    assert torch.equal(sp.W, st.W) and p['hash'] != r['hash'] and p['eval']['selection']['T'] == r['eval']['selection']['T']
    assert extra['recipe']['kind'] == 'basis_prefix' and extra['recipe']['name'].startswith('cache:')
    blob = torch.load(F.trial_dir(lab.store, cfg) / 'state.pt', weights_only=True)
    assert blob['state']['W'].shape == (D, 0)                                       # W comes back from the eigenbasis
    # every rung shares one eigendecomposition: the cached basis has max(H rungs) columns
    rec = json.loads(next((lab.store.out / 'trials' / '_cache').glob('basis_*/record.json')).read_text())
    assert rec['K'] == 8 and rec['alpha'] == 0.0 and rec['trS'] == pytest.approx(np.trace(S), rel=1e-12)
    r8 = run(lab, dataclasses.replace(cfg, H=8))
    assert len(list((lab.store.out / 'trials' / '_cache').glob('basis_*'))) == 1
    assert r8['fit']['objective']['value'] == pytest.approx(float(np.trace(S) - ev[:8].sum()), rel=1e-10)
    assert r8['eval']['selection']['T'] < r['eval']['selection']['T']
    # alpha > 0: top-H eigenvectors of (1 - alpha) S + alpha S_b; J* equals the token-level J at W*
    ca = F.TrialConfig(stream='dev', H=4, alpha=0.5, lambda_a=0.05, init='closed_form')
    ra = run(lab, ca)
    sa, _ = F.load_state(lab.store, ca)
    Jd = float(M.objective_direct(lab.dev.batches, sa, 'kappa')['total'])
    assert ra['status'] == 'converged' and ra['fit']['objective']['value'] == pytest.approx(Jd, rel=1e-6)
    fx = M.fixed_dense(lab.dev.batches, sa.mu_c, 'kappa', 0.05, gemm=F64)
    Ws, Js, _ = M.closed_form_q0(fx.S, fx.Sb, 0.5, 4)
    assert cosines(sa.W.numpy(), Ws.numpy()).min() > 1 - 1e-6 and float(Js) == pytest.approx(Jd, rel=1e-9)
    sb = list((lab.store.out / 'trials' / '_cache').glob('Sb_*/record.json'))
    assert len(sb) == 1 and json.loads(sb[0].read_text())['identity']['lambda_a'] == 0.05
    # the alternating engine from another start reaches the same optimum (solver 2.4: an engine test)
    it = F.TrialConfig(stream='dev', H=4, alpha=0.5, lambda_a=0.05, init='reinit:1', max_passes=30)
    written = sb[0].stat().st_mtime_ns
    ri = run(lab, it)
    Ji = float(M.objective_direct(lab.dev.batches, F.load_state(lab.store, it)[0], 'kappa')['total'])
    assert ri['status'] in ('converged', 'unconverged') and Jd - 1e-9 <= Ji <= Jd * 1.02
    assert len(list(sb[0].parent.parent.glob('Sb_*'))) == 1 and sb[0].stat().st_mtime_ns == written   # S_b reused, not rebuilt
    assert F.load_state(lab.store, it)[1]['recipe'] is None                          # a fitted W is stored in full


# ------------------------------------------------------------------------------------------------------------ resume
@pytest.mark.parametrize('alpha', [0.0, 0.5])
def test_iterative_trial_resumes_exactly(lab, alpha):
    cfg = F.TrialConfig(stream='dev', H=4, Q=2, alpha=alpha, max_passes=7)
    r1 = run(lab, cfg, stop_after=2)
    d = F.trial_dir(lab.store, cfg)
    assert r1['status'] == 'interrupted' and r1['passes'] == 2
    assert (d / 'checkpoint.pt').exists() and (d / 'trace.json').exists() and (d / 'config.json').exists()
    assert not (d / 'done.json').exists() and not (d / 'state.pt').exists()
    part = json.loads((d / 'trace.json').read_text())
    assert part['status'] == 'running' and part['passes'] == 2 and len(part['tracker']['trace']) == 2
    r2 = run(lab, cfg)                                                             # resume from the checkpoint
    ref = run(lab, cfg, root=lab.tmp / 'ref')                                      # the same trial, uninterrupted
    t2 = json.loads((d / 'trace.json').read_text())
    t0 = json.loads((lab.tmp / 'ref' / cfg.hash() / 'trace.json').read_text())
    assert t2 == t0                                                                # identical trace, bit for bit
    s2, _ = F.load_state(lab.store, cfg)
    s0, _ = F.load_state(lab.store, cfg, root=lab.tmp / 'ref')
    assert torch.equal(s2.W, s0.W) and torch.equal(s2.B, s0.B)
    assert r2['status'] == ref['status'] and r2['passes'] == ref['passes'] > 2 and r2['status'] in ('converged', 'unconverged')
    assert r2['eval']['selection']['S'] == ref['eval']['selection']['S']
    assert os.path.samefile(d / 'state.pt', d / 'checkpoint.pt')
    rows = [r for r in t2['log'] if r['block'] == 'pass']
    assert len(rows) == r2['passes'] and [r['pass_'] for r in rows] == list(range(len(rows)))
    assert all({'T', 'F', 'scene', 'ridge', 'field', 'stationarity', 'checks', 'chol_fail', 'rise'} <= set(r) for r in rows)
    assert rows[0]['rise'] is None and all(r['rise'] is not None and r['rise'] <= 1e-6 for r in rows[1:])   # never above the inner value
    assert rows[2]['prev_inner'] is not None                                        # the pass after the interruption
    steps = [r for r in t2['log'] if r['block'] in ('B', 'W')]
    assert all(r['accepted'] in (True, False) for r in steps) and any(r['accepted'] for r in steps if r['block'] == 'B')
    if alpha == 0.0:                                                                # W = PCA stays; F is fitted conditionally
        assert all(r['before'] is None for r in steps if r['block'] == 'W') and t2['tracker']['series'].keys() == {'T', 'F'}
        assert len(set(t2['tracker']['series']['T'])) == 1 and s2.W.shape == (D, 4)
        F_series = t2['tracker']['series']['F']
        assert all(b <= a * (1 + 1e-9) for a, b in zip(F_series, F_series[1:]))
    else:
        assert any(r['accepted'] for r in steps if r['block'] == 'W') and list(t2['tracker']['series']) == ['J']
        J = t2['tracker']['series']['J']
        assert all(b <= a * (1 + 1e-9) for a, b in zip(J, J[1:]))
        assert len(list((lab.store.out / 'trials' / '_cache').glob('Sb_*'))) == 1    # one S_b for both runs
    fit = r2['fit']
    assert fit['constraints']['orthonormality'] < 1e-12 and fit['constraints']['whitening'] < 1e-10 and fit['failures'] == []
    assert r2['gpu_seconds'] == pytest.approx(sum(r2['seconds'].values())) and r2['seconds']['passes'] > 0
    assert r2['seconds']['eval:selection'] > 0 and r2['device'] == 'cpu'
    # a finished trial is returned without work
    before = (d / 'state.pt').stat().st_mtime_ns, (d / 'done.json').stat().st_mtime_ns
    again = run(lab, cfg)
    assert again['completed'] == r2['completed'] and (d / 'state.pt').stat().st_mtime_ns == before[0]


def test_resume_counts_the_checkpoint_against_the_trace(lab):
    cfg = F.TrialConfig(stream='dev', H=4, Q=1, max_passes=6)
    run(lab, cfg, stop_after=2)
    d = F.trial_dir(lab.store, cfg)
    good = (d / 'trace.json').read_text()
    doc = json.loads(good)
    doc['log'][0]['value'] += 1e-9                                                  # a trace this checkpoint did not write
    (d / 'trace.json').write_text(json.dumps(doc))
    with pytest.raises(StageRefused, match='does not match the checkpoint'):
        run(lab, cfg)
    doc = json.loads(good)                                                          # a trace that is ahead of the checkpoint
    doc['log'] = doc['log'] + doc['log'][-3:]
    (d / 'trace.json').write_text(json.dumps(doc))
    with pytest.raises(StageRefused):
        run(lab, cfg)
    (d / 'trace.json').unlink()                                                     # passes without a trace
    with pytest.raises(StageRefused, match='no trace.json'):
        run(lab, cfg)
    doc = json.loads(good)                                                          # one pass behind: the interrupted write
    cut = max(i for i, r in enumerate(doc['log']) if r['block'] == 'pass')
    doc['log'] = doc['log'][:cut]
    (d / 'trace.json').write_text(json.dumps(doc))
    r = run(lab, cfg)
    assert r['status'] in ('converged', 'unconverged')
    ref = run(lab, cfg, root=lab.tmp / 'ref')
    assert json.loads((d / 'trace.json').read_text()) == json.loads((lab.tmp / 'ref' / cfg.hash() / 'trace.json').read_text())
    other = F.TrialConfig(stream='dev', H=4, Q=1, max_passes=5)                     # a directory holds one configuration
    do = F.trial_dir(lab.store, other)
    do.mkdir(parents=True)
    (do / 'config.json').write_text(json.dumps(dict(hash=cfg.hash(), config=cfg.as_dict())))
    with pytest.raises(StageRefused, match='another configuration'):
        run(lab, other)
    r0 = run(lab, cfg, resume=False)                                                # an explicit restart refits
    assert r0['completed'] > r['completed'] and r0['passes'] == r['passes']


# ------------------------------------------------------------------------------------------------------------ R23 control
def test_reassigned_control_is_fitted_like_the_model_it_controls(lab):
    cfg = F.TrialConfig(stream='dev', H=4, Q=2, max_passes=5)
    ctl = dataclasses.replace(cfg, reassign_positions=True)
    r, rc = run(lab, cfg), run(lab, ctl)
    sm, _ = F.load_state(lab.store, cfg)
    sc, _ = F.load_state(lab.store, ctl)
    rb = EV.reassign_positions(lab.dev.batch, EV.REASSIGN_PURPOSE)[0]
    X, cell, view = dense(rb)
    w = (rb.omega / rb.n_cells)[view]
    cs = np.zeros((64, D))
    np.add.at(cs, cell, X * w[:, None])
    pi = np.bincount(cell, weights=w, minlength=64)
    np.testing.assert_allclose(sc.mu_c.numpy()[pi > 0], cs[pi > 0] / pi[pi > 0, None], rtol=1e-12, atol=1e-15)   # its own cell means
    np.testing.assert_allclose(sc.mu.numpy(), sm.mu.numpy(), rtol=0, atol=1e-14)        # the global mean is position-free
    assert not np.allclose(sc.mu_c.numpy(), sm.mu_c.numpy(), atol=1e-3)
    m = lab.prov.moments('dev')
    S2 = m['G'] - np.einsum('c,cd,ce->de', pi, sc.mu_c.numpy(), sc.mu_c.numpy())        # its own PCA basis
    ev, V = np.linalg.eigh(S2)
    assert cosines(sc.W.numpy(), V[:, ::-1][:, :4]).min() > 1 - 1e-9
    assert cosines(sc.W.numpy(), sm.W.numpy()).min() < 1 - 1e-6
    assert rc['status'] in ('converged', 'unconverged') and rc['fit']['init']['stream']['reassign'] == EV.REASSIGN_PURPOSE
    e, ec = r['eval']['selection'], rc['eval']['selection']
    assert ec['reference']['key'] != e['reference']['key'] and ec['controls']['permuted']['purpose'] == EV.GUARD_PURPOSE
    assert ec['D_eval'] == pytest.approx(e['D_eval'], rel=1e-12)                     # the denominator is position-free
    a = EV.load_capture_losses(F.trial_dir(lab.store, cfg) / 'losses', 'selection')
    b = EV.load_capture_losses(F.trial_dir(lab.store, ctl) / 'losses', 'selection')
    g = lab.sel.views.groupby('group_id', as_index=False).agg(median_e=('capture_e', 'median'), median_n=('capture_n', 'median'))
    design = EV.block_design(lab.store, groups=g, verify=False)
    eff = EV.arrangement_effect(a, b, design)
    assert eff['delta'] == pytest.approx(ec['S'] - e['S'], rel=1e-9) and eff['inference_status'] == 'unresolved'
    assert len(list((lab.store.out / 'trials' / '_cache' / 'reassigned').glob('*.npz'))) == 1


# ------------------------------------------------------------------------------------------------------------ failures
def fake_passes(values, error=None):
    """A stand-in for model.run_passes that reports the given pass-level objectives (or raises)."""
    def run_passes(batches, state, shrink='kappa', fixed=None, tracker=None, on_pass=None, **kw):
        if error is not None:
            raise error
        stats = M.pass_stats(batches(), state, shrink, fixed=fixed)
        log = []
        for j, J in enumerate(values):
            log.append(dict(pass_=j, block='pass', value=J, check='F_rest', prev_inner=None, rise=None, T=1.0, F=J, F_rest=J,
                            stationarity={}, checks={}))
            tracker.update(dict(T=1.0, F=J))
            on_pass(state, stats, tracker, log)
        tracker.status = 'unconverged'
        return state, log, tracker
    return run_passes


def test_failed_trials_are_kept_and_not_evaluated(lab, monkeypatch):
    base = dict(stream='dev', H=4, Q=1, max_passes=4)
    # a last pass that rose
    monkeypatch.setattr(M, 'run_passes', fake_passes([1.0, 0.9, 0.95]))
    c1 = F.TrialConfig(**base, seed=1)
    r = run(lab, c1)
    d = F.trial_dir(lab.store, c1)
    assert r['status'] == 'failed' and 'rising objective' in r['reason'] and r['eval'] == {} and 'not evaluated' in r['note']
    assert (d / 'done.json').exists() and (d / 'checkpoint.pt').exists() and not (d / 'state.pt').exists()
    assert json.loads((d / 'trace.json').read_text())['status'] == 'failed' and not (d / 'losses').exists()
    assert r['fit']['rises'] == [dict(pass_=2, series='F', rel_rise=pytest.approx(0.05 / 0.9))]
    assert run(lab, c1)['completed'] == r['completed']                              # kept: returned as it is, not refitted
    # a rise that is followed by a fall is recorded, not a failure
    monkeypatch.setattr(M, 'run_passes', fake_passes([1.0, 1.1, 0.9]))
    r = run(lab, F.TrialConfig(**base, seed=2))
    assert r['status'] == 'unconverged' and len(r['fit']['rises']) == 1 and r['eval']['selection']['T'] > 0
    # NaN / Inf
    monkeypatch.setattr(M, 'run_passes', fake_passes([1.0, float('nan'), 0.5]))
    r = run(lab, F.TrialConfig(**base, seed=3))
    assert r['status'] == 'failed' and 'non-finite objective (value, F) at pass 1' in r['reason'] and r['passes'] == 2
    # an unrecovered linear-algebra failure
    monkeypatch.setattr(M, 'run_passes', fake_passes([], error=torch.linalg.LinAlgError('cholesky: not positive definite')))
    r = run(lab, F.TrialConfig(**base, seed=4))
    assert r['status'] == 'failed' and 'unrecovered linear-algebra failure' in r['reason']
    # any other error is a bug, not a failed trial
    monkeypatch.setattr(M, 'run_passes', fake_passes([], error=KeyError('bug')))
    with pytest.raises(KeyError):
        run(lab, F.TrialConfig(**base, seed=5))
    monkeypatch.undo()
    # a constraint violation at the end of the fit
    real = F.constraints
    monkeypatch.setattr(F, 'constraints', lambda st: dict(real(st), orthonormality=3e-9))
    r = run(lab, F.TrialConfig(**base, seed=6))
    assert r['status'] == 'failed' and 'constraint violation' in r['reason'] and r['eval'] == {}


# ------------------------------------------------------------------------------------------------------------ gates
def test_geographic_trials_are_gated_and_delegated(lab, monkeypatch, tmp_path):
    geo = F.TrialConfig(stream='dev', H=4, alpha=0.5, beta=1.0, lambda_f=0.1, heads=((250.0, 32),))
    post = F.TrialConfig(stream='dev', H=4, heads=((250.0, 32),))                    # beta = 0 with heads: the post-hoc control
    prod = production_store(tmp_path / 'p')
    for cfg in (geo, post):
        with pytest.raises(C.AmendmentPending):
            F.run_trial(prod, cfg, 'cpu', provider=lab.prov)
    assert not (prod.out / 'trials').exists()                                        # refused before anything is written
    plain = make_store(tmp_path / 'q', placeholder=False)                            # a smoke without the flag refuses too
    with pytest.raises(C.AmendmentPending):
        F.run_trial(plain, geo, 'cpu', provider=lab.prov)
    calls = []
    monkeypatch.setattr(F, '_joint', lambda: SimpleNamespace(
        run_joint_trial=lambda store, cfg, device, resume: calls.append((cfg.hash(), device, resume)) or 'delegated'))
    assert F.run_trial(lab.store, geo, 'cpu', resume=False, provider=lab.prov) == 'delegated'
    assert calls == [(geo.hash(), 'cpu', False)] and not (F.trial_dir(lab.store, geo)).exists()
    monkeypatch.undo()
    import importlib

    def absent(name, package=None):
        raise ModuleNotFoundError(f"No module named '{package}{name}'", name=f'{package}{name}')
    monkeypatch.setattr(importlib, 'import_module', absent)
    with pytest.raises(NotImplementedError, match='joint.py is absent'):
        F.run_trial(lab.store, geo, 'cpu', provider=lab.prov)
    monkeypatch.undo()
    # the visual path (beta = 0, no heads) asks for no amended item: it runs where every amendment is refused
    monkeypatch.setattr(C, 'require_amendment', lambda name, gen: (_ for _ in ()).throw(C.AmendmentPending(name)))
    r = run(lab, F.TrialConfig(stream='dev', H=4, Q=1, max_passes=3))
    assert r['status'] in ('converged', 'unconverged') and r['eval']['selection']['R_T'] is not None
    with pytest.raises(StageRefused, match='calibration and test rows'):              # trials never read those rows
        run(lab, F.TrialConfig(stream='dev', H=4), eval_streams=('calibration',))
    with pytest.raises(StageRefused):
        run(lab, F.TrialConfig(stream='dev', H=4), eval_streams=('test',))


# ------------------------------------------------------------------------------------------------------------ initial states
def test_extend_reinit_and_warm_start(lab, monkeypatch, tmp_path):
    base = F.TrialConfig(stream='dev', H=3, Q=1, max_passes=3)
    rb = run(lab, base)
    sb, _ = F.load_state(lab.store, base)
    ext = F.TrialConfig(stream='dev', H=5, Q=2, init=f'extend:{base.hash()}', max_passes=3, lambda_q=0.1)
    st, rec, recipe = F.init_state(lab.store, ext, 'cpu', lab.prov)
    assert recipe is None and st.H == 5 and st.Q == 2 and rec['extend']['added'] == 2 and rec['init_B']['added'] == 1
    assert torch.equal(st.W[:, :3], sb.W) and torch.equal(st.B[:, :3, :1], sb.B) and float(st.B[:, 3:, :1].abs().max()) == 0.0
    assert rec['constraints']['orthonormality'] < 1e-12 and rec['constraints']['whitening'] < 1e-10 and st.pen.lambda_q == 0.1
    S = S_dense(lab.prov.moments('dev'))
    ev, V = np.linalg.eigh(S)
    assert cosines(st.W.numpy(), V[:, ::-1][:, :5]).min() > 1 - 1e-9                 # R60 at alpha = 0: the next PCA directions
    assert run(lab, ext)['status'] in ('converged', 'unconverged')
    same = F.TrialConfig(stream='dev', H=3, Q=1, init=f'extend:{base.hash()}', lambda_a=0.1, max_passes=3)   # a warm start
    s2, r2, _ = F.init_state(lab.store, same, 'cpu', lab.prov)
    assert torch.equal(s2.W, sb.W) and torch.equal(s2.B, sb.B) and s2.pen.lambda_a == 0.1 and 'init_B' not in r2
    for bad in (dataclasses.replace(ext, stream='fitA'), dataclasses.replace(ext, H=2), dataclasses.replace(ext, Q=0),
                dataclasses.replace(ext, reassign_positions=True), dataclasses.replace(ext, init='extend:' + '0' * 64)):
        with pytest.raises((StageRefused, FileNotFoundError)):
            F.init_state(lab.store, bad, 'cpu', lab.prov)
    joint = F.TrialConfig(stream='dev', H=3, Q=1, alpha=0.5, max_passes=2)
    run(lab, joint)
    with pytest.raises(StageRefused, match='alpha = 0'):                             # alpha = 0 keeps W = PCA
        F.init_state(lab.store, F.TrialConfig(stream='dev', H=3, Q=1, init=f'extend:{joint.hash()}'), 'cpu', lab.prov)
    # reinit: a hashed random orthonormal start, the same every time
    re = F.TrialConfig(stream='dev', H=4, alpha=0.5, init='reinit:7')
    s3, r3, _ = F.init_state(lab.store, re, 'cpu', lab.prov)
    assert np.array_equal(s3.W.numpy(), EV.hashed_orthonormal(D, 4, 'trial-reinit|seed=7')) and r3['purpose'] == 'trial-reinit|seed=7'
    assert not np.allclose(F.init_state(lab.store, dataclasses.replace(re, init='reinit:8'), 'cpu', lab.prov)[0].W.numpy(), s3.W.numpy())
    # warm start: the registered checkpoint through the smoke atom map, leading columns orthonormalised
    rng = np.random.default_rng(3)                                                  # test data only
    Vw = rng.normal(size=(1, C.D_ATOMS, 64)).astype(np.float32)
    p = tmp_path / 'warm.npz'
    np.savez(p, mu=np.zeros((64, 4), np.float32), V=Vw)
    monkeypatch.setitem(C.INPUTS, 'warm_start', p)
    monkeypatch.setitem(C.INPUT_SHA256, 'warm_start', sha(p))
    amap = np.full(C.D_ATOMS, -1, np.int32)
    kept = np.sort(rng.choice(C.D_ATOMS, D, replace=False))
    amap[kept] = np.arange(D, dtype=np.int32)
    lab.prov.amap = amap
    wc = F.TrialConfig(stream='dev', H=4, alpha=0.5, init='warm_r64')
    s4, r4, rc4 = F.init_state(lab.store, wc, 'cpu', lab.prov)
    assert rc4 is None and r4['warm_start']['smoke_only'] and r4['warm_start']['atom_map'] and r4['warm_start']['columns'] == 4
    assert cosines(s4.W.numpy(), Vw[0][kept][:, :4].astype(np.float64)).min() > 1 - 1e-10 and r4['constraints']['orthonormality'] < 1e-12
    assert cosines(s4.W.numpy()[:, :2], Vw[0][kept][:, :2].astype(np.float64)).min() > 1 - 1e-10      # column order kept
    monkeypatch.setitem(C.INPUT_SHA256, 'warm_start', '0' * 64)
    with pytest.raises(StageRefused, match='sha256'):
        F.init_state(lab.store, wc, 'cpu', lab.prov)
    monkeypatch.setitem(C.INPUT_SHA256, 'warm_start', sha(p))
    prod = production_store(tmp_path / 'p')                                          # production: H = 64 in the full space only
    with pytest.raises(StageRefused, match='H = 64'):
        F.init_state(prod, wc, 'cpu', lab.prov)


# ------------------------------------------------------------------------------------------------------------ meter, reuse
def test_meter_sections_add_up():
    m = F.Meter(torch.device('cpu'))
    t0 = time.perf_counter()
    with m.section('fit'):
        time.sleep(0.02)
        with m.section('Sb'):
            time.sleep(0.03)
            snap = m.snapshot()
        time.sleep(0.01)
    wall = time.perf_counter() - t0
    assert m.t['Sb'] == pytest.approx(0.03, abs=0.015) and m.t['fit'] == pytest.approx(0.03, abs=0.015)
    assert m.total() == pytest.approx(wall, abs=0.005) and snap['Sb'] > 0.02 and snap['fit'] == pytest.approx(0.02, abs=0.015)
    with m.section('fit'):
        time.sleep(0.01)
    assert m.t['fit'] == pytest.approx(0.04, abs=0.02)
    m2 = F.Meter(torch.device('cpu'))
    m2.load(m.t)
    assert m2.total() == pytest.approx(m.total())


def test_reuse_stale_code_added_streams_and_lock(lab):
    cfg = F.TrialConfig(stream='dev', H=4, Q=1, max_passes=3)
    r = run(lab, cfg)
    d = F.trial_dir(lab.store, cfg)
    assert F.trial_record(lab.store, cfg)['completed'] == r['completed'] and set(r['eval']) == {'selection'}
    assert {p.name for p in d.iterdir()} == {'config.json', 'checkpoint.pt', 'state.pt', 'trace.json', 'done.json', 'losses', 'lock'}
    assert {p.name for p in (d / 'losses').iterdir()} == {'selection_views.npz', 'selection_captures.parquet', 'selection_summary.json'}
    written = (d / 'state.pt').stat().st_mtime_ns
    r2 = run(lab, cfg, eval_streams=('selection', 'dev'))                            # a missing stream is added, nothing refitted
    assert set(r2['eval']) == {'selection', 'dev'} and (d / 'state.pt').stat().st_mtime_ns == written and r2['passes'] == r['passes']
    assert r2['eval']['selection'] == r['eval']['selection'] and r2['gpu_seconds'] > r['gpu_seconds']
    assert r2['eval']['dev']['T'] < r2['eval']['selection']['T'] * 1.5 and (d / 'losses' / 'dev_captures.parquet').exists()
    with open(d / 'lock', 'a') as fh:                                                # another process works on the trial
        fcntl.flock(fh, fcntl.LOCK_EX)
        with pytest.raises(StageRefused, match='another process'):
            run(lab, cfg)
    lab.store.code0['fit'] = 'f' * 64                                                # other code: stale, reported, refitted
    assert F.trial_record(lab.store, cfg) is None
    r3 = run(lab, cfg)
    assert r3['code']['fit'] == 'f' * 64 and r3['completed'] > r2['completed'] and set(r3['eval']) == {'selection'}
    assert (d / 'state.pt').stat().st_mtime_ns == written and r3['fit']['objective']['value'] == r['fit']['objective']['value']
    assert F.trial_dir(lab.store,cfg)!=d and json.loads((d/'done.json').read_text())['code']['fit']!=r3['code']['fit']
    assert F.trial_record(lab.store, 'e' * 64) is None                               # an unknown trial


# ------------------------------------------------------------------------------------------------------------ the store path
def test_store_provider_on_the_synth_world(tmp_path, monkeypatch):
    from .test_moments import synth_pipeline
    S = synth_pipeline(tmp_path, monkeypatch)
    st, args = S.store, SimpleNamespace(device='cpu', card=None, threads=2, rebuild=False)
    MO.run_accumulate(st, args)
    MO.run_spectra(st, args)
    prov = F.StoreProvider(st, fit_batch=3, eval_batch=3)
    assert prov.stored_basis('dev')['name'] == 'spectra:dev_cell' and prov.stored_basis('fitA') is None
    assert prov.source('dev').host is not None and prov.moments('fit')['n_views'] == len(prov.source('fit').views)
    r = F.run_trial(st, F.TrialConfig(stream='dev', H=2, init='closed_form'), 'cpu', provider=prov)
    assert r['status'] == 'converged' and r['fit']['recipe']['name'] == 'spectra:dev_cell' and r['generation'] == 'mlaxes_synth'
    sel = r['eval']['selection']
    assert sel['captures_T'] == prov.source('selection', 'eval').views['capture_id'].nunique() and sel['guards']['ok']
    ladder = json.loads((st.out / 'spectra' / 'spectra.json').read_text())['ladders']['development']
    assert sel['D_eval'] == pytest.approx(ladder['denominators']['capture']['D_eval'], rel=1e-9)      # the moments' own number
    z = np.load(st.out / 'spectra' / 'ladders.npz')
    assert sel['T'] == pytest.approx(float(z['dev_cell__capture__T_cell'][2]), rel=1e-5)             # the ladder's T(2)
    f = F.run_trial(st, F.TrialConfig(stream='fit', H=2, init='closed_form'), 'cpu', provider=prov)   # flat-archive stream
    assert f['fit']['recipe']['name'] == 'spectra:fit_cell'
    assert f['eval']['selection']['T'] == pytest.approx(float(z['fit_cell__capture__T_cell'][2]), rel=1e-5)
    a = F.run_trial(st, F.TrialConfig(stream='fitA', H=2, init='closed_form'), 'cpu', provider=prov)  # no stored basis: one eig
    assert a['fit']['recipe']['name'].startswith('cache:') and a['status'] == 'converged'
    q = F.run_trial(st, F.TrialConfig(stream='dev', H=2, Q=1, max_passes=3), 'cpu', provider=prov)
    assert q['status'] in F.FINAL and (F.trial_dir(st, q['hash']) / 'trace.json').exists()
    default = F.run_trial(st, F.TrialConfig(stream='dev', H=4, init='closed_form'), 'cpu')            # the default provider
    assert default['status'] == 'converged' and default['eval']['selection']['T'] < sel['T']
