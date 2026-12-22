"""Known answers for moments.py on synthetic data (CPU only): the pair-scatter Gram with √w equals Xᵀ diag(w) X; halves
add exactly; S and S_tot; capture- and token-weighted means; the selection-ladder algebra equals direct per-token
computation for random W prefixes and every centring; the denominators; H_cov; a resumed pass is bit-identical to an
uninterrupted one whatever the checkpoint schedule; pass reuse is bound to inputs, weights and code; eigen, accuracy,
angle and R21 helpers; the spectra stage body end to end and resumable per eigendecomposition; the national comparator's
hash checks; the flat-archive units through the real archive reader (synth_data world); review repros, inverted."""
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import pandas as pd
import pytest
import torch

from explanatory_axes.multilevel import config as C, moments as M, schema
from explanatory_axes.multilevel.store import Store, StageRefused, sha

torch.set_num_threads(4)
D = 24
CPU = torch.device('cpu')


# ------------------------------------------------------------------------------------------------------------ fixtures
def world(seed=0, P=30, dim=D, nviews=(1, 2, 4), kinds=(0, 1, 2, 3)):
    """Synthetic views dict(gi, cap, toks=[(cell, atoms int32, unit float32 values)]): 1, 2-7, 8-63 and 64-cell views."""
    rng = np.random.default_rng(seed)
    out, gi = [], 0
    for p in range(P):
        for _ in range(int(rng.choice(nviews))):
            n = [1, int(rng.integers(2, 8)), int(rng.integers(8, 64)), 64][int(rng.choice(kinds))]
            toks = []
            for c in np.sort(rng.choice(64, n, replace=False)):
                a = rng.choice(dim, int(rng.integers(1, 6)), replace=False).astype(np.int32)
                v = rng.random(len(a)) + 0.05
                toks.append((int(c), a, (v / np.linalg.norm(v)).astype(np.float32)))
            out.append(dict(gi=gi, cap=p, toks=toks)); gi += 1
    return out


def nview(views):
    u, c = np.unique([v['cap'] for v in views], return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


def make_batch(views, nv, dim=D):
    """schema.ViewBatch with the unnormalised view mass 1/|V_p| as omega."""
    mask = np.array([[c in {t[0] for t in v['toks']} for c in range(64)] for v in views])
    tv, tc, ptr, ix, val = [], [], [0], [], []
    for i, v in enumerate(views):
        for c, a, x in v['toks']:
            tv.append(i); tc.append(c); ix.append(a); val.append(x); ptr.append(ptr[-1] + len(a))
    b = schema.ViewBatch(rows=np.array([v['gi'] for v in views], np.int64),
                         capture=np.array([v['cap'] for v in views], np.int64),
                         omega=np.array([1.0 / nv[v['cap']] for v in views]),
                         n_cells=np.array([len(v['toks']) for v in views], np.int16), bits=schema.pack_bits(mask),
                         tok_view=np.array(tv, np.int32), tok_cell=np.array(tc, np.int8), indptr=np.array(ptr, np.int64),
                         idx=np.concatenate(ix), val=np.concatenate(val), dim=dim)
    assert b.check()
    return b


def units(views, nv, size=4, per=2):
    """Plan units of `size` views, each yielding batches of `per` views."""
    out = []
    for u, s in enumerate(range(0, len(views), size)):
        bs = [views[s:s + size][i:i + per] for i in range(0, len(views[s:s + size]), per)]
        out.append((u, (lambda bs=bs: [make_batch(x, nv) for x in bs])))
    return out


def dense(views, nv, weighting='capture', dim=D):
    """Token matrix X (float64), unnormalised token weights u and cells."""
    X, u, cell = [], [], []
    for v in views:
        for c, a, x in v['toks']:
            r = np.zeros(dim); r[a] = x.astype(np.float64)
            X.append(r); cell.append(c)
            u.append(1.0 / (nv[v['cap']] * len(v['toks'])) if weighting == 'capture' else 1.0)
    return np.array(X), np.array(u), np.array(cell)


def make_store(root, dim=D, rungs=(2, 4, 8)):
    out = root / 'out'
    return Store(C.Generation(name='mlaxes_test', smoke=True, out=out, fast=out / 'fast', cold=out / 'cold',
                              root_cap_bytes=4 << 30, atom_dim=dim, H_rungs=list(rungs), bench_H=[2, 4], bench_Q=[2]))


def ident(views):
    return dict(n_captures=len({v['cap'] for v in views}), n_views=len(views))


def streams(seed=4, P=60):
    """fitA / fitB / dev / selection captures by capture id (whole captures per stream)."""
    vs = world(seed, P=P)
    pick = lambda r: [v for v in vs if v['cap'] % 4 == r]
    return vs, nview(vs), dict(fitA=pick(0), fitB=pick(1), dev=pick(2), selection=pick(3))


def run_streams(st, nv, parts):
    for name, kind in (('fitA', 'out'), ('fitB', 'out'), ('dev', 'fast'), ('selection', 'fast')):
        M.run_pass(st, kind, name, 'capture', units(parts[name], nv), D, CPU, ident(parts[name]), every=2)
    M.run_pass(st, 'fast', 'selection', 'token', units(parts['selection'], nv), D, CPU, ident(parts['selection']), every=2)


def reference_moments(views, nv, weighting='capture'):
    X, u, cell = dense(views, nv, weighting)
    w = u / (len(nv_of(views)) if weighting == 'capture' else len(u))
    pi = np.bincount(cell, weights=w, minlength=64)
    mu = w @ X
    cs = np.zeros((64, D)); np.add.at(cs, cell, X * w[:, None])
    mu_c = np.where(pi[:, None] > 0, cs / np.where(pi > 0, pi, 1)[:, None], mu[None])
    return X, w, cell, pi, mu, mu_c


def nv_of(views):
    return {v['cap'] for v in views}

# ------------------------------------------------------------------------------------------------------------ tests
def test_weighted_gram_equals_dense():
    vs = world(1)
    nv = nview(vs)
    for weighting in ('capture', 'token'):
        acc = M.Accumulator(D, CPU, weighting, budget=50)            # tiny pair budget: many scatter sub-batches
        for _, f in units(vs, nv):
            for b in f():
                acc.add(b)
        R = acc.host_R().reshape(D, D).copy()
        M.symmetrize_blocked(R, block=5)
        X, u, cell = dense(vs, nv, weighting)
        assert np.allclose(R, X.T @ (X * u[:, None]), rtol=1e-12, atol=1e-15)
        s = acc.sums()
        cs = np.zeros((64, D)); np.add.at(cs, cell, X * u[:, None])
        assert np.allclose(s['cell_sums'], cs, rtol=1e-12, atol=1e-15)
        cst = np.zeros((64, D)); np.add.at(cst, cell, X)                # token-weighted sums (u = 1), every weighting
        assert np.allclose(s['cell_sums_token'], cst, rtol=1e-12, atol=1e-15)
        assert np.allclose(s['mass'], np.bincount(cell, weights=u, minlength=64), rtol=1e-13, atol=0)
        assert np.allclose(s['sq'], np.bincount(cell, weights=u * (X ** 2).sum(1), minlength=64), rtol=1e-12)
        assert np.array_equal(s['tokens'], np.bincount(cell, minlength=64))
        assert s['counts'].tolist() == [len(vs), len(u), int(sum(len(t[1]) for v in vs for t in v['toks']))]
        if weighting == 'capture':                                  # each capture carries mass exactly one
            assert abs(s['mass'].sum() - len(nv)) < 1e-12 and abs(acc.views_mass - len(nv)) < 1e-12
    # both scatter methods agree (index_add = atomics on CUDA, index_put = sorted)
    a, b = M.Accumulator(D, CPU, 'capture', 'index_add'), M.Accumulator(D, CPU, 'capture', 'index_put')
    for _, f in units(vs, nv):
        for x in f():
            a.add(x); b.add(x)
    assert np.allclose(a.host_R(), b.host_R(), rtol=1e-13, atol=1e-16)


def test_symmetrize_blocked_bit_identical():
    G = M._gram()
    rng = np.random.default_rng(3)
    for n, blk in ((7, 3), (24, 5), (40, 40), (33, 8), (1, 4)):
        R = rng.standard_normal((n, n)) * np.exp(rng.standard_normal((n, n)))
        a, b = G.symmetrize(R.copy()), M.symmetrize_blocked(R.copy(), blk)
        assert np.array_equal(a, b) and np.array_equal(b, b.T)


def test_halves_add_exactly(tmp_path):
    st = make_store(tmp_path)
    vs = world(2, P=40)
    nv = nview(vs)
    A, B = [v for v in vs if v['cap'] % 2 == 0], [v for v in vs if v['cap'] % 2 == 1]
    for name, part in (('fitA', A), ('fitB', B)):
        M.run_pass(st, 'out', name, 'capture', units(part, nv), D, CPU, ident(part), every=2)
    m, a, b = M.load_moments(st, 'fit'), M.load_moments(st, 'fitA'), M.load_moments(st, 'fitB')
    for k in ('cell_sums', 'cell_sums_token', 'mass', 'sq', 'tokens'):   # the stored sums add exactly
        assert np.array_equal(m['unnormalised'][k], a['unnormalised'][k] + b['unnormalised'][k])
    assert m['n_captures'] == a['n_captures'] + b['n_captures'] == len(nv)
    assert m['n_views'] == len(vs) and m['n_tokens'] == a['n_tokens'] + b['n_tokens']
    assert len(m['G_terms']) == 2 and m['G_scale'] == 1.0 / len(nv)
    assert np.array_equal(np.asarray(m['G']), M.gram_dense(m)) and np.array_equal(m['G'][3:7], M.gram_dense(m)[3:7])
    acc = M.Accumulator(D, CPU, 'capture')                           # the union accumulated directly
    for _, f in units(vs, nv):
        for x in f():
            acc.add(x)
    s, P = acc.sums(), len(nv)
    R = acc.host_R().reshape(D, D).copy()
    M.symmetrize_blocked(R)
    G = M.gram_dense(m)
    assert np.allclose(G, R / P, rtol=1e-12, atol=1e-16)
    assert np.allclose(m['pi'], s['mass'] / P, rtol=1e-12) and np.allclose(m['cs'], s['cell_sums'] / P, rtol=1e-12)
    X, w, cell, pi, mu, mu_c = reference_moments(vs, nv)
    assert np.allclose(G, X.T @ (X * w[:, None]), rtol=1e-12, atol=1e-16)
    assert abs(m['pi'].sum() - 1) < 1e-13 and abs(w.sum() - 1) < 1e-13
    assert np.allclose(m['mu'], mu, rtol=1e-12, atol=1e-16) and np.allclose(m['mu_c'], mu_c, rtol=1e-11, atol=1e-15)
    assert abs(m['trace'] - np.trace(G)) < 1e-13
    Xt, wt, cellt, pit, mut, mu_ct = reference_moments(vs, nv, 'token')   # token-weighted means (spec §3 "its own mean")
    assert np.allclose(m['pi_tok'], pit, rtol=1e-12, atol=0) and abs(m['pi_tok'].sum() - 1) < 1e-13
    assert np.allclose(m['mu_tok'], mut, rtol=1e-11, atol=1e-16) and np.allclose(m['mu_c_tok'], mu_ct, rtol=1e-11, atol=1e-15)
    assert not np.allclose(m['mu_tok'], m['mu'], rtol=1e-6)            # the two weightings really differ here
    assert m['atom_map_sha'] is None and len(m['passes']) == 2


def test_S_and_S_tot_formulas(tmp_path):
    st = make_store(tmp_path)
    vs = world(7, P=12, kinds=(0, 1))                                # small supports: some cells unobserved
    nv = nview(vs)
    A, B = [v for v in vs if v['cap'] % 2 == 0], [v for v in vs if v['cap'] % 2 == 1]
    for name, part in (('fitA', A), ('fitB', B)):
        M.run_pass(st, 'out', name, 'capture', units(part, nv, size=3), D, CPU, ident(part), every=1)
    m = M.load_moments(st, 'fit')
    X, w, cell, pi, mu, mu_c = reference_moments(vs, nv)
    assert (pi == 0).any() and np.array_equal(m['observed'], pi > 0)
    assert np.allclose(m['mu_c'][pi == 0], mu[None], rtol=0, atol=1e-15)   # unobserved cells take mu (spec §4.1)
    xt, xg = X - mu_c[cell], X - mu
    S, Stot = M.centred_gram(m, 'cell', block=5), M.centred_gram(m, 'global', block=7)
    assert np.allclose(S, xt.T @ (xt * w[:, None]), rtol=1e-11, atol=1e-15)
    assert np.allclose(Stot, xg.T @ (xg * w[:, None]), rtol=1e-11, atol=1e-15)
    dm = mu_c - mu                                                    # S_tot − S = Σ_c π_c (μ_c − μ)(μ_c − μ)ᵀ
    assert np.allclose(Stot - S, dm.T @ (dm * pi[:, None]), rtol=1e-9, atol=1e-15)
    model = pytest.importorskip('explanatory_axes.multilevel.model')   # the engine reads load_moments as G_w
    fx = model.data_stats(m)
    assert np.allclose(fx.S.to_dense().numpy(), S, rtol=1e-11, atol=1e-15)
    assert np.allclose(fx.meta['S_tot'].to_dense().numpy(), Stot, rtol=1e-11, atol=1e-15)


def test_ladder_algebra_equals_direct(tmp_path):
    st = make_store(tmp_path)
    vs, nv, parts = streams(4, P=60)
    run_streams(st, nv, parts)
    fit, sel, tok = M.load_moments(st, 'fit'), M.load_moments(st, 'selection'), M.load_moments(st, 'selection', 'token')
    S = M.centred_gram(fit, 'cell')
    w_, V = np.linalg.eigh(S)
    V = V[:, ::-1].copy()
    rnd = np.linalg.qr(np.random.default_rng(9).standard_normal((D, D)))[0]
    trainviews = parts['fitA'] + parts['fitB']
    _, _, _, _, mu_ref, mu_c_ref = reference_moments(trainviews, nv)
    assert np.allclose(fit['mu_c'], mu_c_ref, rtol=1e-11, atol=1e-15)
    for weighting, ev in (('capture', sel), ('token', tok)):
        Xs, us, cs_ = dense(parts['selection'], nv, weighting)
        ws = us / us.sum() if weighting == 'token' else us / len(nv_of(parts['selection']))
        xt, xg = Xs - fit['mu_c'][cs_], Xs - fit['mu']
        ms = ws @ Xs
        # centres: training capture-weighted (primary), training token-weighted (spec §3), the evaluation's own (spec §8)
        for mc_, m_ in ((fit['mu_c'], fit['mu']), (fit['mu_c_tok'], fit['mu_tok']), (ev['mu_c'], ev['mu'])):
            xt, xg = Xs - mc_[cs_], Xs - m_
            for basis in (V, rnd):
                L = M.ladder(ev, basis, mc_, m_)
                den = L['den']
                assert np.isclose(den['D2'], ws @ (xg ** 2).sum(1), rtol=1e-11)
                assert np.isclose(den['D3'], ws @ (xt ** 2).sum(1), rtol=1e-11)
                assert np.isclose(den['D_eval'], ws @ ((Xs - ms) ** 2).sum(1), rtol=1e-11)
                assert np.isclose(den['positional_share'], 1 - den['D3'] / den['D2'], rtol=1e-12)
                for H in (0, 1, 3, 7, 13, D):
                    W = basis[:, :H]
                    rc, rg = xt - (xt @ W) @ W.T, xg - (xg @ W) @ W.T
                    assert np.isclose(L['T_cell'][H], ws @ (rc ** 2).sum(1), rtol=1e-9, atol=1e-13)
                    assert np.isclose(L['T_glob'][H], ws @ (rg ** 2).sum(1), rtol=1e-9, atol=1e-13)
                assert abs(L['T_cell'][D]) < 1e-12 and abs(L['T_glob'][D]) < 1e-12
                assert np.allclose(L['g'], np.einsum('ij,ik,kj->j', basis, M.gram_dense(ev), basis), rtol=1e-11, atol=1e-15)
                assert np.allclose(L['proj_sum'], basis.T @ ms, rtol=1e-11, atol=1e-15)
                Lg = M.ladder(ev, basis, mc_, m_, g=L['g'])                  # a shared g gives the same ladder
                assert all(np.array_equal(Lg[k], L[k]) for k in ('cell', 'glob', 'T_cell', 'T_glob'))
        L = M.ladder(ev, V, ev['mu_c'], ev['mu'])                           # own mean: D2 = D_eval, d = g − (v·s)²
        assert np.isclose(L['den']['D2'], L['den']['D_eval'], rtol=1e-12)
        assert np.allclose(L['glob'], L['g'] - L['proj_sum'] ** 2, rtol=1e-10, atol=1e-15)


def test_capacity_and_crossing():
    ret = np.array([0.1, 0.5, 0.8, 0.9, 0.93, 0.95, 0.96, 0.97, 0.99])
    assert M.capacity(ret, [1, 2, 4, 8], 0.95) == 8 and M.crossing(ret, 0.95) == 5
    assert M.capacity(ret, [1, 2, 4, 8], 0.90) == 4 and M.crossing(ret, 0.90) == 3
    assert M.capacity(ret, [1, 2, 4, 8], 0.995) is None and M.crossing(ret, 0.995) is None
    assert M.capacity(ret, [16], 0.5) is None and M.capacity(ret, [8, 2], 0.5) == 2 and M.crossing(ret, 0.05) == 0
    s = M.curve_summary(ret, [1, 2, 4, 8, 16])
    assert s['K'] == 8 and '16' not in s['at_rungs'] and s['crossings']['0.95'] == 5 and s['crossings']['0.99'] == 8


def test_resume_bit_identical(tmp_path):
    vs = world(5, P=30)
    nv = nview(vs)
    idn = ident(vs)
    a = make_store(tmp_path / 'a')
    ref = M.run_pass(a, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, idn, every=2)
    assert ref['resumed_from'] == 0 and ref['units'] == len(units(vs, nv, size=3)) >= 9
    again = M.run_pass(a, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, idn, every=2)
    assert again == ref                                               # verified products reused, not recomputed

    class Crash(Exception):
        pass

    b = make_store(tmp_path / 'b')
    ck = M.pass_dir(b, 'out', 'fitA', 'capture') / 'ckpt'
    for stop, last in ((5, 4), (8, 8)):                              # between checkpoints; right after one
        def hook(n, stop=stop):
            if n == stop:
                raise Crash
        with pytest.raises(Crash):
            M.run_pass(b, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, idn, every=2, interrupt=hook)
        meta = json.loads((ck / 'ckpt.json').read_text())
        assert meta['n_units'] == last and meta['units'] == list(range(last))
        assert sorted(p.name for p in ck.iterdir()) == ['R_%06d.npy' % last, 'ckpt.json', 'sums_%06d.npz' % last]
    rec = M.run_pass(b, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, idn, every=2)
    assert rec['resumed_from'] == 8 and not ck.exists()
    da, db = M.pass_dir(a, 'out', 'fitA', 'capture'), M.pass_dir(b, 'out', 'fitA', 'capture')
    assert np.array_equal(np.load(da / 'gram.npy'), np.load(db / 'gram.npy'))
    with np.load(da / 'sums.npz') as x, np.load(db / 'sums.npz') as y:
        assert all(np.array_equal(x[k], y[k]) for k in x.files)
    # a damaged checkpoint or a changed plan is refused, never silently resumed
    c = make_store(tmp_path / 'c')
    ckc = M.pass_dir(c, 'out', 'fitA', 'capture') / 'ckpt'
    with pytest.raises(Crash):
        M.run_pass(c, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, idn, every=2,
                   interrupt=lambda n: (_ for _ in ()).throw(Crash()) if n == 4 else None)
    with pytest.raises(StageRefused, match='another plan'):
        M.run_pass(c, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, dict(idn, n_views=idn['n_views'] + 1),
                   every=2)
    meta = json.loads((ckc / 'ckpt.json').read_text())
    R = np.load(meta['R']['path']); R[7] += 1e-9; np.save(meta['R']['path'], R)
    with pytest.raises(StageRefused, match='changed or missing|checksum'):
        M.run_pass(c, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, idn, every=2)
    # --rebuild clears the damaged state and recomputes the same sums
    M.run_pass(c, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, idn, every=2, rebuild=True)
    assert np.array_equal(np.load(da / 'gram.npy'), np.load(M.pass_dir(c, 'out', 'fitA', 'capture') / 'gram.npy'))


def test_checkpoint_schedule(tmp_path):
    """Checkpoints follow the contract's time rule (NUMERICS checkpoint_every_s by default) or a unit count, never after
    the last unit (finish writes the products next); the sums are bit-identical whatever the schedule (review)."""
    vs = world(5, P=30)
    nv = nview(vs)
    n = len(units(vs, nv, size=3))
    grams = []
    by4 = [max([j for j in range(4, k + 1, 4) if j < n] or [0]) for k in range(1, n + 1)]
    for i, (every, every_s, want) in enumerate(((None, 0.0, list(range(1, n)) + [n - 1]), (None, 1e9, [0] * n),
                                                (4, None, by4), (None, None, [0] * n))):
        st = make_store(tmp_path / f's{i}')
        ck = M.pass_dir(st, 'out', 'fitA', 'capture') / 'ckpt'
        seen = []
        hook = lambda k: seen.append(json.loads((ck / 'ckpt.json').read_text())['n_units'] if (ck / 'ckpt.json').exists() else 0)
        rec = M.run_pass(st, 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, ident(vs), every=every,
                         every_s=every_s, interrupt=hook)
        assert seen == want, (every, every_s, seen)                    # what the checkpoint held after each unit
        assert rec['checkpoints_written'] == len(set(want) - {0}) and not ck.exists()
        assert rec['checkpoint_rule']['every_s'] == (C.NUMERICS['checkpoint_every_s'] if every is None and every_s is None
                                                     else every_s)
        grams.append(np.load(M.pass_dir(st, 'out', 'fitA', 'capture') / 'gram.npy'))
    assert all(np.array_equal(g, grams[0]) for g in grams[1:])
    with pytest.raises(StageRefused, match='the plan has'):                 # a short read is refused, never finished
        M.run_pass(make_store(tmp_path / 'short'), 'out', 'fitA', 'capture', units(vs, nv, size=3), D, CPU, ident(vs),
                   every=2, n_units=n + 1)


def test_pass_reuse_binds_identity(tmp_path, capsys):
    """Pass products are reused only under the same plan identity (views, weights, input identity, code; review: stale
    Grams under a receipt that verifies); a reused record's checks are re-asserted."""
    vs = world(12, P=20)
    nv = nview(vs)
    st = make_store(tmp_path)
    idn = dict(ident(vs), input=dict(plan_sha256='a', content_sha256='c'), omega_sha256='w0')
    r0 = M.run_pass(st, 'out', 'fitA', 'capture', units(vs, nv), D, CPU, idn, every=2)
    assert r0['ident']['code'] == M.accumulation_code() and r0['ident']['input'] == idn['input']
    capsys.readouterr()
    assert M.run_pass(st, 'out', 'fitA', 'capture', units(vs, nv), D, CPU, idn, every=2) == r0
    assert 'verified pass products reused' in capsys.readouterr().out
    for change in (dict(input=dict(plan_sha256='a', content_sha256='c2')), dict(omega_sha256='w1')):
        r = M.run_pass(st, 'out', 'fitA', 'capture', units(vs, nv), D, CPU, dict(idn, **change), every=2)
        assert 'not reusable; recomputing' in capsys.readouterr().out and r['ident_sha'] != r0['ident_sha']
    d = M.pass_dir(st, 'out', 'fitA', 'capture')
    rec = json.loads((d / 'pass.json').read_text())
    rec['checks']['mass_minus_P_rel'] = 1e-3
    (d / 'pass.json').write_text(json.dumps(rec))
    with pytest.raises(StageRefused, match='capture mass'):                # a failing recorded check is never reused
        M.run_pass(st, 'out', 'fitA', 'capture', units(vs, nv), D, CPU, dict(idn, omega_sha256='w1'), every=2)


def test_accumulation_code_scope(monkeypatch):
    """The pass code identity covers this module's weight and unit code and the archive reader code it reaches, not
    unrelated archive.py functions (review: an archive.py edit discarded valid passes; a weight edit reused stale ones)."""
    archive = pytest.importorskip('explanatory_axes.multilevel.archive')
    c0 = M.accumulation_code()
    src = M.code_closure((archive.flat_batches, archive.FlatArchive, archive.SubsetArchive), (archive, schema))
    for name in ('def decode_values', 'class FlatArchive', 'def _batch', 'def _views', 'def _cells_match', 'class RawBlock',
                 'class SubsetArchive', 'def popcount64', 'def unpack_bits', 'class ViewBatch', 'MAX_SPAN_ROWS = '):
        assert name in src, name
    assert 'def run_subsets' not in src and 'def smoke_atom_map' not in src and 'def spot_check_identity' not in src
    monkeypatch.setattr(archive, 'run_subsets', lambda store, args: None)              # unrelated to the reader
    monkeypatch.setattr(archive, 'spot_check_identity', lambda *a, **k: None)
    assert M.accumulation_code() == c0
    real = archive.decode_values
    monkeypatch.setattr(archive, 'decode_values', lambda vbits, l2, lens: real(vbits, l2, lens))   # a reader edit
    assert M.accumulation_code() != c0
    monkeypatch.setattr(archive, 'decode_values', real)
    assert M.accumulation_code() == c0
    vm = M.view_mass
    monkeypatch.setattr(M, 'view_mass', lambda views: vm(views))                       # a weight-code edit
    assert M.accumulation_code() != c0


def test_code_closure_semantics(tmp_path, monkeypatch):
    """code_closure follows names (functions, classes, methods, properties, lambdas, `module.attr`) into the given modules
    only, records the constants they reference (arrays by hash) and leaves out everything unreferenced."""
    import importlib, sys
    (tmp_path / 'mlx_clo_b.py').write_text('K = 3\ndef helper(x):\n    return x * K\ndef unused():\n    return 0\n')
    (tmp_path / 'mlx_clo_a.py').write_text(
        'import numpy as np\nimport mlx_clo_b\nLIMIT = 7\nARR = np.arange(4)\nclass Box:\n    @property\n    def v(self):\n'
        '        return mlx_clo_b.helper(LIMIT)\n    def m(self):\n        return (lambda: inner())()\n'
        'def inner():\n    return ARR.sum()\ndef other():\n    return 1\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        a, b = importlib.import_module('mlx_clo_a'), importlib.import_module('mlx_clo_b')
        src = M.code_closure((a.Box,), (a, b))
        for x in ('class Box', 'def helper', 'def inner', 'mlx_clo_a:LIMIT = 7', 'mlx_clo_b:K = 3', 'mlx_clo_a:ARR = ndarray'):
            assert x in src, x
        assert 'def other' not in src and 'def unused' not in src
        assert 'def helper' not in M.code_closure((a.Box,), (a,))             # modules not listed are not followed
        assert M.code_closure((a.Box,), (a, b)) == src                          # deterministic
    finally:
        sys.modules.pop('mlx_clo_a', None); sys.modules.pop('mlx_clo_b', None)


def test_readers_refuse_other_accumulation_code(tmp_path):
    """load_moments refuses pass products summed by other accumulation code (the stage receipt does not bind the reused
    scatter module, so this check stales its products)."""
    vs = world(13, P=12)
    nv = nview(vs)
    st = make_store(tmp_path)
    for name, r in (('fitA', 0), ('fitB', 1)):
        part = [v for v in vs if v['cap'] % 2 == r]
        M.run_pass(st, 'out', name, 'capture', units(part, nv), D, CPU, ident(part), every=2)
    M.load_moments(st, 'fit')
    d = M.pass_dir(st, 'out', 'fitB', 'capture')
    rec = json.loads((d / 'pass.json').read_text())
    rec['ident']['code'] = '0' * 64
    (d / 'pass.json').write_text(json.dumps(rec))
    with pytest.raises(StageRefused, match='other accumulation code'):
        M.load_moments(st, 'fit')


def test_eig_top_and_signs():
    rng = np.random.default_rng(11)
    A = rng.standard_normal((30, 40))
    S = A @ A.T / 40
    w_ref, V_ref = np.linalg.eigh(S)
    w_ref, V_ref = w_ref[::-1], V_ref[:, ::-1]
    for k in (30, 7):
        w, V, info = M.eig_top(S.copy(), k)
        assert np.allclose(w, w_ref, rtol=1e-10, atol=1e-13) and V.shape == (30, k) and V.flags.f_contiguous
        assert np.allclose(np.abs(np.sum(V * V_ref[:, :k], 0)), 1, atol=1e-9)
        assert np.abs(V.T @ V - np.eye(k)).max() < 1e-13                       # NUMERICS orthonormality_tol 1e-12
        assert info['orthonormality'] == M.ortho_err(V) < 1e-13 and info['qr_passes'] in (1, 2)
        assert 0 <= info['pre_qr_orthonormality'] < 1e-10 and info['call'].startswith('one evr call')
        i = np.abs(V).argmax(0)
        assert np.all(V[i, np.arange(k)] > 0)
    V = np.linalg.qr(rng.standard_normal((50, 12)))[0] + 3e-11 * rng.standard_normal((50, 12))
    U = M.orthonormalise(np.asfortranarray(V))                            # nested spans and orientations kept
    assert np.abs(U.T @ U - np.eye(12)).max() < 1e-14 and np.abs(U - V).max() < 1e-9
    assert np.isclose(M.ortho_err(V), np.abs(V.T @ V - np.eye(12)).max(), rtol=1e-12, atol=0)
    for h in (1, 5, 12):
        assert np.allclose(M.principal_cosines(np.linalg.qr(V[:, :h])[0], U[:, :h]), 1, atol=1e-12)
    assert M.n_vectors(4096, [8, 16, 32]) == 4096 and M.n_vectors(32768, [64, 4096]) == 8192
    assert M.n_vectors(32768, [64, 128]) == 1024


def test_compression_reference_and_angles(tmp_path):
    st = make_store(tmp_path)
    vs, nv, parts = streams(6, P=60)
    run_streams(st, nv, parts)
    fit, sel = M.load_moments(st, 'fit'), M.load_moments(st, 'selection')
    w, V, _ = M.eig_top(M.centred_gram(fit, 'cell'), D)
    L = M.ladder(sel, V, fit['mu_c'], fit['mu'])
    r21 = M.compression_reference(sel, V, fit['mu_c'], fit['mu'], L, [2, 4, 8, 16])
    assert [r['H'] for r in r21] == [2, 4, 8]                         # 2H must fit inside the computed basis
    for r in r21:
        H = r['H']
        assert np.isclose(r['gain_eigen'], L['T_cell'][H] - L['T_cell'][2 * H], rtol=1e-9, atol=1e-14)
        assert r['gain_random'] >= 0 and r['min_direction_gain_random'] >= -1e-14
        assert np.isclose(r['isotropic_expected'], H / (D - H) * L['T_cell'][H])
        R = M.random_family(np.ascontiguousarray(V[:, :H]), H, f'r21-random|H={H}')
        assert np.abs(V[:, :H].T @ R).max() < 1e-12 and np.allclose(R.T @ R, np.eye(H), atol=1e-12)
    g1, g2 = M.gaussian('t', 1001), M.gaussian('t', 1001)
    assert np.array_equal(g1, g2) and abs(g1.mean()) < 0.15 and abs(g1.std() - 1) < 0.1
    cos, tab = M.angle_table(V, V, D)
    assert all(np.allclose(c, 1, atol=1e-12) for c in cos.values()) and [t['k'] for t in tab] == [1, 2, 4, 8, 16]
    assert np.allclose(M.principal_cosines(V[:, :4], V[:, 4:8]), 0, atol=1e-12)


def test_spectra_end_to_end(tmp_path):
    st = make_store(tmp_path)
    vs, nv, parts = streams(8, P=80)
    run_streams(st, nv, parts)
    rng = np.random.default_rng(1)
    nat = dict(Q=np.linalg.qr(rng.standard_normal((D, 6)))[0], values=np.sort(rng.random(D))[::-1].copy(),
               desc=dict(what='synthetic national comparator'))
    r = M.spectra(st, national=nat)
    out = st.out / 'spectra'
    res = json.loads((out / 'spectra.json').read_text())
    fit = M.load_moments(st, 'fit')
    for name, centring in (('fit_cell', 'cell'), ('fit_global', 'global')):
        w = np.load(out / f'eig_{name}_values.npy')
        assert np.allclose(w, np.linalg.eigvalsh(M.centred_gram(fit, centring))[::-1], rtol=1e-10, atol=1e-14)
        assert np.load(out / f'eig_{name}_vectors.npy').shape == (D, D)
    assert np.allclose(M.load_basis(st, 'dev_cell', 4), np.load(out / 'eig_dev_cell_vectors.npy')[:, :4])
    prod = res['ladders']['production']
    curve_names = {c[0] for c in M.CURVES}
    Vf, Vg = np.load(out / 'eig_fit_cell_vectors.npy'), np.load(out / 'eig_fit_global_vectors.npy')
    Xs, us, cs_ = dense(parts['selection'], nv, 'token')                 # selection tokens, uniform token weights
    Xf, _, cf = dense(parts['fitA'] + parts['fitB'], nv, 'token')
    mt, mct = Xf.mean(0), np.array([Xf[cf == c].mean(0) if (cf == c).any() else Xf.mean(0) for c in range(64)])
    with np.load(out / 'ladders.npz') as z:
        prim = z['production__primary_capture_D2']
        assert np.isclose(prim[0], prod['denominators']['capture']['positional_share'], rtol=1e-10, atol=1e-14)
        assert abs(prim[-1] - 1) < 1e-10 and np.all(np.diff(prim) >= -1e-12)     # S'_sel is PSD: d_j ≥ 0
        assert prod['H_cov'] == M.capacity(prim, [2, 4, 8], 0.95)
        assert prod['crossing_target'] == M.crossing(prim, 0.95) and prod['crossing_target'] is not None
        assert prod['H_cov_sensitivity'] == M.capacity(prim, [2, 4, 8], 0.90)
        assert 'national_control__primary_capture_D2' in z.files and len(z['national_control__primary_capture_D2']) == 7
        for title, recon in (('production', 'cell'), ('development', 'cell'), ('fit_global_control', 'glob'),
                             ('national_control', 'glob')):
            for c, var, rec, den in M.CURVES:              # matched reconstruction / denominator starts at 0 (no mixing)
                curve, dd = z[f'{title}__{c}'], res['ladders'][title]['denominators']
                r_ = recon if rec == 'recon' else rec
                d_ = dd[dict(capture='capture', token_own='token_own_mean', token='token_capture_centres',
                             token_eval='token_eval_mean')[var]]
                start = 0.0 if (r_, den) in (('glob', 'D2'), ('cell', 'D3')) else 1 - d_['D3'] / d_['D2']
                assert np.isclose(curve[0], start, rtol=1e-9, atol=1e-12), (title, c)
                assert np.all(np.diff(curve) >= -1e-12) and (len(curve) < D + 1 or abs(curve[-1] - 1) < 1e-9), (title, c)
        # the D3 companion of a global control is its cell-centred reconstruction over D3 (review: was negative at H = 0)
        for title, V_ in (('fit_global_control', Vg), ('production', Vf)):
            Xc, wc, cc = dense(parts['selection'], nv)
            wc = wc / len(nv_of(parts['selection']))
            xt = Xc - fit['mu_c'][cc]
            D3 = wc @ (xt ** 2).sum(1)
            for H in (0, 3, 8, D):
                rr = xt - (xt @ V_[:, :H]) @ V_[:, :H].T
                assert np.isclose(z[f'{title}__capture_D3'][H], 1 - wc @ (rr ** 2).sum(1) / D3, rtol=1e-9, atol=1e-12)
        # token companion with its own (token-weighted training) means, spec §3, against direct token sums
        D2t = ((Xs - mt) ** 2).sum(1).mean()
        for H in (0, 2, 5, D):
            rr = (Xs - mct[cs_]) - ((Xs - mct[cs_]) @ Vf[:, :H]) @ Vf[:, :H].T
            assert np.isclose(z['production__token_D2'][H], 1 - (rr ** 2).sum(1).mean() / D2t, rtol=1e-9, atol=1e-12)
            rr = (Xs - Xs.mean(0)) - ((Xs - Xs.mean(0)) @ Vf[:, :H]) @ Vf[:, :H].T     # the selection's own mean
            assert np.isclose(z['production__token_eval_mean'][H],
                              1 - (rr ** 2).sum(1).mean() / ((Xs - Xs.mean(0)) ** 2).sum(1).mean(), rtol=1e-9, atol=1e-12)
        assert np.isclose(prod['denominators']['token_own_mean']['D2'], D2t, rtol=1e-11)
        assert not np.allclose(z['production__token_D2'], z['production__token_capture_centres_D2'], rtol=1e-6)
    assert set(res['ladders']) == {'production', 'development', 'fit_global_control', 'national_control'}
    assert set(prod['curves']) == set(prod['curve_labels']) == curve_names
    assert res['ladders']['fit_global_control']['curve_labels']['capture_D3']['reconstruction'] == M.RECON_TEXT['cell']
    assert res['ladders']['fit_global_control']['curve_labels']['primary_capture_D2']['reconstruction'] == M.RECON_TEXT['glob']
    assert set(prod['denominators']) == {'capture', 'token_own_mean', 'token_capture_centres', 'token_eval_mean'}
    for name in ('fit_cell', 'fit_global', 'dev_cell'):
        e = res['eigendecompositions'][name]
        assert e['accuracy']['max_residual_rel'] < 1e-12 and e['orthonormality'] < 1e-13 and not e['reused']
    assert [x['H'] for x in res['compression_reference']] == [2, 4, 8]
    assert set(res['principal_angles']) == {'fit_cell__fit_global', 'fit_cell__dev_cell', 'fit_cell__national',
                                            'fit_global__national'}
    assert set(res['spectra_side_by_side']) == {'fit_cell', 'fit_global', 'dev_cell', 'national_token_weighted'}
    assert r['counts']['H_cov'] == prod['H_cov'] and res['streams']['fit']['n_captures'] == 40
    assert all(p.exists() for p in r['products'])
    r2 = M.spectra(st, national=None)                                 # the comparator is optional
    assert 'national_control' not in r2['result']['ladders']


def test_eig_residuals_and_refusal(tmp_path, monkeypatch):
    """eig_residuals rebuilds S (both centrings) from the Gram terms and measures ||S v − λ v|| and the Rayleigh error;
    a wrong eigenvector is caught, and eig_unit refuses to store it (review: only the post-QR orthonormality was kept)."""
    st = make_store(tmp_path)
    vs, nv, parts = streams(14, P=60)
    run_streams(st, nv, parts)
    fit = M.load_moments(st, 'fit')
    for centring in ('cell', 'global'):
        S = M.centred_gram(fit, centring)
        w_, V_ = np.linalg.eigh(S)
        w_, V_ = w_[::-1].copy(), V_[:, ::-1].copy()
        r = M.eig_residuals(fit, centring, V_[:, :10], w_[:10], block=5)
        assert np.isclose(r['max_residual'], np.linalg.norm(S @ V_[:, :10] - V_[:, :10] * w_[:10], axis=0).max(),
                          rtol=1e-3, atol=1e-15)
        assert r['max_residual_rel'] < 1e-12 and r['max_rayleigh_abs'] < 1e-14 and r['scale'] == abs(w_[0])
        bad = V_[:, :10].copy()
        bad[:, 3] = V_[:, 4]
        assert M.eig_residuals(fit, centring, bad, w_[:10])['max_residual_rel'] > 1e-6
    out = st.path('out', 'spectra', 'x').parent
    real = M.eig_top

    def swapped(S, k, driver='evr'):
        w, V, info = real(S, k, driver)
        V = V.copy()
        V[:, [0, 1]] = V[:, [1, 0]]
        return w, V, info
    monkeypatch.setattr(M, 'eig_top', swapped)
    with pytest.raises(StageRefused, match='inaccurate'):
        M.eig_unit(st, out, 'fit_cell', fit, 'cell', D)
    assert not (out / 'eig_fit_cell.json').exists() and not (out / 'eig_fit_cell_vectors.npy').exists()


def test_spectra_resumes_per_eigendecomposition(tmp_path, monkeypatch):
    """moments.spectra keeps a unit receipt per eigendecomposition: after a crash in the second one, a rerun recomputes
    only the missing two and gives the uninterrupted results; a damaged eigenbasis is recomputed; rebuild redoes all
    (review: a crash repeated every eigendecomposition, about 1 h each in production)."""
    import scipy.linalg
    vs, nv, parts = streams(8, P=80)
    ref = make_store(tmp_path / 'ref')
    run_streams(ref, nv, parts)
    want = M.spectra(ref, national=None)['result']
    st = make_store(tmp_path / 'st')
    run_streams(st, nv, parts)
    real, calls, crash = scipy.linalg.eigh, [], [2]

    def counting(*a, **k):                     # the solver call (not part of the eigen code identity)
        calls.append(1)
        if len(calls) in crash:
            raise RuntimeError('simulated crash in the second eigendecomposition')
        return real(*a, **k)
    monkeypatch.setattr(scipy.linalg, 'eigh', counting)
    with pytest.raises(RuntimeError, match='simulated'):
        M.spectra(st, national=None)
    out = st.out / 'spectra'
    assert (out / 'eig_fit_cell.json').exists() and not (out / 'eig_fit_global.json').exists()
    calls.clear(); crash.clear()
    got = M.spectra(st, national=None)['result']
    assert len(calls) == 2                                               # fit_global and dev_cell only
    assert [got['eigendecompositions'][n]['reused'] for n in ('fit_cell', 'fit_global', 'dev_cell')] == [True, False, False]
    for n in ('fit_cell', 'fit_global', 'dev_cell'):
        for kind in ('values', 'vectors'):
            assert np.allclose(np.load(out / f'eig_{n}_{kind}.npy'), np.load(ref.out / 'spectra' / f'eig_{n}_{kind}.npy'),
                               rtol=1e-12, atol=1e-14)
    assert got['ladders']['production']['crossing_target'] == want['ladders']['production']['crossing_target']
    with np.load(out / 'ladders.npz') as a, np.load(ref.out / 'spectra' / 'ladders.npz') as b:
        assert set(a.files) == set(b.files) and all(np.allclose(a[k], b[k], rtol=1e-10, atol=1e-13) for k in a.files)
    V = np.load(out / 'eig_dev_cell_vectors.npy')                       # a damaged eigenbasis is not reused
    V[0, 0] += 1e-6
    np.save(out / 'eig_dev_cell_vectors.npy', V)
    calls.clear()
    got = M.spectra(st, national=None)['result']
    assert len(calls) == 1 and not got['eigendecompositions']['dev_cell']['reused']
    calls.clear()
    M.spectra(st, national=None, rebuild=True)
    assert len(calls) == 3


def test_national_comparator_hash_checks(tmp_path, monkeypatch):
    """The national comparator is used only when axes_f32.npy and its exact fit hash to the values their contract (and
    the fit's complete.json) recorded; the identities are returned for the receipt (review: rayleigh.npz was unchecked)."""
    root = synth_national(tmp_path / 'nat')
    monkeypatch.setitem(C.INPUTS, 'national_axes', root)
    nat = M.national_comparator(C.D_ATOMS)
    d = nat['desc']
    assert d['sha256'] == sha(root / 'axes_f32.npy') and d['fit_sha256'] == sha(root / 'rayleigh.npz')
    assert d['checks']['axes_match_contract'] and d['checks']['fit_matches_contract'] and d['checks']['fit_matches_complete'] is None
    assert np.abs(nat['Q'].T @ nat['Q'] - np.eye(8)).max() < 1e-12 and nat['values'].shape == (C.D_ATOMS,)
    c = json.loads((root / 'contract.json').read_text())
    for key, pattern in (('fit_sha256', 'fit_sha256'), ('axes_sha256', 'axes_sha256')):
        (root / 'contract.json').write_text(json.dumps(dict(c, **{key: '0' * 64})))
        with pytest.raises(StageRefused, match=pattern):
            M.national_comparator(C.D_ATOMS)
    (root / 'contract.json').write_text(json.dumps(c))
    (root / 'complete.json').write_text(json.dumps(dict(result_sha256='1' * 64)))
    with pytest.raises(StageRefused, match='complete.json'):
        M.national_comparator(C.D_ATOMS)
    (root / 'complete.json').write_text(json.dumps(dict(result_sha256=sha(root / 'rayleigh.npz'), method='exact evr')))
    assert M.national_comparator(C.D_ATOMS)['desc']['checks']['fit_matches_complete'] is True
    np.savez(root / 'rayleigh.npz', eigenvalues=np.zeros(C.D_ATOMS), atom_loadings=np.load(root / 'axes_f32.npy'))
    with pytest.raises(StageRefused, match='fit_sha256'):                # a changed fit file
        M.national_comparator(C.D_ATOMS)
    monkeypatch.setitem(C.INPUTS, 'national_axes', tmp_path / 'absent')
    assert M.national_comparator(C.D_ATOMS) is None


def test_view_mass_and_halves():
    v = pd.DataFrame(dict(global_index=np.arange(6), capture_id=[3, 3, 5, 7, 7, 7]))
    om, P = M.view_mass(v)
    assert P == 3 and np.allclose(om, [.5, .5, 1, 1 / 3, 1 / 3, 1 / 3])
    v['omega'] = om / P
    assert M.view_mass(v)[1] == 3
    v.loc[0, 'omega'] = 0.4
    with pytest.raises(StageRefused, match='split across streams'):
        M.view_mass(v)
    a = pd.DataFrame(dict(global_index=[0, 1], capture_id=[3, 3]))
    b = pd.DataFrame(dict(global_index=[3], capture_id=[7]))
    f = pd.DataFrame(dict(global_index=[0, 1, 2, 3], capture_id=[3, 3, 5, 7]))
    with pytest.raises(StageRefused, match='needs a half'):
        M.check_halves(a, b, f)
    M.check_halves(a, b, f.iloc[[0, 1, 3]])


def test_flat_units_through_archive_reader(tmp_path):
    """fit-pass units via the real archive.flat_batches on the synth_data world (compacting atom map): the Gram equals
    the dense reference of the decoded tokens; units are the parts holding views, in row order."""
    archive = pytest.importorskip('explanatory_axes.multilevel.archive')
    synth = pytest.importorskip('explanatory_axes.multilevel.synth_data')
    syn = synth.build(tmp_path / 'syn', listing_order=[3, 0, 4, 1, 2])
    flat = archive.open_flat(syn.archive, syn.mask_dir)
    bits = syn.usable_bits()
    rows = np.flatnonzero(bits != 0)
    cap = np.where(rows < 2, 0, rows)                                # rows 0 and 1: two views of one panorama
    views = pd.DataFrame(dict(global_index=rows.astype(np.int64), capture_id=cap.astype(np.int64),
                              usable_bits=bits[rows].astype(np.uint64)))
    om, P = M.view_mass(views)
    present = np.unique(syn.idx[:syn.indptr[-1]])
    amap = np.full(C.D_ATOMS, -1, np.int32)
    amap[present] = np.arange(len(present), dtype=np.int32)
    dim = len(present)
    us = M.flat_units(archive, flat, views, om, np.stack([flat.row_start, flat.row_end], 1), 2, amap)
    assert [u for u, _ in us] == sorted({int(flat.part_of([r])[0]) for r in rows})
    st = make_store(tmp_path, dim=dim)
    rec = M.run_pass(st, 'out', 'fitA', 'capture', us, dim, CPU, dict(n_captures=P, n_views=len(views)), every=2)
    G = np.load(M.pass_dir(st, 'out', 'fitA', 'capture') / 'gram.npy')
    ex = syn.expected(rows, bits[rows])
    n_of_row = dict(zip(rows.tolist(), [int(b).bit_count() for b in bits[rows]]))
    X = np.zeros((len(ex['tok_row']), dim))
    for t in range(len(X)):
        a, b = ex['indptr'][t], ex['indptr'][t + 1]
        X[t, amap[ex['idx'][a:b]]] = ex['val'][a:b]
    u = np.array([om[np.searchsorted(rows, r)] / n_of_row[int(r)] for r in ex['tok_row']])
    assert np.allclose(G, X.T @ (X * u[:, None]), rtol=1e-12, atol=1e-15)
    assert rec['counts']['n_tokens'] == len(X) and rec['counts']['n_captures'] == P
    assert abs(rec['checks']['mass_total'] - P) < 1e-12


# ------------------------------------------------------------------------------------------------------------ stage level
FIT, SEL, CAL, TEST = (schema.TRACK_CODE[t] for t in ('fit', 'selection', 'calibration', 'test'))
# captures of the supported synth_data rows (rows 0 and 1: two views of one panorama, others singletons) cycle through
# (track, half, development sample); every stream is non-empty with at least 8 captures
SYNTH_CYCLE = [(FIT, 0, True), (FIT, 1, False), (FIT, 0, False), (FIT, 1, True), (SEL, -1, False), (SEL, -1, False),
               (CAL, -1, False), (TEST, -1, False)]


def synth_plan(rows):
    cap = np.where(np.isin(rows, [0, 1]) & np.isin(0, rows) & np.isin(1, rows), 0, rows)
    cap = np.unique(cap, return_inverse=True)[1]
    assert cap.max() + 1 >= len(SYNTH_CYCLE), f'synth_data world too small: supported rows {rows.tolist()}'
    track, half, dev = (np.array([SYNTH_CYCLE[c % len(SYNTH_CYCLE)][k] for c in cap]) for k in range(3))
    return cap, track, half, dev


def synth_national(root, n=8):
    """A synthetic national comparator in the production file layout (axes_f32.npy, contract.json, rayleigh.npz)."""
    root.mkdir(parents=True, exist_ok=True)
    A = np.linalg.qr(np.random.default_rng(5).standard_normal((C.D_ATOMS, n)))[0].astype(np.float32)
    np.save(root / 'axes_f32.npy', A)
    np.savez(root / 'rayleigh.npz', eigenvalues=np.sort(np.random.default_rng(6).random(C.D_ATOMS))[::-1],
             atom_loadings=A, residual_relative=0.0, explained_fraction=np.zeros(1))
    (root / 'contract.json').write_text(json.dumps(dict(fit=str(root / 'rayleigh.npz'), axes=n,
                                                        axes_sha256=sha(root / 'axes_f32.npy'),
                                                        fit_sha256=sha(root / 'rayleigh.npz'))))
    return root


def synth_pipeline(tmp_path, monkeypatch, atom_dim=64, rungs=(2, 4, 8, 16)):
    """The synth_data world through the real readers up to a valid subsets receipt (stage-level fixture): flat archive,
    a views.parquet / partitions_summary / rows.parquet, the smoke atom map, dev and selection subset archives."""
    archive = pytest.importorskip('explanatory_axes.multilevel.archive')
    synth = pytest.importorskip('explanatory_axes.multilevel.synth_data')
    identity = pytest.importorskip('explanatory_axes.multilevel.identity')
    syn = synth.build(tmp_path / 'syn')
    monkeypatch.setitem(C.INPUTS, 'archive', syn.archive)
    monkeypatch.setitem(C.INPUTS, 'mask_dir', syn.mask_dir)
    monkeypatch.setitem(C.INPUTS, 'national_axes', synth_national(tmp_path / 'national'))
    out = tmp_path / 'out'
    st = Store(C.Generation(name='mlaxes_synth', smoke=True, out=out, fast=out / 'fast', cold=out / 'cold',
                            root_cap_bytes=4 << 30, atom_dim=atom_dim, H_rungs=list(rungs), bench_H=[2, 4], bench_Q=[1, 2]))
    bits = syn.usable_bits()
    rows = np.flatnonzero(bits != 0)
    cap, track, half, dev = synth_plan(rows)
    n = schema.popcount64(bits[rows]).astype(np.int64)
    qmask = np.zeros((len(rows), 64), bool)
    for i, b in enumerate(schema.unpack_bits(bits[rows])):
        cells = np.flatnonzero(b)
        qmask[i, cells[:max(1, (len(cells) + 2) // 4)]] = len(cells) >= 2
    views = pd.DataFrame(dict(global_index=rows.astype(np.int64), capture_id=cap.astype(np.int64),
                              group_id=cap.astype(np.int64), capture_track=track.astype(np.int8), n_usable=n.astype(np.int8),
                              usable_bits=bits[rows].astype(np.uint64), view_in_capture=np.zeros(len(rows), np.int8),
                              n_views_capture=np.bincount(cap)[cap].astype(np.int8), s_eligible=n >= 2,
                              s25_query_bits=schema.pack_bits(qmask), s50_query_bits=schema.pack_bits(qmask),
                              dev_sample=dev.astype(bool), half=half.astype(np.int8)))
    views.to_parquet(st.out / 'views.parquet', index=False)
    (st.out / 'partitions_summary.json').write_text(json.dumps(dict(tracks=dict(views={
        t: dict(count=int((track == schema.TRACK_CODE[t]).sum())) for t in schema.CAPTURE_TRACK}))))
    pd.DataFrame(dict(n_usable=schema.popcount64(bits).astype(np.int8),
                      support_status=np.where(bits != 0, 0, 1).astype(np.int8))).to_parquet(st.out / 'rows.parquet')
    st.write_receipt('inventory', [st.out / 'rows.parquet'])
    st.write_receipt('partitions', [st.out / 'views.parquet', st.out / 'partitions_summary.json'], split_sha256='synthetic')
    flat = archive.open_flat()
    amap, info = archive.smoke_atom_map(st, flat, identity.load_views(st, 'fit'))
    subs = [archive.SubsetArchive.build(st, s, identity.load_views(st, s), flat, atom_map=amap) for s in ('dev', 'selection')]
    st.write_receipt('subsets', [f for s in subs for f in s.files()] + [Path(info['path'])],
                     split_sha256='synthetic', extra=dict(atom_map=info))
    return SimpleNamespace(store=st, syn=syn, amap=amap, rows=rows, views=views, identity=identity, archive=archive)


def dense_rows(syn, rows, bits, amap, views):
    """Remapped dense unit tokens of the given rows (synth truth) with unnormalised capture weights and token cells."""
    ex = syn.expected(rows, bits)
    dim = int((amap >= 0).sum())
    X = np.zeros((len(ex['tok_row']), dim))
    for t in range(len(X)):
        a, b = ex['indptr'][t], ex['indptr'][t + 1]
        keep = amap[ex['idx'][a:b]] >= 0
        X[t, amap[ex['idx'][a:b]][keep]] = ex['val'][a:b][keep]
    v = views.set_index('global_index')
    u = np.array([1.0 / (float(v.loc[r, 'n_views_capture']) * float(v.loc[r, 'n_usable'])) for r in ex['tok_row']])
    return X, u, ex['tok_cell'].astype(np.int64)


def test_stages_accumulate_and_spectra_on_synth_world(tmp_path, monkeypatch):
    S = synth_pipeline(tmp_path, monkeypatch)
    st, args = S.store, SimpleNamespace(device='cpu', card=None, threads=2, rebuild=False)
    M.run_accumulate(st, args)
    r = st.verify('moments.accumulate')
    assert r['extra']['deterministic_scatter'] and r['extra']['atom_dim'] == 64 and r['split_sha256'] == 'synthetic'
    assert set(r['counts']) == {'fitA_capture', 'fitB_capture', 'dev_capture', 'selection_capture', 'selection_token'}
    v = S.views
    for stream, mask in (('fit', v['capture_track'] == FIT), ('selection', v['capture_track'] == SEL),
                         ('dev', v['dev_sample'])):
        sub = v[mask]
        X, u, cell = dense_rows(S.syn, sub['global_index'].to_numpy(), sub['usable_bits'].to_numpy(np.uint64), S.amap, sub)
        m = M.load_moments(st, stream)
        P = sub['capture_id'].nunique()
        w = u / P
        assert m['n_captures'] == P and m['n_views'] == len(sub) and m['n_tokens'] == len(X)
        assert np.allclose(M.gram_dense(m), X.T @ (X * w[:, None]), rtol=1e-12, atol=1e-16)
        assert np.allclose(m['pi'], np.bincount(cell, weights=w, minlength=64), rtol=1e-12, atol=0)
        if stream == 'selection':
            t = M.load_moments(st, 'selection', 'token')
            assert np.allclose(M.gram_dense(t), X.T @ X / len(X), rtol=1e-12, atol=1e-16)
    assert r['extra']['checkpoint_every_s'] == C.NUMERICS['checkpoint_every_s'] and r['extra']['accumulation_code'] == M.accumulation_code()
    assert set(r['extra']['inputs']) == set(r['counts']) and 'complete_sha256' in r['extra']['inputs']['fitA_capture']
    assert r['extra']['inputs']['selection_token']['content_sha256'] == S.archive.open_subset(st, 'selection').manifest['content_sha256']
    for name, kind in (('fitA', 'out'), ('dev', 'fast')):                   # each pass binds its weights and input
        idn = json.loads((M.pass_dir(st, kind, name, 'capture') / 'pass.json').read_text())['ident']
        vv = S.identity.load_views(st, name)
        assert idn['omega_sha256'] == M.array_sha(M.view_mass(vv)[0]) and idn['views_sha'] == M.views_sha(vv)
        assert idn['input'] == (M.flat_input_identity(S.archive.open_flat()) if kind == 'out'
                                else M.subset_input_identity(S.archive.open_subset(st, name)))
    pg = json.loads((st.progress_dir / 'moments.accumulate.json').read_text())     # the running pass's checkpoint location
    assert pg['state'] == 'done' and pg['checkpoint'] == str(M.pass_dir(st, 'fast', 'selection', 'token') / 'ckpt')
    first = {p: ident['sha256'] for p, ident in r['products'].items() if 'sha256' in ident}
    M.run_accumulate(st, args)                                           # verified passes are reused, sums unchanged
    again = st.verify('moments.accumulate')
    assert {p: i['sha256'] for p, i in again['products'].items() if p.endswith('.npz') or p.endswith('gram.npy')} == \
        {p: h for p, h in first.items() if p.endswith('.npz') or p.endswith('gram.npy')}
    res = M.run_spectra(st, args)
    rs = st.verify('moments.spectra')
    js = json.loads((st.out / 'spectra' / 'spectra.json').read_text())
    assert js['national']['restricted_to_compact_atoms'] and js['k_vectors'] == 64
    nat = C.INPUTS['national_axes']
    assert rs['extra']['national']['sha256'] == sha(nat / 'axes_f32.npy') and rs['extra']['national']['fit_sha256'] == sha(nat / 'rayleigh.npz')
    assert all(not e['reused'] and e['accuracy']['max_residual_rel'] < 1e-10 for e in rs['extra']['eigendecompositions'].values())
    assert all(str((st.out / 'spectra' / f'eig_{n}.json').resolve()) in rs['products'] for n in ('fit_cell', 'fit_global', 'dev_cell'))
    pg = json.loads((st.progress_dir / 'moments.spectra.json').read_text())
    assert pg['state'] == 'done' and pg['checkpoint'] == str(st.out / 'spectra')
    prod = js['ladders']['production']
    assert prod['H_cov'] in (None, 2, 4, 8, 16) and res['counts']['H_cov'] == prod['H_cov']
    assert [x['H'] for x in js['compression_reference']] == [2, 4, 8, 16]
    assert 0 < prod['denominators']['capture']['positional_share'] < 1


def dense_subset_gram(st, name, archive):
    """Capture-weighted Gram of a subset archive's tokens, densely (the truth for its current content)."""
    sub = archive.SubsetArchive(Path(st.gen.fast) / name)
    om, P = M.view_mass(sub.views)
    X, u = [], []
    for b in sub.batches(8192, om):
        for t in range(b.n_tokens):
            r = np.zeros(b.dim)
            r[b.idx[b.indptr[t]:b.indptr[t + 1]]] = b.val[b.indptr[t]:b.indptr[t + 1]]
            X.append(r); u.append(b.omega[b.tok_view[t]] / b.n_cells[b.tok_view[t]])
    X, u = np.array(X), np.array(u) / P
    return X.T @ (X * u[:, None])


def test_stage_recomputes_passes_of_changed_inputs(tmp_path, monkeypatch, capsys):
    """Review repro, inverted: the selection tokens change in a new archive (values reversed within each token: same L2,
    layout and complete.json) and the subsets are rebuilt on it; moments.accumulate without --rebuild recomputes the
    passes of the subset archives whose content changed (their Grams equal the new data, not the old ones), while the fit
    passes, whose rows and archive record are unchanged, are reused."""
    S = synth_pipeline(tmp_path, monkeypatch)
    st, args = S.store, SimpleNamespace(device='cpu', card=None, threads=2, rebuild=False)
    M.run_accumulate(st, args)
    G_old = M.gram_dense(M.load_moments(st, 'selection'))
    assert np.allclose(G_old, dense_subset_gram(st, 'selection', S.archive), rtol=1e-12, atol=1e-16)
    new = tmp_path / 'archive2'
    shutil.copytree(S.syn.archive, new)
    v = S.views
    ptr = np.load(new / 'indptr.npy')
    vals = np.memmap(new / 'values_uint16.mmap', dtype=np.uint16, mode='r+')
    changed = 0
    for r in v.loc[v['capture_track'] == SEL, 'global_index'].to_numpy():
        for c in range(64):
            lo, hi = int(ptr[64 * int(r) + c]), int(ptr[64 * int(r) + c + 1])
            if hi - lo >= 2 and not np.array_equal(vals[lo:hi], vals[lo:hi][::-1]):
                vals[lo:hi] = vals[lo:hi][::-1].copy(); changed += 1
    vals.flush(); del vals
    assert changed > 0
    monkeypatch.setitem(C.INPUTS, 'archive', new)
    st.write_receipt('inventory', [st.out / 'rows.parquet'])
    st.write_receipt('partitions', [st.out / 'views.parquet', st.out / 'partitions_summary.json'], split_sha256='synthetic')
    flat = S.archive.open_flat()
    amap, info = S.archive.smoke_atom_map(st, flat, S.identity.load_views(st, 'fit'))
    assert np.array_equal(amap, S.amap)                                  # fit rows untouched: same atom map
    subs = [S.archive.SubsetArchive.build(st, s, S.identity.load_views(st, s), flat, atom_map=amap, replace_stale=True)
            for s in ('dev', 'selection')]
    st.write_receipt('subsets', [f for s in subs for f in s.files()] + [Path(info['path'])], split_sha256='synthetic',
                     extra=dict(atom_map=info))
    G_truth = dense_subset_gram(st, 'selection', S.archive)
    assert not np.allclose(G_truth, G_old, rtol=1e-6, atol=1e-9)           # the data really changed
    capsys.readouterr()
    M.run_accumulate(st, args)                                           # no --rebuild
    log = capsys.readouterr().out
    assert 'selection/capture: verified pass products reused' not in log and 'selection/token: verified pass products reused' not in log
    assert 'fitA/capture: verified pass products reused' in log and 'fitB/capture: verified pass products reused' in log
    st.verify('moments.accumulate')
    assert np.allclose(M.gram_dense(M.load_moments(st, 'selection')), G_truth, rtol=1e-12, atol=1e-16)


def test_stage_weight_edit_is_never_served_from_old_passes(tmp_path, monkeypatch, capsys):
    """Review repro, inverted: an edit of the weight code (view_mass) recomputes every pass with the new weights, and a
    weight change that breaks capture mass is refused by the pass self-check instead of being reused."""
    S = synth_pipeline(tmp_path, monkeypatch)
    st, args = S.store, SimpleNamespace(device='cpu', card=None, threads=2, rebuild=False)
    M.run_accumulate(st, args)
    G_old = np.load(M.pass_dir(st, 'out', 'fitA', 'capture') / 'gram.npy')
    real = M.view_mass

    def reweighted(views):                     # unequal view mass within a capture, capture mass still 1
        om, P = real(views)
        cap = views['capture_id'].to_numpy(np.int64)
        rank = pd.Series(np.ones(len(cap))).groupby(cap).cumsum().to_numpy()
        return rank / pd.Series(rank).groupby(cap).transform('sum').to_numpy(), P
    monkeypatch.setattr(M, 'view_mass', reweighted)
    capsys.readouterr()
    M.run_accumulate(st, args)
    assert 'verified pass products reused' not in capsys.readouterr().out
    assert not np.array_equal(np.load(M.pass_dir(st, 'out', 'fitA', 'capture') / 'gram.npy'), G_old)   # 2-view capture
    st.verify('moments.accumulate')
    monkeypatch.setattr(M, 'view_mass', lambda views: (lambda om, P: (om * om, P))(*real(views)))
    with pytest.raises(StageRefused, match='capture mass'):
        M.run_accumulate(st, args)
