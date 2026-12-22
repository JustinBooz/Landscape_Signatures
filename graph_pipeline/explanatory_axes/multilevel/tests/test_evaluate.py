"""evaluate.py on CPU with synthetic streams: the R23 reassignment; per-view T and S against dense token-level references;
the population sums of the amended denominator; capture aggregation and task denominators; the fidelity table, its
undefined case, the fidelity rules and their invariance when identical observations are replicated; the controls and the
loss products of evaluate_state; the block design (scaffold, resolved range, origins, missing coordinates); the paired
block bootstrap against a brute-force reference with its eligibility statuses, p-value and leverage diagnostics; stratum
splits; the arrangement effect; the stream readers on the synth_data world; the production refusals."""
import json
import os
from types import SimpleNamespace

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import pandas as pd
import pytest
import torch

from explanatory_axes.multilevel import config as C, evaluate as EV, identity, model as M, schema, synth_engine as SE
from explanatory_axes.multilevel.store import Store, StageRefused, stream as hstream

torch.set_num_threads(3)
F64 = torch.float64
D = 24


# ------------------------------------------------------------------------------------------------------------ fixtures
def make_store(root, dim=D, rungs=(2, 4, 8), smoke=True, placeholder=True, name='mlaxes_test'):
    out = root / 'out'
    return Store(C.Generation(name=name, smoke=smoke, out=out, fast=out / 'fast', cold=out / 'cold', root_cap_bytes=4 << 30,
                              atom_dim=dim, H_rungs=list(rungs), Q_rungs=[0, 1, 2], bench_H=[2], bench_Q=[1],
                              placeholder_amendments=placeholder))


def production_store(root):
    return Store(C.Generation(name=C.GEN_PRODUCTION, smoke=False, out=root / 'o', fast=root / 'f', cold=root / 'c',
                              root_cap_bytes=1 << 30))


def views_frame(b, group=2):
    """Views table of a ViewBatch with the columns identity.load_views gives (omega of the stream, R10 query cells)."""
    elig, s25, s50 = identity.s_query_bits(b.rows, b.bits)
    cap = np.asarray(b.capture, np.int64)
    nv = np.bincount(cap - cap.min())[cap - cap.min()]
    return pd.DataFrame(dict(global_index=np.asarray(b.rows, np.int64), capture_id=cap, group_id=cap // group,
                             omega=np.asarray(b.omega, np.float64), usable_bits=np.asarray(b.bits, np.uint64),
                             n_usable=np.asarray(b.n_cells, np.int8), n_views_capture=nv.astype(np.int8), s_eligible=elig,
                             s25_query_bits=s25, s50_query_bits=s50, source_code=(cap % 3).astype(np.int8),
                             identity_stratum=(cap % 2).astype(np.int8), capture_e=b.coords[:, 0], capture_n=b.coords[:, 1]))


def make_stream(name, seed, n_captures=14, dim=D, row0=0, cap0=0, parts=2, max_views=3, group=2, sizes=None):
    """A synthetic stream: one ViewBatch (rows and captures offset as in a ledger), its views table and its batches."""
    b = SE.make_batch(seed, n_captures=n_captures, max_views=max_views, D=dim, extent_m=60_000.0, sizes=sizes)
    b = schema.ViewBatch(**{**b.__dict__, 'rows': b.rows + row0, 'capture': b.capture + cap0})
    views = views_frame(b, group)
    batches = SE.split(b, parts)
    return SimpleNamespace(name=name, batch=b, views=views, batches=batches, dim=dim,
                           source=EV.StreamSource(name, views, (lambda: iter(batches)), dim, host=list(batches)))


def bit(q, cells):
    """Bits of one uint64 word at the given cells."""
    return ((np.uint64(q) >> np.asarray(cells).astype(np.uint64)) & np.uint64(1)).astype(bool)


def dense(b):
    """Dense tokens (T, D) float64, token cells, token views of a ViewBatch."""
    X = np.zeros((b.n_tokens, b.dim))
    for t in range(b.n_tokens):
        a, e = b.indptr[t], b.indptr[t + 1]
        X[t, b.idx[a:e]] = b.val[a:e].astype(np.float64)
    return X, np.asarray(b.tok_cell, np.int64), np.asarray(b.tok_view, np.int64)


def make_state(fit, H=5, Q=2, seed=3, lambda_a=0.05, lambda_q=0.1, alpha=0.0):
    pen = M.Penalties(alpha=alpha, lambda_a=lambda_a, lambda_q=lambda_q, lambda_B=0.01, lambda_f=0.0)
    return SE.make_state(fit.batches, H=H, Q=Q, pen=pen, seed=seed)


def reference_losses(b, qbits, st):
    """Dense per-view references of T and S (spec §6): t, d1, d0, xx, s, s0 with theta from the context cells only."""
    X, cell, view = dense(b)
    W, B = st.W.numpy(), st.B.numpy()
    mu_c, mu = st.mu_c.numpy(), st.mu.numpy()
    H, Q = W.shape[1], B.shape[2]
    lam = np.r_[np.full(H, st.pen.lambda_a), np.full(Q, st.pen.lambda_q)]
    Xt = X - mu_c[cell]
    Y = Xt @ W
    out = {k: np.full(b.n_views, np.nan) for k in ('t', 'd1', 'd0', 'xx', 's', 's0')}
    for i in range(b.n_views):
        tk = np.flatnonzero(view == i)
        out['t'][i] = np.mean(np.sum((Xt[tk] - Y[tk] @ W.T) ** 2, 1))
        out['d1'][i] = np.mean(np.sum(Xt[tk] ** 2, 1))
        out['d0'][i] = np.mean(np.sum((X[tk] - mu) ** 2, 1))
        out['xx'][i] = np.mean(np.sum(X[tk] ** 2, 1))
        inq = bit(qbits[i], cell[tk])
        if inq.sum() == 0 or (~inq).sum() == 0:
            continue
        A = np.concatenate([np.broadcast_to(np.eye(H), (64, H, H)), B], 2)
        ctx, qry = tk[~inq], tk[inq]
        Mm = np.einsum('thk,thl->kl', A[cell[ctx]], A[cell[ctx]]) / len(ctx)
        h = np.einsum('thk,th->k', A[cell[ctx]], Y[ctx]) / len(ctx)
        th = np.linalg.solve(Mm + (64.0 / len(ctx)) * np.diag(lam), h)
        pred = np.einsum('thk,k->th', A[cell[qry]], th) @ W.T
        out['s'][i] = np.mean(np.sum((Xt[qry] - pred) ** 2, 1))
        out['s0'][i] = np.mean(np.sum(Xt[qry] ** 2, 1))
    return out


@pytest.fixture
def world():
    fit = make_stream('dev', 1, n_captures=18)
    sel = make_stream('selection', 2, n_captures=14, row0=5000, cap0=700)
    return SimpleNamespace(fit=fit, sel=sel, state=make_state(fit))


# ------------------------------------------------------------------------------------------------------------ reassignment
def test_reassign_positions_is_a_hashed_within_view_permutation(world):
    b = world.sel.batch
    qb = world.sel.views['s25_query_bits'].to_numpy(np.uint64)
    r, rq = EV.reassign_positions(b, 'p1', qb)
    r.check()
    assert np.array_equal(r.bits, b.bits) and np.array_equal(r.n_cells, b.n_cells) and np.array_equal(r.tok_cell, b.tok_cell)
    X0, cell, view = dense(b)
    X1, _, _ = dense(r)
    moved = 0
    for i in range(b.n_views):
        tk = np.flatnonzero(view == i)
        h = hstream('p1', (np.uint64(b.rows[i]) << np.uint64(6)) | cell[tk].astype(np.uint64))
        order = tk[np.argsort(h, kind='stable')]                    # the token with the j-th smallest hash ...
        assert np.array_equal(X1[tk], X0[order])                    # ... sits at the j-th usable position
        moved += int((order != tk).sum())
        inq = bit(qb[i], cell[tk])
        new = bit(rq[i], cell[tk])
        assert np.array_equal(new, inq[np.argsort(h, kind='stable')])       # the query cells follow their tokens
        assert new.sum() == inq.sum()
    assert moved > 0
    one = np.flatnonzero(b.n_cells == 1)[0]                          # a one-cell view cannot move
    assert np.array_equal(X1[view == one], X0[view == one])
    again, _ = EV.reassign_positions(b, 'p1')
    other, _ = EV.reassign_positions(b, 'p2')
    assert np.array_equal(again.val, r.val) and np.array_equal(again.idx, r.idx) and not np.array_equal(dense(other)[0], X1)
    parts = [EV.reassign_positions(p, 'p1')[0] for p in world.sel.batches]          # independent of the batch layout
    assert np.array_equal(np.concatenate([dense(p)[0] for p in parts]), X1)


def test_hashed_orthonormal_is_nested_and_deterministic():
    A, B = EV.hashed_orthonormal(40, 6, 'x'), EV.hashed_orthonormal(40, 3, 'x')
    assert np.abs(A.T @ A - np.eye(6)).max() < 1e-13 and np.allclose(A[:, :3], B, rtol=0, atol=1e-13)
    assert np.array_equal(A, EV.hashed_orthonormal(40, 6, 'x')) and not np.allclose(A, EV.hashed_orthonormal(40, 6, 'y'))


# ------------------------------------------------------------------------------------------------------------ the pass
def test_view_losses_equal_dense_references(world, tmp_path):
    st, sel = world.state, world.sel
    res = EV.view_losses(None, st, sel.source, 'cpu', cuts=[0, 2, 5])
    A = res['arrays']
    qb = sel.views['s25_query_bits'].to_numpy(np.uint64)
    ref = reference_losses(sel.batch, qb, st)
    for k in ('t', 'd1', 'd0', 'xx', 's0'):
        np.testing.assert_allclose(A[k], ref[k], rtol=2e-5, atol=1e-6, err_msg=k)
    ok = np.isfinite(ref['s'])
    assert np.array_equal(ok, A['s_eligible']) and np.array_equal(ok, sel.views['s_eligible'].to_numpy(bool))
    np.testing.assert_allclose(A['s'][ok], ref['s'][ok], rtol=5e-5, atol=1e-6)
    assert np.all(np.isnan(A['s'][~ok])) and (~ok).sum() >= 1                     # one-cell views: no fabricated S
    n = sel.batch.n_cells.astype(np.int64)
    assert np.array_equal(A['n_query'][ok], np.maximum(1, (n[ok] + 2) // 4)) and np.array_equal(A['n_query'] + A['n_context'], n)
    # H-cuts in column order: one pass serves every rung
    assert res['cuts'] == [0, 2, 5] and A['t_cuts'].shape == (sel.batch.n_views, 3)
    np.testing.assert_allclose(A['t_cuts'][:, 0], ref['d1'], rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(A['t_cuts'][:, 2], A['t'], rtol=0, atol=0)
    st2 = M.State(st.W[:, :2].contiguous(), torch.zeros(64, 2, 0, dtype=F64), st.mu_c, st.mu, st.pi, st.pen)
    np.testing.assert_allclose(A['t_cuts'][:, 1], reference_losses(sel.batch, qb, st2)['t'], rtol=2e-5, atol=1e-6)
    # the inference guard is the same state on the reassigned batch with the mapped query cells
    pb, pq = EV.reassign_positions(sel.batch, EV.REASSIGN_PURPOSE, qb)
    pref = reference_losses(pb, pq, st)
    np.testing.assert_allclose(A['t_perm'], pref['t'], rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(A['d1_perm'], pref['d1'], rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(A['s_perm'][ok], pref['s'][ok], rtol=5e-5, atol=1e-6)
    np.testing.assert_allclose(A['s0_perm'][ok], pref['s0'][ok], rtol=2e-5, atol=1e-6)
    assert np.all(A['t'] <= A['d1'] + 1e-12)                                       # projection never adds error
    # population sums: the evaluated population's own mean and denominator (never a scoring input)
    X, cell, view = dense(sel.batch)
    w = (sel.batch.omega / sel.batch.n_cells)[view]
    mu_eval = w @ X
    pop = res['population']
    np.testing.assert_allclose(pop['cs'].sum(0), mu_eval, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(pop['pi'], np.bincount(cell, weights=w, minlength=64), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(pop['cs_tok'].sum(0), X.sum(0), rtol=1e-12, atol=1e-13)
    caps, den = EV.capture_losses(sel.views, A)
    pm = EV.population_moments(A, caps, pop)
    assert pm['D_eval'] == pytest.approx(float(w @ np.sum((X - mu_eval) ** 2, 1)), rel=1e-11)
    mu_tok = X.mean(0)
    assert pm['token']['D_eval'] == pytest.approx(float(np.mean(np.sum((X - mu_tok) ** 2, 1))), rel=1e-11)
    mc = np.zeros((64, D))
    np.add.at(mc, cell, X * w[:, None])
    pi = np.bincount(cell, weights=w, minlength=64)
    mc[pi > 0] /= pi[pi > 0, None]
    assert pm['D_cell_own'] == pytest.approx(float(w @ np.sum((X - mc[cell]) ** 2, 1)), rel=1e-10)
    assert pm['A_d1'] == pytest.approx(float(sel.batch.omega @ ref['d1']), rel=1e-5)
    # a reassigned control is scored in its own convention: equal to scoring the reassigned stream directly
    rs = EV.view_losses(None, st, sel.source, 'cpu', reassign=True, permuted=False, strata=False)['arrays']
    np.testing.assert_allclose(rs['t'], A['t_perm'], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(rs['s'][ok], A['s_perm'][ok], rtol=1e-12, atol=1e-14)


def test_view_losses_refuses_misaligned_batches_and_foreign_mass(world):
    st, sel = world.state, world.sel
    swapped = EV.StreamSource('selection', sel.views, (lambda: iter(sel.batches[::-1])), D)
    with pytest.raises(StageRefused, match='do not follow'):
        EV.view_losses(None, st, swapped, 'cpu')
    half = EV.StreamSource('selection', sel.views, (lambda: iter(sel.batches[:1])), D)
    with pytest.raises(StageRefused):
        EV.view_losses(None, st, half, 'cpu')
    b = sel.batch
    heavy = [schema.ViewBatch(**{**b.__dict__, 'omega': b.omega * 2})]
    with pytest.raises(StageRefused, match='sum to'):
        EV.view_losses(None, st, EV.StreamSource('selection', sel.views, (lambda: iter(heavy)), D), 'cpu')


# ------------------------------------------------------------------------------------------------------------ captures
def test_capture_losses_and_denominators():
    views = pd.DataFrame(dict(global_index=np.arange(6), capture_id=[7, 7, 7, 9, 9, 4], group_id=[1, 1, 1, 1, 1, 0]))
    arrays = dict(t=np.array([1.0, 2.0, 6.0, 4.0, 8.0, 5.0]), s=np.array([np.nan, 2.0, 4.0, np.nan, np.nan, 3.0]),
                  s_eligible=np.array([False, True, True, False, False, True]), n_query=np.array([0, 2, 4, 0, 0, 1]),
                  n_context=np.array([1, 6, 12, 1, 1, 3]), n_cells=np.array([1, 8, 16, 1, 1, 4]),
                  t_cuts=np.arange(12.0).reshape(6, 2))
    caps, den = EV.capture_losses(views, arrays)
    assert caps['capture_id'].tolist() == [4, 7, 9] and caps['group_id'].tolist() == [0, 1, 1]
    assert caps['n_views'].tolist() == [1, 3, 2] and caps['n_views_S'].tolist() == [1, 2, 0]
    assert caps['t'].tolist() == [5.0, 3.0, 6.0]                                  # equal-view-weight means
    assert caps['s'].tolist()[:2] == [3.0, 3.0] and np.isnan(caps['s'][2])          # capture 9 has no S task
    assert caps['t_cuts_1'].tolist() == [11.0, 3.0, 8.0]
    assert EV.population_value(caps['t']) == (pytest.approx(14.0 / 3), 3)          # mass 1/P per capture
    assert EV.population_value(caps['s']) == (3.0, 2)                              # mass 1/P_S over the captures with a task
    assert den['captures'] == 3 and den['views'] == 6 and den['tokens'] == 31 and den['one_cell_views'] == 3
    S = den['S']
    assert S['captures'] == 2 and S['views'] == 3 and S['query_cells'] == 7 and S['context_cells'] == 21
    assert S['capture_mass_without_task'] == pytest.approx(1 / 3)
    assert S['within_capture_view_mass_without_task'] == pytest.approx((1 / 3) / 3)   # capture 7: one of its three views
    assert EV.token_weighted(arrays['t'], arrays['n_cells']) == pytest.approx((1 + 16 + 96 + 4 + 8 + 20) / 31)
    bad = views.assign(group_id=[1, 2, 1, 1, 1, 0])
    with pytest.raises(StageRefused, match='two dependence groups'):
        EV.capture_losses(bad, arrays)


# ------------------------------------------------------------------------------------------------------------ fidelity
def test_fidelity_table_decomposition_and_undefined_ratio():
    pm = dict(A_xx=1.0, mu_eval_sq=0.2, D_eval=0.8, A_d1=0.6, A_d0=0.82, D_cell_own=0.58,
              token=dict(D_eval=0.81, A_d1=0.61, A_d0=0.83, D_cell_own=0.59))
    f = EV.fidelity_table(0.04, pm, T_tok=0.05)
    assert f['R_T'] == pytest.approx(0.95) and f['framing_baseline'] == pytest.approx(0.25)
    assert f['projection_gain'] == pytest.approx(0.70) and f['R_T'] == pytest.approx(f['framing_baseline'] + f['projection_gain'])
    assert f['cell_centred']['own_cell_means']['R'] == pytest.approx(1 - 0.04 / 0.58)
    assert f['cell_centred']['training_cell_means']['R'] == pytest.approx(1 - 0.04 / 0.6)
    assert f['token_weighted']['R_T'] == pytest.approx(1 - 0.05 / 0.81) and f['pre_amendment']['R'] == pytest.approx(1 - 0.04 / 0.82)
    z = EV.fidelity_table(0.0, dict(pm, D_eval=0.0, A_d1=0.0))                     # zero variation: undefined, not fabricated
    assert z['defined'] is False and z['R_T'] is None and z['framing_baseline'] is None and z['T'] == 0.0 and 'note' in z
    fidelity = pytest.importorskip('explanatory_axes.multilevel.fidelity')
    assert EV.DEN_TOL == fidelity.TOL                                               # one documented tolerance


def test_fidelity_rules_are_pure_and_gated(tmp_path):
    gen = make_store(tmp_path).gen
    a = EV.fidelity_compatible(0.95, gen)
    assert a['compatible'] is True and a['sensitivity_compatible'] is True and a['target'] == 0.95 and a['uncertified'] is True
    b = EV.fidelity_compatible(0.9499999, gen)
    assert b['compatible'] is False and b['sensitivity_compatible'] is True          # the .90 crossing is a sensitivity
    assert EV.fidelity_compatible(0.5, gen)['sensitivity_compatible'] is False
    u = EV.fidelity_compatible(None, gen)
    assert u['compatible'] is None and u['defined'] is False                         # undefined is not a failure
    p = EV.partial_winner_ok(0.108, 0.1, 0.8, gen)                                    # cost exactly .01
    assert p['cost'] == pytest.approx(0.01) and p['sensitivities'] == {'0.0': False, '0.005': False}
    assert EV.partial_winner_ok(0.1079, 0.1, 0.8, gen)['ok'] is True and EV.partial_winner_ok(0.109, 0.1, 0.8, gen)['ok'] is False
    q = EV.partial_winner_ok(0.1, 0.1, 0.8, gen)
    assert q['ok'] and q['sensitivities'] == {'0.0': True, '0.005': True}
    assert EV.partial_winner_ok(0.1, 0.1, 0.0, gen)['ok'] is None                     # undefined denominator
    prod = production_store(tmp_path / 'p').gen                                       # production waits for certification
    for call in (lambda: EV.fidelity_compatible(0.99, prod), lambda: EV.partial_winner_ok(0.1, 0.1, 0.8, prod),
                 lambda: EV.fidelity_rule(prod)):
        with pytest.raises(C.AmendmentPending):
            call()
    plain = make_store(tmp_path / 'q', placeholder=False).gen                         # a smoke without the flag refuses too
    with pytest.raises(C.AmendmentPending):
        EV.fidelity_compatible(0.99, plain)


def replicate(stream, copies=3):
    """The same observations `copies` times: new rows and captures, each capture's mass divided accordingly."""
    b, bs = stream.batch, []
    for k in range(copies):
        bs.append(schema.ViewBatch(**{**b.__dict__, 'rows': b.rows + 100000 * k, 'capture': b.capture + 10000 * k,
                                      'omega': b.omega / copies}))
    views = pd.concat([views_frame(x) for x in bs], ignore_index=True)
    views['omega'] = np.concatenate([x.omega for x in bs])
    # the S query cells are a hash of the row: the replicated rows keep the cells of the rows they copy
    for c in ('s25_query_bits', 's50_query_bits', 's_eligible'):
        views[c] = np.tile(stream.views[c].to_numpy(), copies)
    return SimpleNamespace(views=views, batches=bs, source=EV.StreamSource('selection', views, (lambda: iter(bs)), stream.dim))


def test_fidelity_rules_do_not_change_when_observations_are_replicated(world, tmp_path, monkeypatch):
    """Amendment §6: "Fidelity .95 and partial .01 rules do not change when identical evaluation observations are
    replicated": every quantity is a capture-weighted mean, so tripling the evaluation set leaves it unchanged."""
    gen = make_store(tmp_path).gen
    st, sel = world.state, world.sel
    rep = replicate(sel)
    out = []
    for src in (sel.source, rep.source):
        r = EV.view_losses(None, st, src, 'cpu', permuted=False)
        caps, _ = EV.capture_losses(src.views, r['arrays'])
        pm = EV.population_moments(r['arrays'], caps, r['population'])
        T = EV.population_value(caps['t'])[0]
        S = EV.population_value(caps['s'])[0]
        out.append((pm, EV.fidelity_table(T, pm, EV.token_weighted(r['arrays']['t'], r['arrays']['n_cells'])), T, S, len(caps)))
    (pm1, f1, T1, S1, P1), (pm3, f3, T3, S3, P3) = out
    assert P3 == 3 * P1
    for k in ('A_xx', 'mu_eval_sq', 'D_eval', 'A_d1', 'A_d0', 'D_cell_own', 'A_s0'):
        assert pm3[k] == pytest.approx(pm1[k], rel=1e-12, abs=1e-14), k
    # the losses agree to the float32 batch-GEMM precision of the engine (the two sources batch the views differently)
    assert T3 == pytest.approx(T1, rel=1e-6) and S3 == pytest.approx(S1, rel=1e-6)
    for k in ('R_T', 'framing_baseline', 'projection_gain'):
        assert f3[k] == pytest.approx(f1[k], abs=1e-6)
    assert f3['framing_baseline'] == pytest.approx(f1['framing_baseline'], abs=1e-12)        # float64 sums only
    assert f3['token_weighted']['R_T'] == pytest.approx(f1['token_weighted']['R_T'], abs=1e-6)
    assert EV.fidelity_compatible(f1['R_T'], gen)['compatible'] is False                 # a random basis is far from .95
    assert EV.fidelity_compatible(f3['R_T'], gen)['compatible'] is False
    for target, expect in ((f1['R_T'] - 0.01, True), (f1['R_T'] + 0.01, False)):         # both outcomes of the rule
        monkeypatch.setitem(C.CONTRACT['fidelity_target'], 'value', target)
        assert EV.fidelity_compatible(f1['R_T'], gen)['compatible'] is expect
        assert EV.fidelity_compatible(f3['R_T'], gen)['compatible'] is expect
    for cost, ok, sens in ((0.004, True, {'0.0': False, '0.005': True}), (0.02, False, {'0.0': False, '0.005': False})):
        T_best = T1 - cost * pm1['D_eval']
        a, b = EV.partial_winner_ok(T1, T_best, pm1['D_eval'], gen), EV.partial_winner_ok(T3, T_best, pm3['D_eval'], gen)
        assert a['cost'] == pytest.approx(cost, abs=1e-12) and b['cost'] == pytest.approx(cost, abs=1e-6)
        assert a['ok'] is ok and b['ok'] is ok and a['sensitivities'] == sens and b['sensitivities'] == sens


# ------------------------------------------------------------------------------------------------------------ products
def test_evaluate_state_products_controls_and_reference(world, tmp_path):
    store = make_store(tmp_path)
    st, sel = world.state, world.sel
    out = tmp_path / 'trial' / 'losses'
    s = EV.evaluate_state(store, st, sel.source, out, 'cpu', cuts=[2])
    assert json.loads((out / 'selection_summary.json').read_text())['T'] == s['T']
    A = EV.view_losses(None, st, sel.source, 'cpu')['arrays']
    caps, den = EV.capture_losses(sel.views, A)
    # controls are listed before the state and are what they say
    ctl = s['controls']
    assert ctl['order'] == ['untrained', 'constant', 'permuted', 'state']
    assert ctl['constant']['T'] == pytest.approx(EV.population_value(caps['d1'])[0], rel=1e-12)
    assert ctl['constant']['S'] == pytest.approx(EV.population_value(caps['s0'])[0], rel=1e-12)
    assert ctl['permuted']['T'] == pytest.approx(EV.population_value(caps['t_perm'])[0], rel=1e-6)
    Wu = torch.as_tensor(EV.hashed_orthonormal(D, st.H, EV.UNTRAINED_PURPOSE))
    un = M.State(Wu, torch.zeros(64, st.H, 0, dtype=F64), st.mu_c, st.mu, st.pi, st.pen)
    ua = EV.view_losses(None, un, sel.source, 'cpu', permuted=False)['arrays']
    ucap, _ = EV.capture_losses(sel.views, ua)
    assert ctl['untrained']['T'] == pytest.approx(EV.population_value(ucap['t'])[0], rel=1e-12) and not ctl['untrained']['cached']
    assert ctl['untrained']['S'] == pytest.approx(EV.population_value(ucap['s'])[0], rel=1e-12)
    g = s['guards']
    assert g['ok'] and g['t_le_constant'] and g['untrained_le_constant']
    assert g['permuted_S_minus_S'] == pytest.approx(ctl['permuted']['S'] - s['S'])
    assert s['T'] == pytest.approx(EV.population_value(caps['t'])[0], rel=1e-12) and s['denominators'] == json.loads(json.dumps(den))
    f = s['fidelity']
    assert f['R_T'] == pytest.approx(1 - s['T'] / f['D_eval']) and f['framing_baseline'] == ctl['constant']['R_T']
    assert s['cuts']['2'] > s['cuts'][str(st.H)] == pytest.approx(s['T'])
    # the saved arrays: trial files (float32) and the shared reference (float64), loadable side by side
    V = EV.load_view_losses(out, 'selection')
    assert V['t'].dtype == np.float32 and V['d1'].dtype == np.float64 and list(V['cuts']) == [2, st.H]
    np.testing.assert_allclose(V['t'], A['t'], rtol=1e-6)
    np.testing.assert_array_equal(V['d1'], A['d1'])
    np.testing.assert_array_equal(V['s_eligible'], A['s_eligible'])
    T = EV.load_capture_losses(out, 'selection')
    assert {'capture_id', 'group_id', 'n_views', 'n_views_S', 't', 's', 't_perm', 's_perm', 't_cut_2', 'xx', 'd0', 'd1', 's0'} \
        <= set(T.columns)
    np.testing.assert_allclose(T['t'], caps['t'], rtol=1e-12)
    ref = EV.load_reference(s['reference']['dir'], population=True)
    assert ref['json']['has_guard'] and ref['json']['moments']['D_eval'] == f['D_eval']
    assert set(ref['population']) >= {'cs', 'pi', 'cs_tok', 'tokens', 'source__cap', 'identity_stratum__cap', 'support_band__cap'}
    # a second state with the same training means shares the reference and the cached untrained control of its (H, lambda_a)
    st2 = M.State(SE.random_orthonormal(D, st.H, 99), st.B, st.mu_c, st.mu, st.pi, st.pen)
    before = (ref_dir := EV.reference_dir(store, EV.reference_identity(sel.source, st, False))).joinpath('views.npz').stat().st_mtime_ns
    s2 = EV.evaluate_state(store, st2, sel.source, tmp_path / 'trial2' / 'losses', 'cpu', decisive=True)
    assert s2['reference']['key'] == s['reference']['key'] and ref_dir.joinpath('views.npz').stat().st_mtime_ns == before
    assert s2['controls']['untrained']['cached'] and s2['controls']['untrained']['T'] == ctl['untrained']['T']
    assert s2['dtype'] == 'float64' and s2['T'] != s['T']
    assert EV.load_view_losses(tmp_path / 'trial2' / 'losses', 'selection')['t'].dtype == np.float64
    # a control trained on reassigned cells is scored in its own convention, with its own reference
    s3 = EV.evaluate_state(store, st, sel.source, tmp_path / 'trial3' / 'losses', 'cpu', reassign=True)
    assert s3['reference']['key'] != s['reference']['key'] and s3['controls']['permuted']['purpose'] == EV.GUARD_PURPOSE
    assert s3['T'] == pytest.approx(ctl['permuted']['T'], rel=1e-6) and s3['fidelity']['D_eval'] == pytest.approx(f['D_eval'], rel=1e-12)
    # other training means are another reference; a stream that changed under a stored reference is refused
    st4 = M.State(st.W, st.B, st.mu_c + 0.01, st.mu, st.pi, st.pen)
    assert EV.evaluate_state(store, st4, sel.source, tmp_path / 'trial4' / 'losses', 'cpu')['reference']['key'] != s['reference']['key']
    rj = ref_dir / 'reference.json'
    doc = json.loads(rj.read_text())
    doc['moments']['A_xx'] *= 1.001
    rj.write_text(json.dumps(doc))
    with pytest.raises(StageRefused, match='disagrees with the stored reference'):
        EV.evaluate_state(store, st, sel.source, tmp_path / 'trial5' / 'losses', 'cpu')


# ------------------------------------------------------------------------------------------------------------ blocks
def groups_table(e, n):
    return pd.DataFrame(dict(group_id=np.arange(len(e), dtype=np.int64), median_e=np.asarray(e, float), median_n=np.asarray(n, float)))


def grid_groups(nx, ny, spacing=10_000.0, e0=2_500_000.0, n0=1_100_000.0):
    """One group at the centre of every cell of an nx x ny grid of `spacing` (LV95)."""
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    return groups_table(e0 + spacing * ix.ravel() + spacing / 2, n0 + spacing * iy.ravel() + spacing / 2)


def test_block_design_scaffold_resolved_and_refusals(tmp_path):
    store = make_store(tmp_path)
    g = groups_table([2_600_100.0, 2_605_100.0, 2_612_000.0, np.nan, 2_612_000.0], [1_200_100.0, 1_200_100.0, 1_207_000.0, 1.0, np.nan])
    d = EV.block_design(store, groups=g, verify=False)                              # no dependence receipt: the scaffold
    assert d.B == 10_000.0 and d.b is None and d.scaffold and d.range_status == 'unresolved' and d.inference_status == 'unresolved'
    assert d.sides == {'B/2': 5_000.0, 'B': 10_000.0, '2B': 20_000.0} and d.uncertified is True
    assert d.origins('B') == [(0.0, 0.0), (5000.0, 0.0), (0.0, 5000.0), (5000.0, 5000.0)]
    assert d.origins('2B')[3] == (10_000.0, 10_000.0)
    k = d.keys(np.arange(5), 'B', 0)
    assert k[0] == k[1] != k[2] and k[3] == -4 and k[4] == -5                          # missing coordinate: its own unit
    assert k[0] == ((260 + (1 << 20)) << 32) | (120 + (1 << 20))
    k1 = d.keys(np.arange(5), 'B', 1)                                                  # origin (B/2, 0) splits the first two
    assert k1[0] != k1[1] and k1[1] == ((260 + (1 << 20)) << 32) | (120 + (1 << 20))
    assert k1[0] == ((259 + (1 << 20)) << 32) | (120 + (1 << 20))
    assert len(set(d.keys(np.arange(3), 'B/2', 0))) == 3 and len(set(d.keys(np.arange(3), '2B', 0))) == 1
    t = d.table()
    assert list(t['has_coordinate']) == [True, True, True, False, False] and 'block_B_2_3' in t and 'block_2B_0' in t
    dep = pytest.importorskip('explanatory_axes.multilevel.dependence')               # the frozen table uses the same ids
    for lab, side in d.sides.items():
        for o in range(4):
            ref = dep.block_ids(g['median_e'], g['median_n'], side, o)
            assert np.array_equal(d.keys(np.arange(5), lab, o), np.where(ref >= 0, ref, -1 - np.arange(5)))
    r = EV.block_design(store, dependence=dict(b=8_000.0, B=16_000.0, status='resolved'), groups=g, verify=False)
    assert r.B == 16_000.0 and r.b == 8_000.0 and not r.scaffold and r.range_status == 'resolved'
    assert r.sides == {'B/2': 8_000.0, 'B': 16_000.0, '2B': 32_000.0} and r.describe()['groups_without_coordinate'] == 2
    low = EV.block_design(store, dependence=dict(b=1_000.0, B=10_000.0, status='resolved'), groups=g, verify=False)
    assert low.sides['B/2'] == 5_000.0 and low.B == 10_000.0                           # B = max(10 km, 2 b); sides >= 5 km
    u = EV.block_design(store, dependence=dict(b=None, B=10_000.0, status='unresolved'), groups=g, verify=False)
    assert u.scaffold and u.B == 10_000.0 and u.inference_status == 'unresolved'
    with pytest.raises(StageRefused, match='not max'):
        EV.block_design(store, dependence=dict(b=8_000.0, B=10_000.0, status='resolved'), groups=g, verify=False)
    # a dependence.json without a stage receipt is not frozen
    (store.out / 'dependence').mkdir()
    (store.out / 'dependence' / 'dependence.json').write_text(json.dumps(dict(b=9_000.0, B=18_000.0, status='resolved')))
    assert EV.block_design(store, groups=g, verify=False).scaffold
    # production refuses before reading anything; so does a smoke without the flag
    prod = production_store(tmp_path / 'p')
    with pytest.raises(C.AmendmentPending):
        EV.block_design(prod, groups=g, verify=False)
    with pytest.raises(C.AmendmentPending):
        EV.ratio_bootstrap(np.ones(3), np.ones(3), np.arange(3), SimpleNamespace(gen=prod.gen))
    with pytest.raises(C.AmendmentPending):
        EV.paired_bootstrap(np.ones(3), np.ones(3), np.arange(3), SimpleNamespace(gen=prod.gen))
    assert sorted(p.name for p in prod.out.iterdir()) == ['locks', 'progress', 'rc', 'receipts', 'test_read']   # nothing written


def test_resample_counts_are_the_registered_stream():
    Cn = EV.resample_counts(7, 5, 'unit|B|0')
    assert Cn.shape == (5, 7) and np.all(Cn.sum(1) == 7) and np.array_equal(Cn, EV.resample_counts(7, 5, 'unit|B|0'))
    ref = np.zeros((5, 7), int)
    for r in range(5):
        for k in range(7):
            u = int(hstream('unit|B|0', np.array([r * 7 + k], np.uint64))[0]) >> 11
            ref[r, min(int(u * 7 / 2 ** 53), 6)] += 1
    assert np.array_equal(Cn, ref) and not np.array_equal(Cn, EV.resample_counts(7, 5, 'unit|B|1'))
    big = EV.resample_counts(50, 2000, 'unit')
    assert abs(big.mean() - 1.0) < 1e-12 and 0.9 < big.var() < 1.1                     # multinomial(K, 1/K): variance 1 - 1/K


def brute_bootstrap(num, den, group, design, label, o, R, purpose):
    """Loop reference of one origin: block sums over whole groups, replicates, SE, percentile interval."""
    side, (ox, oy) = design.sides[label], design.origins(label)[o]
    blocks = {}
    for p in range(len(num)):
        g = int(group[p])
        e, n = design.group_e[g], design.group_n[g]
        key = (0, int(np.floor((e - ox) / side)), int(np.floor((n - oy) / side))) if np.isfinite(e) and np.isfinite(n) else (-1, -g, 0)
        s = blocks.setdefault(key, [0.0, 0.0])
        s[0] += num[p]
        s[1] += den[p]
    keys = sorted(k for k, v in blocks.items() if v[1] > 0)
    S, N = np.array([blocks[k][0] for k in keys]), np.array([blocks[k][1] for k in keys])
    Cn = EV.resample_counts(len(keys), R, f'{purpose}|{label}|{o}')
    reps = np.array([(c @ S) / (c @ N) for c in Cn.astype(float)])
    return dict(estimate=S.sum() / N.sum(), reps=reps, se=reps.std(ddof=1), lo=np.quantile(reps, 0.025), hi=np.quantile(reps, 0.975),
                K=len(keys), K_eff=N.sum() ** 2 / (N ** 2).sum(), share=N.max() / N.sum(), S=S, N=N)


def boot_world(tmp_path, nx=12, ny=12, per_group=3, seed=0, status='resolved'):
    store = make_store(tmp_path)
    g = grid_groups(nx, ny)
    dep = dict(b=5_000.0, B=10_000.0, status=status)
    design = EV.block_design(store, dependence=dep, groups=g, verify=False)
    rng = np.random.default_rng(seed)                                              # test data only
    group = np.repeat(np.arange(len(g)), per_group)
    cand = rng.normal(1.0, 0.3, len(group))
    comp = cand + 0.05 + rng.normal(0, 0.1, len(group)) + 0.02 * rng.normal(size=len(g))[group]
    return store, design, group, cand, comp


def test_paired_bootstrap_equals_brute_force_and_is_eligible(tmp_path):
    store, design, group, cand, comp = boot_world(tmp_path)
    cand[5] = np.nan                                                               # no task in one model: not eligible
    comp[11] = np.nan
    res = EV.paired_bootstrap(cand, comp, group, design, purpose='t')
    ok = np.isfinite(cand) & np.isfinite(comp)
    diff = np.where(ok, comp - cand, 0.0)
    assert res['n_captures'] == ok.sum() and res['delta'] == pytest.approx(diff.sum() / ok.sum(), rel=1e-12)
    assert res['R'] == 1000 and res['level'] == 0.95 and res['B'] == 10_000.0
    for lab in EV.SIDES:
        side = res['primary'] if lab == 'B' else res['sensitivities'][lab]
        refs = [brute_bootstrap(diff, ok.astype(float), group, design, lab, o, 1000, 't') for o in range(4)]
        for row, ref in zip(side['origins'], refs):
            assert row['estimate'] == pytest.approx(ref['estimate'], rel=1e-12) and row['n_blocks'] == ref['K']
            assert row['se'] == pytest.approx(ref['se'], rel=1e-10) and row['lo'] == pytest.approx(ref['lo'], rel=1e-10)
            assert row['hi'] == pytest.approx(ref['hi'], rel=1e-10) and row['K_eff'] == pytest.approx(ref['K_eff'], rel=1e-12)
            assert row['max_block_share'] == pytest.approx(ref['share'], rel=1e-12) and row['admissible']
        assert side['lo'] == pytest.approx(min(r['lo'] for r in refs)) and side['hi'] == pytest.approx(max(r['hi'] for r in refs))
        assert side['se'] == pytest.approx(max(r['se'] for r in refs)) and side['counts_eligible']       # envelope, largest SE
    assert res['lo'] == res['primary']['lo'] and res['se'] == res['primary']['se']
    assert res['inference_status'] == 'eligible' and res['primary']['eligible'] and res['interval_above_zero'] is True
    refs = [brute_bootstrap(diff, ok.astype(float), group, design, 'B', o, 1000, 't') for o in range(4)]
    ps = [(1 + np.sum(r['reps'] - res['delta'] >= res['delta'])) / 1001 for r in refs]                     # centred, one-sided
    assert [row['p'] for row in res['primary']['origins']] == pytest.approx(ps) and res['p'] == pytest.approx(max(ps))
    assert res['p'] == pytest.approx(1 / 1001)                                                             # a clear improvement
    assert res['prevents_scale_robust_promotion'] is False and res['sensitivities_crossing_zero'] == []
    assert EV.paired_bootstrap(cand, comp, group, design, purpose='t') == res                              # deterministic
    # the capture-weighted ratio, not the mean of block means
    means = [r for r in [brute_bootstrap(diff, ok.astype(float), group, design, 'B', 1, 10, 't')]][0]
    assert abs(np.mean(means['S'] / means['N']) - res['delta']) > 1e-6
    # shared resample vectors: with a common task the paired replicates are the difference of the two models' replicates
    both = np.isfinite(cand) & np.isfinite(comp)
    reps = {}
    one = {}
    for name, x in (('cand', cand), ('comp', comp)):
        EV.ratio_bootstrap(np.where(both, x, 0.0), both.astype(float), group, design, purpose='t', _reps=one.setdefault(name, {}))
    EV.ratio_bootstrap(diff, both.astype(float), group, design, purpose='t', _reps=reps)
    np.testing.assert_allclose(reps[('B', 2)][0], one['comp'][('B', 2)][0] - one['cand'][('B', 2)][0], rtol=0, atol=1e-12)
    # identical models: zero effect, zero width, no degeneracy flag
    z = EV.paired_bootstrap(cand, cand, group, design, purpose='t')
    assert z['delta'] == 0.0 and z['lo'] == z['hi'] == 0.0 and z['se'] == 0.0 and not z['primary']['origins'][0]['degenerate']
    assert z['interval_above_zero'] is False and z['p'] == 1.0


def test_inference_statuses(tmp_path):
    # unresolved range: descriptive intervals, no p-value, status unresolved (never a negative finding)
    store, design, group, cand, comp = boot_world(tmp_path / 'a', status='unresolved')
    u = EV.paired_bootstrap(cand, comp, group, design)
    assert design.scaffold and u['inference_status'] == 'unresolved' and u['p'] is None and u['primary']['eligible'] is False
    assert u['lo'] is not None and u['se'] > 0 and u['primary']['counts_eligible'] and u['scaffold'] is True
    assert all(r['p'] is None for r in u['primary']['origins'])
    # resolved range, 6 x 6 groups: 36 blocks at B and B/2, 9 to 16 at 2B
    store, design, group, cand, comp = boot_world(tmp_path / 'b', nx=6, ny=6, per_group=4)
    r = EV.paired_bootstrap(cand, comp, group, design)
    assert r['primary']['eligible'] and not r['sensitivities']['2B']['counts_eligible'] and r['sensitivities']['B/2']['counts_eligible']
    assert r['inference_status'] == 'supported only at the registered block scale; broader-scale inference unresolved'
    assert r['p'] is not None and r['sensitivities']['2B']['origins'][0]['conditions']['min_blocks'] is False
    # one block above 10 % of the eligible mass: the primary rule may not be invoked
    store, design, group, cand, comp = boot_world(tmp_path / 'c')
    heavy = np.r_[group, np.zeros(80, np.int64)]
    hc, hp = np.r_[cand, np.ones(80)], np.r_[comp, np.ones(80) + 0.05]
    h = EV.paired_bootstrap(hc, hp, heavy, design)
    assert h['inference_status'] == 'unresolved' and h['p'] is None
    cond = h['primary']['origins'][0]['conditions']
    assert cond['min_blocks'] and cond['nondegenerate'] and cond['max_block_share'] is False
    assert h['primary']['origins'][0]['max_block_share'] == pytest.approx(83 / 512)
    # fewer than 30 blocks; a single block is degenerate
    store, design, group, cand, comp = boot_world(tmp_path / 'd', nx=4, ny=4)
    f = EV.paired_bootstrap(cand, comp, group, design)
    assert f['inference_status'] == 'unresolved' and f['primary']['origins'][0]['n_blocks'] == 16
    one = EV.paired_bootstrap(cand[:3], comp[:3], group[:3], design)
    assert one['primary']['origins'][0]['degenerate'] and one['primary']['se'] == pytest.approx(0.0, abs=1e-12)
    assert 'fewer than two occupied blocks' in one['primary']['origins'][0]['degenerate_reasons']
    # an eligible sensitivity whose interval crosses zero prevents a scale-robust promotion
    store, design, group, cand, comp = boot_world(tmp_path / 'e', seed=4)
    noise = np.random.default_rng(9).normal(0, 1.0, len(cand))
    c = EV.paired_bootstrap(cand, cand + 0.01 + noise - noise.mean(), group, design)
    assert c['sensitivities']['B/2']['crosses_zero'] and c['prevents_scale_robust_promotion'] and 'B/2' in c['sensitivities_crossing_zero']
    assert c['interval_above_zero'] is False


def test_leverage_diagnostics(tmp_path):
    store, design, group, cand, comp = boot_world(tmp_path, per_group=2)
    cand, comp = np.ones(len(group)), np.ones(len(group)) - 0.01                    # the candidate is slightly worse ...
    big = group == 7
    comp[big] = 1.0 + 5.0                                                           # ... except in one block
    creator = np.where(big, 42, np.where(group % 2 == 0, 5, -1))
    r = EV.paired_bootstrap(cand, comp, group, design, creator=creator)
    assert r['delta'] > 0
    lb = r['leverage']['largest_block']
    assert len(lb) == 4 and all(x['share'] == pytest.approx(2 / len(group)) for x in lb)   # equal masses: the first block key
    lc = r['leverage']['largest_creator']
    assert lc['creator_id'] == 5 and lc['recorded_share'] == pytest.approx(np.mean(creator >= 0)) and not lc['sign_reversal']
    creator2 = np.where(big, 42, -1)                                                # the only recorded creator holds the effect
    r2 = EV.paired_bootstrap(cand, comp, group, design, creator=creator2)
    assert r2['leverage']['largest_creator']['creator_id'] == 42 and r2['leverage']['largest_creator']['delta'] == pytest.approx(-0.01)
    assert r2['leverage']['largest_creator']['sign_reversal'] and r2['unqualified_national_claim_prevented']
    heavy = np.r_[group, np.full(6, 7)]                                             # make that block the largest
    r3 = EV.paired_bootstrap(np.ones(len(heavy)), np.r_[comp, np.full(6, 6.0)], heavy, design)
    assert all(x['sign_reversal'] and x['delta'] == pytest.approx(-0.01) for x in r3['leverage']['largest_block'])
    assert r3['leverage']['largest_creator'] is None and r3['unqualified_national_claim_prevented']
    none = EV.paired_bootstrap(cand, comp, group, design, creator=np.full(len(group), -1))
    assert none['leverage']['largest_creator']['creator_id'] is None


def test_arrangement_effect(tmp_path):
    store, design, group, cand, comp = boot_world(tmp_path)
    a = pd.DataFrame(dict(capture_id=np.arange(len(group)), group_id=group, s=cand, t=cand))
    b = pd.DataFrame(dict(capture_id=np.arange(len(group)), group_id=group, s=comp, t=cand))
    r = EV.arrangement_effect(a, b, design)
    assert r['reading'] == 'R23' and r['metric'] == 's' and r['delta'] == pytest.approx(np.mean(comp - cand))
    assert r['delta'] == EV.paired_bootstrap(cand, comp, group, design, purpose='paired-bootstrap|arrangement|s')['delta']
    assert EV.arrangement_effect(a, b, design, metric='t')['delta'] == 0.0
    with pytest.raises(StageRefused):
        EV.arrangement_effect(a, b.iloc[::-1].reset_index(drop=True), design)


# ------------------------------------------------------------------------------------------------------------ strata
def test_stratum_table_equals_direct_subsets(world, tmp_path):
    st, sel = world.state, world.sel
    res = EV.view_losses(None, st, sel.source, 'cpu')
    A, views = res['arrays'], sel.views
    pop = {f'{k}__cap': v['cap'] for k, v in res['population']['strata'].items()}
    X, cell, view = dense(sel.batch)
    P = views['capture_id'].nunique()
    undefined = 0
    for by, lev in (('source', views['source_code'].to_numpy()), ('identity_stratum', views['identity_stratum'].to_numpy()),
                    ('support_band', identity.band_of(views['n_usable'].to_numpy(np.int64)))):
        tab = EV.stratum_table(views, A, by, pop)
        assert len(tab) == {'source': 8, 'identity_stratum': 4, 'support_band': 8}[by]
        for k in np.unique(lev):
            m = lev == k
            row = tab[tab['code'] == k].iloc[0]
            caps, _ = EV.capture_losses(views[m], {key: A[key][m] for key in ('t', 's', 'xx', 'd1', 's_eligible')})
            assert row['captures'] == len(caps) and row['views'] == m.sum() and row['capture_share'] == pytest.approx(len(caps) / P)
            assert row['t'] == pytest.approx(caps['t'].mean(), rel=1e-12)
            if np.isfinite(caps['s']).any():
                assert row['s'] == pytest.approx(np.nanmean(caps['s']), rel=1e-12)
            # the level's own-mean denominator: each of its captures has mass 1/P_k, its views of the level share it
            w = EV.stratum_weights(views['capture_id'].to_numpy(), lev, int(lev.max()) + 1)[0]
            wt = np.where(m[view], (w / sel.batch.n_cells)[view], 0.0)
            mu = wt @ X
            D_k = float(wt @ np.sum((X - mu) ** 2, 1))
            assert row['D_eval'] == pytest.approx(D_k, rel=1e-9, abs=1e-13)
            if D_k > 1e-9:
                assert row['R_T'] == pytest.approx(1 - row['t'] / D_k, rel=1e-9)
            else:                                                   # a level with one observation: zero variation, undefined
                assert pd.isna(row['R_T']) and row['t'] >= 0
                undefined += 1
        empty = tab[~tab['code'].isin(np.unique(lev))]
        assert (empty['captures'] == 0).all()                                      # sparse and empty strata stay visible
    w, Pk = EV.stratum_weights(np.array([1, 1, 2, 2, 3]), np.array([0, 1, 0, 0, 1]), 2)
    assert Pk.tolist() == [2, 2] and w.tolist() == [0.5, 0.5, 0.25, 0.25, 0.5]


# ------------------------------------------------------------------------------------------------------------ readers
def test_stream_sources_on_the_synth_world(tmp_path, monkeypatch):
    from .test_moments import synth_pipeline
    S = synth_pipeline(tmp_path, monkeypatch)
    st = S.store
    for name, reader in (('dev', 'subset'), ('selection', 'subset'), ('fit', 'flat'), ('fitA', 'flat'), ('calibration', 'flat')):
        src = EV.stream_source(st, name, batch_views=2)
        assert src.info['reader'] == reader and src.dim == 64
        rows = np.concatenate([b.rows for b in src.batches()])
        assert np.array_equal(rows, src.views['global_index'].to_numpy()) and abs(src.views['omega'].sum() - 1) < 1e-12
        assert sum(float(b.omega.sum()) for b in src.batches()) == pytest.approx(1.0)
        assert len(src.views_sha()) == 64
    a = EV.stream_source(st, 'dev').cache()
    assert a.host is not None and [b.rows.tolist() for b in a.batches()] == [b.rows.tolist() for b in a.batches()]
    m = a.mapped(lambda b: EV.reassign_positions(b)[0])
    assert m.host is not None and np.array_equal(next(m.batches()).rows, next(a.batches()).rows)
    with pytest.raises(StageRefused):                                                # test rows: only after the claims freeze
        EV.stream_source(st, 'test')
    with pytest.raises(StageRefused):
        EV.view_losses(st, None, 'test', 'cpu', stage='development_fit', block='capture_track_test')
