"""Engine invariants of solver_engine_review.md 2.8 on tiny synthetic data (synth_engine.py), plus unit checks of the
loss functions, statistics routes and bookkeeping of the VISUAL engine (model.py after the amendment of 2026-10-02:
T + alpha F_visual; the geographic term is tested in test_joint.py, test_geo_heads.py and test_geo_local.py). CPU always;
CUDA when visible (skipped otherwise).

Run: cd graph_pipeline && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 python -m pytest -x -q explanatory_axes/multilevel/tests/test_model.py
"""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from explanatory_axes.multilevel import model as M
from explanatory_axes.multilevel import synth_engine as SE
from explanatory_axes.multilevel import geo as G
from explanatory_axes.multilevel import schema

torch.set_num_threads(4)
F64 = torch.float64
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='no visible CUDA device'))]


def _ok(r):
    assert r['ok'], {k: v for k, v in r.items() if k not in ('init', 'extra')}


# ------------------------------------------------------------------------------------------------ solver 2.8 invariants
@pytest.mark.parametrize('device', DEVICES)
def test_sparse_vs_dense_loss(device):
    _ok(SE.ka_sparse_dense_loss(device))


@pytest.mark.parametrize('device', DEVICES)
def test_retained_support_normalisation(device):
    _ok(SE.ka_support_normalisation(device))


@pytest.mark.parametrize('device', DEVICES)
def test_token_order_with_and_without_positions(device):
    _ok(SE.ka_token_order(device))


@pytest.mark.parametrize('device', DEVICES)
def test_masked_cell_invariance(device):
    _ok(SE.ka_masked_cells(device))


@pytest.mark.parametrize('device', DEVICES)
def test_schur_vs_dense_and_field_inner_product(device):
    _ok(SE.ka_schur_dense(device))


@pytest.mark.parametrize('device', DEVICES)
def test_fast_gemm_precision(device):
    _ok(SE.ka_fast_gemm(device))


@pytest.mark.parametrize('device', DEVICES)
def test_statistics_identity(device):
    _ok(SE.ka_statistics_identity(device))


@pytest.mark.parametrize('device', DEVICES)
def test_monotonicity_constraints_and_rejection(device):
    _ok(SE.ka_monotonicity(device, passes=20))


@pytest.mark.parametrize('device', DEVICES)
def test_closed_forms_K1_K4(device):
    _ok(SE.ka_closed_forms(device))


@pytest.mark.parametrize('device', DEVICES)
def test_planted_configuration_K5(device):
    _ok(SE.ka_planted(device))


@pytest.mark.parametrize('device', DEVICES)
def test_mask_diagnostics_equal_dense(device):
    _ok(SE.ka_mask_diagnostics(device))


@pytest.mark.parametrize('device', DEVICES)
def test_rotations(device):
    _ok(SE.ka_rotations(device))


@pytest.mark.parametrize('device', DEVICES)
def test_rank_extension_monotone(device):
    _ok(SE.ka_rank_extension(device))


@pytest.mark.parametrize('device', DEVICES)
def test_resume_reproduces_state(device):
    _ok(SE.ka_resume(device))


@pytest.mark.parametrize('device', DEVICES)
def test_zero_geography_inference(device):
    _ok(SE.ka_zero_geography(device))


@pytest.mark.parametrize('device', DEVICES)
def test_no_target_leakage(device):
    _ok(SE.ka_no_target_leakage(device))


def test_known_answer_registry():
    assert set(SE.KNOWN_ANSWERS) >= {'sparse_dense_loss', 'support_normalisation', 'token_order', 'masked_cells',
                                     'schur_dense', 'statistics_identity', 'monotonicity', 'closed_forms', 'planted',
                                     'mask_diagnostics', 'rotations', 'rank_extension', 'resume', 'zero_geography', 'kernel'}
    out = SE.run_known_answers('cpu', names=['sparse_dense_loss', 'kernel'])
    assert set(out) == {'sparse_dense_loss', 'kernel'} and all(r['ok'] for r in out.values())


# ------------------------------------------------------------------------------------------------ unsupported cells
@pytest.mark.parametrize('device', DEVICES)
def test_unsupported_cells(device):
    """Cells never observed in training: pi_c = 0, mu_c = mu there, B_c = 0 there, grid edges at them omitted; the fit stays
    monotone with exact constraints and the statistics identity holds (spec §4.1, §4.2)."""
    dev = torch.device(device)
    allowed = [c for c in range(64) if c not in (0, 1, 8, 9, 37, 63)]
    b = SE.make_batch(21, n_captures=14, allowed=allowed)
    st = SE.make_state([b], H=5, Q=2, device=dev)
    sup = st.pi > 0
    assert int(sup.sum()) == len(allowed)
    assert torch.equal(st.mu_c[~sup], st.mu[None].expand(int((~sup).sum()), -1))
    assert float(st.B[~sup].abs().max()) == 0.0
    L, ne = M.field_laplacian(st.pi)
    e = M.grid_edges()
    bad = torch.tensor([c not in allowed for c in range(64)])
    assert ne == int((~bad[e[:, 0]] & ~bad[e[:, 1]]).sum()) < 112
    st = replace(st, heads=SE.make_bank([b], st.H + st.Q, device=dev))
    parts = SE.split(b, 2)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    stats = M.pass_stats(parts, st, fixed=fx, gemm=F64)
    JB, JD = M.objective(stats, st)['total'], M.objective_direct(parts, st, 'kappa')['total']
    assert abs(float(JB - JD)) < 1e-11
    st2, log, tr = M.run_passes(parts, st, fixed=fx, tracker=M.Convergence(rel=0.0, passes=10 ** 6, max_passes=6), b_iters=3,
                                gemm=F64)
    assert all(r['after'] <= r['before'] for r in log if r['block'] != 'pass' and r.get('accepted'))
    cr = M.constraint_residuals(st2)
    assert max(cr.values()) < 1e-12
    assert float(st2.B[~sup].abs().max()) == 0.0
    assert tr.trace[-1] < tr.trace[0]


# ------------------------------------------------------------------------------------------------ statistics routes
@pytest.mark.parametrize('device', DEVICES)
def test_pass_routes_and_gemm(device):
    """The 64Q-column pooled route and the H-column route give the same Set B; the float32 batch-GEMM pass gives J within
    float32 accuracy of the float64 pass."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    s1 = M.pass_stats(parts, st, fixed=fx, gemm=F64, terms=False, route='pooled')
    s2 = M.pass_stats(parts, st, fixed=fx, gemm=F64, terms=False, route='ybar')
    for k in ('dT', 'Qc', 'Qt', 'sq'):
        assert float((getattr(s1, k) - getattr(s2, k)).abs().max()) < 1e-12, k
    s3 = M.pass_stats(parts, st, fixed=fx, gemm=torch.float32)
    J64, J32 = float(M.objective(s2, st)['total']), float(M.objective(s3, st)['total'])
    assert abs(J64 - J32) / abs(J64) < 1e-5


@pytest.mark.parametrize('device', DEVICES)
def test_geo_weight_is_refused_by_the_visual_pass(device):
    """The kappa-profiled head term is superseded (amendment §1.2): the visual pass takes no geographic weight at all (the
    data weight of F_geo is exactly omega_i delta_i and is joint.py's), so any `geo` is refused, the old tie included."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    M.pass_stats(parts, st, geo=None, fixed=fx, gemm=F64)
    for geo in (lambda tb: tb.omega * (M.KAPPA / tb.n_cells), lambda tb: tb.omega, 1.0):
        with pytest.raises(ValueError, match='superseded'):
            M.pass_stats(parts, st, geo=geo, fixed=fx, gemm=F64)
        with pytest.raises(ValueError, match='superseded'):
            M.run_passes(parts, st, fixed=fx, geo=geo, max_passes=1, gemm=F64)


@pytest.mark.parametrize('device', DEVICES)
def test_alpha0_without_Sb(device):
    """At alpha = 0 the fit needs no S_b: J = T, B and U steps are accepted on F_rest (F up to a W-only constant), and F is
    reported at the pass basis from the pass-point term (spec §4.2 conditional fit)."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev, alpha=0.0)
    fx = M.fixed_dense(parts, st.mu_c)
    Ws, _, _ = M.closed_form_q0(fx.S, None, 0.0, st.H)
    st = replace(st, W=Ws)
    stats = M.pass_stats(parts, st, fixed=fx, gemm=F64)
    o = M.objective(stats, st)
    fxb = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    ob = M.objective(M.pass_stats(parts, st, fixed=fxb, gemm=F64), st)
    assert abs(float(o['F'] - ob['F'])) < 1e-12 and abs(float(o['total'] - o['T'])) == 0.0
    st2, log, tr = M.run_passes(parts, st, fixed=fx, tracker=M.Convergence(rel=0.0, passes=10 ** 6, max_passes=5), gemm=F64)
    assert all(r['after'] <= r['before'] for r in log if r['block'] in ('B', 'U') and r.get('accepted'))
    T, F = tr.series['T'], tr.series['F']                 # J = T is fixed at the PCA basis; the conditional F is fitted
    assert tr.trace == T and max(T) - min(T) <= 1e-14 * T[0] and F[-1] < F[0]
    rises = [r['rise'] for r in log if r['block'] == 'pass' and r['rise'] is not None]
    assert len(rises) == 4 and all(np.isfinite(rises)) and max(rises) <= 1e-12          # F_rest at one W: never NaN
    assert float(SE.principal_cos(st2.W, Ws).min()) > 1 - 1e-12


# ------------------------------------------------------------------------------------------------ evaluation losses
def _dense_view_losses(b, st, theta, sel=None):
    dev = st.device
    tb = M.as_torch(b, dev)
    X = M.dense_tokens(tb, st.D)
    keep = torch.ones(tb.T, dtype=torch.bool, device=dev) if sel is None else sel.to(dev)
    A = M._A_cells(st.B, st.H)
    pred = st.mu_c[tb.tok_cell] + torch.einsum('dh,thk,tk->td', st.W, A[tb.tok_cell], theta[tb.tok_view])
    e = ((X - pred) ** 2).sum(1)
    d1 = ((X - st.mu_c[tb.tok_cell]) ** 2).sum(1)
    cnt = torch.zeros(tb.V, dtype=F64, device=dev).index_add_(0, tb.tok_view[keep],
                                                               torch.ones(int(keep.sum()), dtype=F64, device=dev))
    vs = lambda x: torch.zeros(tb.V, dtype=F64, device=dev).index_add_(0, tb.tok_view[keep], x[keep]) / cnt
    return vs(e), vs(d1), X


@pytest.mark.parametrize('device', DEVICES)
def test_T_losses(device):
    """t_i, d0_i, d1_i and leading-k cuts equal the dense computation (ids §3)."""
    dev = torch.device(device)
    b = SE.make_batch(31, n_captures=12)
    st = SE.make_state([b], H=6, Q=2, device=dev)
    tb = M.as_torch(b, dev)
    out = M.token_T_losses(b, st.W, st.mu_c, mu=st.mu, cuts=[1, 3, 6], gemm=F64)
    X = M.dense_tokens(tb, st.D)
    Xt = X - st.mu_c[tb.tok_cell]
    n = tb.n_cells
    vs = lambda x: torch.zeros(tb.V, *x.shape[1:], dtype=F64, device=dev).index_add_(0, tb.tok_view, x)
    for j, k in enumerate([1, 3, 6]):
        Wk = st.W[:, :k]
        t = ((Xt - Xt @ Wk @ Wk.T) ** 2).sum(1)
        assert float((out['t'][:, j] - vs(t) / n).abs().max()) < 1e-12
    assert float((out['d1'] - vs((Xt ** 2).sum(1)) / n).abs().max()) < 1e-12
    assert float((out['d0'] - vs(((X - st.mu) ** 2).sum(1)) / n).abs().max()) < 1e-12
    full = M.token_T_losses(b, st.W, st.mu_c, gemm=F64)
    assert float((full['t'] - out['t'][:, -1]).abs().max()) < 1e-12
    lo = M.token_T_losses(b, st.W, st.mu_c)          # production float32 projections
    assert float((lo['t'] - full['t']).abs().max()) < 1e-5


@pytest.mark.parametrize('device', DEVICES)
def test_S_task_losses(device):
    """S: theta from the context cells only with shrink 64/|C_i| (R52), loss on the query cells with r = 0; views without a
    task are NaN and ineligible (spec §6; ids §3)."""
    dev = torch.device(device)
    b = SE.make_batch(32, n_captures=12, sizes=[1, 2, 64, 5, 3])
    st = SE.make_state([b], H=5, Q=2, device=dev)
    tb = M.as_torch(b, dev)
    rng = np.random.default_rng(1)
    um = schema.unpack_bits(b.bits)
    qm = np.zeros_like(um)
    for i in range(b.n_views):
        cells = np.flatnonzero(um[i])
        k = max(1, (len(cells) + 2) // 4) if len(cells) >= 2 else 0
        qm[i, rng.choice(cells, size=k, replace=False)] = True
    qbits = schema.pack_bits(qm)
    r = M.S_task_losses(b, st, qbits, gemm=F64)
    inq = torch.as_tensor(qm[b.tok_view, b.tok_cell.astype(int)]).to(dev)
    ctx, vid = M.subset_tokens(tb, ~inq)
    assert float((M.shrink_of('kappa', ctx) - 64.0 / ctx.n_cells).abs().max()) == 0.0
    th_full = torch.zeros(tb.V, st.H + st.Q, dtype=F64, device=dev)
    th_full[vid] = M.view_solve_dense(ctx, st, 'kappa')
    s_ref, s0_ref, _ = _dense_view_losses(b, st, th_full, inq)
    el = r['eligible']
    assert bool((el.cpu() == torch.as_tensor(um.sum(1) >= 2)).all())
    assert float((r['s'][el] - s_ref[el]).abs().max()) < 1e-10
    assert float((r['s0'][el] - s0_ref[el]).abs().max()) < 1e-12
    assert bool(torch.isnan(r['s'][~el]).all())


@pytest.mark.parametrize('device', DEVICES)
def test_G_losses_token_free(device):
    """g_i = d1_i - 2 h_i^T f + f^T M_i f from stored (d1, h, bits) equals the dense loss of the prediction W A_c f; f = 0
    gives d1 (ids §3)."""
    dev = torch.device(device)
    b = SE.make_batch(33, n_captures=12, sizes=[1, 2, 64])
    st = SE.make_state([b], H=5, Q=3, device=dev)
    inp = M.G_inputs(b, st, gemm=F64)
    g = torch.Generator().manual_seed(4)
    f = torch.randn(b.n_views, 8, generator=g, dtype=F64).to(dev)
    ref, d1, _ = _dense_view_losses(b, st, f)
    assert float((M.G_losses(inp, st, f) - ref).abs().max()) < 1e-11
    assert float((M.G_losses(inp, st, torch.zeros_like(f)) - inp['d1']).abs().max()) == 0.0
    pv = M.view_pred_sqerr(b, st, f, gemm=F64)
    assert float((pv['err'] / pv['n'] - ref).abs().max()) < 1e-11


# ------------------------------------------------------------------------------------------------ amended criterion
@pytest.mark.parametrize('device', DEVICES)
def test_objective_direct_amended(device):
    """Token-level J of amendment §1.1: J = T + alpha (F_visual + beta F_geo), F_geo = C[delta_i L_i(f)] + lambda_f ||U||^2
    with L_i(f) = g_i - t_i (the G loss of the view minus its projection loss), delta from the coordinates (one is
    missing: its mass is not reassigned), theta always the visual solve; beta = 0 leaves J visual; an explicit f carries no
    penalty."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev, missing=3)
    geo = None
    for beta in (0.0, 0.1, 10.0):
        sj = replace(st, pen=replace(st.pen, beta=beta))
        d = M.objective_direct(parts, sj, 'kappa', per_view=True)
        geo, mass = 0.0, 0.0
        for p, v in zip(parts, d['views']):
            tb = M.as_torch(p, dev)
            f = M.f_of(tb, sj)
            g = M.G_losses(M.G_inputs(tb, sj, gemm=F64), sj, f)
            t = M.token_T_losses(tb, sj.W, sj.mu_c, gemm=F64)['t']
            delta = M.known_coords(tb).to(F64)
            assert float(((g - t) - v['geo']).abs().max()) < 1e-12
            assert float((v['t'] - t).abs().max()) < 1e-12
            geo = geo + float((tb.omega * delta * (g - t)).sum())
            mass = mass + float((tb.omega * delta).sum())
            assert float((v['theta'] - M.view_solve_dense(tb, sj, 'kappa', None)).abs().max()) == 0.0
        head = float(sj.pen.lambda_f * sj.heads.penalty())
        assert abs(float(d['geo_fit']) - geo) < 1e-12 and abs(float(d['geo_mass']) - mass) < 1e-15 and mass < 1.0
        assert abs(float(d['F_geo']) - (geo + head)) < 1e-12 and float(d['head']) == head
        assert abs(float(d['F']) - float(d['F_visual'] + beta * d['F_geo'])) < 1e-13
        assert abs(float(d['total']) - float(d['T'] + sj.pen.alpha * d['F'])) < 1e-13
        vis = M.objective_direct(parts, sj, 'kappa', f=None)
        assert abs(float(vis['total']) - float(d['T'] + sj.pen.alpha * d['F_visual'])) < 1e-13
        assert float(vis['F_geo']) == 0.0 and float(vis['geo_mass']) == 0.0
    fs = [M.f_of(M.as_torch(p, dev), st) for p in parts]
    e = M.objective_direct(parts, replace(st, pen=replace(st.pen, beta=1.0)), 'kappa', f=fs)
    assert float(e['head']) == 0.0 and abs(float(e['geo_fit']) - geo) < 1e-12


@pytest.mark.parametrize('device', DEVICES)
def test_pass_hook_record(device):
    """PassAccumulator.add(hook=) hands each batch's visual solve to the caller (the route by which joint.py accumulates
    F_geo): [ybar; hq] and the per-token ||x - mu_c||^2 give G_inputs' h and d1, [a; q] is view_solve's theta, s the
    shrink; the hook leaves the statistics unchanged, with or without pass-point terms."""
    dev = torch.device(device)
    b, parts, st = SE._setup(dev)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    ref = M.pass_stats(parts, st, fixed=fx, gemm=F64)
    for terms in (True, False):
        seen = []
        acc = M.PassAccumulator(st, fixed=fx, gemm=F64, terms=terms)
        for p in parts:
            acc.add(p, hook=lambda tb, s, r: seen.append((tb, s, r)))
        got = acc.finalize()
        for k in ('dT', 'Qc', 'Qt', 'sq'):
            assert float((getattr(ref, k) - getattr(got, k)).abs().max()) < 1e-13, k
        assert len(seen) == len(parts)
        for (tb, s, r), p in zip(seen, parts):
            gi = M.G_inputs(p, st, gemm=F64)
            assert float((torch.cat([r['ybar'], r['hq']], 1) - gi['h']).abs().max()) < 1e-13
            assert float((M._vsum(tb, r['xt2']) / r['n'] - gi['d1']).abs().max()) < 1e-13
            assert float((torch.cat([r['a'], r['q']], 1) - M.view_solve(p, st, 'kappa', None, F64)).abs().max()) < 1e-13
            assert torch.equal(s, M.shrink_of('kappa', tb)) and r['P'].shape == (tb.V, st.D)
            assert torch.equal(M.mask_to_bits(r['mask']), tb.bits)


@pytest.mark.parametrize('device', DEVICES)
def test_visual_engine_refuses_beta(device):
    """model.py updates the visual criterion only: at beta > 0 its steps, passes and residuals are refused (a step accepted
    on the visual part would be accepted on another objective, amendment §1.2); objective() and the pass statistics, which
    do not involve beta, are the visual part of the joint criterion."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev, alpha=0.5)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    joint = replace(st, pen=replace(st.pen, beta=0.1))
    stats = M.pass_stats(parts, joint, fixed=fx, gemm=F64)
    for fn in (lambda: M.update_B(joint, stats), lambda: M.update_W(joint, stats), lambda: M.try_step(joint, joint, stats, 'B'),
               lambda: M.run_passes(parts, joint, fixed=fx, gemm=F64), lambda: M.stationarity(joint, stats)):
        with pytest.raises(ValueError, match='beta'):
            fn()
    o, ov = M.objective(stats, joint), M.objective(M.pass_stats(parts, st, fixed=fx, gemm=F64), st)
    assert float(o['total']) == float(ov['total']) and float(o['head']) == 0.0 and float(o['head_fit']) == 0.0
    d = M.objective_direct(parts, joint, 'kappa')
    assert abs(float(o['total']) + 0.5 * 0.1 * float(d['F_geo']) - float(d['total'])) < 1e-12


@pytest.mark.parametrize('device', DEVICES)
def test_mm_fields_is_the_B_step(device):
    """update_B is mm_fields on _B_problem with the visual objective as the accepted value; the caller's value decides
    acceptance (one that rises rejects every proposal and returns the state unchanged)."""
    dev = torch.device(device)
    b, parts, st = SE._setup(dev)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    stats = M.pass_stats(parts, st, fixed=fx, gemm=F64)
    a, oka, a0, a1 = M.update_B(st, stats, iters=7)
    c, okc, c0, c1 = M.mm_fields(st, M._B_problem(st, stats), lambda s: M.objective(stats, s)['total'], iters=7)
    assert oka and okc and torch.equal(a.B, c.B) and (a0, a1) == (c0, c1) and a1 < a0
    calls = []

    def rising(s):
        calls.append(1)
        return float(len(calls))

    e, oke, e0, e1 = M.mm_fields(st, M._B_problem(st, stats), rising, iters=7)
    assert not oke and e is st and e0 == e1 == 1.0 and len(calls) == 2


def test_penalties_beta_and_head_registry(tmp_path):
    """Penalties.beta defaults to 0 (existing constructors keep working) and round-trips through a checkpoint; a state
    dict written before the amendment (no beta) loads with beta = 0; a carried head model is restored by the loader
    registered under its kind (geo.HeadBank when the kind is absent), an unknown kind is refused."""
    assert M.Penalties(0.5, 0.05, 0.1, 0.02, 0.1).beta == 0.0
    assert M.Penalties(alpha=0, lambda_a=0, lambda_q=0, lambda_B=0, lambda_f=0, beta=10.0).beta == 10.0
    b, parts, st = SE._geo_setup(torch.device('cpu'))
    st = replace(st, pen=replace(st.pen, beta=0.1))
    st2, _, _ = M.load_checkpoint(M.save_checkpoint(tmp_path / 'ck.pt', st))
    assert st2.pen.beta == 0.1 and torch.equal(st2.heads.U, st.heads.U) and isinstance(st2.heads, G.HeadBank)
    sd = M.state_dict(st)
    del sd['pen']['beta']
    assert M.state_from_dict(sd).pen.beta == 0.0
    sd['heads'] = dict(kind='no-such-model')
    with pytest.raises(ValueError, match='loader'):
        M.state_from_dict(sd)
    M.register_heads('test-kind', lambda d, dev: 'loaded')
    try:
        assert M.state_from_dict(dict(sd, heads=dict(kind='test-kind'))).heads == 'loaded'
    finally:
        M.HEAD_LOADERS.pop('test-kind')
    assert M.state_from_dict(dict(sd, heads=None)).heads is None



# ------------------------------------------------------------------------------------------------ operators and moments
@pytest.mark.parametrize('device', DEVICES)
def test_data_stats_from_moments(device):
    """S = G_w - sum_c pi_c mu_c mu_c^T and S_tot = G_w - mu mu^T from a moments dict equal the dense token sums (R33);
    accumulate_Sb in float32 GEMMs agrees with float64; the upper-form operator equals the dense one."""
    dev = torch.device(device)
    b = SE.make_batch(41, n_captures=12)
    pi, mu_c, mu = M.token_moments([b], b.dim, dev)
    tb = M.as_torch(b, dev)
    X = M.dense_tokens(tb, b.dim)
    w = (tb.omega / tb.n_cells)[tb.tok_view]
    Gw = X.T @ (w[:, None] * X)
    mom = dict(G=Gw.cpu().numpy(), pi=pi.cpu().numpy(), mu_c=mu_c.cpu().numpy(), mu=mu.cpu().numpy())
    fx = M.data_stats(mom, dev)
    ref = M.fixed_dense([b], mu_c)
    I = torch.eye(b.dim, dtype=F64, device=dev)
    assert float((fx.S.mm(I) - ref.S.to_dense()).abs().max()) < 1e-13
    assert abs(float(fx.trS - ref.trS)) < 1e-13
    Xg = X - mu
    assert float((fx.meta['S_tot'].mm(I) - Xg.T @ (w[:, None] * Xg)).abs().max()) < 1e-13
    up = torch.triu(Gw)
    assert float((M.SymOp(upper=up).mm(I) - Gw).abs().max()) < 1e-14
    Sb64 = M.accumulate_Sb([b], mu_c, 'kappa', 0.05, gemm=F64)
    Sb32 = M.accumulate_Sb([b], mu_c, 'kappa', 0.05, gemm=torch.float32, block=7)
    assert float((Sb64 - Sb32).abs().max()) < 1e-6
    assert float((Sb64 - Sb64.T).abs().max()) < 1e-15


def test_token_moments_capture_mass():
    """Sum omega = sum w = sum pi = 1 and each capture carries 1/P (spec §3; INTERFACES streams and weights)."""
    b = SE.make_batch(42, n_captures=9)
    tb = M.as_torch(b)
    pi, mu_c, mu = M.token_moments([b], b.dim)
    w = (tb.omega / tb.n_cells)[tb.tok_view]
    assert abs(float(tb.omega.sum()) - 1) < 1e-14 and abs(float(w.sum()) - 1) < 1e-14 and abs(float(pi.sum()) - 1) < 1e-14
    cap = torch.zeros(9, dtype=F64).index_add_(0, torch.as_tensor(b.capture), tb.omega)
    assert float((cap - 1.0 / 9).abs().max()) < 1e-15


# ------------------------------------------------------------------------------------------------ bookkeeping
def test_convergence_rule():
    """Registered stall rule: relative improvement below 1e-5 for 3 consecutive passes -> converged; 30 passes -> unconverged."""
    c = M.Convergence()
    assert (c.rel, c.passes, c.max_passes) == (1e-5, 3, 30)
    for v in (10.0, 9.0, 8.99999, 8.99998, 8.99997):
        st = c.update(v)
    assert st == 'converged' and c.streak == 3
    c2 = M.Convergence()
    for k in range(30):
        st = c2.update(10.0 - k)
    assert st == 'unconverged' and len(c2.trace) == 30
    c3 = M.Convergence.from_state_dict(c.state_dict())
    assert c3.trace == c.trace and c3.status == 'converged'


@pytest.mark.parametrize('device', DEVICES)
def test_stationarity_residuals(device):
    """R26: the W residual vanishes at the closed-form optimum and not at a random basis; the B residual falls under MM."""
    dev = torch.device(device)
    b = SE.make_batch(12, n_captures=16)
    st = SE.make_state([b], H=4, Q=2, pen=M.Penalties(0.5, 0.05, 0.1, 0.01, 0.0), device=dev)
    fx = M.fixed_dense([b], st.mu_c, 'kappa', 0.05, gemm=F64)
    st0 = replace(st, B=torch.zeros(64, 4, 0, dtype=F64, device=dev))
    Ws, _, _ = M.closed_form_q0(fx.S, fx.Sb, 0.5, 4)
    s0 = M.pass_stats([b], replace(st0, W=Ws), fixed=fx, gemm=F64)
    assert M.stationarity(replace(st0, W=Ws), s0)['W'] < 1e-12
    assert M.stationarity(st0, M.pass_stats([b], st0, fixed=fx, gemm=F64))['W'] > 1e-3
    stats = M.pass_stats([b], st, fixed=fx, gemm=F64)
    r0 = M.stationarity(st, stats)['B']
    st2, ok, j0, j1 = M.update_B(st, stats, iters=1500)
    assert ok and j1 <= j0 and M.stationarity(st2, stats)['B'] < 1e-2 * r0
    st3, ok3, j3, j4 = M.update_B(st2, stats, iters=10 ** 6, rel_stop=1e-13)
    assert j4 <= j1 and M.stationarity(st3, stats)['B'] < 1e-4 * r0


@pytest.mark.parametrize('device', DEVICES)
def test_init_B_deterministic(device):
    """B initialisation is a function of the recorded seed; receipts carry seed, iterations and Ritz values; constraints
    hold; requesting fewer columns than present is a no-op."""
    dev = torch.device(device)
    b = SE.make_batch(51, n_captures=12)
    st = SE.make_state([b], H=5, Q=0, device=dev)
    a, ra = M.init_B([b], st, 'kappa', 3, seed=4, iters=8)
    c, rc = M.init_B([b], st, 'kappa', 3, seed=4, iters=8)
    assert torch.equal(a.B, c.B) and ra['seed'] == 4 and ra['iterations'] >= 1 and len(ra['ritz']) == 3 + 8
    assert max(M.constraint_residuals(a).values()) < 1e-12 and a.Q == 3
    e, re_ = M.init_B([b], a, 'kappa', 3)
    assert e is a and re_['added'] == 0
    f_, rf = M.init_B([b], a, 'kappa', 5, seed=1, iters=8)
    assert f_.Q == 5 and torch.equal(f_.B[:, :, :3], a.B) and max(M.constraint_residuals(f_).values()) < 1e-12


def test_constrain_fields_drops_rank_deficient():
    """Proposed columns that vanish after centring (a constant field) or repeat an existing column are dropped and counted,
    never padded (spec §4.1)."""
    pi = torch.full((64,), 1.0 / 64, dtype=F64)
    g = torch.Generator().manual_seed(1)
    F = torch.randn(64, 4, 3, generator=g, dtype=F64)
    F[:, :, 1] = torch.randn(1, 4, generator=g, dtype=F64)          # constant over cells -> removed by centring
    F[:, :, 2] = F[:, :, 0] * 2.0                                   # duplicate of column 0
    B, rec = M.constrain_fields(F, pi)
    assert rec['kept'] == [0] and rec['dropped'] == [1, 2] and B.shape[2] == 1
    st = M.State(torch.eye(4, dtype=F64), B, torch.zeros(64, 4, dtype=F64), torch.zeros(4, dtype=F64), pi,
                 M.Penalties(0, 0, 0, 0, 0))
    assert max(M.constraint_residuals(st).values()) < 1e-14


def test_bits_roundtrip_and_subset():
    """uint64 footprints <-> masks (bit 63 included); a token subset recomputes |E_i| and bits."""
    rng = np.random.default_rng(3)
    m = rng.random((7, 64)) < 0.5
    m[0] = True
    m[1, 63] = True
    bits = schema.pack_bits(m)
    mask = M.bits_to_mask(bits)
    assert np.array_equal(mask.numpy().astype(bool), m)
    assert np.array_equal(M.mask_to_bits(mask).numpy().view(np.uint64), bits)
    b = SE.make_batch(52, n_captures=6)
    tb = M.as_torch(b)
    keep = tb.tok_cell % 2 == 0
    sub, vid = M.subset_tokens(tb, keep)
    assert torch.equal(sub.n_cells, torch.bincount(tb.tok_view[keep], minlength=tb.V)[vid].to(F64))
    assert torch.equal(M.token_mask(sub), M.bits_to_mask(sub.bits))
    assert torch.equal(M.dense_tokens(sub, b.dim), M.dense_tokens(tb, b.dim)[keep])


@pytest.mark.parametrize('device', DEVICES)
def test_alpha1_identity(device):
    """a1: at alpha = 1 the projection error plus the in-basis scene residual is exactly the full-atom scene reconstruction
    error A[||x~ - W A_c theta||^2] (W orthonormal), per token."""
    dev = torch.device(device)
    b = SE.make_batch(71, n_captures=10)
    st = SE.make_state([b], H=5, Q=2, pen=M.Penalties(1.0, 0.05, 0.1, 0.0, 0.0), device=dev)
    tb = M.as_torch(b, dev)
    th = M.view_solve(tb, st, 'kappa', None, F64)
    Xt = M.dense_tokens(tb, st.D) - st.mu_c[tb.tok_cell]
    pred = torch.einsum('dh,thk,tk->td', st.W, M._A_cells(st.B, st.H)[tb.tok_cell], th[tb.tok_view])
    y = Xt @ st.W
    full = ((Xt - pred) ** 2).sum(1)
    split = ((Xt - y @ st.W.T) ** 2).sum(1) + ((y - torch.einsum('thk,tk->th', M._A_cells(st.B, st.H)[tb.tok_cell],
                                                                  th[tb.tok_view])) ** 2).sum(1)
    assert float((full - split).abs().max()) < 1e-12


@pytest.mark.parametrize('device', DEVICES)
def test_truncated_scene_losses(device):
    """Truncated scene reconstructions in frozen order equal the token-level losses of theta_k = m + V_k z_k; k = all axes
    reproduces theta's own loss (spec §8)."""
    dev = torch.device(device)
    b = SE.make_batch(72, n_captures=12)
    st = SE.make_state([b], H=5, Q=2, device=dev)
    tb = M.as_torch(b, dev)
    th = M.view_solve(tb, st, 'kappa', None, F64)
    V, d, m = M.scene_rotation(th, tb.omega, st)
    inp = M.G_inputs(tb, st, gemm=F64)
    ks = [0, 1, 3, 7]
    L = M.truncated_scene_losses(inp, st, th, V, m, ks)
    z = M.scene_scores(th, V, m)
    for j, k in enumerate(ks):
        r = M.view_pred_sqerr(tb, st, m + z[:, :k] @ V[:, :k].T, gemm=F64)
        assert float((L[:, j] - r['err'] / r['n']).abs().max()) < 1e-11
    r = M.view_pred_sqerr(tb, st, th, gemm=F64)
    assert float((L[:, -1] - r['err'] / r['n']).abs().max()) < 1e-11


def test_archive_torchbatch_accepted():
    """as_torch accepts archive.to_torch's TorchBatch (same fields; its token-of-nonzero map is reused)."""
    archive = pytest.importorskip('explanatory_axes.multilevel.archive')
    b = SE.make_batch(73, n_captures=5)
    tb = archive.to_torch(b, 'cpu')
    mine = M.as_torch(tb)
    assert torch.equal(mine.nz_tok(), M.as_torch(b).nz_tok())
    st = SE.make_state([b], H=4, Q=2)
    assert torch.equal(M.view_solve(tb, st, 'kappa', None, F64), M.view_solve(b, st, 'kappa', None, F64))


@pytest.mark.parametrize('device', DEVICES)
def test_scene_moments_streaming(device):
    """Streaming SceneMoments over batches (with a checkpoint in between) equals scene_rotation on the concatenated theta."""
    dev = torch.device(device)
    b = SE.make_batch(74, n_captures=16)
    st = SE.make_state([b], H=5, Q=2, device=dev)
    parts = SE.split(b, 3)
    ths = [M.view_solve(p, st, 'kappa', None, F64) for p in parts]
    oms = [torch.as_tensor(p.omega, dtype=F64, device=dev) for p in parts]
    V, d, m = M.scene_rotation(torch.cat(ths), torch.cat(oms), st)
    sm = M.SceneMoments().add(ths[0], oms[0])
    sm = M.SceneMoments().load_state_dict(sm.state_dict(), dev)
    for t, o in zip(ths[1:], oms[1:]):
        sm.add(t, o)
    V2, d2, m2 = sm.finalize(st)
    assert float((d - d2).abs().max()) < 1e-13 and float((m - m2).abs().max()) < 1e-13
    assert float((V - V2).abs().max()) < 1e-9


def test_extrapolated_cells():
    """Usable cells at positions never observed in training are counted per view."""
    pi = torch.full((64,), 1.0 / 60, dtype=F64)
    pi[[0, 9, 33, 63]] = 0.0
    m = np.zeros((3, 64), bool)
    m[0, [0, 1, 2]] = True
    m[1, [63, 9, 33, 5]] = True
    m[2, 10:20] = True
    assert M.extrapolated_cells(schema.pack_bits(m), pi).tolist() == [1, 3, 0]


def _real_batches():
    from explanatory_axes.multilevel import config as C
    if not (C.INPUTS['archive'] / 'complete.json').exists():
        pytest.skip('flat archive not mounted')
    A = pytest.importorskip('explanatory_axes.multilevel.archive')
    import pandas as pd
    flat = A.open_flat(check_pointers=False)
    rows = np.concatenate([np.arange(int(flat.row_start[j]), int(flat.row_start[j]) + 400, 7)[:40] for j in (0, 1000)])
    usable = np.asarray(flat.primary_bits[rows]) & ~np.asarray(flat.invalid_bits[rows])
    keep = schema.popcount64(usable) > 0
    rows, usable = rows[keep], usable[keep]
    views = pd.DataFrame(dict(global_index=rows, usable_bits=usable.astype(np.uint64), omega=np.full(len(rows), 1.0 / len(rows)),
                              capture_id=np.arange(len(rows))))
    raw = list(A.flat_batches(flat, views, None, 1000))[0]
    amap = np.full(32768, -1, np.int32)
    act = np.unique(raw.idx)
    amap[act] = np.arange(len(act), dtype=np.int32)
    return list(A.flat_batches(flat, views, None, 16, atom_map=amap))


def test_real_tokens_identities():
    """Real archive tokens (two parts, about 80 rows, atoms compacted to those present): unit norms, Schur = dense, Set B =
    direct J (float64 and float32 GEMMs), T losses = dense, mask diagnostics = dense, monotone passes with exact
    constraints, K1 closed form = direct J."""
    batches = _real_batches()
    D = batches[0].dim
    tb = M.as_torch(batches[0])
    X = M.dense_tokens(tb, D)
    assert float(((X ** 2).sum(1) - 1).abs().max()) < 5e-7
    st = SE.make_state(batches, H=8, Q=3, pen=M.Penalties(0.5, 0.01, 0.01, 0.01, 0.0))
    fx = M.fixed_dense(batches, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    for b in batches:
        assert float((M.view_solve(b, st, 'kappa', None, F64) - M.view_solve_dense(b, st, 'kappa')).abs().max()) < 1e-12
    JD = float(M.objective_direct(batches, st, 'kappa')['total'])
    assert abs(float(M.objective(M.pass_stats(batches, st, fixed=fx, gemm=F64), st)['total']) - JD) / JD < 1e-12
    assert abs(float(M.objective(M.pass_stats(batches, st, fixed=fx), st)['total']) - JD) / JD < 1e-6
    t = M.token_T_losses(tb, st.W, st.mu_c, gemm=F64)
    Xt = X - st.mu_c[tb.tok_cell]
    ref = torch.zeros(tb.V, dtype=F64).index_add_(0, tb.tok_view, ((Xt - Xt @ st.W @ st.W.T) ** 2).sum(1)) / tb.n_cells
    assert float((t['t'] - ref).abs().max()) < 1e-12
    d, dr = M.mask_diagnostics(tb.bits, st), SE.dense_diagnostics(tb.bits, st, 'kappa')
    for k in ('cond', 'leverage', 'axis_leverage', 'energy', 'ref_share', 'unidentified'):
        assert float((d[k] - dr[k]).abs().max() / dr[k].abs().max().clamp(min=1)) < 1e-9, k
    st2, log, tr = M.run_passes(batches, st, fixed=fx, tracker=M.Convergence(rel=0.0, passes=10 ** 6, max_passes=4), b_iters=20,
                                gemm=F64)
    assert all(r['after'] <= r['before'] for r in log if r['block'] != 'pass' and r.get('accepted'))
    assert tr.trace[-1] < tr.trace[0] and max(M.constraint_residuals(st2).values()) < 1e-12
    Ws, Js, _ = M.closed_form_q0(fx.S, fx.Sb, 0.5, 8)
    J0 = M.objective_direct(batches, replace(st, W=Ws, B=torch.zeros(64, 8, 0, dtype=F64)), 'kappa')['total']
    assert abs(float(J0 - Js)) < 1e-12


# ------------------------------------------------------------------------------------------------ review fixes (2026-10-02)
def _moments_of(parts, dev):
    """A moments dict (moments.load_moments keys) of a stream from its tokens: the shape data_stats reads in production."""
    pi, mu_c, mu = M.token_moments(parts, parts[0].dim, dev)
    D = parts[0].dim
    Gw = torch.zeros(D, D, dtype=F64, device=dev)
    fp = M.stream_fingerprint()
    for p in parts:
        tb = M.as_torch(p, dev)
        M.fingerprint_add(fp, tb)
        X = M.dense_tokens(tb, D)
        Gw += X.T @ (((tb.omega / tb.n_cells)[tb.tok_view])[:, None] * X)
    return dict(G=Gw, pi=pi, mu_c=mu_c, mu=mu, n_views=fp['views'], n_tokens=fp['tokens'], nnz=fp['nnz'], trace=fp['sq'])


@pytest.mark.parametrize('device', DEVICES)
def test_fixed_arrays_bound_to_stream_and_shrink(device):
    """S, tr S and S_b are bound to the stream, its means, the shrink rule and lambda_a (review finding: only lambda_a was
    checked, so a kappa = 1 pass on a kappa S_b, or a pass over another stream, gave a wrong J on which steps were accepted).
    Production-shaped fixed arrays (data_stats from a moments dict, S_b by accumulate_Sb) pass on their own stream and are
    refused for another shrink, lambda_a, stream or set of means; a bare S_b is checked by the data check at the pass basis."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev, alpha=0.5)
    mom = _moments_of(parts, dev)
    Sb = M.accumulate_Sb(parts, st.mu_c, 'kappa', st.pen.lambda_a)
    fx = M.data_stats(mom, dev, Sb=Sb, lambda_a=st.pen.lambda_a)
    assert fx.shrink == 'kappa' and fx.lambda_a == st.pen.lambda_a and fx.Sb_stream['views'] == fx.stream['views']
    stats = M.pass_stats(parts, st, fixed=fx)
    JD = float(M.objective_direct(parts, st, 'kappa')['total'])
    assert abs(float(M.objective(stats, st)['total']) - JD) / JD < 1e-6
    ch = stats.meta['checks']
    assert ch['Sb_rel'] < 1e-6 and ch['Sb_tol'] == M.SB_RTOL['float32'] and stats.meta['fingerprint']['views'] == b.n_views
    with pytest.raises(ValueError, match='shrink'):                                           # the kappa = 1 sensitivity
        M.pass_stats(parts, st, shrink=1.0, fixed=fx)
    with pytest.raises(ValueError, match='lambda_a'):
        M.pass_stats(parts, replace(st, pen=replace(st.pen, lambda_a=0.07)), fixed=fx)
    with pytest.raises(ValueError, match='stream'):                                          # another stream
        M.pass_stats([SE.make_batch(77, n_captures=16)], st, fixed=fx)
    with pytest.raises(ValueError, match='stream'):                                          # one part of the stream
        M.pass_stats(parts[:1], st, fixed=fx)
    with pytest.raises(ValueError, match='stream'):                                          # other means (tr S differs)
        M.pass_stats(parts, replace(st, mu_c=st.mu_c + 0.01), fixed=fx)
    with pytest.raises(ValueError):                                                          # data_stats: record vs argument
        M.data_stats(mom, dev, Sb=Sb, lambda_a=0.5)
    with pytest.raises(ValueError):
        M.data_stats(mom, dev, Sb=Sb, shrink=1.0)
    with pytest.raises(ValueError):                                                          # bare S_b needs its rule
        M.data_stats(mom, dev, Sb=Sb.clone(), lambda_a=st.pen.lambda_a)
    with pytest.raises(ValueError):                                                          # S_b of another stream
        M.data_stats(mom, dev, Sb=M.accumulate_Sb(parts[:1], st.mu_c, 'kappa', st.pen.lambda_a), lambda_a=st.pen.lambda_a)
    bare = M.data_stats(mom, dev, Sb=M.accumulate_Sb(parts, st.mu_c, 1.0, st.pen.lambda_a).clone(),
                        lambda_a=st.pen.lambda_a, shrink='kappa')                             # mislabelled bare S_b
    with pytest.raises(ValueError, match='S_b disagrees'):
        M.pass_stats(parts, st, fixed=bare)
    s1 = M.data_stats(mom, dev, Sb=M.accumulate_Sb(parts, st.mu_c, 1.0, st.pen.lambda_a), lambda_a=st.pen.lambda_a)
    o1 = M.objective(M.pass_stats(parts, st, shrink=1.0, fixed=s1, gemm=F64), st)           # the matching rule is exact
    assert abs(float(o1['total']) - float(M.objective_direct(parts, st, 1.0)['total'])) < 1e-6


@pytest.mark.parametrize('device', DEVICES)
def test_heads_need_coordinates(device):
    """A carried head model is read only by f_of and objective_direct, and only with coordinates: a batch delivered without
    them is refused there (R55's zero geographic term is a per-capture rule for non-finite coordinates, never a batch
    default). The visual computations never read coordinates: they accept such batches and give the same numbers."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev, alpha=0.5, missing=2)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    none = [schema.ViewBatch(**{**p.__dict__, 'coords': None}) for p in parts]
    tb = M.as_torch(none[0], dev)
    for fn in (lambda: M.f_of(tb, st), lambda: M.objective_direct(none, st, 'kappa'), lambda: st.heads.f(None),
               lambda: st.heads.phi(None)):
        with pytest.raises(ValueError, match='coordinates'):
            fn()
    assert not bool(M.known_coords(tb).any()) and int((~M.known_coords(M.as_torch(b, dev))).sum()) >= 1
    s1, s2 = M.pass_stats(parts, st, fixed=fx, gemm=F64), M.pass_stats(none, st, fixed=fx, gemm=F64)
    for k in ('dT', 'Qc', 'Qt', 'sq'):
        assert float((getattr(s1, k) - getattr(s2, k)).abs().max()) < 1e-13, k
    assert abs(float(M.objective_direct(none, st, 'kappa', f=None)['total']) - float(M.objective(s1, st)['total'])) < 1e-12
    grown, rec = M.init_B(none, st, 'kappa', st.Q + 1, iters=2)           # the visual residual needs no coordinates
    assert grown.Q == st.Q + 1 and grown.heads.width == st.heads.width + 1


@pytest.mark.parametrize('device', DEVICES)
def test_scene_sign_rule_needs_state(device):
    """The registered scene sign rule (largest absolute field loading positive) needs W and B: without the state the call is
    refused (review finding: the coefficient fallback flipped 45 of 84 axes), with it the rule holds on every axis."""
    dev = torch.device(device)
    b = SE.make_batch(100, n_captures=16)
    st = SE.make_state([b], H=5, Q=2, seed=3, device=dev)
    tb = M.as_torch(b, dev)
    th = M.view_solve(tb, st, 'kappa', None, F64)
    with pytest.raises(TypeError):
        M.scene_rotation(th, tb.omega)
    with pytest.raises(ValueError, match='state'):
        M.scene_rotation(th, tb.omega, None)
    with pytest.raises(ValueError, match='state'):
        M.SceneMoments().add(th, tb.omega).finalize(None)
    V, d, m = M.scene_rotation(th, tb.omega, st)
    F = M.axis_fields(st, V).permute(2, 0, 1).reshape(V.shape[1], -1)
    assert bool((F[torch.arange(V.shape[1]), F.abs().argmax(1)] > 0).all())


@pytest.mark.parametrize('device', DEVICES)
def test_stationarity_needs_Sb_at_joint_alpha(device):
    """At alpha > 0 the W residual needs S_b (it would leave out alpha S_b W and alpha N_q): refused, as the W step is; the B
    residual needs no S_b."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev, alpha=0.5)
    stats = M.pass_stats(parts, st, fixed=M.fixed_dense(parts, st.mu_c), gemm=F64)
    with pytest.raises(ValueError, match='S_b'):
        M.stationarity(st, stats)
    assert set(M.stationarity(st, stats, ('B',))) == {'B'}
    full = M.stationarity(st, M.pass_stats(parts, st, fixed=M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a,
                                                                          gemm=F64), gemm=F64))
    assert full['W'] > 0 and full['B'] > 0


def test_batch_contract():
    """Tokens at masked cells, duplicated cells and wrong counts are refused at conversion (check_batch)."""
    b = SE.make_batch(5, n_captures=6)
    i = 2
    cells = np.flatnonzero(schema.unpack_bits(b.bits[i:i + 1])[0])
    assert len(cells) >= 2
    t = np.flatnonzero(b.tok_view == i)
    dup = b.tok_cell.copy()
    dup[t[1]] = dup[t[0]]                                                        # two tokens at one cell
    for bad in (schema.ViewBatch(**{**b.__dict__, 'tok_cell': dup}),
                schema.ViewBatch(**{**b.__dict__, 'n_cells': b.n_cells + np.int16(1)})):
        with pytest.raises(ValueError):
            M.as_torch(bad)
    assert M.check_batch(M.as_torch(b)) is not None


@pytest.mark.parametrize('device', DEVICES)
def test_pass_log_rows(device):
    """Each pass row persists every objective term (spec §4.2), the stationarity residuals (R26) and the consistency checks;
    scene + ridge + field + head = F at the pass state; rises are finite at alpha = 0 from a random start (review: NaN)."""
    dev = torch.device(device)
    for alpha in (0.5, 0.0):
        b, parts, st = SE._geo_setup(dev, alpha=alpha)
        fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64) if alpha else M.fixed_dense(parts, st.mu_c)
        st2, log, tr = M.run_passes(parts, st, fixed=fx, tracker=M.Convergence(rel=0.0, passes=10 ** 6, max_passes=4),
                                    b_iters=5, gemm=F64)
        rows = [r for r in log if r['block'] == 'pass']
        assert len(rows) == 4
        for r in rows:
            assert {'T', 'F', 'F_rest', 'scene', 'ridge', 'field', 'head', 'scene_ridge', 'linear', 'quadB', 'head_fit',
                    'ridge_q', 'stationarity', 'checks', 'check'} <= set(r)
            assert abs(r['scene'] + r['ridge'] + r['field'] + r['head'] - r['F']) <= 1e-12 * max(1.0, abs(r['F']))
            assert set(r['stationarity']) == {'W', 'B'} and all(np.isfinite(list(r['stationarity'].values())))
        rises = [r['rise'] for r in rows[1:]]
        assert all(np.isfinite(rises)) and max(rises) <= 1e-12


@pytest.mark.parametrize('device', DEVICES)
def test_objective_keys(device):
    """objective() carries every key INTERFACES pins: scene and ridge are the pass-point terms at the pass state and NaN
    away from it (with a profiled only their sum is defined)."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    stats = M.pass_stats(parts, st, fixed=fx, gemm=F64)
    o = M.objective(stats, st)
    assert {'total', 'T', 'scene', 'ridge', 'field', 'head'} <= set(o)
    pt = M.pass_terms(stats, st)
    assert float(o['scene']) == float(pt['scene']) and float(o['ridge']) == float(pt['ridge'])
    assert abs(float(o['scene'] + o['ridge'] - o['scene_ridge'])) < 1e-12
    st2, ok, _, _ = M.update_B(st, stats, iters=3)
    o2 = M.objective(stats, st2)
    assert ok and math.isnan(float(o2['scene'])) and math.isnan(float(o2['ridge'])) and math.isfinite(float(o2['total']))


def test_stall_rule_rises_and_series():
    """A rise beyond RISE_TOL breaks the streak (alpha = 0: F rises while W moves); roundoff rises do not; every tracked
    series must stall; the trace is the first series; rises are recorded; state round-trips."""
    c = M.Convergence()
    for v in (dict(T=1.0, F=0.5), dict(T=1.0, F=0.51), dict(T=1.0, F=0.52), dict(T=1.0, F=0.53), dict(T=1.0, F=0.54)):
        st = c.update(v)
    assert st == 'running' and c.streak == 0 and len(c.rises) == 4 and c.trace == [1.0] * 5
    c2 = M.Convergence()
    for v in (dict(T=1.0, F=0.5), dict(T=1.0, F=0.5 * (1 + 3e-16)), dict(T=1.0, F=0.5), dict(T=1.0, F=0.5)):
        st = c2.update(v)
    assert st == 'converged' and c2.rises == []
    c3 = M.Convergence()
    for v in (dict(T=1.0, F=0.5), dict(T=0.99, F=0.5), dict(T=0.98, F=0.5), dict(T=0.97, F=0.5)):
        st = c3.update(v)
    assert st == 'running' and c3.streak == 0                       # T still improving by 1 %
    c4 = M.Convergence.from_state_dict(c.state_dict())
    assert c4.series == c.series and c4.rises == c.rises and c4.rise_tol == M.RISE_TOL
    with pytest.raises(ValueError):
        c4.update(1.0)


def test_alpha0_no_false_convergence():
    """Review finding (seeds 8-10): at alpha = 0 from a non-PCA start the stall rule on F alone declared convergence while
    J = T was 1-2 % above its optimum. Tracking T and F together, no trial is declared converged away from the optimum."""
    for seed in (8, 9, 10):
        b, parts, st = SE._geo_setup(torch.device('cpu'), alpha=0.0, seed=seed)
        fx = M.fixed_dense(parts, st.mu_c)
        _, Js, _ = M.closed_form_q0(fx.S, None, 0.0, st.H)
        st2, log, tr = M.run_passes(parts, st, fixed=fx, gemm=F64)
        T_end = float(fx.trS - (st2.W * fx.S.mm(st2.W)).sum())
        gap = (T_end - float(Js)) / float(Js)
        assert tr.status != 'converged' or gap < 1e-4, (seed, tr.status, gap)


def test_checkpoint_plain_values(tmp_path):
    """Numpy batch keys and numpy values in `extra` are converted at save time and the checkpoint loads weights-only; an
    object a weights-only load cannot restore is refused when saving, not at resume, and no file is left behind."""
    b, parts, st = SE._geo_setup(torch.device('cpu'), n_parts=3)
    fixed = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    acc = M.PassAccumulator(st, fixed=fixed, gemm=F64)
    acc.add(parts[0], key=np.int64(163))
    extra = dict(J_trace=[np.float64(1.0), 0.5], seed=np.int32(4), arr=np.arange(3), name=np.str_('dev'),
                 pen=M.Penalties(np.float64(0.5), 0.05, 0.1, 0.02, 0.1).__dict__)
    p = M.save_checkpoint(tmp_path / 'ck.pt', replace(st, pen=M.Penalties(np.float64(0.5), 0.05, 0.1, 0.02, 0.1)), acc, extra)
    st2, accsd, ex = M.load_checkpoint(p)
    assert accsd['keys'] == [163] and ex['J_trace'] == [1.0, 0.5] and ex['seed'] == 4 and ex['name'] == 'dev'
    assert torch.equal(ex['arr'], torch.arange(3)) and st2.pen.alpha == 0.5
    with pytest.raises(TypeError):
        M.save_checkpoint(tmp_path / 'bad.pt', st, None, dict(obj=object()))
    with pytest.raises(TypeError):
        acc.add(parts[1], key=object())
    assert not (tmp_path / 'bad.pt').exists() and not (tmp_path / 'bad.pt.tmp').exists()


def test_T_cuts_bounds():
    """H-cut 0 is the no-basis loss d1; cuts outside [0, H] are refused (review: 0 returned the full-H loss)."""
    b = SE.make_batch(31, n_captures=12)
    st = SE.make_state([b], H=6, Q=2)
    out = M.token_T_losses(b, st.W, st.mu_c, cuts=[0, 3, 6], gemm=F64)
    assert float((out['t'][:, 0] - out['d1']).abs().max()) < 1e-15
    full = M.token_T_losses(b, st.W, st.mu_c, gemm=F64)
    assert float((out['t'][:, 2] - full['t']).abs().max()) < 1e-12
    for bad in ([7], [-1]):
        with pytest.raises(ValueError):
            M.token_T_losses(b, st.W, st.mu_c, cuts=bad)


def test_multi_pass_batch_sources():
    """Computations that pass over the data more than once refuse one-shot iterators (review: fixed_dense returned a zero
    S_b from a generator) and accept callables; single-pass ones accept both."""
    b, parts, st = SE._geo_setup(torch.device('cpu'))
    gen = lambda: (p for p in parts)
    for fn in (lambda src: M.fixed_dense(src, st.mu_c, 'kappa', 0.05),
               lambda src: M.run_passes(src, st, fixed=M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64),
                                        max_passes=1, gemm=F64),
               lambda src: M.init_B(src, replace(st, B=st.B[:, :, :0], heads=st.heads.with_U(st.heads.U[:, :st.H])),
                                    'kappa', 2, iters=2),
               lambda src: M.setA_stats(src, st)):
        with pytest.raises(TypeError):
            fn(gen())
        fn(gen)                                                     # a callable gives a fresh iterator per pass
    ref = M.fixed_dense(parts, st.mu_c, 'kappa', 0.05, gemm=F64)
    viaf = M.fixed_dense(gen, st.mu_c, 'kappa', 0.05, gemm=F64)
    assert float((ref.Sb.to_dense() - viaf.Sb.to_dense()).abs().max()) == 0.0
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    for fn in (lambda src: M.pass_stats(src, st, fixed=fx, gemm=F64), lambda src: M.objective_direct(src, st),
               lambda src: M.token_moments(src, b.dim), lambda src: M.accumulate_Sb(src, st.mu_c, 'kappa', 0.05)):
        fn(gen())
        fn(gen)




def test_mask_diagnostics_chunked():
    """Chunk boundaries and the width-sized chunk rule leave the mask diagnostics unchanged."""
    b = SE.make_batch(13, n_captures=14, sizes=[1, 2, 3, 64, 5, 1, 4])
    st = SE.make_state([b], H=5, Q=3)
    tb = M.as_torch(b)
    a, c = M.mask_diagnostics(tb.bits, st), M.mask_diagnostics(tb.bits, st, chunk=2)
    for k in ('cond', 'leverage', 'axis_leverage', 'energy', 'ref_share', 'unidentified', 'rank'):
        assert float((a[k].to(F64) - c[k].to(F64)).abs().max()) < 1e-13, k


@pytest.mark.parametrize('device', DEVICES)
def test_residual_operator_equals_dense(device):
    """(K Om)_c of init_B's residual-field operator by the GEMM contraction equals the dense sum
    sum_i (omega_i/n_i) rho_ic <rho_i, Om> with rho_ic = y_ic - a_i - B_c q_i on E_i (solver 2.5)."""
    dev = torch.device(device)
    b = SE.make_batch(81, n_captures=10)
    st = SE.make_state([b], H=5, Q=2, device=dev)
    g = torch.Generator().manual_seed(2)
    Om = torch.randn(64, 5, 4, generator=g, dtype=F64).to(dev)
    got = M._residual_apply([b], st, 'kappa', Om, None, F64)
    tb = M.as_torch(b, dev)
    th = M.view_solve(tb, st, 'kappa', None, F64)
    y = (M.dense_tokens(tb, st.D) - st.mu_c[tb.tok_cell]) @ st.W
    rho = y - th[tb.tok_view, :5] - torch.einsum('thq,tq->th', st.B[tb.tok_cell], th[tb.tok_view, 5:])
    t = torch.zeros(tb.V, 4, dtype=F64, device=dev).index_add_(0, tb.tok_view, torch.einsum('th,thk->tk', rho, Om[tb.tok_cell]))
    w = (tb.omega / tb.n_cells)[tb.tok_view]
    ref = torch.zeros(64, 5, 4, dtype=F64, device=dev).index_put_((tb.tok_cell,), w[:, None, None] * rho[:, :, None] *
                                                                   t[tb.tok_view][:, None, :], accumulate=True)
    assert float((got - ref).abs().max()) < 1e-13


@pytest.mark.parametrize('device', DEVICES)
def test_dense_algebra(device):
    """to_dense of every operator form equals the dense matrix (no identity GEMM); rows() and add_to() agree; eigh_top equals
    the leading pairs of a full eigendecomposition; the closed form and the rank extension match full-eigh references."""
    dev = torch.device(device)
    g = torch.Generator().manual_seed(5)
    D = 40
    A = torch.randn(D, 7, generator=g, dtype=F64)
    Gw = (A @ A.T + 0.1 * torch.eye(D, dtype=F64)).to(dev)
    L = torch.randn(3, D, generator=g, dtype=F64).to(dev) * 0.1
    c = torch.rand(3, generator=g, dtype=F64).to(dev)
    ref = Gw - L.T @ (c[:, None] * L)
    for op in (M.SymOp(dense=Gw, low=(L, c)), M.SymOp(upper=torch.triu(Gw), low=(L, c)),
               M.SymOp(fn=lambda X: Gw @ X, low=(L, c), dim=D)):
        assert float((op.to_dense(dev) - ref).abs().max()) < 1e-13
        assert float((op.to_dense('cpu', copy=True).to(dev) - ref).abs().max()) < 1e-13
        assert float((op.rows(5, 17) - ref[5:17]).abs().max()) < 1e-13
    plain = M.SymOp(dense=Gw)
    assert plain.to_dense() is Gw and plain.to_dense(copy=True) is not Gw
    w, V = M.eigh_top(ref.to('cpu').clone(), 6)
    wf, Vf = torch.linalg.eigh(ref.to('cpu'))
    assert float((w - wf.flip(0)[:6]).abs().max()) < 1e-12
    assert float(SE.principal_cos(V, Vf.flip(1)[:, :6]).min()) > 1 - 1e-12
    assert float((V.T @ V - torch.eye(6, dtype=F64)).abs().max()) < 1e-14
    Wc, Jc, ev = M.closed_form_q0(M.SymOp(dense=Gw, low=(L, c)), None, 0.0, 4, n_eig=9)
    assert Wc.device == dev and ev.shape == (9,) and abs(float(Jc) - float(torch.trace(ref) - wf.flip(0)[:4].sum())) < 1e-12
    W2 = M.extend_rank(M.SymOp(dense=Gw, low=(L, c)), Wc, 3)
    P = torch.eye(D, dtype=F64, device=dev) - Wc @ Wc.T
    e2, V2 = torch.linalg.eigh((P @ ref @ P).cpu())
    assert float(SE.principal_cos(W2[:, 4:].cpu(), V2.flip(1)[:, :3]).min()) > 1 - 1e-10
    assert float((W2.T @ W2 - torch.eye(7, dtype=F64, device=dev)).abs().max()) < 1e-12


_MEM_PROBE = r'''
import gc, json, sys, torch
torch.set_num_threads(4)
from explanatory_axes.multilevel import model as M, synth_engine as SE
F64 = torch.float64

def status(key):
    for line in open('/proc/self/status'):
        if line.startswith(key):
            return int(line.split()[1]) * 1024

def peak(fn):
    gc.collect()
    base = status('VmRSS:')
    open('/proc/self/clear_refs', 'w').write('5')
    out = fn()
    return status('VmHWM:') - base, out

which = sys.argv[1]
g = torch.Generator().manual_seed(0)
if which == 'dense':
    D, H = 3072, 128
    X = torch.randn(D, 64, generator=g, dtype=F64)
    Gw = X @ X.T / 64 + 1e-3 * torch.eye(D, dtype=F64)
    del X
    mu_c = torch.randn(64, D, generator=g, dtype=F64) * 1e-3
    pi = torch.full((64,), 1.0 / 64, dtype=F64)
    Sb = Gw * 0.9
    W = torch.linalg.qr(torch.randn(D, H, generator=g, dtype=F64))[0]
    S = M.SymOp(dense=Gw, low=(mu_c, pi))
    unit = D * D * 8
    res = dict(to_dense=peak(lambda: S.to_dense())[0] / unit,
               closed_form_alpha0=peak(lambda: M.closed_form_q0(S, None, 0.0, H))[0] / unit,
               closed_form_alpha05=peak(lambda: M.closed_form_q0(S, Sb, 0.5, H))[0] / unit,
               extend_rank=peak(lambda: M.extend_rank(S, W, 64, 0.5))[0] / unit)
elif which == 'Sb':
    D = 8192
    b = SE.make_batch(5, n_captures=4096, max_views=1, D=D, density=0.005)
    tb = M.as_torch(b)
    tb.nz_tok()
    pi, mu_c, mu = M.token_moments([tb], D)
    extra, _ = peak(lambda: M.accumulate_Sb([tb], mu_c, 'kappa', 0.01, block=256))
    res = dict(Sb_transient_VxD=(extra - D * D * 8) / (tb.V * D * 4))
else:
    D, H = 2048, 1024
    b = SE.make_batch(6, n_captures=1024, max_views=1, D=D, density=0.005)
    tb = M.as_torch(b)
    tb.nz_tok()
    st = SE.make_state([b], H=H, Q=2)
    Om = torch.randn(64, H, 10, generator=g, dtype=F64)
    extra, _ = peak(lambda: M._residual_apply([tb], st, 'kappa', Om, None, torch.float32))
    res = dict(residual_apply_MB=extra / 2 ** 20, old_intermediate_MB=tb.V * 64 * H * 8 / 2 ** 20)
print(json.dumps(res))
'''


@pytest.mark.parametrize('which', ['dense', 'Sb', 'residual'])
def test_peak_memory_scaled(which):
    """Peak host memory of the dense paths, the S_b accumulation and init_B's residual operator, measured in a fresh process
    (VmHWM after clear_refs) and stated in scale-free units (review findings: closed forms and rank extension peaked at
    6.2 and 5.4 D x D beyond their inputs, to_dense at 4.1; S_b at 6.4 x V x D float32 per batch; the residual operator
    formed a (V, 64, H) float64 intermediate). Now about 1 D x D, about 2.6 V x D and a few (V, 64 k) blocks."""
    import json, os, subprocess, sys
    from pathlib import Path
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               PYTHONPATH=str(Path(M.__file__).resolve().parents[2]))
    out = subprocess.run([sys.executable, '-c', _MEM_PROBE, which], env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    if which == 'dense':
        assert r['to_dense'] < 1.3 and r['closed_form_alpha0'] < 1.7 and r['closed_form_alpha05'] < 1.7, r
        assert r['extend_rank'] < 1.7, r
    elif which == 'Sb':
        assert r['Sb_transient_VxD'] < 3.5, r
    else:
        assert r['residual_apply_MB'] < 0.5 * r['old_intermediate_MB'], r
