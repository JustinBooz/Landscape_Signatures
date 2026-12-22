"""Known answers for dependence.py (amendment §4.2 pilot and §4.3 block metadata), CPU only, synthetic data:
the production gate (AmendmentPending before any write); the half-model rank rule; batch regrouping into whole captures;
the scoring pass against a dense reference (T, S, signed pooled query residual, common-basis coordinates and outside norm,
fixed visual score) and its invariance to the batch cuts; the endpoint rule against brute force and against the geo_facts
diagnostic's rule; neighbour queries and the inverse-distance donor residual against brute force; annulus merging, the
correlations, the range rule and the b / B / status logic; the RESOLVED path on fields with planted spatial correlation of
known range; the unresolved path of a small panel; the block table; the stage body end to end on a synthetic store with
resume."""
import json
import os
from types import SimpleNamespace

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import pandas as pd
import pytest
import torch

from explanatory_axes.multilevel import config as C, dependence as DP, moments as MO, schema as S
from explanatory_axes.multilevel.store import Store, StageRefused

torch.set_num_threads(3)
CPU = torch.device('cpu')
F64 = torch.float64
LAM = DP.LAMBDA_A


# ------------------------------------------------------------------------------------------------------------ fixtures
def unit_rows(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def make_views(seed=0, n_caps=14, D=12, sizes=(1, 2, 3, 5, 9, 64), max_views=3, signal=None, scatter=True):
    """Synthetic views: dict(gi, cap, cells (ascending), X (n, D) float32 unit rows, q (query cells)). With `scatter` the
    later views of a capture get global indices far from its first view (non-adjacent in archive order)."""
    rng = np.random.default_rng(seed)
    views, k = [], 0
    for p in range(n_caps):
        for v in range(int(rng.integers(1, max_views + 1))):
            n = int(rng.choice(sizes))
            cells = np.sort(rng.choice(64, n, replace=False))
            x = rng.normal(size=(n, D))
            if signal is not None:
                x = signal(p, cells, rng)
            x[np.abs(x) < (0.3 if signal is None else 0.02)] = 0.0     # sparse tokens
            x[:, 0] += 1e-3
            q = np.sort(rng.choice(cells, max(1, (n + 2) // 4), replace=False)) if n >= 2 else np.zeros(0, np.int64)
            views.append(dict(cap=p, v=v, cells=cells, X=unit_rows(x), q=q, order=(v, p) if scatter else (0, k)))
            k += 1
    views.sort(key=lambda d: d['order'])
    for gi, d in enumerate(views):
        d['gi'] = gi * 3 + 7
    return views


def bits_of(cells):
    m = np.zeros(64, bool)
    m[np.asarray(cells, np.int64)] = True
    return S.pack_bits(m[None])[0]


def batch_of(views, D, nvc=None):
    """schema.ViewBatch of the given views (tokens view-major, cells ascending); omega = 1 / |V_p|."""
    tv, tc, ptr, ix, val = [], [], [0], [], []
    for i, d in enumerate(views):
        for c, x in zip(d['cells'], d['X']):
            a = np.flatnonzero(x)
            tv.append(i); tc.append(c); ix.append(a.astype(np.int32)); val.append(x[a]); ptr.append(ptr[-1] + len(a))
    b = S.ViewBatch(rows=np.array([d['gi'] for d in views], np.int64), capture=np.array([d['cap'] for d in views], np.int64),
                    omega=np.array([1.0 / (nvc[d['cap']] if nvc else 1) for d in views]),
                    n_cells=np.array([len(d['cells']) for d in views], np.int16),
                    bits=np.array([bits_of(d['cells']) for d in views], np.uint64), tok_view=np.array(tv, np.int32),
                    tok_cell=np.array(tc, np.int8), indptr=np.array(ptr, np.int64), idx=np.concatenate(ix),
                    val=np.concatenate(val).astype(np.float32), dim=D)
    assert b.check()
    return b


def views_table(views, half=None, xy=None, group=None):
    cap = np.array([d['cap'] for d in views], np.int64)
    nv = np.bincount(cap)[cap]
    return pd.DataFrame(dict(
        global_index=np.array([d['gi'] for d in views], np.int64), capture_id=cap,
        group_id=cap if group is None else np.asarray(group)[cap], half=np.zeros(len(cap), np.int8) if half is None else np.asarray(half)[cap],
        capture_e=np.zeros(len(cap)) if xy is None else xy[cap, 0], capture_n=np.zeros(len(cap)) if xy is None else xy[cap, 1],
        n_views_capture=nv.astype(np.int8), usable_bits=np.array([bits_of(d['cells']) for d in views], np.uint64),
        n_usable=np.array([len(d['cells']) for d in views], np.int8),
        s25_query_bits=np.array([bits_of(d['q']) for d in views], np.uint64)))


def moments_of(views, D):
    """Capture-weighted pi, mu_c, mu of a set of views (dense reference)."""
    cap = np.array([d['cap'] for d in views])
    nv = np.bincount(cap)[cap]
    P = len(np.unique(cap))
    pi, cs = np.zeros(64), np.zeros((64, D))
    for d, n in zip(views, nv):
        w = 1.0 / (P * n * len(d['cells']))
        np.add.at(pi, d['cells'], w)
        np.add.at(cs, d['cells'], w * d['X'].astype(np.float64))
    mu = cs.sum(0)
    mu_c = np.where(pi[:, None] > 0, cs / np.where(pi > 0, pi, 1)[:, None], mu[None])
    return dict(pi=pi, mu_c=mu_c, mu=mu)


def pca_basis(views, mom, H):
    X = np.concatenate([d['X'].astype(np.float64) - mom['mu_c'][d['cells']] for d in views])
    return np.linalg.svd(X, full_matrices=False)[2][:H].T.copy()


def reference(views, W, mom, Wfit, momfit):
    """Dense per-capture reference of the scoring pass (float64 on the float32 token values)."""
    by = {}
    for d in views:
        X = d['X'].astype(np.float64)
        n = len(d['cells'])
        Xt = X - mom['mu_c'][d['cells']]
        y = Xt @ W
        r = dict(t=np.mean((Xt ** 2).sum(1) - (y ** 2).sum(1)), d1=np.mean((Xt ** 2).sum(1)), d0=np.mean(((X - mom['mu']) ** 2).sum(1)),
                 score=Wfit.T @ (X - momfit['mu_c'][d['cells']]).mean(0) / (1 + 64.0 / n * LAM))
        if n >= 2:
            isq = np.isin(d['cells'], d['q'])
            a = W.T @ Xt[~isq].mean(0) / (1 + 64.0 / (~isq).sum() * LAM)
            res = Xt[isq] - (W @ a)[None]
            r.update(s=np.mean((res ** 2).sum(1)), s0=np.mean((Xt[isq] ** 2).sum(1)), r=res.mean(0))
        by.setdefault(d['cap'], []).append(r)
    out = {}
    for p, rs in by.items():
        el = [r for r in rs if 's' in r]
        o = dict(t=np.mean([r['t'] for r in rs]), d1=np.mean([r['d1'] for r in rs]), d0=np.mean([r['d0'] for r in rs]),
                 score=np.mean([r['score'] for r in rs], 0), n_views=len(rs), n_views_s=len(el))
        if el:
            rbar = np.mean([r['r'] for r in el], 0)
            o.update(s=np.mean([r['s'] for r in el]), s0=np.mean([r['s0'] for r in el]), resid_sq=rbar @ rbar, coord=Wfit.T @ rbar)
        out[p] = o
    return out


def bases(views, D, H=3, K=5, seed=3):
    mom = moments_of(views, D)
    W = pca_basis(views, mom, H)
    momfit = dict(mom, mu_c=mom['mu_c'] + 0.01 * np.random.default_rng(seed).normal(size=mom['mu_c'].shape))
    Wfit = np.linalg.qr(np.random.default_rng(seed + 1).normal(size=(D, K)))[0]
    return DP.Basis('half', W, mom, CPU, F64), DP.Basis('fit', Wfit, momfit, CPU, F64), W, mom, Wfit, momfit


def tmp_store(tmp_path, D=32, smoke=True, placeholder=True):
    out = tmp_path / 'out'
    return Store(C.Generation(name='mlaxes_test', smoke=smoke, out=out, fast=out / 'fast', cold=out / 'cold',
                              root_cap_bytes=4 << 30, atom_dim=D, H_rungs=[2, 4, 8], bench_H=[2], bench_Q=[2],
                              placeholder_amendments=placeholder))


# ------------------------------------------------------------------------------------------------------------ the gate
def test_production_generation_refuses_before_writing(tmp_path):
    for smoke, flag in ((False, False), (True, False)):                 # production; the smoke without its flag
        st = tmp_store(tmp_path / f'g{int(smoke)}', smoke=smoke, placeholder=flag)
        before = sorted(str(p) for p in st.out.rglob('*'))
        with pytest.raises(C.AmendmentPending):
            DP.run(st, SimpleNamespace(device='cpu', card=None, threads=1, rebuild=False))
        assert sorted(str(p) for p in st.out.rglob('*')) == before          # nothing written by the stage
        assert not (st.out / 'dependence').exists() and st.read_receipt('dependence') is None


# ------------------------------------------------------------------------------------------------------------ rank rule
def test_half_rank_rule():
    w = np.array([5.0, 3.0, 1.0, 1.0])                                  # tr S = 10; D_half = 12.5: R = .2, .6, .84, .92, 1
    r = DP.half_rank(w, 10.0, 12.5, 4, target=0.9, rungs=[1, 2, 4])
    assert (r['rank'], r['needed'], r['reached']) == (3, 3, True) and abs(r['retention_at_rank'] - 0.92) < 1e-12
    assert abs(r['framing_baseline'] - 0.2) < 1e-12 and r['alternative_smallest_registered_rung'] == 4
    r = DP.half_rank(w, 10.0, 12.5, 4, target=0.95)
    assert (r['rank'], r['reached']) == (4, True)
    r = DP.half_rank(w, 10.0, 12.5, 3, target=0.95)                    # needs 4, only 3 vectors computed
    assert (r['rank'], r['needed'], r['reached']) == (3, 4, False) and 'largest completed rank' in r['note']
    r = DP.half_rank(w, 10.0, 10.2, 4, target=0.01)                    # the cell means alone reach it: rank floor 1, need recorded
    assert (r['rank'], r['needed'], r['reached']) == (1, 0, True)
    r = DP.half_rank(w, 10.0, 0.0, 4)                                  # zero variation: undefined, never a fabricated ratio
    assert r['defined'] is False and r['rank'] == 4 and r['reached'] is False


# ------------------------------------------------------------------------------------------------------------ batches
def canon(batches):
    """{global_index: (capture, n_cells, bits, [(cell, sorted (atom, value))])} of a list of batches."""
    out = {}
    for b in batches:
        for i in range(b.n_views):
            t = np.flatnonzero(b.tok_view == i)
            toks = []
            for k in t:
                a, e = b.indptr[k], b.indptr[k + 1]
                toks.append((int(b.tok_cell[k]), tuple(sorted(zip(b.idx[a:e].tolist(), b.val[a:e].tolist())))))
            assert int(b.rows[i]) not in out
            out[int(b.rows[i])] = (int(b.capture[i]), int(b.n_cells[i]), int(b.bits[i]), sorted(toks))
    return out


def test_select_concat_and_whole_capture_batches():
    D = 10
    views = make_views(1, n_caps=17, D=D)
    full = batch_of(views, D)
    cap = np.array([d['cap'] for d in views])
    nvc = np.bincount(cap)
    assert any(np.ptp(np.flatnonzero(cap == p)) + 1 > nvc[p] for p in range(17))        # some captures are non-adjacent
    for size in (1, 4, 7, len(views)):
        src = [batch_of(views[a:a + size], D) for a in range(0, len(views), size)]
        assert canon([DP.concat_batches(src)]) == canon([full])
        caps = np.array([p for p in range(17) if p % 3 != 1])                         # deliver a subset of the captures
        info = {}
        got = list(DP.whole_capture_batches(iter(src), caps, nvc[caps], max_views=5, info=info))
        for b in got:                                                                  # every batch holds whole captures
            u, c = np.unique(b.capture, return_counts=True)
            assert np.array_equal(c, nvc[u]) and b.check()
        want = {g: v for g, v in canon([full]).items() if v[0] in set(caps.tolist())}
        assert canon(got) == want and info['source_batches'] == len(src)
    with pytest.raises(StageRefused):                                                  # a view missing from the stream
        list(DP.whole_capture_batches(iter([batch_of(views[1:], D)]), np.arange(17), nvc))
    # token subset: bits and counts follow the kept tokens, emptied views disappear
    keep = np.asarray(full.tok_cell) % 2 == 0
    sub, vid = DP.select_tokens(full, keep)
    assert sub.check() and np.array_equal(sub.rows, full.rows[vid])
    for i, v in enumerate(vid):
        assert sorted(np.asarray(sub.tok_cell)[sub.tok_view == i].tolist()) == [c for c in views[v]['cells'] if c % 2 == 0]


def test_reassign_positions_and_pooled():
    D = 9
    views = make_views(2, n_caps=6, D=D)
    b = batch_of(views, D)
    r = DP.reassign_positions(b)
    assert np.array_equal(r.bits, b.bits) and np.array_equal(r.val, b.val) and not np.array_equal(r.tok_cell, b.tok_cell)
    for i in range(b.n_views):                                         # the same cells, permuted among the view's tokens
        assert sorted(np.asarray(r.tok_cell)[r.tok_view == i].tolist()) == sorted(np.asarray(b.tok_cell)[b.tok_view == i].tolist())
    assert np.array_equal(DP.reassign_positions(b).tok_cell, r.tok_cell)                # deterministic (hashed)
    P = DP.pooled_dense(b, CPU, F64).numpy()
    for i, d in enumerate(views):
        assert np.allclose(P[i], d['X'].astype(np.float64).mean(0), atol=1e-14)


# ------------------------------------------------------------------------------------------------------------ scoring
def test_score_batch_equals_dense_reference():
    D = 12
    views = make_views(3, n_caps=15, D=D)
    views += [dict(cap=15, v=0, cells=np.array([5]), X=unit_rows(np.random.default_rng(0).normal(size=(1, D))),
                   q=np.zeros(0, np.int64), gi=10_000)]                 # a one-cell capture: T and score, never S
    hm, fit, W, mom, Wfit, momfit = bases(views, D)
    b = batch_of(views, D)
    qb = np.array([bits_of(d['q']) for d in views], np.uint64)
    r = DP.score_batch(b, qb, hm, fit, hm.W.T @ fit.W, F64)
    ref = reference(views, W, mom, Wfit, momfit)
    assert np.array_equal(r['capture'], np.arange(16))
    for k, p in enumerate(r['capture']):
        o = ref[int(p)]
        for key in ('t', 'd1', 'd0'):
            assert abs(r[key][k] - o[key]) < 1e-10
        assert r['n_views'][k] == o['n_views'] and r['n_views_s'][k] == o['n_views_s']
        assert np.allclose(r['score'][k].numpy(), o['score'], atol=1e-10)
        if 's' in o:
            assert abs(r['s'][k] - o['s']) < 1e-10 and abs(r['s0'][k] - o['s0']) < 1e-10
            assert abs(r['resid_sq'][k] - o['resid_sq']) < 1e-10
            assert np.allclose(r['coord'][k].numpy(), o['coord'], atol=1e-10)
            assert abs(r['resid_in_sq'][k] - o['coord'] @ o['coord']) < 1e-10
            assert r['resid_sq'][k] - r['resid_in_sq'][k] > 1e-6          # K_fit < D: a real norm outside the common basis
        else:                                                              # no task: nothing fabricated
            assert np.isnan(r['s'][k]) and np.isnan(r['resid_sq'][k]) and bool(torch.isnan(r['coord'][k]).all())
    assert np.isnan(r['s'][15]) and np.isfinite(r['t'][15])
    # the context coefficients are those of the engine's S task
    from explanatory_axes.multilevel import model
    st = model.S_task_losses(model.as_torch(b, CPU), hm.state, qb, 'kappa', gemm=F64)
    assert torch.allclose(st['theta'], r['theta_context'], atol=1e-13) and np.array_equal(st['views'].numpy(), r['eligible_views'])
    # float32 GEMMs (production precision) agree to float32 level
    hm32, fit32 = DP.Basis('half', W, mom, CPU, torch.float32), DP.Basis('fit', Wfit, momfit, CPU, torch.float32)
    r32 = DP.score_batch(b, qb, hm32, fit32, hm32.W.T @ fit32.W, torch.float32)
    assert np.allclose(r32['t'], r['t'], atol=1e-5) and np.allclose(r32['resid_sq'], r['resid_sq'], atol=1e-5, equal_nan=True)


def test_score_panel_invariant_to_batch_cuts_and_controls():
    D = 12
    views = make_views(4, n_caps=20, D=D)
    hm, fit, W, mom, Wfit, momfit = bases(views, D)
    vt = views_table(views)
    caps = np.arange(20)
    nvc = np.bincount(vt['capture_id'].to_numpy())
    ref = reference(views, W, mom, Wfit, momfit)
    results = []
    for size in (len(views), 5, 1):
        src = [batch_of(views[a:a + size], D) for a in range(0, len(views), size)]
        out, coord, score, controls, info = DP.score_panel(iter(src), vt, hm, fit, caps, nvc, F64)
        results.append((out, coord, score))
        assert info['views'] == len(views) and np.array_equal(out['n_views'], nvc)
        assert controls['consumes_model'] and controls['fitted']['T'] < controls['untrained']['T'] < controls['constant']['T'] + 1e-12
        assert controls['views'] == len(views) and np.isfinite(controls['permuted_position']['T'])
    for out, coord, score in results:
        for p in caps:
            o = ref[int(p)]
            assert abs(out['t'][p] - o['t']) < 1e-10
            assert np.allclose(score[p], o['score'], atol=1e-6)
            if 's' in o:
                assert abs(out['s'][p] - o['s']) < 1e-10 and abs(out['resid_sq'][p] - o['resid_sq']) < 1e-10
                assert np.allclose(coord[p], o['coord'], atol=1e-6)
    for a, b in zip(results[0][0].values(), results[2][0].values()):
        assert np.allclose(a, b, rtol=0, atol=1e-10, equal_nan=True)
    # a model that does not beat the untrained control is refused before any metric is read
    bad = DP.Basis('bad', DP.orthonormal(D, 3, DP.PURPOSES['untrained']), mom, CPU, F64)    # exactly the untrained control
    with pytest.raises(StageRefused):
        DP.score_panel(iter([batch_of(views, D)]), vt, bad, fit, caps, nvc, F64)


# ------------------------------------------------------------------------------------------------------------ geometry
def brute_other(xy_q, g_q, xy_t, g_t):
    d = np.hypot(xy_q[:, None, 0] - xy_t[None, :, 0], xy_q[:, None, 1] - xy_t[None, :, 1])
    return np.where(g_q[:, None] != g_t[None, :], d, np.inf)


def test_endpoints_against_brute_force_and_geo_facts_rule():
    from explanatory_axes.multilevel import geo_facts
    rng = np.random.default_rng(5)
    xy = rng.uniform(0, 20_000, size=(700, 2)) + np.array([2_600_000.0, 1_200_000.0])
    g = rng.integers(0, 260, size=700)
    g[:150] = 0                                                          # one large group: forces the growing-k rounds
    xy[:150] = xy[0] + rng.normal(scale=30.0, size=(150, 2))
    xy[150:160] = xy[400:410]                                            # coincident captures of other groups: zero distance
    g = np.unique(g, return_inverse=True)[1]
    d, rounds = DP.nearest_other_group(xy, g, workers=2, ks=(4, 16))
    ref = brute_other(xy, g, xy, g).min(1)
    assert np.allclose(d, ref, rtol=0, atol=1e-9) and (d == 0).sum() >= 10 and len(rounds) >= 3
    d2, _, _ = geo_facts.nearest_other_group(xy, g, 2)
    assert np.array_equal(d, d2)                                         # the diagnostic's rule, recomputed
    for q in (10, 50, 90):
        x = rng.normal(size=int(rng.integers(1, 400)))
        assert DP.pct(x, q) == geo_facts.pct(x, q=[q])[q]
    e = DP.measure_endpoints(xy, g, workers=2)
    pos = d[d > 0]
    p10 = geo_facts.pct(pos, q=[10])[10]
    assert e['lower_percentile_m'] == p10 and e['lower_endpoint_m'] == 2.0 ** np.floor(np.log2(p10))
    assert e['upper_endpoint_m'] == 2.0 ** np.ceil(np.log2(e['upper_percentile_m'])) >= e['upper_percentile_m']
    dm = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]).max()
    assert abs(e['domain_diameter_m'] - dm) < 1e-6
    assert DP.power_of_two(106.18, up=False) == 64.0 and DP.power_of_two(248637.7, up=True) == 262144.0
    assert DP.power_of_two(64.0, up=False) == 64.0 == DP.power_of_two(64.0, up=True)
    assert DP.diameter(np.array([[0.0, 0.0], [3.0, 4.0]])) == 5.0 and DP.diameter(np.zeros((1, 2))) == 0.0
    assert DP.diameter(np.stack([np.arange(9.0), 2 * np.arange(9.0)], 1)) == pytest.approx(8 * 5 ** 0.5)      # collinear
    one = DP.measure_endpoints(xy[:150], np.zeros(150, np.int64))       # a single group: no other group exists
    assert one['lower_endpoint_m'] is None and one['nearest_other_group']['no_other_group'] == 150
    edges = DP.octave_edges(64.0, 350_000.0)
    assert edges[0] == 64.0 and np.all(edges[1:] == 2 * edges[:-1]) and edges[-2] < 350_000.0 <= edges[-1]
    assert DP.octave_bins(np.array([0.0, 64.0, 64.01, 128.0, 128.5, edges[-1]]), edges).tolist() == [0, 0, 1, 1, 2, len(edges) - 1]


def test_nearest_other_and_near_edges():
    rng = np.random.default_rng(6)
    xy = rng.uniform(0, 10_000, size=(300, 2))
    g = rng.integers(0, 40, size=300)
    xy[10:14] = xy[20]                                                    # coincident captures: kept, ties by index
    nb, dd, _ = DP.nearest_other(xy[:120], g[:120], xy, g, 7, workers=2)
    ref = brute_other(xy[:120], g[:120], xy, g)
    for r in range(120):
        order = np.lexsort((np.arange(300), ref[r]))[:7]
        assert np.array_equal(nb[r], order) and np.allclose(dd[r], ref[r][order])
        assert np.all(g[nb[r]] != g[r])
    nb, dd, _ = DP.nearest_other(xy[:5], g[:5], xy[:3], np.full(3, 99), 7)          # fewer tree points than k
    assert np.all(np.sort(nb[:, :3], 1) == np.arange(3)) and np.all(np.diff(dd[:, :3], axis=1) >= 0)
    assert np.all(nb[:, 3:] == -1) and np.all(np.isinf(dd[:, 3:]))
    known = np.ones(300, bool)
    known[5] = False
    i, j, dist, info = DP.near_edges(xy, g, known)
    assert info['edges_total'] == info['edges_kept'] == len(i) == 299 * DP.NEAR_NEIGHBORS and 5 not in i and 5 not in j
    assert np.all(g[i] != g[j]) and np.allclose(dist, np.hypot(*(xy[i] - xy[j]).T))
    # more edges than the cap: the hash keeps exactly the cap, deterministically
    xy2 = rng.uniform(0, 10_000, size=(1700, 2))
    g2 = np.arange(1700)
    i2, j2, d2, info2 = DP.near_edges(xy2, g2, np.ones(1700, bool))
    assert info2['edges_total'] == 1700 * 64 and len(i2) == DP.PAIRS_NEAR_MAX == info2['edges_kept']
    i3, j3, _, _ = DP.near_edges(xy2, g2, np.ones(1700, bool))
    assert np.array_equal(i2, i3) and np.array_equal(j2, j3) and len(np.unique(i2)) > 1600
    a, b = DP.random_pairs(500)
    assert len(a) == DP.PAIRS_RANDOM and a.min() == 0 and a.max() == 499 and np.array_equal(a, DP.random_pairs(500)[0])
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.02


def test_donor_residuals_inverse_distance_mean():
    rng = np.random.default_rng(7)
    n, K = 60, 4
    Z = rng.normal(size=(n, K)).astype(np.float32)
    xy = rng.uniform(0, 5_000, size=(n, 2))
    xy[40] = xy[3]                                                        # a coincident donor: weight 1 / max(0, 1 m) = 1
    tgt, don = np.arange(0, 25), np.arange(25, 60)
    g = np.arange(n)
    g[26] = g[2]                                                          # a donor of target 2's own group: excluded
    nb, dd, _ = DP.nearest_other(xy[tgt], g[tgt], xy[don], g[don], 16)
    res = DP.donor_residuals(Z, tgt, don, nb, dd, CPU, counts=[4, 8, 16], chunk=7)
    d = brute_other(xy[tgt], g[tgt], xy[don], g[don])
    for k in (4, 8, 16):
        for r in range(len(tgt)):
            o = np.lexsort((np.arange(len(don)), d[r]))[:k]
            w = 1.0 / np.maximum(d[r][o], 1.0)
            pred = (w[:, None] * Z[don[o]].astype(np.float64)).sum(0) / w.sum()
            assert np.allclose(res[k][r], Z[tgt[r]] - pred, atol=1e-5)
    assert 1 not in nb[2].tolist()                                        # don[1] = row 26 shares target 2's group
    assert dd[3].min() == 0.0
    # fewer donors than the count: the available donors, reported by the caller; none: no prediction
    nb2, dd2, _ = DP.nearest_other(xy[tgt], g[tgt], xy[don[:5]], g[don[:5]], 16)
    res2 = DP.donor_residuals(Z, tgt, don[:5], nb2, dd2, CPU, counts=[4, 16])
    assert np.allclose(res2[16][0], Z[0] - (1.0 / np.maximum(dd2[0, :5], 1) @ Z[don[:5]][nb2[0, :5]].astype(np.float64)) / (1.0 / np.maximum(dd2[0, :5], 1)).sum(), atol=1e-5)
    nb3, dd3, _ = DP.nearest_other(xy[tgt], g[tgt], np.zeros((0, 2)), np.zeros(0, np.int64), 16)
    assert np.isnan(DP.donor_residuals(Z, tgt, np.zeros(0, np.int64), nb3, dd3, CPU, counts=[4])[4]).all()


# ------------------------------------------------------------------------------------------------------------ rules
def ann(corrs, resolved=None, first=1000.0):
    out = []
    for k, c in enumerate(corrs):
        out.append(dict(lower_m=first * 2 ** k, upper_m=first * 2 ** (k + 1), corr=c,
                        resolved=True if resolved is None else resolved[k]))
    return out


def test_range_rule_cases():
    r = DP.range_of(ann([0.6, 0.3, 0.05, -0.02, 0.09]))                  # last above .1 at annulus 1, three follow
    assert r['closed'] and r['range_m'] == 4000.0
    r = DP.range_of(ann([0.6, 0.3, 0.05, -0.02]))                        # only two follow
    assert not r['closed'] and r['range_m'] is None and r['last_above_upper_m'] == 4000.0
    r = DP.range_of(ann([0.05, -0.1, 0.1, 0.0]))                         # all at or below: first resolved upper edge, not zero
    assert r['closed'] and r['range_m'] == 2000.0
    r = DP.range_of(ann([0.6, 0.02, -0.4, 0.0, 0.0, 0.0]))               # |correlation|: a negative excursion counts
    assert r['closed'] and r['range_m'] == 8000.0
    r = DP.range_of(ann([0.6, 0.0, 0.0, 0.0, 0.5], [True, True, True, True, False]))    # unresolved top annulus: not counted
    assert r['closed'] and r['range_m'] == 2000.0 and r['resolved_annuli'] == 4
    r = DP.range_of(ann([0.6, 0.0, 0.0, 0.0], [True, True, True, False]))               # ... nor as a subsequent annulus
    assert not r['closed']
    r = DP.range_of(ann([0.6, None, 0.0, 0.0, 0.0]))                     # an undefined correlation is no resolved annulus
    assert r['closed'] and r['resolved_annuli'] == 4
    r = DP.range_of(ann([0.3, 0.2], [False, False]))
    assert not r['closed'] and r['reason'] == 'no resolved annulus'
    r = DP.range_of(ann([0.0, 0.0, 0.0, 0.0, 0.2]))                      # still above the threshold at the largest distance
    assert not r['closed']
    r = DP.range_of(ann([0.05], [True]))                                 # a single resolved annulus below the threshold
    assert r['closed'] and r['range_m'] == 2000.0


def test_merge_annuli_and_correlations():
    G = 12
    P1 = np.zeros((6, G), bool); P2 = np.zeros((6, G), bool)
    P1[0, :2] = P2[0, :3] = True                                          # 2 / 3 groups
    P1[1, 1:4] = P2[1, 2:5] = True                                        # merged: 4 / 5
    P1[2, :5] = P2[2, :5] = True                                          # alone: 5 / 5
    P1[3, :1] = P2[3, :9] = True                                          # first endpoints too few ...
    P1[4, 3:8] = P2[4, :2] = True                                         # ... until merged with the next
    P1[5, :3] = P2[5, :3] = True                                          # top remainder: unresolved
    assert DP.merge_annuli(P1, P2, 4) == [(0, 1, 4, 5, True), (2, 2, 5, 5, True), (3, 4, 6, 9, True), (5, 5, 3, 3, False)]
    assert DP.merge_annuli(P1[:3], P2[:3], 100) == [(0, 2, 5, 5, False)]
    rng = np.random.default_rng(8)
    x, i, j = rng.normal(size=50) + 3.0, rng.integers(0, 50, 400), rng.integers(0, 50, 400)
    bins = rng.integers(0, 4, 400)
    st = DP.scalar_stats(x, i, j, bins, 4)
    for b in range(4):
        m = bins == b
        c, note = DP.correlation('scalar', {k: v[b] for k, v in st.items()}, np.var(x))
        assert note is None and abs(c - np.corrcoef(x[i[m]], x[j[m]])[0, 1]) < 1e-12
    U = (rng.normal(size=(50, 5)) + 1.0).astype(np.float32)
    sq, msq, var = DP.vector_moments(U, np.ones(50, bool), CPU, chunk=7)
    U64 = U.astype(np.float64)
    assert np.allclose(sq, (U64 ** 2).sum(1)) and abs(var - np.trace(np.cov(U64.T, bias=True))) < 1e-10
    vs, dots = DP.vector_stats(U, sq, i, j, bins, 4, CPU, pair_chunk=33, row_chunk=9)
    assert np.allclose(dots, (U64[i] * U64[j]).sum(1))
    for b in range(4):
        m = bins == b
        a, c_ = U64[i[m]] - U64[i[m]].mean(0), U64[j[m]] - U64[j[m]].mean(0)
        ref = (a * c_).sum() / np.sqrt((a ** 2).sum() * (c_ ** 2).sum())
        c, note = DP.correlation('vector', {k: v[b] for k, v in vs.items()}, var)
        assert note is None and abs(c - ref) < 1e-12
    assert DP.correlation('scalar', dict(n=1.0, sx=1.0, sy=1.0, sxx=1.0, syy=1.0, sxy=1.0), 1.0) == (None, 'fewer than two pairs')
    const = DP.scalar_stats(np.full(50, 2.5), i, j, bins, 4)
    assert DP.correlation('scalar', {k: v[0] for k, v in const.items()}, 1.0) == (None, 'zero variance at an endpoint')


def curve_stub(closed, rng=None):
    return dict(closed=closed, range_m=rng)


def diag(enters=True, **series):
    return dict(enters_b=enters, series={k: dict(available=v.get('available', True), constant=v.get('constant', False),
                                                 curves=v.get('curves', {})) for k, v in series.items()})


def test_freeze_status_b_and_B():
    ok = lambda r: dict(curves=dict(random=curve_stub(True, r), near=curve_stub(False)))
    d = dict(T=diag(T=ok(3000.0)), S=diag(S=ok(4096.0)), signed_residual=diag(x=ok(2000.0)),
             geographic_residual=diag(donors_64=ok(1000.0), donors_128=dict(curves=dict(random=curve_stub(False), near=curve_stub(False))),
                                      donors_256=ok(4500.0)),
             residual_norm_outside=diag(False, x=dict(curves=dict(random=curve_stub(True, 90_000.0)))))
    f = DP.freeze(d)
    assert f['status'] == 'unresolved' and f['independence_based_promotion'] == 'withheld'
    # A different donor count cannot rescue the unclosed 128-donor diagnostic.
    d['geographic_residual'] = diag(donors_64=ok(1000.), donors_128=ok(2000.), donors_256=ok(4500.))
    f = DP.freeze(d)
    assert f['status'] == 'resolved' and f['b'] == 4500.0 and f['B'] == 10_000.0      # 2 b below the 10-km floor
    assert f['alternative_every_curve_must_close']['status'] == 'unresolved'          # the near curves are open
    assert d['geographic_residual']['range_m'] == 4500.0 and d['residual_norm_outside']['range_m'] == 90_000.0   # companion: never in b
    d['S'] = diag(S=ok(16_384.0))
    f = DP.freeze(d)
    assert f['b'] == 16_384.0 and f['B'] == 32_768.0 and 'registered block side' in f['B_role']
    d['T'] = diag(T=dict(curves=dict(random=curve_stub(False), near=curve_stub(False))))  # a nonconstant diagnostic without closure
    f = DP.freeze(d)
    assert f['status'] == 'unresolved' and f['b'] is None and f['B'] == 10_000.0 and f['diagnostics_without_closed_range'] == ['T']
    assert f['independence_based_promotion'] == 'withheld' and f['largest_closed_range_m'] == 16_384.0
    d['T'] = diag(T=dict(constant=True))                                   # a zero-variance diagnostic is reported, not required
    f = DP.freeze(d)
    assert f['status'] == 'resolved' and f['zero_variance_diagnostics'] == ['T']
    d['T'] = diag(T=dict(available=False))                                 # an unavailable one likewise
    assert DP.freeze(d)['unavailable_diagnostics'] == ['T'] and DP.freeze(d)['status'] == 'resolved'
    all_closed = dict(T=diag(T=dict(curves=dict(random=curve_stub(True, 7000.0), near=curve_stub(True, 500.0)))))
    f = DP.freeze(all_closed)
    assert f['alternative_every_curve_must_close'] == dict(f['alternative_every_curve_must_close'], status='resolved', b=7000.0, B=14_000.0)
    assert DP.freeze(dict(T=diag(T=dict(constant=True))))['status'] == 'unresolved'    # nothing nonconstant: no range exists


# ------------------------------------------------------------------------------------------------------------ planted range
def shot_noise(xy, radius, K, seed, extent, per_disc=20):
    """Unit-variance moving-average fields: sums of iid marks of Poisson centres within `radius`; the correlation at
    distance d is the overlap share of two discs of that radius: exactly zero beyond 2 * radius."""
    rng = np.random.default_rng(seed)
    m = int(per_disc * (extent + 2 * radius) ** 2 / (np.pi * radius ** 2))
    c = rng.uniform(-radius, extent + radius, size=(m, 2))
    marks = rng.normal(size=(m, K))
    out = np.empty((len(xy), K))
    for a in range(0, len(xy), 256):
        A = (np.hypot(xy[a:a + 256, None, 0] - c[None, :, 0], xy[a:a + 256, None, 1] - c[None, :, 1]) < radius).astype(np.float64)
        out[a:a + 256] = (A @ marks) / np.sqrt(np.maximum(A.sum(1), 1.0))[:, None]
    return out


def designs_of(xy, group, edges):
    n = len(xy)
    i, j = DP.random_pairs(n)
    ok = group[i] != group[j]
    out = dict(random=(i[ok], j[ok], DP.octave_bins(np.hypot(*(xy[i[ok]] - xy[j[ok]]).T), edges)))
    i, j, dist, _ = DP.near_edges(xy, group, np.ones(n, bool), workers=2)
    out['near'] = (i, j, DP.octave_bins(dist, edges))
    return out


def test_planted_spatial_correlation_resolves_with_known_range():
    rng = np.random.default_rng(11)
    n, extent, radius = 1500, 200_000.0, 5_000.0                         # disc-overlap correlation: zero beyond 10 km;
                                                                          # mean about .27 over (4, 8] km, .01 over (8, 16] km
    xy = rng.uniform(0, extent, size=(n, 2))
    group = np.arange(n)
    group[:60] = np.repeat(np.arange(20), 3)                              # a few multi-capture groups
    group = np.unique(group, return_inverse=True)[1]
    edges = DP.octave_edges(250.0, DP.diameter(xy))
    assert edges[-1] == 512_000.0
    designs = designs_of(xy, group, edges)
    F = shot_noise(xy, radius, 7, 12, extent)
    noise = rng.normal(size=n)
    valid = np.ones(n, bool)
    save = {}
    recs = dict(
        T=dict(enters_b=True, series=dict(T=DP.correlograms(dict(kind='scalar', values=F[:, 0] + 5.0, valid=valid), designs, group, edges, CPU))),
        S=dict(enters_b=True, series=dict(S=DP.correlograms(dict(kind='scalar', values=noise, valid=valid), designs, group, edges, CPU))),
        signed_residual=dict(enters_b=True, series=dict(v=DP.correlograms(
            dict(kind='vector', values=F[:, 1:].astype(np.float32), valid=valid), designs, group, edges, CPU, save))),
        constant=dict(enters_b=True, series=dict(c=DP.correlograms(dict(kind='scalar', values=np.full(n, 0.25), valid=valid), designs, group, edges, CPU))),
        missing=dict(enters_b=True, series=dict(m=DP.correlograms(dict(kind='scalar', values=np.full(n, np.nan), valid=np.zeros(n, bool)), designs, group, edges, CPU))))
    for key in ('T', 'signed_residual'):                                  # planted range: last annulus above .1 is (4, 8] km
        c = next(iter(recs[key]['series'].values()))['curves']['random']
        assert c['closed'] and c['range_m'] == 8000.0, (key, c['annuli'])
        last = [a for a in c['annuli'] if a['upper_m'] == 8000.0][0]
        assert last['resolved'] and 0.15 < last['corr'] < 0.6
        for a in c['annuli']:
            if a['resolved'] and a['lower_m'] >= 8_000.0:
                assert abs(a['corr']) < 0.08                              # (8, 16] km: about .01; beyond 10 km exactly zero
            assert not a['resolved'] or (a['groups_first'] >= 200 and a['groups_second'] >= 200)
        cn = next(iter(recs[key]['series'].values()))['curves']['near']
        near_res = [a for a in cn['annuli'] if a['resolved']]
        assert near_res[0]['corr'] > 0.5 and near_res[0]['upper_m'] <= 4_000.0   # the near design sees the short range
        assert cn['range_m'] in (None, 8000.0)
    c = recs['S']['series']['S']['curves']['near']                        # white noise: every annulus below the threshold:
    first = [a for a in c['annuli'] if a['resolved']][0]                  # the first resolved annulus's upper edge, not zero
    assert c['closed'] and c['range_m'] == first['upper_m'] == 2000.0 and all(abs(a['corr']) < 0.1 for a in c['annuli'] if a['resolved'])
    c = recs['S']['series']['S']['curves']['random']
    assert c['closed'] and all(abs(a['corr']) < 0.1 for a in c['annuli'] if a['resolved'] and a['pairs'] >= 1000)
    assert recs['constant']['series']['c']['constant'] and recs['constant']['series']['c']['curves'] == {}
    assert not recs['missing']['series']['m']['available']
    f = DP.freeze(recs)
    assert f['status'] == 'resolved' and f['b'] == 8000.0 and f['B'] == 16_000.0
    assert f['zero_variance_diagnostics'] == ['constant'] and f['unavailable_diagnostics'] == ['missing']
    # the saved per-pair dots and per-octave endpoint sums reproduce an annulus correlation (alternative merges stay computable)
    i, j, bins = designs['random']
    a = [x for x in recs['signed_residual']['series']['v']['curves']['random']['annuli'] if x['upper_m'] == 8000.0][0]
    m = (bins >= a['octaves'][0] + 1) & (bins <= a['octaves'][1] + 1)
    U = F[:, 1:].astype(np.float32).astype(np.float64)
    s1 = save['random__sum_first'][a['octaves'][0] + 1:a['octaves'][1] + 2].sum(0)
    s2 = save['random__sum_second'][a['octaves'][0] + 1:a['octaves'][1] + 2].sum(0)
    cov = save['random__dot'][m].sum() - s1 @ s2 / m.sum()
    e1 = (U[i[m]] ** 2).sum() - s1 @ s1 / m.sum()
    e2 = (U[j[m]] ** 2).sum() - s2 @ s2 / m.sum()
    assert abs(cov / np.sqrt(e1 * e2) - a['corr']) < 1e-9 and a['pairs'] == m.sum()
    # pairs at or below the first edge are reported apart and enter no annulus
    cn = recs['T']['series']['T']['curves']['near']
    assert cn['at_or_below_first_edge']['pairs'] == int((designs['near'][2] == 0).sum())
    assert sum(o['pairs'] for o in cn['octaves']) + cn['at_or_below_first_edge']['pairs'] == cn['pairs']


def test_small_panel_is_unresolved_never_a_negative_finding():
    rng = np.random.default_rng(13)
    n = 150                                                               # fewer than 200 groups: no annulus can resolve
    xy = rng.uniform(0, 50_000.0, size=(n, 2))
    group = np.arange(n)
    edges = DP.octave_edges(64.0, DP.diameter(xy))
    designs = designs_of(xy, group, edges)
    rec = DP.correlograms(dict(kind='scalar', values=rng.normal(size=n), valid=np.ones(n, bool)), designs, group, edges, CPU)
    for c in rec['curves'].values():
        assert not c['closed'] and c['reason'] == 'no resolved annulus' and len(c['annuli']) == 1 and not c['annuli'][0]['resolved']
        assert c['annuli'][0]['corr'] is not None                         # the curve is still published
    f = DP.freeze(dict(T=dict(enters_b=True, series=dict(T=rec))))
    assert f['status'] == 'unresolved' and f['b'] is None and f['B'] == 10_000.0 and 'descriptive scaffold' in f['B_role']


# ------------------------------------------------------------------------------------------------------------ blocks
def test_block_table_ids_origins_cross_mass():
    assert DP.block_sides(10_000.0) == dict(half=5_000.0, B=10_000.0, double=20_000.0)
    assert DP.block_sides(32_768.0) == dict(half=16_384.0, B=32_768.0, double=65_536.0)
    assert [DP.block_origin(10_000.0, o) for o in range(4)] == [(0.0, 0.0), (5_000.0, 0.0), (0.0, 5_000.0), (5_000.0, 5_000.0)]
    e, n = np.array([2_604_999.0, 2_605_000.0, np.nan]), np.array([1_209_999.0, 1_210_000.0, 1.0])
    ids = DP.block_ids(e, n, 10_000.0, 0)
    assert ids[2] == -1 and [x.tolist() for x in DP.unpack_block(ids[:2])] == [[260, 260], [120, 121]]
    assert [x.tolist() for x in DP.unpack_block(DP.block_ids(e[:2], n[:2], 10_000.0, 3))] == [[259, 260], [120, 120]]
    groups = pd.DataFrame(dict(group_id=[3, 5, 9, 11], median_e=[2_609_000.0, 2_618_000.0, np.nan, 2_631_000.0],
                               median_n=[1_203_000.0, 1_203_000.0, np.nan, 1_244_000.0],
                               min_e=[2_603_000.0, 2_618_000.0, np.nan, 2_631_000.0], max_e=[2_611_000.0, 2_618_000.0, np.nan, 2_631_000.0],
                               min_n=[1_203_000.0, 1_203_000.0, np.nan, 1_244_000.0], max_n=[1_203_000.0, 1_203_000.0, np.nan, 1_244_000.0],
                               population=[True, True, True, False]))
    caps = pd.DataFrame(dict(
        capture_id=np.arange(8), group_id=[3, 3, 3, 5, 9, 9, 11, 3],
        capture_e=[2_603_000.0, 2_609_000.0, 2_611_000.0, 2_618_000.0, np.nan, np.nan, 2_631_000.0, 2_604_500.0],
        capture_n=[1_203_000.0] * 4 + [np.nan, np.nan, 1_244_000.0, 1_203_000.0],
        capture_supported=[True] * 7 + [False], population=[True] * 6 + [False, True], capture_track=[0, 0, 0, 1, 0, 0, 3, 0]))
    bt, summ = DP.block_table(groups, caps, 10_000.0)
    assert bt['group_id'].tolist() == [3, 5, 9, 11] and bt['supported_captures'].tolist() == [3, 1, 2, 0]
    assert bt['has_coordinate'].tolist() == [True, True, False, True] and bt['block_B_o0'][2] == -1 - 9     # its own unit
    assert bt['block_B_o0'][0] != bt['block_B_o0'][1] and bt['block_double_o0'][0] == bt['block_double_o0'][1]
    assert bt['cross_B_o0'].tolist() == [1, 0, 0, 0]                    # the capture at E = 2,611,000 lies in the next 10-km block
    assert bt['cross_double_o0'].tolist() == [0, 0, 0, 0] and bt['cross_half_o0'].tolist() == [2, 0, 0, 0]
    assert bt['extent_diag_m'][0] == 8_000.0
    s = summ['schemes']['B_o0']
    assert s['occupied_blocks'] == 3 and s['cross_block_captures'] == 1 and abs(s['cross_block_mass'] - 1 / 6) < 1e-12
    assert s['by_capture_track']['selection']['occupied'] == 1 and s['by_capture_track']['test']['occupied'] == 0
    assert summ['groups_without_coordinate'] == 1 and summ['supported_captures_in_groups_without_coordinate'] == 2
    assert summ['route_extent_m']['groups_longer_than_side'] == dict(half=1, B=0, double=0)
    assert len([c for c in bt.columns if c.startswith('block_')]) == 12


# ------------------------------------------------------------------------------------------------------------ end to end
def world(seed=21, n=560, D=32, extent=60_000.0):
    """A synthetic fit partition with coordinates, groups and group-disjoint halves; tokens with a spatially correlated
    content coefficient and a spatially correlated noise level (so losses and scores are spatially dependent)."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, extent, size=(n, 2)) + np.array([2_600_000.0, 1_150_000.0])
    group = np.arange(n)
    group[:45] = np.repeat(np.arange(15), 3)
    xy[:45] = xy[np.repeat(np.arange(0, 45, 3), 3)] + rng.normal(scale=40.0, size=(45, 2))
    group = np.unique(group, return_inverse=True)[1]
    half = (DP.hstream('test-half', np.arange(group.max() + 1, dtype=np.uint64)) & np.uint64(1)).astype(np.int8)[group]
    f = shot_noise(xy - xy.min(0), 5_000.0, 5, seed + 1, extent)
    W0 = np.linalg.qr(rng.normal(size=(D, 4)))[0]
    mu0 = 0.15 * rng.normal(size=(64, D))
    sigma = 0.08 + 0.12 / (1 + np.exp(-2 * f[:, 4]))

    def signal(p, cells, r):
        return mu0[cells] + (W0 @ (0.5 * f[p, :4]))[None] + sigma[p] * r.normal(size=(len(cells), D))
    views = make_views(seed + 2, n_caps=n, D=D, sizes=(1, 2, 4, 6, 9), max_views=2, signal=signal)
    return dict(views=views, xy=xy, group=group, half=half, n=n, D=D)


def units_of(views, D, nvc, size=97):
    return [(u, (lambda vs=views[a:a + size]: [batch_of(vs, D, nvc)])) for u, a in enumerate(range(0, len(views), size))]


@pytest.fixture(scope='module')
def synthetic(tmp_path_factory):
    w = world()
    D = w['D']
    st = tmp_store(tmp_path_factory.mktemp('dep'), D=D)
    cap = np.array([d['cap'] for d in w['views']])
    nvc = dict(enumerate(np.bincount(cap).tolist()))
    for name, code in (('fitA', 0), ('fitB', 1)):
        vs = [d for d in w['views'] if w['half'][d['cap']] == code]
        MO.run_pass(st, 'out', name, 'capture', units_of(vs, D, nvc), D, CPU,
                    dict(n_captures=len({d['cap'] for d in vs}), n_views=len(vs)), every=3)
    fit = MO.load_moments(st, 'fit')
    MO.eig_unit(st, st.path('out', 'spectra', 'x').parent, 'fit_cell', fit, 'cell', 20)      # common basis of rank 20 < D
    panel = [d for d in w['views'] if d['cap'] % 7 != 0]                                    # the development panel: whole captures
    vt = views_table(panel, half=w['half'], xy=w['xy'], group=w['group'])
    n = w['n']
    captures = pd.DataFrame(dict(capture_id=np.arange(n + 40), group_id=np.r_[w['group'], w['group'].max() + 1 + np.arange(40)],
                                 capture_supported=True, population=True,
                                 capture_e=np.r_[w['xy'][:, 0], w['xy'][:40, 0] + 500.0], capture_n=np.r_[w['xy'][:, 1], w['xy'][:40, 1]],
                                 capture_track=np.r_[np.zeros(n, np.int8), np.ones(40, np.int8)]))
    g = captures.groupby('group_id')
    groups = pd.DataFrame(dict(group_id=g['capture_e'].median().index.to_numpy(), median_e=g['capture_e'].median().to_numpy(),
                               median_n=g['capture_n'].median().to_numpy(), min_e=g['capture_e'].min().to_numpy(),
                               max_e=g['capture_e'].max().to_numpy(), min_n=g['capture_n'].min().to_numpy(),
                               max_n=g['capture_n'].max().to_numpy(), population=True))
    batches = lambda: iter([batch_of(panel[a:a + 61], D) for a in range(0, len(panel), 61)])
    return dict(w=w, st=st, panel=panel, vt=vt, captures=captures, groups=groups, batches=batches, D=D)


def test_pilot_end_to_end_and_resume(synthetic, monkeypatch):
    s = synthetic
    st, D = s['st'], s['D']
    d = st.out / 'dependence'
    monkeypatch.setenv(DP.UNTIL, 'bases')                                  # engineering stop: half bases only, no table
    assert DP.pilot(st, s['vt'], s['batches'], s['captures'], s['groups'], CPU, source=dict(test=1), threads=2, gemm=F64) is None
    assert (d / 'eig_fitA_cell.json').exists() and (d / 'endpoints.json').exists() and not (d / 'dependence.json').exists()
    monkeypatch.delenv(DP.UNTIL)
    r = DP.pilot(st, s['vt'], s['batches'], s['captures'], s['groups'], CPU, source=dict(test=1), threads=2, gemm=F64)
    res = r['result']
    assert all(p.exists() for p in r['products']) and len(set(map(str, r['products']))) == len(r['products'])
    assert res['half_models']['fitA']['eig_reused'] and res['endpoints']['reused']          # units of the stopped run
    assert not res['half_models']['fitA']['scoring']['reused']
    js = json.loads((d / 'dependence.json').read_text())
    assert js['b'] == res['freeze']['b'] and js['B'] == res['freeze']['B'] and js['status'] in ('resolved', 'unresolved')
    assert js['uncertified'] is False and set(js['diagnostics']) == {'T', 'S', 'signed_residual', 'geographic_residual', 'residual_norm_outside'}
    assert set(js['diagnostics']['geographic_residual']['series']) == {'donors_64', 'donors_128', 'donors_256'}
    assert js['diagnostics']['residual_norm_outside']['enters_b'] is False and not js['common_basis']['complete']
    # the stored status is the rule applied to the stored curves
    again = DP.freeze(json.loads(json.dumps(js['diagnostics'])))
    assert (again['status'], again['b'], again['B']) == (js['status'], js['b'], js['B'])
    # endpoints: the fit captures only (track 0), by the ledger
    fitc = s['captures'][s['captures']['capture_track'] == 0]
    assert js['endpoints']['captures'] == len(fitc) and js['annuli']['edges_m'][0] == js['endpoints']['lower_endpoint_m']
    assert js['annuli']['edges_m'][-1] >= js['endpoints']['domain_diameter_m'] > js['annuli']['edges_m'][-2]
    # panel table against the dense reference with the opposite half's stored model
    tab = pd.read_parquet(d / 'panel.parquet')
    w = s['w']
    caps = np.unique([v['cap'] for v in s['panel']])
    assert tab['capture_id'].tolist() == caps.tolist() and np.array_equal(tab['half'].to_numpy(), w['half'][caps])
    assert np.array_equal(tab['scored_by'].to_numpy(), 1 - w['half'][caps])                # scored by the OPPOSITE half's model
    Wfit = MO.load_basis(st, 'fit_cell')
    fitm = MO.load_moments(st, 'fit')
    checked = 0
    for name, code in (('fitA', 0), ('fitB', 1)):
        hm = MO.load_moments(st, name)
        rank = js['half_models'][name]['rank']
        assert js['half_models'][name]['complete'] and 1 <= rank <= D and js['half_models'][name]['retention_at_rank'] >= 0.95
        w_all = np.load(d / f'eig_{name}_cell_values.npy')
        ret = 1 - (js['half_models'][name]['trace_cell_centred'] - np.r_[0, np.cumsum(w_all)]) / js['half_models'][name]['D_half']
        assert ret[rank] >= 0.95 > ret[rank - 1]                                           # the smallest rank reaching .95
        W = np.load(d / f'eig_{name}_cell_vectors.npy')[:, :rank]
        mine = [v for v in s['panel'] if w['half'][v['cap']] == 1 - code]
        ref = reference(mine, W, hm, Wfit, fitm)
        resid = np.load(d / f'resid_{name}.npy')
        score = np.load(d / f'score_{name}.npy')
        ids = np.load(d / f'score_{name}.npz')['capture_id']
        for p, o in ref.items():
            row = tab[tab['capture_id'] == p].iloc[0]
            assert abs(row['T'] - o['t']) < 1e-9 and abs(row['T_constant'] - o['d1']) < 1e-9 and row['n_views'] == o['n_views']
            k = int(np.searchsorted(ids, p))
            assert np.allclose(score[k], o['score'], atol=1e-6)
            if 's' in o:
                assert abs(row['S'] - o['s']) < 1e-9 and abs(row['resid_norm'] - np.sqrt(o['resid_sq'])) < 1e-8
                assert np.allclose(resid[k], o['coord'], atol=1e-6)
                assert abs(row['resid_norm_outside'] - np.sqrt(max(o['resid_sq'] - o['coord'] @ o['coord'], 0))) < 1e-5
            else:
                assert np.isnan(row['S']) and np.isnan(row['resid_norm']) and np.isfinite(row['T'])
            checked += 1
    assert checked == len(caps) and js['panel']['without_S_task'] == int(tab['S'].isna().sum()) > 0
    # geographic residual: donors of the opposite half, inverse-distance mean, own group never a donor
    Z = np.full((len(tab), Wfit.shape[1]), np.nan)
    for name in ('fitA', 'fitB'):
        ids = np.load(d / f'score_{name}.npz')['capture_id']
        Z[np.searchsorted(caps, ids)] = np.load(d / f'score_{name}.npy')
    xy = tab[['capture_e', 'capture_n']].to_numpy()
    for r_ in (0, 17, 203):
        opp = np.flatnonzero(tab['half'].to_numpy() != tab['half'][r_])
        dist = np.hypot(*(xy[opp] - xy[r_]).T)
        o = np.lexsort((opp, dist))[:128]
        wgt = 1.0 / np.maximum(dist[o], 1.0)
        e = Z[r_] - (wgt[:, None] * Z[opp[o]]).sum(0) / wgt.sum()
        assert abs(tab['geo_resid_norm_128'][r_] - np.linalg.norm(e)) < 1e-5 and tab['donors_128'][r_] == 128
        assert tab['donor_nearest_m'][r_] == pytest.approx(dist[o[0]])
    for code in (0, 1):
        di = js['donors'][f'targets_half_{code}']
        assert di['targets'] == int((tab['half'] == code).sum()) and di['donor_panel'] == int((tab['half'] == 1 - code).sum())
        assert di['insufficient']['256'] == (di['targets'] if di['donor_panel'] < 256 else 0) and di['without_any_donor'] == 0
        assert (tab['donors_256'][tab['half'] == code] == min(256, di['donor_panel'])).all()
    # pairs: different groups only; saved distances and bins
    z = np.load(d / 'pairs.npz')
    gid = tab['group_id'].to_numpy()
    for name in ('random', 'near'):
        i, j = z[f'{name}__first'], z[f'{name}__second']
        assert np.all(gid[i] != gid[j]) and np.allclose(z[f'{name}__distance_m'], np.hypot(*(xy[i] - xy[j]).T))
        assert np.array_equal(z[f'{name}__bin'], DP.octave_bins(z[f'{name}__distance_m'], np.array(js['annuli']['edges_m'])))
    assert js['designs']['random']['drawn'] == 100_000 and js['designs']['random']['kept'] == len(z['random__first'])
    # a scalar curve recomputed from the saved table and pairs
    c = js['diagnostics']['T']['series']['T']['curves']['random']
    i, j, b = z['random__first'], z['random__second'], z['random__bin']
    T = tab['T'].to_numpy()
    for a in c['annuli']:
        m = (b >= a['octaves'][0] + 1) & (b <= a['octaves'][1] + 1)
        assert a['pairs'] == m.sum() and (a['corr'] is None or abs(a['corr'] - np.corrcoef(T[i[m]], T[j[m]])[0, 1]) < 1e-9)
        assert a['groups_first'] == len(np.unique(gid[i[m]])) and a['resolved'] == (min(a['groups_first'], a['groups_second']) >= 200)
    assert any(a['resolved'] for a in c['annuli'])
    # blocks: every group of the ledger, sides from B
    bt = pd.read_parquet(d / 'blocks.parquet')
    assert len(bt) == len(s['groups']) and js['blocks']['sides_m'] == DP.block_sides(js['B'])
    assert bt['supported_captures'].sum() == len(s['captures'])
    # resume: every unit is reused and the result is identical
    r2 = DP.pilot(st, s['vt'], s['batches'], s['captures'], s['groups'], CPU, source=dict(test=1), threads=2, gemm=F64)
    js2 = r2['result']
    assert js2['half_models']['fitB']['scoring']['reused'] and js2['half_models']['fitB']['eig_reused'] and js2['endpoints']['reused']
    strip = lambda x: json.dumps({k: v for k, v in json.loads(json.dumps(x, default=str)).items()
                                  if k not in ('seconds', 'memory', 'half_models', 'endpoints')}, sort_keys=True)
    from explanatory_axes.multilevel.store import clean
    assert strip(clean(js2)) == strip(clean(res))
    # a changed panel recomputes the scoring units (identity bound to the views)
    vt2 = s['vt'].copy()
    vt2.loc[vt2['n_usable'] >= 4, 's25_query_bits'] = np.uint64(0)        # those views lose their task
    q = vt2['s25_query_bits'].to_numpy()
    assert (q == 0).sum() > (s['vt']['s25_query_bits'].to_numpy() == 0).sum()
    r3 = DP.pilot(st, vt2, s['batches'], s['captures'], s['groups'], CPU, source=dict(test=1), threads=2, gemm=F64)
    assert not r3['result']['half_models']['fitA']['scoring']['reused'] and r3['result']['half_models']['fitA']['eig_reused']
    assert r3['result']['panel']['without_S_task'] > js['panel']['without_S_task']


def test_half_unit_incomplete_rank(synthetic):
    st = synthetic['st']
    d = st.path('out', 'dependence_k2', 'x').parent
    m, W, rank, isha = DP.half_unit(st, d, 'fitA', 2)
    assert W.shape == (synthetic['D'], 2) and rank['rank'] == 2 and rank['complete'] is False and rank['needed'] > 2
    assert rank['retention_at_rank'] < 0.95 and (d / 'eig_fitA_cell.json').exists()
