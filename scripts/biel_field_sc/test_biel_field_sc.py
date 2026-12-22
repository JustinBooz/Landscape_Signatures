"""Known-answer battery of the shared geography / campaign variation generation (CPU only; synthetic data and fixture folders; no real row is
read). Run: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m pytest -q scripts/biel_field_sc/test_biel_field_sc.py --junitxml <xml>

Sections: exactness (laws, centring, prior scale, residual diagnostics, masks, weights), limiting cases (balancing-only = the r3 field;
infinite prior = the residual-free field), recovery where identifiable and flagging / withholding where not (eight synthetic worlds),
negative controls (collapse, erasure, permuted labels, leakage), engineering (exact resume, immutability, bindings, sidecars, payload
authentication, verification, pooled acceptance, driver failure injection, fail-closed forecast, receipt references)."""
import os, sys, json, tempfile, subprocess, hashlib, time, math, copy
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import numpy as np, torch, pytest
from pathlib import Path
from biel_field_sc import synthetic as SY, stages as ST, laws as LW, scfield as SF, data as DA, overlap as OV, release as RL, fitting as FT, common as CM, evaluate as EVS
from biel_field_ms_r3.scores import es_mixture
torch.set_num_threads(4)
LOG = lambda m: None
R = CM.REPO; PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
_CACHE = {}


def tiny(M=6, residual=True, q=3, seed=1, cp=(0, 0, 1, 1, 1, 2), caps=(3., 1., 2., 2., 4., 5.)):
    cp = np.asarray(cp); caps = np.asarray(caps); P = int(cp.max()) + 1; cpt = np.bincount(cp, weights=caps, minlength=P); op = cpt / cpt.sum(); okp = caps / cpt[cp]
    torch.manual_seed(seed); m = SF.SharedCampaignField(M, SY.FOOT, [250.0, 125.0], 2, 8, np.log(np.ones(M) / M), cp, op, okp, q=q, residual=residual, seed=seed)
    with torch.no_grad():
        m.mlp[-1].weight.normal_(0, 0.5)
        if residual: m.mu.normal_(); m.e.normal_()
    return m, cp, op, okp


def trained(kind, variants=('control', 'sc', 'sc_free'), seed=0, cfg=None, tau=None, M=48, tag=''):
    key = (kind, tuple(variants), seed, json.dumps(cfg, sort_keys=True, default=str) if cfg else '', tau, M, tag)
    if key in _CACHE: return _CACHE[key]
    T, truth = SY.world(kind, seed=seed); fit, stop, sc, unit = SY.split(T, truth); out = {}
    for v in variants:
        S = SY.setup(T, fit, stop, unit, v, cfg=cfg or SY.SYNTH_CFG, M=M, tau=tau, scored=sc if len(sc) else None); d = Path(tempfile.mkdtemp()) / v
        st = ST.train(S, cfg or SY.SYNTH_CFG, d, 'cpu', LOG); out[v] = (S, st, d)
    _CACHE[key] = (T, truth, fit, stop, sc, unit, out); return _CACHE[key]


def es_scored(S, T, rows, mode):
    """Energy scores of a law on held-out rows (any subset of the setup's scored rows; their atom distances are selected by position)."""
    sc_all = S['scored']; pos = np.searchsorted(sc_all, rows); assert np.array_equal(sc_all[pos], rows)
    pi = LW.field_pi(S['model'], T, rows, mode); A = S['A']
    return LW.es_panel(pi, A['d_bands_scored'][pos], A['d_img_scored'][pos], A['Dpp_bands'], A['Dpp_img'], T.rel(rows), T.rel(S['atoms']))['es_bands'], pi


# ================================================================================================================ exactness
def test_predictive_matches_brute_force_with_masks_exclusion_and_solo_provider():
    m, cp, op, okp = tiny(); X = torch.tensor([[100., 200.], [700., 650.], [400., 900.], [880., 120.]], dtype=torch.float64); prov = torch.tensor([0, 1, 2, 1])
    g = torch.Generator().manual_seed(3); mask = torch.rand(4, 6, generator=g) < 0.3; mask[:, 0] = False
    with torch.no_grad(): lg = m.logits(X).masked_fill(mask, float('-inf')); T = m.tilts(); U = m.U(); a = m.raw_codes(); c = m.omega_k @ a
    assert torch.allclose(T, (a - c[None]) @ U.T, atol=1e-6)   # entering codes are centred at the size-biased mean
    sm = lambda v: torch.softmax(v, -1)
    for mode in ('provider', 'any', 'shared'):
        got = SF.predictive(m, X, prov, mode, mask=mask)
        for i in range(4):
            if mode == 'shared': ref = sm(lg[i])
            elif mode == 'provider': ref = sum(okp[k] * sm(lg[i] + T[k]) for k in range(6) if cp[k] == int(prov[i]))
            else: ref = sum(op[cp[k]] * okp[k] * sm(lg[i] + T[k]) for k in range(6))
            assert torch.allclose(got[i], ref.float(), atol=1e-6), (mode, i)
        assert torch.allclose(got.sum(-1), torch.ones(4), atol=1e-5) and float(got[mask].abs().max()) == 0.0
    ex = torch.tensor([1, 4, 5, 2]); got = SF.predictive(m, X, prov, 'provider', exclude_kidx=ex, mask=mask)
    for i in range(4):
        p = int(prov[i]); ks = [k for k in range(6) if cp[k] == p and k != int(ex[i])]
        if ks: ref = sum(okp[k] * sm(lg[i] + T[k]) for k in ks) / sum(okp[k] for k in ks)
        else: ref = sum(op[cp[k]] * okp[k] * sm(lg[i] + T[k]) for k in range(6) if cp[k] != p) / sum(op[cp[k]] * okp[k] for k in range(6) if cp[k] != p)   # solo provider: the other providers' mixture
        assert torch.allclose(got[i], ref.float(), atol=1e-6), i
    got = SF.predictive(m, X, prov, 'any', exclude_kidx=ex, mask=mask)
    for i in range(4):
        parts = []
        for pp in range(3):
            kk = [k for k in range(6) if cp[k] == pp and k != int(ex[i])]
            if not kk: continue
            parts.append(op[pp] * sum(okp[k] * sm(lg[i] + T[k]) for k in kk) / sum(okp[k] for k in kk))
        ref = sum(parts); ref = ref / ref.sum(); assert torch.allclose(got[i], ref.float(), atol=1e-6), i


def test_zero_code_law_differs_from_averaged_probabilities():
    m, cp, op, okp = tiny(); X = torch.tensor([[300., 300.]], dtype=torch.float64); prov = torch.tensor([1])
    assert float((SF.predictive(m, X, prov, 'shared') - SF.predictive(m, X, prov, 'any')).abs().max()) > 1e-3


def test_centring_weighted_means_are_zero_and_predictions_invariant_to_a_common_code_shift():
    m, cp, op, okp = tiny()
    with torch.no_grad():
        mu, e = m.centred(); assert float((m.omega_p[:, None] * mu).sum(0).abs().max()) < 1e-6
        for p in range(3): assert float((m.omega_kp[torch.as_tensor(cp == p)][:, None] * e[torch.as_tensor(cp == p)]).sum(0).abs().max()) < 1e-6
        assert float((m.omega_k[:, None] * m.codes()).sum(0).abs().max()) < 1e-6
        X = torch.tensor([[100., 200.], [650., 700.]], dtype=torch.float64); prov = torch.tensor([0, 2]); before = {md: SF.predictive(m, X, prov, md) for md in ('provider', 'any', 'shared')}
        shift = torch.randn(m.q); m.mu += shift[None]   # a common shift of every raw code changes nothing (removed in the forward pass)
        for md, b in before.items(): assert torch.allclose(SF.predictive(m, X, prov, md), b, atol=1e-5), md


def test_prior_scale_matches_an_autograd_second_derivative():
    """The analytic curvature equals autograd's second derivative along every appearance direction, row by row, at the field's laws and
    at the rows' own-campaign laws (non-zero codes), with own-campaign masking; the measurement is its capture-weighted mean; a mean that is
    not positive is refused (strict) or reported (not strict)."""
    torch.manual_seed(0); M, n = 7, 40; m, cp, op, okp = tiny(M=M); g = np.random.default_rng(0); A = g.normal(size=(M, 5)); Y = g.normal(size=(n, 5))
    Dpp = np.linalg.norm(A[:, None] - A[None], axis=-1); d = np.linalg.norm(Y[:, None] - A[None], axis=-1); X = g.uniform(0, 1000, (n, 2)); w = g.uniform(0.2, 1.0, n)
    cap = np.arange(n); unit = g.integers(0, 3, n); acap = np.arange(100, 100 + M); aunit = g.integers(0, 3, M); aunit[0] = 9; kidx = g.integers(0, len(cp), n)
    U = m.U().detach().double(); xa = torch.from_numpy(X); D64 = torch.from_numpy(Dpp); mk = torch.from_numpy(aunit[None, :] == unit[:, None]); means = {}
    for own in (False, True):
        LG = (m.campaign_logits(xa, torch.from_numpy(kidx)) if own else m.logits(xa)).detach().double()
        an = SF.curvature_along(LG, mk, U, torch.from_numpy(d), D64); ag = torch.zeros_like(an)
        for i in range(n):
            for j in range(U.shape[1]):
                t = torch.zeros((), dtype=torch.float64, requires_grad=True)
                f = es_mixture(torch.softmax((LG[i] + t * U[:, j]).masked_fill(mk[i], float('-inf')), -1)[None], torch.from_numpy(d[i:i + 1]), D64)[0]
                g1, = torch.autograd.grad(f, t, create_graph=True); g2, = torch.autograd.grad(g1, t); ag[i, j] = g2
        assert torch.allclose(an, ag, rtol=1e-9, atol=1e-12); means[own] = float((torch.from_numpy(w) * an.mean(1)).sum() / w.sum())
        k = SF.measure_kappa(m, X, d, w, cap, unit, acap, aunit, Dpp, 'own_campaign', n_rows=n, seed=0, kidx=kidx if own else None, strict=False)
        assert k['at'] == ('own campaign laws' if own else 'field laws') and abs(k['h'] - means[own]) < 1e-9 * max(1.0, abs(means[own])) and k['positive'] == (means[own] > 0)
    assert abs(means[True] - means[False]) > 1e-6   # the codes move the operating point (the own-campaign laws are where the prior acts)
    with pytest.raises(ValueError, match='prior scale refused'): SF.measure_kappa(m, X, d * 0, w, cap, unit, acap, aunit, Dpp * 0, 'own_campaign', n_rows=n)


def test_prior_is_recalibrated_before_every_epoch_and_the_best_state_keeps_its_own():
    T, truth = SY.world('sparse', seed=0); fit, stop, sc, unit = SY.split(T, truth); cfg = json.loads(json.dumps(SY.SYNTH_CFG)); cfg['field'].update(epochs=4, patience=50)
    S = SY.setup(T, fit, stop, unit, 'sc', cfg=cfg); d = Path(tempfile.mkdtemp()) / 'p'; st = ST.train(S, cfg, d, 'cpu', LOG)
    cv = json.load(open(d / 'curves.json')); path = [c['epoch_record'] for c in cv]; assert [p['epoch'] for p in path] == list(range(len(cv)))
    hs = [p['measurement']['h'] for p in path]; assert len(set(hs)) == len(hs) and max(hs) > 1.2 * hs[0]   # re-measured each epoch; the learned directions carry more curvature
    assert all(abs(p['lambda_campaign'] - p['measurement']['kappa'] * cfg['residual']['W0_campaign']) < 1e-6 * p['lambda_campaign'] for p in path)   # lambda lives in a float32 buffer
    fr = json.load(open(d / 'fit_record.json')); b = st['best_epoch']; assert fr['prior']['at_best']['epoch'] == b and abs(fr['prior']['lambda_campaign'] - path[b]['lambda_campaign']) < 1e-9 * path[b]['lambda_campaign']
    assert abs(float(torch.load(d / 'field_model.pt', weights_only=False)['model']['lam_e']) - path[b]['lambda_campaign']) < 1e-6 * path[b]['lambda_campaign']
    with pytest.raises(ValueError, match='kappa_calibration'):
        c2 = json.loads(json.dumps(cfg)); c2['residual'].pop('kappa_calibration'); ST.train(SY.setup(T, fit, stop, unit, 'sc', cfg=c2), c2, Path(tempfile.mkdtemp()) / 'q', 'cpu', LOG)


def test_curvature_matrix_equals_the_autograd_hessian_along_the_appearance_directions():
    torch.manual_seed(0); M, n, q = 7, 12, 3; g = np.random.default_rng(1); U = torch.from_numpy(g.normal(size=(M, q))); lg = torch.from_numpy(g.normal(size=(n, M)))
    A = g.normal(size=(M, 4)); Y = g.normal(size=(n, 4)); Dp = torch.from_numpy(np.linalg.norm(A[:, None] - A[None], axis=-1)); d = torch.from_numpy(np.linalg.norm(Y[:, None] - A[None], axis=-1))
    mk = torch.from_numpy(g.uniform(size=(n, M)) < 0.25); mk[:, 0] = False
    Hm = SF.curvature_matrix(lg, mk, U, d, Dp)
    for i in range(n):
        f = lambda z: es_mixture(torch.softmax((lg[i] + U @ z).masked_fill(mk[i], float('-inf')), -1)[None], d[i:i + 1], Dp)[0]
        assert torch.allclose(Hm[i], torch.autograd.functional.hessian(f, torch.zeros(q, dtype=torch.float64)), rtol=1e-9, atol=1e-12)
    assert torch.allclose(torch.diagonal(Hm, dim1=1, dim2=2), SF.curvature_along(lg, mk, U, d, Dp), rtol=1e-12, atol=1e-14)


def test_residual_diagnostics_differentiate_the_all_row_centred_objective_for_campaign_and_provider_codes():
    """Review r1, R1-1: the conditional Hessians of the ALL-row pointwise objective through the global centring (raw e_k and raw mu_p),
    with several campaigns per provider, unbalanced capture shares and row weights, non-zero codes and own-campaign masking, equal autograd
    of the actual model objective; the shrinkage proxies follow from them; no sampling uncertainty is reported."""
    torch.manual_seed(3); g = np.random.default_rng(2); M, n, q = 9, 90, 3; cp = np.array([0, 0, 1, 1, 1, 2]); caps = np.array([5., 1., 9., 2., 2., 3.])
    P = 3; cpt = np.bincount(cp, weights=caps, minlength=P); op = cpt / cpt.sum(); okp = caps / cpt[cp]
    m = SF.SharedCampaignField(M, SY.FOOT, [250., 125.], 2, 8, np.log(np.ones(M) / M), cp, op, okp, q=q, seed=4)
    with torch.no_grad(): m.mlp[-1].weight.normal_(0, 0.5); m.mu.normal_(0, .3); m.e.normal_(0, .3); m.lam_e.fill_(.3); m.lam_mu.fill_(.2)
    X = g.uniform(0, 1000, (n, 2)); kidx = g.integers(0, len(cp), n); Y, At = g.normal(size=(n, 4)), g.normal(size=(M, 4))
    d = np.linalg.norm(Y[:, None] - At[None], axis=-1); D = np.linalg.norm(At[:, None] - At[None], axis=-1); w = g.uniform(.1, 2.0, n); cap = np.arange(n); unit = kidx.copy(); ac, au = np.arange(100, 100 + M), np.arange(M) % len(cp)
    R_, Rp = SF.residual_diagnostics(m, X, d, w, cap, unit, kidx, ac, au, D, 'own_campaign')
    with torch.no_grad(): base = m.logits(torch.from_numpy(X)).double(); U = m.U().double(); e0, mu0 = m.e.double().clone(), m.mu.double().clone()
    om = m.omega_k.double(); ki, cpt_ = torch.from_numpy(kidx), torch.from_numpy(cp); mask = SF.own_mask(torch.from_numpy(ac), torch.from_numpy(au), torch.from_numpy(cap), torch.from_numpy(unit), 'own_campaign')
    def total(delta, kind, index):
        e, mu = e0.clone(), mu0.clone()
        if kind == 'campaign': e[index] = e[index] + delta
        else: mu[index] = mu[index] + delta
        codes = mu[cpt_] + e; centred = codes - (om @ codes)[None]
        return (torch.from_numpy(w) * es_mixture(torch.softmax((base + centred[ki] @ U.T).masked_fill(mask, -torch.inf), -1), torch.from_numpy(d), torch.from_numpy(D))).sum()
    z = torch.zeros(q, dtype=torch.float64)
    for kind, count, lam, Rd in (('campaign', len(cp), .3, R_), ('provider', P, .2, dict(shrinkage=Rp['shrinkage'], shrinkage_mean=Rp['shrinkage_mean'], H_trace=Rp['H_trace']))):
        for k in range(count):
            H = torch.autograd.functional.hessian(lambda zz: total(zz, kind, k), z).numpy(); Hs = (H + H.T) / 2
            assert abs(np.trace(H) - Rd['H_trace'][k]) < 1e-6 * max(1.0, abs(np.trace(H))), (kind, k, np.trace(H), Rd['H_trace'][k])
            assert abs(2 * lam / (max(np.linalg.eigvalsh(Hs).max(), 0) + 2 * lam) - Rd['shrinkage'][k]) < 1e-6
            if np.linalg.eigvalsh(Hs).min() + 2 * lam > 0: assert abs(np.trace(2 * lam * np.linalg.inv(Hs + 2 * lam * np.eye(q))) / q - Rd['shrinkage_mean'][k]) < 1e-6
    # the own-row restriction of iteration 1 differs (the indirect effects through the centring are not negligible here)
    own = np.zeros(q); k = int(np.argmax(m.omega_k.numpy()))
    assert float(m.omega_k[k]) > 0.3 and np.all(np.isnan(R_['sd_rms'])) and 'NOT included' in SF.DIAGNOSTICS_DEFINITION and 'not measured fractions removed' in SF.DIAGNOSTICS_DEFINITION


def test_batch_loss_masks_own_campaign_and_reports_the_prior_without_adding_it():
    m, cp, op, okp = tiny(M=6); m.lam_e.fill_(0.3); m.lam_mu.fill_(0.2); X = torch.tensor([[100., 100.], [800., 800.]], dtype=torch.float64); d = torch.rand(2, 6); Dpp = torch.cdist(torch.randn(6, 3), torch.randn(6, 3)).abs(); Dpp = (Dpp + Dpp.T) / 2; Dpp.fill_diagonal_(0)
    ac = torch.arange(6); au = torch.tensor([0, 0, 1, 1, 2, 2]); cap = torch.tensor([50, 51]); unit = torch.tensor([0, 2]); kidx = torch.tensor([0, 3]); w = torch.tensor([1.0, 0.5])
    loss, parts = SF.batch_loss(m, X, d, w, cap, unit, kidx, ac, au, Dpp, 'own_campaign', 10.0)
    with torch.no_grad():
        lg = m.campaign_logits(X, kidx).masked_fill(SF.own_mask(ac, au, cap, unit, 'own_campaign'), float('-inf')); pi = torch.softmax(lg, -1)
        assert float(pi[0, :2].sum()) == 0.0 and float(pi[1, 4:].sum()) == 0.0
        assert abs(float(loss) - float((w * es_mixture(pi, d, Dpp)).sum() / w.sum())) < 1e-6
        assert abs(parts['pen'] - float(0.3 * (m.e ** 2).sum() + 0.2 * (m.mu ** 2).sum()) / 10.0) < 1e-6


def test_capped_weights_known_answer():
    T, truth = SY.world('sparse', seed=1); fit = np.flatnonzero(truth['role'] == 'fit'); unit = T.campaign.copy()
    w, rep = DA.capped_weights(T, fit, unit, radius_m=50.0, tau=2.0); wc = DA.capture_weights(T.capture, fit)
    assert np.all(w <= wc + 1e-12) and rep['share_capped'] >= 0
    import pandas as pd
    vc = pd.Series(T.campaign[fit]).value_counts(); single = np.isin(T.campaign[fit], vc.index[vc == 1].values); assert single.sum() >= 60 and np.allclose(w[single], wc[single])
    w_inf, _ = DA.capped_weights(T, fit, unit, 50.0, float('inf')); assert np.allclose(w_inf, wc)
    # a dense synthetic drive: 20 captures within 10 m of one point, tau = 4: each capture weighs 4 / 20
    xy = np.r_[np.random.default_rng(0).uniform(495, 505, (20, 2)), [[900., 900.]]]; S2 = SY.SynthTable(xy, np.arange(21), np.zeros(21, int), np.r_[np.zeros(20, int), [1]], np.ones((21, 32)), D=8)
    w2, _ = DA.capped_weights(S2, np.arange(21), S2.campaign.copy(), 50.0, 4.0); assert np.allclose(w2[:20], 0.2) and w2[20] == 1.0


# ================================================================================================================ limiting cases
def test_a_non_positive_curvature_keeps_the_previous_prior_after_epoch_0_and_fails_closed_at_epoch_0(monkeypatch):
    T, truth = SY.world('sparse', seed=0); fit, stop, sc, unit = SY.split(T, truth); cfg = json.loads(json.dumps(SY.SYNTH_CFG)); cfg['field'].update(epochs=3, patience=50)
    real = SF.measure_kappa; calls = []
    def fake(*a, **k):
        r = real(*a, **dict(k, strict=False)); calls.append(r)
        if len(calls) == 2: r = dict(r, h=-abs(r['h']), kappa=-abs(r['kappa']), positive=False)   # epoch 1: a non-positive mean curvature
        if k.get('strict') and not r['positive']: raise ValueError('prior scale refused')
        return r
    monkeypatch.setattr(SF, 'measure_kappa', fake); d = Path(tempfile.mkdtemp()) / 'k'; ST.train(SY.setup(T, fit, stop, unit, 'sc', cfg=cfg), cfg, d, 'cpu', LOG)
    path = [c['epoch_record'] for c in json.load(open(d / 'curves.json'))]
    assert [p['kept_previous'] for p in path] == [False, True, False] and path[1]['lambda_campaign'] == path[0]['lambda_campaign'] and path[2]['lambda_campaign'] != path[0]['lambda_campaign']
    calls.clear()
    def bad(*a, **k):
        r = real(*a, **dict(k, strict=False)); r = dict(r, h=-1.0, kappa=-0.5, positive=False)
        if k.get('strict'): raise ValueError('prior scale refused')
        return r
    monkeypatch.setattr(SF, 'measure_kappa', bad)
    with pytest.raises(ValueError, match='prior scale refused'): ST.train(SY.setup(T, fit, stop, unit, 'sc', cfg=cfg), cfg, Path(tempfile.mkdtemp()) / 'z', 'cpu', LOG)


def test_balancing_only_limit_reproduces_the_r3_field_training():
    """The control with tau = infinity (capture weights), own-capture masking and the r3 starting law is the r3 atom field: identical training."""
    from biel_field_ms_r3 import field as R3F
    T, truth = SY.world('shared_shift', seed=0); fit, stop, sc, unit = SY.split(T, truth); cfg = json.loads(json.dumps(SY.SYNTH_CFG)); cfg['field'].update(epochs=3, patience=50)
    S = SY.setup(T, fit, stop, unit, 'control', cfg=cfg, tau=float('inf')); lm = S['model'].bias.detach().numpy().copy(); d1 = Path(tempfile.mkdtemp()) / 'c'; ST.train(S, cfg, d1, 'cpu', LOG)
    F = cfg['field']; torch.manual_seed(F['seed']); r3 = R3F.FieldModel('multires', 48, SY.FOOT, F['cell_sizes_m'], F['features_per_level'], F['hidden'], lm)
    A = S['A']; wn = DA.capture_weights(T.capture, fit); wn = wn / wn.mean(); ws = DA.capture_weights(T.capture, stop); ws = ws / ws.mean()
    from biel_field_ms_r3 import spatial as R3SP
    I = R3SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); rungs = [(I, R3SP.lattice_nodes(I, r, SY.FOOT)[1]) for r in F['nbr_radii_m']]; pos = np.full(T.n, -1, np.int64); pos[fit] = np.arange(len(fit))
    D = dict(fit=dict(X=T.coords[fit], d=A['d_bands_fit'], w=wn, cap=T.capture[fit]), stop=dict(X=T.coords[stop], d=A['d_bands_stop'], w=ws, cap=T.capture[stop]), atom_cap=T.capture[S['atoms']], Dpp=torch.from_numpy(A['Dpp_bands']), rungs=rungs, pos_in_fit=pos)
    assert F['lam'] > 0; d2 = Path(tempfile.mkdtemp()) / 'r3'; R3F.fit(r3, D, F, d2, 'cpu', LOG, 'b')   # the r3 trainer WITH its neighbourhood term
    a = torch.load(d1 / 'field_model.pt', weights_only=False)['model']; b = torch.load(d2 / 'field_model.pt', weights_only=False)['model']
    for k in b: assert torch.allclose(a[k], b[k], atol=1e-5), k
    ca = json.load(open(d1 / 'curves.json')); cb = json.load(open(d2 / 'curves.json'))
    assert all(abs(x['stop'] - y['stop_es_bands']) < 1e-5 for x, y in zip(ca, cb))


def test_infinite_prior_is_exactly_the_residual_free_field():
    cfg = json.loads(json.dumps(SY.SYNTH_CFG)); cfg['field'].update(epochs=4, patience=50); cfg['residual'].update(W0_campaign=float('inf'), W0_provider=float('inf'))
    T, truth = SY.world('shared_shift', seed=0); fit, stop, sc, unit = SY.split(T, truth)
    S1 = SY.setup(T, fit, stop, unit, 'sc', cfg=cfg); d1 = Path(tempfile.mkdtemp()) / 'a'; ST.train(S1, cfg, d1, 'cpu', LOG)
    S2 = SY.setup(T, fit, stop, unit, 'sc_free', cfg=cfg); d2 = Path(tempfile.mkdtemp()) / 'b'; ST.train(S2, cfg, d2, 'cpu', LOG)
    assert float(S1['model'].mu.detach().abs().max()) == 0.0 and float(S1['model'].e.detach().abs().max()) == 0.0
    a = torch.load(d1 / 'field_model.pt', weights_only=False)['model']; b = torch.load(d2 / 'field_model.pt', weights_only=False)['model']
    for k in b:
        if k.startswith('phi') or k.startswith('mlp') or k == 'bias': assert torch.equal(a[k], b[k]), k


# ================================================================================================================ recovery / withholding
def _app_mass(T, truth, S, rows, mode):
    app = truth['campaigns'].set_index('campaign').appearance; atom_app = app.reindex(truth['campaign_id'][S['atoms']]).values
    return LW.field_pi(S['model'], T, rows, mode)[:, atom_app == 1].sum(1).mean()


def test_shared_shift_transports_the_appearance_mix_and_beats_the_control_where_coverage_is_unrepresentative():
    T, truth, fit, stop, sc, unit, out = trained('shared_shift'); S, Sc, Sf = out['sc'][0], out['control'][0], out['sc_free'][0]
    share = float(np.sum(S['CI']['captures'][[k for k, nm in enumerate(S['CI']['key_names']) if truth['campaigns'].set_index('campaign').appearance[int(nm.split('c')[-1])] == 1]]) / S['CI']['captures'].sum())
    north = sc[T.coords[sc, 1] > 500]; south = sc[T.coords[sc, 1] <= 500]
    mn, ms = _app_mass(T, truth, S, north, 'provider'), _app_mass(T, truth, S, south, 'provider')
    assert abs(mn - share) < 0.06 and abs(ms - share) < 0.06 and abs(mn - ms) < 0.03          # the population mix is carried to every place
    cn, cs = _app_mass(T, truth, Sc, north, 'plain'), _app_mass(T, truth, Sc, south, 'plain')
    assert cn > mn + 0.03 and (cn - cs) > 3 * abs(mn - ms) + 0.03                                 # the control follows the local (unrepresentative) coverage
    app = truth['campaigns'].set_index('campaign').appearance; north0 = north[app.reindex(truth['campaign_id'][north]).values == 0]   # held-out appearance-0 photographs of the north
    e_sc, _ = es_scored(S, T, north0, 'provider'); e_c, _ = es_scored(Sc, T, north0, 'plain'); assert e_sc.mean() < e_c.mean() - 0.05   # where the control is known to be wrong
    e_n_sc, _ = es_scored(S, T, north, 'provider'); e_n_c, _ = es_scored(Sc, T, north, 'plain'); assert e_n_sc.mean() < e_n_c.mean()   # over every northern held-out photograph too (a small gain: the score is flat in the mixture weight)
    print(f'north: sc {e_n_sc.mean():.5f} control {e_n_c.mean():.5f}; north appearance 0: sc {e_sc.mean():.5f} control {e_c.mean():.5f}')
    e_all_sc, _ = es_scored(S, T, sc, 'provider'); e_all_f, _ = es_scored(Sf, T, sc, 'plain'); assert e_all_sc.mean() < e_all_f.mean()
    codes = S['model'].codes().detach().numpy(); U = S['model'].U().detach().numpy(); app = truth['campaigns'].set_index('campaign').appearance
    atom_app = app.reindex(truth['campaign_id'][S['atoms']]).values; tilt = (codes @ U.T)[:, atom_app == 1].mean(1) - (codes @ U.T)[:, atom_app == 0].mean(1)
    ca = np.array([app[int(nm.split('c')[-1])] for nm in S['CI']['key_names']]); assert tilt[ca == 1].min() > tilt[ca == 0].max()   # codes separate the appearances


def test_campaign_only_world_gives_a_flat_shared_law_and_codes_that_carry_appearance():
    T, truth, fit, stop, sc, unit, out = trained('campaign_only', ('sc',)); S = out['sc'][0]; m = S['model']
    pw = LW.field_pi(m, T, np.flatnonzero(T.coords[:, 0] < 300)[:300], 'shared').mean(0); pe = LW.field_pi(m, T, np.flatnonzero(T.coords[:, 0] > 700)[:300], 'shared').mean(0)
    Dp = S['A']['Dpp_bands']; ed = float(2 * pw @ Dp @ pe - pw @ Dp @ pw - pe @ Dp @ pe); assert ed < 0.02
    blind, _ = LW.provider_marginal(T, fit, sc, True, 512, 0); e_sc, _ = es_scored(S, T, sc, 'provider'); assert abs(e_sc.mean() - blind['es_bands'].mean()) < 0.05
    codes = m.codes().detach().numpy(); app = truth['campaigns'].set_index('campaign').appearance; ca = np.array([app[int(nm.split('c')[-1])] for nm in S['CI']['key_names']])
    atom_app = app.reindex(truth['campaign_id'][S['atoms']]).values; tl = codes @ m.U().detach().numpy().T; tilt = tl[:, atom_app == 1].mean(1) - tl[:, atom_app == 0].mean(1)
    assert tilt[ca == 1].min() > tilt[ca == 0].max()                                              # every code points to its campaign's appearance


def test_genuine_temporal_change_is_retained_in_the_shared_law_not_erased():
    T, truth, fit, stop, sc, unit, out = trained('temporal_change', ('sc',)); S = out['sc'][0]
    inside = fit[(T.coords[fit, 0] - 300) ** 2 + (T.coords[fit, 1] - 300) ** 2 < 100 ** 2]; pal = truth['palette']
    confA = pal.conf(0, 0); confC = pal.conf(2, 0); Ab = S['A']['atoms']; Y = T.bands(Ab)
    isC = np.linalg.norm(Y - confC, axis=1) < np.linalg.norm(Y - confA, axis=1); outside = fit[(T.coords[fit, 0] - 300) ** 2 + (T.coords[fit, 1] - 300) ** 2 > 250 ** 2][:500]
    T2, truth2, fit2, stop2, sc2, unit2, out2 = trained('temporal_change', ('control',)); Sc = out2['control'][0]; Yc = T.bands(Sc['atoms']); isCc = np.linalg.norm(Yc - confC, axis=1) < np.linalg.norm(Yc - confA, axis=1)
    pp_in = LW.field_pi(S['model'], T, inside, 'provider')[:, isC].sum(1).mean(); pp_out = LW.field_pi(S['model'], T, outside, 'provider')[:, isC].sum(1).mean()
    sh_in = LW.field_pi(S['model'], T, inside, 'shared')[:, isC].sum(1).mean(); sh_out = LW.field_pi(S['model'], T, outside, 'shared')[:, isC].sum(1).mean(); c_in = LW.field_pi(Sc['model'], T, inside, 'plain')[:, isCc].sum(1).mean()
    assert pp_in >= 0.8 * c_in and pp_in > 5 * pp_out and sh_in > 5 * sh_out and pp_out < 0.1   # the change is kept where it happened, not erased and not absorbed as a global appearance


def test_view_mix_codes_carry_the_view_preference_and_the_shared_law_keeps_both_views():
    T, truth, fit, stop, sc, unit, out = trained('view_mix', ('sc',)); S = out['sc'][0]; pal = truth['palette']; Y = T.bands(S['atoms'])
    v1 = np.minimum(np.linalg.norm(Y - pal.conf(0, 1), axis=1), np.linalg.norm(Y - pal.conf(1, 1), axis=1)) < np.minimum(np.linalg.norm(Y - pal.conf(0, 0), axis=1), np.linalg.norm(Y - pal.conf(1, 0), axis=1))
    codes = S['model'].codes().detach().numpy(); tilt = (codes @ S['model'].U().detach().numpy().T); d = tilt[:, v1].mean(1) - tilt[:, ~v1].mean(1)
    prov = S['CI']['provider']; assert d[prov == 3].min() > d[prov == 0].max()
    pa = LW.field_pi(S['model'], T, fit[:400], 'any').mean(0)[v1].sum(); ps = LW.field_pi(S['model'], T, fit[:400], 'shared').mean(0)[v1].sum()
    assert 0.1 < pa < 0.4 and ps < pa   # the unseen-campaign law keeps both view types; the zero-code reference law concentrates (a logit-space centre, not a mixture)


def test_confounding_without_overlap_is_flagged_and_withheld():
    T, truth = SY.world('confounded', seed=0); fit = np.flatnonzero(truth['role'] == 'fit'); rep, arr = OV.inventory(T, fit, (50.0,), 3, 512, list(DA.PROVIDER_NAMES))
    rr = rep['radii']['50.0']; assert rr['components_any'] == 1 and rr['isolated_campaigns'] == 0   # the two campaigns meet only along e = 500 m
    # away from that line no place holds both: the shared law there rests on one campaign whose code is identified only at the boundary
    c, mem, tab = OV.node_flags(T, fit, arr, 200.0, SY.FOOT, 50.0, 1); names = np.asarray(tab['flag_names'])[tab['flag']]
    far = (np.abs(c[:, 0] - 500) > 300); assert np.all(np.isin(names[far], ['single_campaign', 'single_campaign_isolated', 'thin', 'unsupported']))
    T2, truth2 = SY.world('confounded', seed=0); keep = np.flatnonzero((truth2['role'] == 'fit') & (np.abs(T2.coords[:, 0] - 500) > 120))
    rep2, arr2 = OV.inventory(T2, keep, (50.0,), 3, 512, list(DA.PROVIDER_NAMES)); assert rep2['radii']['50.0']['components_any'] == 2 and rep2['radii']['50.0']['isolated_campaigns'] == 2
    c2, mem2, tab2 = OV.node_flags(T2, keep, arr2, 200.0, SY.FOOT, 50.0, 1); n2 = np.asarray(tab2['flag_names'])[tab2['flag']]
    assert np.all(np.isin(n2[tab2['captures'] >= 2], ['single_campaign_isolated'])) and np.all(np.isin(n2, OV.WITHHELD))


def test_disconnected_overlap_is_counted_as_separate_components():
    T, truth = SY.world('disconnected', seed=0); fit = np.flatnonzero((truth['role'] == 'fit') & (np.abs(T.coords[:, 0] - 500) > 120))
    rep, arr = OV.inventory(T, fit, (50.0, 100.0), 3, 512, list(DA.PROVIDER_NAMES)); assert rep['radii']['50.0']['components_any'] == 2 and rep['radii']['50.0']['isolated_campaigns'] == 0
    c, mem, tab = OV.node_flags(T, fit, arr, 200.0, SY.FOOT, 50.0, 1); names = np.asarray(tab['flag_names'])[tab['flag']]
    assert 'multi_campaign' in set(names[c[:, 0] < 380]) and 'multi_provider' not in set(names)


def _line_table(xs, camp, prov):
    xy = np.array([[x, 250.] for x in xs], np.float64); n = len(xy)
    T = SY.SynthTable(xy, np.arange(n), np.asarray(prov), np.asarray(camp), np.ones((n, 32)), D=8); fit = np.arange(n)
    rep, arr = OV.inventory(T, fit, (50.0,), 3, 512, list(DA.PROVIDER_NAMES), log=LOG); ctx = OV.component_context(arr, 50.0)
    from biel_field_ms_r3.spatial import CaptureIndex
    I = CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); ck = arr['capture_campaign']; cp_ = arr['capture_provider']
    def sup(x, r):
        m = I.ball(np.array([[x, 250.]]), r)[0]; return OV.support_of(ck[m], cp_[m], ctx['comp'][ck[m]], ctx['comp_robust'][ck[m]], ctx['size'][ck[m]], ctx['main'])
    return rep, ctx, sup


def test_component_comparability_for_disconnected_groups_a_weak_bridge_and_a_well_overlapped_case():
    """Review r1, R1-2: disconnected groups with several campaigns each are decomposed separately (other components observed only, a
    non-main component is component-specific, a mixture of non-main components is withheld); a weak (non-robust) bridge is labelled; a
    well-overlapped group is reported with a robust bridge."""
    xs = [250 + 4 * i for i in range(10)] + [400 + 4 * i for i in range(6)] + [550 + 4 * i for i in range(6)]
    rep, ctx, sup = _line_table(xs, [0, 1] * 5 + [2, 3] * 3 + [4, 5] * 3, [0] * 16 + [3] * 6); assert rep['radii']['50.0']['components_any'] == 3
    a = sup(268., 30.); assert (a['comparability'], a['flag'], a['bridge']) == ('main', 'multi_campaign', 'robust')
    ab = sup(330., 100.); assert ab['comparability'] == 'main_other_excluded' and ab['n_other_captures'] == 6 and ab['decompose'].sum() == 10 and ab['flag'] not in OV.WITHHELD
    b = sup(410., 20.); assert b['comparability'] == 'other_component' and b['flag'] == 'multi_campaign' and b['component'] != ctx['main'] and 'other_component' not in OV.COMPARABLE
    bc = sup(485., 100.); assert bc['comparability'] == 'mixed_other_components' and bc['flag'] == 'mixed_components' and bc['flag'] in OV.WITHHELD and bc['decompose'].sum() == 0
    # a weak bridge: one capture of campaign 1 lies within 50 m of the second group, which is otherwise disconnected
    xs = [250 + 4 * i for i in range(10)] + [360] + [400 + 4 * i for i in range(10)]
    rep, ctx, sup = _line_table(xs, [0, 1] * 5 + [1] + [2, 3] * 5, [0] * 21); r = rep['radii']['50.0']; assert r['components_any'] == 1 and r['components_robust'] == 2
    w = sup(375., 75.); assert w['comparability'] == 'main' and w['bridge'] == 'weak' and w['flag'] == 'multi_campaign'
    g = sup(418., 20.); assert g['bridge'] == 'robust'


def test_export_flags_agree_with_place_word_and_photo_routes_across_disconnected_components(tmp_path):
    """Review r1, R1-2: node files and the place / word / photo routes use one support rule; rankings use only reported main-component nodes
    and count the rest; the observed fallback stays available where the decomposition is withheld or component-specific."""
    from biel_field_sc import query as QY
    cfg = json.loads(json.dumps(SY.SYNTH_CFG)); cfg['field'].update(epochs=3, patience=50); cfg.update(export=dict(scales_m=[50.0, 200.0, 800.0], prior_sensitivity_fraction=0.25), overlap=dict(flag_radius_m=50.0))
    T, truth = SY.world('disconnected', seed=0, D=1024); fit0, stop, sc, unit = SY.split(T, truth); fit = fit0[np.abs(T.coords[fit0, 0] - 500) > 120]; fits = {}
    for v in ('sc', 'sc_free', 'sc_weak'):
        S = SY.setup(T, fit, stop, unit, v, cfg=cfg); st = ST.train(S, cfg, tmp_path / v, 'cpu', LOG); fits[v] = (S['model'], st, S)
    rep, ov = OV.inventory(T, fit, (50.0,), 3, 512, list(DA.PROVIDER_NAMES), log=LOG); assert rep['radii']['50.0']['components_any'] == 2
    S0 = fits['sc'][2]; pr = dict(S0['pr'], protocol='descriptive_campaign', disclosure='synthetic')
    out = QY.build_export(cfg, T, pr, S0['A'], S0['am'], fits, tmp_path / 'export' / 'x', LOG, 'cpu', ov, tmp_path / 'sc' / 'residuals.npz'); q = QY.SCQuery(out)
    seen = set()
    for r, nd in q.nodes.items():
        names = lambda key, i: str(nd[key + '_names'][nd[key][i]])
        for i in range(len(nd['centres'])):
            caps = q.index.ball(nd['centres'][i][None], r)[0]; s_ = q._support(caps)
            assert (s_['flag'], s_['comparability'], s_['bridge'], int(s_['decompose'].sum())) == (names('flag', i), names('comparability', i), names('bridge', i), int(nd['decomposed_captures'][i]))
            assert bool(nd['withheld'][i]) == (s_['flag'] in OV.WITHHELD); seen.add(s_['comparability'])
            if i % 7 == 0:
                a = q.place(float(nd['centres'][i, 0]), float(nd['centres'][i, 1]), r); assert a['flag'] == names('flag', i) and a['comparability']['class_'] == names('comparability', i)
                assert 'observed' in a and (a['shared'].get('status') == 'withheld') == bool(nd['withheld'][i])
        ok, counts = q._rankable(nd); assert counts['ranked'] + counts['withheld'] + counts['other_component_not_comparable'] == len(nd['centres'])
    assert {'main', 'other_component'} <= seen
    for res in (q.word(q.terms[0], 800.0)['geography']['top_places'], q.photo(row=int(q.S['rows'][0]), scale_m=800.0)['where_the_shared_law_places_them']):
        assert res and all(p['comparability'] in OV.COMPARABLE and p['flag'] not in OV.WITHHELD for p in res)
    west, east = q.place(200.0, 500.0, 150.0), q.place(800.0, 500.0, 150.0); classes = sorted([west['comparability']['class_'], east['comparability']['class_']]); assert classes == ['main', 'other_component']
    other = west if west['comparability']['class_'] == 'other_component' else east
    assert 'NOT comparable' in other['comparability']['note'] and 'not proof' in other['comparability']['identification'] and 'component-specific' in other['shared']['note']
    assert q.man['comparability']['main_component'] == int(q.main) and q.campaign(q.camp.key.iloc[0])['uncertainty']['status'].startswith('withheld')


def test_sparse_and_undated_campaigns_are_shrunk_and_no_uncertainty_is_claimed():
    T, truth, fit, stop, sc, unit, out = trained('sparse', ('sc',)); S, st, d = out['sc']; R_ = dict(np.load(d / 'residuals.npz'))
    single = R_['captures'] == 1; assert single.sum() >= 60 and np.max(R_['shrinkage'][~single]) < 0.15 and np.median(R_['shrinkage'][single]) > 5 * np.max(R_['shrinkage'][~single])
    assert np.median(R_['shrinkage_mean'][single]) > 0.8                                          # close to W0 / (W0 + 1) = 0.89 for one capture in average directions
    assert np.all(R_['status'][single] == 0) and np.all(np.isnan(R_['sd_rms'])) and str(R_['uncertainty']).startswith('withheld')   # proxies computed; no uncertainty is claimed
    assert (~R_['date_known']).sum() == 10 and all(str(k).startswith('capture|') for k in R_['key_names'][~R_['date_known']])
    assert np.median(R_['e_norm'][single]) < 0.25 * max(np.median(R_['code_norm'][single]), 1e-6) + 0.05   # singletons sit at their provider code (own part shrunk)


def test_no_signal_world_gives_no_spurious_gain():
    T, truth, fit, stop, sc, unit, out = trained('no_signal', ('sc', 'control')); S = out['sc'][0]
    blind, _ = LW.provider_marginal(T, fit, sc, True, 512, 0); e_sc, _ = es_scored(S, T, sc, 'provider'); e_c, _ = es_scored(out['control'][0], T, sc, 'plain')
    assert e_sc.mean() - blind['es_bands'].mean() > -0.01 and e_sc.mean() - e_c.mean() > -0.01


# ================================================================================================================ negative controls
def test_permuted_campaign_labels_remove_what_the_residual_contributes():
    """Negative control: with campaign labels permuted over captures the codes carry no campaign information, so the residual's own
    contribution (the unseen-campaign law against the same field's zero-code law) collapses. Separately trained fits are NOT compared: their
    difference includes early-stopping noise (they stop at different epochs)."""
    T, truth = SY.world('shared_shift', seed=0); fit, stop, sc, unit = SY.split(T, truth); g = np.random.default_rng(5)
    caps = np.unique(T.capture[fit]); newc = dict(zip(caps.tolist(), g.integers(0, 8, len(caps)).tolist())); camp = T.campaign.copy(); camp[fit] = [newc[c] for c in T.capture[fit].tolist()]
    T.campaign = camp; T.campaign_key = np.asarray([f'apple|p{c}' for c in camp], dtype=object); unit = camp.copy()
    S = SY.setup(T, fit, stop, unit, 'sc', scored=sc); ST.train(S, SY.SYNTH_CFG, Path(tempfile.mkdtemp()) / 'p', 'cpu', LOG)
    perm = abs(es_scored(S, T, sc, 'shared')[0].mean() - es_scored(S, T, sc, 'provider')[0].mean()); pn = float(S['model'].codes().detach().norm(dim=1).mean())
    T0, truth0, fit0, stop0, sc0, unit0, out0 = trained('shared_shift'); S0 = out0['sc'][0]
    real = abs(es_scored(S0, T0, sc0, 'shared')[0].mean() - es_scored(S0, T0, sc0, 'provider')[0].mean()); rn = float(S0['model'].codes().detach().norm(dim=1).mean())
    assert real > 0.02 and perm < 0.2 * real and pn < 0.6 * rn


def test_leakage_guards_refuse_shared_rows_captures_and_units():
    T, truth = SY.world('shared_shift', seed=0); fit, stop, sc, unit = SY.split(T, truth)
    with pytest.raises(ValueError, match='leakage'): DA.separation_check(T, np.r_[fit, sc[:1]], stop, sc, unit)
    with pytest.raises(ValueError, match='leakage'): DA.separation_check(T, fit, np.r_[stop, fit[:1]], sc, unit)
    CI = DA.campaign_index(T, fit); assert not set(CI['keys'].tolist()) & set(np.unique(T.campaign[np.r_[stop, sc]]).tolist())
    m = SY.setup(T, fit, stop, unit, 'sc')['model']; assert m.e.shape[0] == len(np.unique(T.campaign[fit]))


# ================================================================================================================ engineering
def test_exact_resume_cpu():
    T, truth = SY.world('shared_shift', seed=0); fit, stop, sc, unit = SY.split(T, truth); cfg = json.loads(json.dumps(SY.SYNTH_CFG)); cfg['field'].update(epochs=3, patience=50)
    S1 = SY.setup(T, fit, stop, unit, 'sc', cfg=cfg); d1 = Path(tempfile.mkdtemp()) / 'a'; ST.train(S1, cfg, d1, 'cpu', LOG)
    nb = (len(fit) + cfg['field']['batch'] - 1) // cfg['field']['batch']; d2 = Path(tempfile.mkdtemp()) / 'b'
    for k in (nb + 3, 2 * nb):   # inside epoch 1 (after its recalibration), then at the end of epoch 1's batches (before its stop score)
        st = ST.train(SY.setup(T, fit, stop, unit, 'sc', cfg=cfg), cfg, d2, 'cpu', LOG, stop_after_batches=k); assert st['status'] == 'interrupted' and st['batches'] == k
    S3 = SY.setup(T, fit, stop, unit, 'sc', cfg=cfg); ST.train(S3, cfg, d2, 'cpu', LOG)
    assert json.load(open(d1 / 'curves.json')) == json.load(open(d2 / 'curves.json'))[:len(json.load(open(d1 / 'curves.json')))] or \
        [c['epoch_record']['lambda_campaign'] for c in json.load(open(d1 / 'curves.json'))] == [c['epoch_record']['lambda_campaign'] for c in json.load(open(d2 / 'curves.json'))]
    a = torch.load(d1 / 'field_model.pt', weights_only=False)['model']; b = torch.load(d2 / 'field_model.pt', weights_only=False)['model']
    for k in a: assert torch.equal(a[k], b[k]), k
    assert json.load(open(d1 / 'curves.json'))[-1]['stop'] == json.load(open(d2 / 'curves.json'))[-1]['stop'] and np.array_equal(np.load(d1 / 'residuals.npz')['code'], np.load(d2 / 'residuals.npz')['code'])


def test_complete_fit_is_immutable_and_another_binding_is_refused():
    T, truth, fit, stop, sc, unit, out = trained('shared_shift'); S, st, d = out['sc']; before = (d / 'status.json').read_text()
    assert ST.train(S, SY.SYNTH_CFG, d, 'cpu', LOG)['status'] == 'complete' and (d / 'status.json').read_text() == before
    S2 = dict(S, binding='another');
    with pytest.raises(ValueError, match='different binding'): ST.train(S2, SY.SYNTH_CFG, d, 'cpu', LOG)


def test_an_engineering_epoch_cap_is_labelled_bounded_and_never_serves_production(tmp_path):
    """A fit run under a shortened epoch cap (--epochs) is labelled bounded with its cap; a call under the registered cap refuses both the
    complete fit and its checkpoint; production verification refuses it; an unbounded fit of the same setup is accepted."""
    T, truth = SY.world('shared_shift', seed=0); fit, stop, sc, unit = SY.split(T, truth); cap = SY.SYNTH_CFG['field']['epochs']
    d = tmp_path / 'runs' / 'campaign_fold_0' / 'fits' / 'control'; S = SY.setup(T, fit, stop, unit, 'control', scored=sc)
    st = ST.train(S, SY.SYNTH_CFG, d, 'cpu', LOG, epochs=2); assert st['status'] == 'complete' and st['bounded'] and st['epochs_cap'] == 2 and 'BOUNDED' in st['note']
    with pytest.raises(ValueError, match='capped at 2 epochs'): ST.train(SY.setup(T, fit, stop, unit, 'control', scored=sc), SY.SYNTH_CFG, d, 'cpu', LOG)
    args = ('--protocol', 'campaign_fold:0', '--variant', 'control')
    ok, info = RL._check(tmp_path, 'fit', args, True); assert not ok and 'bounded engineering fit' in info
    ok, info = RL._check(tmp_path, 'fit', args, False); assert ok and info['epochs_cap'] == 2
    d2 = tmp_path / 'b'; ST.train(SY.setup(T, fit, stop, unit, 'control', scored=sc), SY.SYNTH_CFG, d2, 'cpu', LOG, epochs=2, stop_after_batches=1)
    with pytest.raises(ValueError, match='resume refused'): ST.train(SY.setup(T, fit, stop, unit, 'control', scored=sc), SY.SYNTH_CFG, d2, 'cpu', LOG)
    d3 = tmp_path / 'runs' / 'campaign_fold_1' / 'fits' / 'control'; st3 = ST.train(SY.setup(T, fit, stop, unit, 'control', scored=sc), SY.SYNTH_CFG, d3, 'cpu', LOG)
    assert st3['bounded'] is False and st3['epochs_cap'] == cap and RL._check(tmp_path, 'fit', ('--protocol', 'campaign_fold:1', '--variant', 'control'), True)[0]


def test_code_identity_is_complete_and_fails_closed(monkeypatch):
    h = CM.code_hashes(); assert any(k.startswith('biel_field_ms_r3/') for k in h) and any(k.startswith('biel_field/') for k in h) and 'scfield.py' in h and 'scripts/biel_field_sc.py' in h
    monkeypatch.setattr(CM, 'REQUIRED_FILES', CM.REQUIRED_FILES + ('not_there.py',))
    with pytest.raises(RuntimeError, match='code identity refused'): CM.code_hashes()


def test_sidecar_copy_and_load_refuse_tampering_and_disclose_an_unmounted_ledger(tmp_path, monkeypatch):
    import pandas as pd
    src = tmp_path / 'src'; (src / 'inputs').mkdir(parents=True); rows = np.arange(5, dtype=np.int64); p = src / 'inputs' / 'capture_time_sidecar.parquet'
    pd.DataFrame(dict(row=rows, a=np.arange(5))).to_parquet(p); part = tmp_path / 'part.bin'; part.write_bytes(b'partition'); led = tmp_path / 'ledger.bin'; led.write_bytes(b'ledger')
    monkeypatch.setattr(DA, 'PARTITION', part); monkeypatch.setattr(DA, 'IMAGES', led); st = led.stat()
    CM.save_json(p.with_suffix('.json'), dict(schema=DA.SIDECAR_SCHEMA, sidecar_sha256=CM.sha_file(p), rows_sha256=CM.sha_array(rows), sources=dict(partition_sha256=CM.sha_file(part), images_size=st.st_size, images_mtime_ns=st.st_mtime_ns)))
    dst = tmp_path / 'dst'; DA.copy_sidecar_from(src, dst, LOG); df, m, chk = DA.load_sidecar(rows, dst); assert chk['images_ledger'].startswith('verified')
    monkeypatch.setattr(DA, 'IMAGES', tmp_path / 'unmounted.bin'); df, m, chk = DA.load_sidecar(rows, dst); assert chk['images_ledger'].startswith('not mounted')
    q = DA.sidecar_path(dst); q.write_bytes(q.read_bytes() + b'x')
    with pytest.raises(ValueError, match='payload differs'): DA.load_sidecar(rows, dst)
    bad = tmp_path / 'bad'; (bad / 'inputs').mkdir(parents=True); CM.save_json(bad / 'inputs' / 'capture_time_sidecar.json', dict(m, sidecar_sha256='0' * 64)); (bad / 'inputs' / 'capture_time_sidecar.parquet').write_bytes(p.read_bytes())
    with pytest.raises(ValueError, match='source sidecar refused'): DA.copy_sidecar_from(bad, tmp_path / 'dst2', LOG)


# ---------------------------------------------------------------------------------------------------------------- fixture generation folders
FOLDS = ['campaign_fold:0', 'campaign_fold:1']


def _fixture(td, folds=FOLDS, n=600, shifts=None, collapse=False, erase=False, area_pairs=200, flatten=False, seed=0):
    """A minimal generation folder (inputs identity, r3 atoms / evaluation, fits, evaluations with completion records) for release tests."""
    out = Path(td) / 'gen'; r3 = Path(td) / 'r3'; g = np.random.default_rng(seed); ident = dict(protocols={}, view_sidecar=dict(sha256='x'))
    for fi, p in enumerate(folds):
        tg = p.replace(':', '_'); rows = np.arange(fi * n, (fi + 1) * n, dtype=np.int64); pr = dict(fit_rows_sha256=f'f{fi}', stop_rows_sha256=f's{fi}', scored_rows_sha256=CM.sha_array(rows))
        ident['protocols'][p] = dict(sizes=dict(fit=10, stop=5, scored=n), **pr, r3=dict(fits={}))
        ad = r3 / 'runs' / tg / 'atoms'; ad.mkdir(parents=True); np.savez(ad / 'atoms.npz', atoms=np.arange(4)); CM.save_json(ad / 'atoms.json', dict(status='complete', binding=f'ab{fi}', atoms_npz_sha256=CM.sha_file(ad / 'atoms.npz'), M=4))
        e3 = r3 / 'runs' / tg / 'evaluation'; e3.mkdir(parents=True); np.savez(e3 / 'rows.npz', rows=rows); CM.save_json(e3 / 'complete.json', dict(status='complete'))
        rd = out / 'runs' / tg; fits = {}
        for v in ('control', 'sc', 'sc_free', 'sc_weak'):
            fd = rd / 'fits' / v; fd.mkdir(parents=True); torch.save(dict(model={}, epochs_cap=60, bounded=False), fd / 'field_model.pt'); st = dict(status='complete', binding=f'b{v}{fi}', field_model_sha256=CM.sha_file(fd / 'field_model.pt'), stopped_by='patience', best_epoch=1, epochs_run=3, epochs_cap=60, bounded=False)
            if v in ('sc', 'sc_weak'): np.savez(fd / 'residuals.npz', code=np.zeros(2)); st['residuals_npz_sha256'] = CM.sha_file(fd / 'residuals.npz')
            CM.save_json(fd / 'status.json', st); fits[v] = st
        ev = rd / 'evaluation'; ev.mkdir(parents=True); base = g.normal(0.75, 0.05, n); blk = rows // 10; w = np.ones(n)
        sh = dict(sc_pp=-0.02, r3_multires=0.0, r3_blind=0.02, blind_provider=0.03, control=-0.005, free=-0.01, sc_any=-0.01, sc_shared=0.01, weak_pp=-0.02) if shifts is None else shifts
        if collapse: sh = dict(sh, sc_pp=sh['blind_provider'])
        laws = {f'{k}__es_{sp}': (base + v + g.normal(0, 0.002, n)).astype(np.float32) for k, v in sh.items() for sp in ('bands', 'image', 'rel')}
        np.savez(ev / 'rows.npz', rows=rows, weight=w, block=blk, stratum__provider=np.zeros(n, np.int64), **laws)
        fr = np.arange(100, dtype=np.int64); dl = {f'{k}__es_{sp}': (np.full(100, 0.7) + (0.0 if (erase and k == 'sc_full_capture') else (-0.05 if k == 'sc_full_capture' else 0.0)) + g.normal(0, 0.001, 100)).astype(np.float32) for k in ('sc_full_capture', 'r3_blind_capture') for sp in ('bands', 'image', 'rel')}
        np.savez(ev / 'description_rows.npz', rows=fr, weight=np.ones(100), block=fr // 5, **dl)
        held = 0.2; ratio_sc = 0.05 if flatten else 0.9
        area = {str(r): dict(nodes=50, contrasts=dict(pairs=area_pairs, spearman_held_vs_sc_pp=0.1 if flatten else 0.6, spearman_held_vs_r3_multires=0.6, mean=dict(held=held, sc_pp=ratio_sc * held, r3_multires=0.9 * held))) for r in (50.0, 100.0)}
        S = dict(paired={'sc_pp_minus_r3_multires__bands': dict(mean=-0.02, lo=-0.03, hi=-0.01)}, area=area, laws={k.split('__')[0]: {} for k in laws}, rows=n, code=None)
        CM.save_json(ev / 'scores.json', S)
        pr_full = dict(pr, fit=None)
        c = EVS.completion_record(ev, p, dict(fit_rows_sha256=pr['fit_rows_sha256'], stop_rows_sha256=pr['stop_rows_sha256'], scored_rows_sha256=pr['scored_rows_sha256']), rows, False, dict(binding=f'ab{fi}', atoms_npz_sha256=CM.sha_file(ad / 'atoms.npz')), 'r3', fits,
                                  dict(evaluation_complete_sha256=CM.sha_file(e3 / 'complete.json'), rows_npz_sha256=CM.sha_file(e3 / 'rows.npz')), {}, None)
        CM.save_json(ev / 'complete.json', c)
    (out / 'inputs').mkdir(parents=True, exist_ok=True); CM.save_json(out / 'inputs' / 'identity.json', ident)
    cfg = json.load(open(R / 'config/biel_field_sc_recipe_20261020.json')); cfg['plan']['final']['pooled'] = list(folds); cfg['evaluation']['area_radii_m'] = [50.0, 100.0]; cfg['evaluation']['bootstrap'] = 100
    return out, r3, cfg


@pytest.fixture
def fx(tmp_path, monkeypatch):
    def make(**kw):
        out, r3, cfg = _fixture(tmp_path / str(len(list(tmp_path.iterdir()))), **kw); monkeypatch.setattr(RL, 'R3_OUT', r3); return out, r3, cfg
    return make


def test_authenticate_evaluation_refuses_each_payload_mutation(fx):
    out, r3, cfg = fx(); p = FOLDS[0]; ev = out / 'runs/campaign_fold_0/evaluation'; ok, info, c = RL.authenticate_evaluation(out, p, True); assert ok, info
    def mutate(path, fn, expect):
        orig = path.read_bytes(); fn(path); ok, info, _ = RL.authenticate_evaluation(out, p, True); path.write_bytes(orig); assert not ok and expect in info, info
    def npz_edit(path):
        z = dict(np.load(path)); z['sc_pp__es_bands'] = z['sc_pp__es_bands'] - 0.5; np.savez(path, **z)
    mutate(ev / 'rows.npz', npz_edit, 'rows.npz differs')
    mutate(ev / 'scores.json', lambda q: q.write_text(q.read_text().replace('-0.02', '-0.9')), 'scores.json differs')
    mutate(ev / 'description_rows.npz', lambda q: q.write_bytes(q.read_bytes() + b'0'), 'description_rows.npz differs')
    mutate(out / 'runs/campaign_fold_0/fits/sc/field_model.pt', lambda q: torch.save(dict(model={'x': torch.ones(1)}), q), 'fit sc changed')
    mutate(out / 'runs/campaign_fold_0/fits/sc/residuals.npz', lambda q: np.savez(q, code=np.ones(2)), 'residual diagnostics of sc changed')
    mutate(r3 / 'runs/campaign_fold_0/atoms/atoms.npz', lambda q: np.savez(q, atoms=np.arange(5)), 'atoms changed')
    mutate(r3 / 'runs/campaign_fold_0/evaluation/rows.npz', lambda q: np.savez(q, rows=np.arange(3)), 'r3 baseline payload changed')
    c2 = dict(c, bounded=True); CM.save_json(ev / 'complete.json', c2); ok, info, _ = RL.authenticate_evaluation(out, p, True); assert not ok and 'bounded' in info
    CM.save_json(ev / 'complete.json', c); sp = out / 'runs/campaign_fold_0/fits/sc/status.json'; s0 = sp.read_bytes(); CM.save_json(sp, dict(json.loads(s0), bounded=True, epochs_cap=2))
    ok, info, _ = RL.authenticate_evaluation(out, p, True); sp.write_bytes(s0); assert not ok and 'bounded engineering fit' in info, info
    ok, info, _ = RL.authenticate_evaluation(out, p, True); assert ok, info
    # a relabelled status cannot hide an engineering fit: the label inside the (sha-bound) model file decides
    mp = out / 'runs/campaign_fold_0/fits/sc/field_model.pt'; m0 = mp.read_bytes(); torch.save(dict(model={}, epochs_cap=2, bounded=True), mp); c3 = json.loads(json.dumps(c)); c3['fits']['sc']['model_sha256'] = CM.sha_file(mp)
    st0 = json.loads(sp.read_bytes()); CM.save_json(sp, dict(st0, field_model_sha256=CM.sha_file(mp))); CM.save_json(ev / 'complete.json', c3)
    ok, info, _ = RL.authenticate_evaluation(out, p, True); assert not ok and 'model file records a bounded engineering fit' in info, info
    ok, info, _ = RL.authenticate_evaluation(out, p, False); assert ok, info
    mp.write_bytes(m0); sp.write_bytes(s0); CM.save_json(ev / 'complete.json', c); ok, info, _ = RL.authenticate_evaluation(out, p, True); assert ok, info
    (ev / 'complete.json').unlink(); ok, info, _ = RL.authenticate_evaluation(out, p, True); assert not ok and 'no completion record' in info


def test_pooled_acceptance_known_answers_collapse_erasure_and_flattening_fail(fx):
    out, r3, cfg = fx(); RL.pooled_stage(cfg, 'r', out, LOG, production=True); P = json.load(open(out / 'pooled/pooled.json')); assert P['accepted'], P['criteria']
    ok, info = RL.verify_pooled(cfg, out, True); assert ok, info
    for kw, crit in ((dict(collapse=True), 'P0_beyond_provider'), (dict(erase=True), 'D1_description'), (dict(flatten=True), 'P3_between_place_variation'),
                     (dict(shifts=dict(sc_pp=0.01, r3_multires=0.0, r3_blind=0.02, blind_provider=0.03, control=0.0, free=0.0, sc_any=0.0, sc_shared=0.0, weak_pp=0.0)), 'E1_primary')):
        o2, r32, cfg2 = fx(**kw); RL.pooled_stage(cfg2, 'r', o2, LOG, production=True); P2 = json.load(open(o2 / 'pooled/pooled.json'))
        assert not P2['accepted'] and not P2['criteria'][crit]['passed'], (crit, P2['criteria'][crit])
    o3, _, cfg3 = fx(area_pairs=10); RL.pooled_stage(cfg3, 'r', o3, LOG, production=True); P3 = json.load(open(o3 / 'pooled/pooled.json'))
    assert not P3['criteria']['P3_between_place_variation']['passed'] and 'not evaluable' in P3['criteria']['P3_between_place_variation']['status']


def test_pooled_refuses_unauthenticated_folds_and_verify_pooled_detects_changes(fx):
    out, r3, cfg = fx(); RL.pooled_stage(cfg, 'r', out, LOG, production=True)
    ev = out / 'runs/campaign_fold_1/evaluation/scores.json'; orig = ev.read_text(); ev.write_text(orig.replace('0.6', '0.61')); ok, info = RL.verify_pooled(cfg, out, True); assert not ok, info; ev.write_text(orig)
    cfg2 = copy.deepcopy(cfg); cfg2['acceptance']['margin_fraction'] = 0.5; ok, info = RL.verify_pooled(cfg2, out, True); assert not ok and 'acceptance rule changed' in info
    (out / 'runs/campaign_fold_1/evaluation/complete.json').unlink()
    with pytest.raises(ValueError, match='refused for pooling'): RL.pooled_stage(cfg, 'r', out, LOG, production=True)


def test_verify_refuses_stale_code_and_a_missing_required_panel(fx, monkeypatch):
    out, r3, cfg = fx(); lines = [('required', 'campaign_fold:0', 'evaluate', ('--protocol', 'campaign_fold:0')), ('required', 'campaign_fold:0', 'fit', ('--protocol', 'campaign_fold:0', '--variant', 'sc'))]
    monkeypatch.setattr(RL, 'plan_lines', lambda cfg_, lane: lines); ev = out / 'runs/campaign_fold_0/evaluation/scores.json'; c = json.load(open(ev.parent / 'complete.json'))
    def put(S):
        CM.save_json(ev, S); c['scores_json_sha256'] = CM.sha_file(ev); CM.save_json(ev.parent / 'complete.json', c)
    S = json.load(open(ev)); S['laws'].pop('sc_shared'); put(S); r = RL.verify(cfg, out, 'A', production=False); assert not r['ok'] and any('lacks panels' in m for m in r['missing_required'])
    S['laws']['sc_shared'] = {}; put(S); r = RL.verify(cfg, out, 'A', production=False); assert r['ok'], r['missing_required']
    c['code'] = {'other': 'code'}; CM.save_json(ev.parent / 'complete.json', c); r = RL.verify(cfg, out, 'A', production=True); assert not r['ok'] and any('different code' in m for m in r['missing_required'])


# ---------------------------------------------------------------------------------------------------------------- driver failure injection
DRIVER = R / 'scripts/biel_field_sc/_run_sc.sh'; MOCK = R / 'scripts/biel_field_sc/mock_cli_sc.py'
PLAN_A = """required setup inputs
required campaign_fold:0 overlap --protocol campaign_fold:0
required campaign_fold:0 fit --protocol campaign_fold:0 --variant sc
optional campaign_fold:0 fit --protocol campaign_fold:0 --variant sc_weak
required campaign_fold:0 evaluate --protocol campaign_fold:0
required campaign_fold:1 fit --protocol campaign_fold:1 --variant sc
required campaign_fold:1 evaluate --protocol campaign_fold:1"""


def _drive(td, lane='A', plan=PLAN_A, **env):
    pf = Path(td) / 'plan.txt'; pf.write_text(plan); e = dict(os.environ, PY=PY, CLI=str(MOCK), OUT=str(td), REC=str(td / 'rec.json'), LANES=lane, SC_TEST='1', DEVICE='cpu', RETRY_SLEEP='0', WATCH_SLEEP='0.2', MOCK_PLAN_FILE=str(pf),
                                                                RECEIPT_CMD=f'touch {td}/receipt.json', MOCK_RECEIPT_FILE=f'{td}/receipt.json', VIEW_SOURCE='/view/src'); e.update(env)
    (Path(td) / 'rec.json').write_text('{}'); r = subprocess.run(['bash', str(DRIVER), lane], env=e, capture_output=True, text=True, timeout=600); return r, (Path(td) / 'logs')


def test_driver_all_required_succeed_done_verified_and_final_step(tmp_path):
    r, logs = _drive(tmp_path); assert r.returncode == 0, r.stdout[-2000:]; assert (logs / 'lane_A.done').exists() and (logs / 'final.done').exists()
    calls = (tmp_path / 'mock' / 'calls.log').read_text(); assert 'inputs [view-source /view/src]' in calls and 'pooled' in calls


def test_driver_required_failure_fails_the_lane_but_other_groups_run(tmp_path):
    r, logs = _drive(tmp_path, MOCK_FAIL='fit --protocol campaign_fold:0 --variant sc', ATTEMPTS='2'); assert r.returncode == 1 and (logs / 'lane_A.failed').exists()
    calls = (tmp_path / 'mock' / 'calls.log').read_text(); assert 'evaluate --protocol campaign_fold:1' in calls and 'evaluate --protocol campaign_fold:0' not in calls


def test_driver_optional_failure_is_reported_not_required(tmp_path):
    r, logs = _drive(tmp_path, MOCK_FAIL='fit --protocol campaign_fold:0 --variant sc_weak', ATTEMPTS='1'); assert r.returncode == 0 and (logs / 'lane_A.done').exists()
    assert 'optional stage failed' in (logs / 'lane_A.log').read_text()


def test_driver_retry_resumes_after_a_transient_failure(tmp_path):
    r, logs = _drive(tmp_path, MOCK_FLAKY='evaluate --protocol campaign_fold:0'); assert r.returncode == 0
    out = [json.loads(l) for l in (logs / 'outcomes_A.jsonl').read_text().splitlines()]; ev = [o for o in out if o['stage'] == 'evaluate' and 'campaign_fold:0' in o['args']]
    assert [o['result'] for o in ev] == ['failed', 'ok']


def test_driver_deadline_stops_then_resumes_only_after_an_explicit_extension(tmp_path):
    r, logs = _drive(tmp_path, MOCK_DEADLINE='fit --protocol campaign_fold:1 --variant sc'); assert r.returncode == 3 and (logs / 'lane_A.failed').exists() and not (logs / 'lane_A.done').exists()
    b = json.load(open(tmp_path / 'budget.json')); b['deadline_unix'] = time.time() - 5; (tmp_path / 'budget.json').write_text(json.dumps(b))
    r, logs = _drive(tmp_path); assert r.returncode == 3, r.stdout[-1500:]
    b['deadline_unix'] = time.time() + 3600; (tmp_path / 'budget.json').write_text(json.dumps(b)); r, logs = _drive(tmp_path); assert r.returncode == 0 and (logs / 'lane_A.done').exists()


def test_driver_deadline_between_the_pooled_verdict_and_the_receipt_leaves_the_run_incomplete(tmp_path):
    rc_file = tmp_path / 'receipt_calls'
    r, logs = _drive(tmp_path, MOCK_EXPIRE='pooled', RECEIPT_CMD=f'touch {rc_file}', MOCK_RECEIPT_FILE=str(rc_file)); assert r.returncode == 3, r.stdout[-1500:]
    assert not (logs / 'final.done').exists() and not rc_file.exists() and 'deadline reached before the receipt' in (logs / 'lane_A.log').read_text()
    b = json.load(open(tmp_path / 'budget.json')); b['deadline_unix'] = time.time() + 3600; (tmp_path / 'budget.json').write_text(json.dumps(b))
    r, logs = _drive(tmp_path, RECEIPT_CMD=f'touch {rc_file}', MOCK_RECEIPT_FILE=str(rc_file)); assert r.returncode == 0 and (logs / 'final.done').exists() and rc_file.exists()


def _pooled_calls(td): return [l for l in (Path(td) / 'mock' / 'calls.log').read_text().splitlines() if l == 'pooled']


def test_driver_final_done_is_a_hint_and_missing_or_changed_final_outputs_are_refinalised_under_the_same_deadline(tmp_path):
    """Review r1, R1-4: a clean second invocation verifies the final bundle idempotently (no new pooled verdict, the same persisted deadline);
    with a stale final.done, a deleted or corrupted pooled verdict, a deleted receipt or an altered marker, the bundle is refinalised and
    verified; a deadline that has passed stops refinalisation without success."""
    r, logs = _drive(tmp_path); assert r.returncode == 0 and (logs / 'final.done').exists(); b0 = (tmp_path / 'budget.json').read_text(); n = len(_pooled_calls(tmp_path))
    r, logs = _drive(tmp_path); assert r.returncode == 0 and len(_pooled_calls(tmp_path)) == n and 'final step already complete (final bundle verified)' in (logs / 'lane_A.log').read_text()
    for damage in (lambda: (tmp_path / 'pooled' / 'pooled.json').unlink(), lambda: (tmp_path / 'pooled' / 'pooled.json').write_text('{"verdict": "ALTERED"}'),
                   lambda: (tmp_path / 'receipt.json').unlink(), lambda: (logs / 'final.done').write_text('{"pooled_sha256": "0"}')):
        damage(); n = len(_pooled_calls(tmp_path)); stale = len(list((logs / 'stale').glob('final.done.*')))
        r, logs = _drive(tmp_path); assert r.returncode == 0, r.stdout[-1500:]
        assert len(_pooled_calls(tmp_path)) == n + 1 and len(list((logs / 'stale').glob('final.done.*'))) == stale + 1 and (tmp_path / 'receipt.json').exists()
        assert json.loads((tmp_path / 'pooled' / 'pooled.json').read_text())['verdict'] == 'mock' and 'FINAL DONE' in (logs / 'lane_A.log').read_text().splitlines()[-1]
    assert (tmp_path / 'budget.json').read_text() == b0                                                      # the same persisted deadline throughout
    b = json.loads(b0); b['deadline_unix'] = time.time() - 5; (tmp_path / 'budget.json').write_text(json.dumps(b)); (tmp_path / 'pooled' / 'pooled.json').unlink()
    r, logs = _drive(tmp_path); assert r.returncode == 3 and not (logs / 'final.done').exists() and not (tmp_path / 'pooled' / 'pooled.json').exists()


def test_verify_pooled_recomputes_the_verdict_and_refuses_every_changed_field_or_identity(fx):
    """Review r1, R1-4: flipping accepted, criteria or reading, consumed fold identities, completion or description hashes, the fold set, the
    recipe or the inputs identity is refused; a changed consumed evaluation is refused; the intact verdict verifies by recomputation."""
    out, r3, cfg = fx(); RL.pooled_stage(cfg, 'r', out, LOG, production=True); ok, info = RL.verify_pooled(cfg, out, True, 'r'); assert ok and info['recomputed'], info
    p = out / 'pooled/pooled.json'; orig = p.read_bytes()
    def flip(fn, expect):
        j = json.loads(orig); fn(j); p.write_text(json.dumps(j)); ok, info = RL.verify_pooled(cfg, out, True, 'r'); p.write_bytes(orig); assert not ok and expect in info, info
    flip(lambda j: j.__setitem__('accepted', not j['accepted']), "['accepted']")
    flip(lambda j: j.__setitem__('reading', 'ALTERED verdict'), "['reading']")
    flip(lambda j: j['criteria']['E1_primary']['interval'].__setitem__('hi', -9.0), "['criteria']")
    flip(lambda j: j['attribution']['A1_vs_control']['weighted'].__setitem__('mean', 1.0), "['attribution']")
    for key in ('rows_npz_sha256', 'complete_json_sha256', 'description_npz_sha256', 'scores_json_sha256', 'evaluated_rows_sha256'):
        flip(lambda j, key=key: j['consumed']['campaign_fold:1'].__setitem__(key, '0' * 64), 'campaign_fold:1')
    flip(lambda j: j['consumed']['campaign_fold:0']['fits'].__setitem__('sc', '0' * 64), 'campaign_fold:0')
    flip(lambda j: j.__setitem__('folds', list(reversed(j['folds']))), 'fold set')
    flip(lambda j: j['consumed'].pop('campaign_fold:1'), 'fold set')
    flip(lambda j: j.__setitem__('recipe_sha256', 'another'), 'another recipe')
    flip(lambda j: j.__setitem__('inputs_identity_sha256', '0' * 64), 'inputs identity')
    flip(lambda j: j.__setitem__('code', {'other': 'code'}), 'different code')
    assert not RL.verify_pooled(cfg, out, True, 'another recipe')[0]
    ev = out / 'runs/campaign_fold_1/evaluation'; c = json.load(open(ev / 'complete.json')); c2 = dict(c, written='a later completion'); CM.save_json(ev / 'complete.json', c2)
    ok, info = RL.verify_pooled(cfg, out, True, 'r'); assert not ok and 'campaign_fold:1' in info; CM.save_json(ev / 'complete.json', c)
    ok, info = RL.verify_pooled(cfg, out, True, 'r'); assert ok, info
    p.unlink(); ok, info = RL.verify_pooled(cfg, out, True, 'r'); assert not ok and 'missing' in info


def test_verify_final_authenticates_the_pooled_verdict_receipt_and_marker_together(fx):
    out, r3, cfg = fx(); RL.pooled_stage(cfg, 'r', out, LOG, production=True); rp = out / 'engineering_receipt.json'; ps = CM.sha_file(out / 'pooled/pooled.json'); cert = out / 'cert.json'; cert.write_text('{}')
    rec = dict(mode='production', recipe=dict(sha256='r'), code=dict(package_and_dependencies=CM.code_hashes()), release=dict(pooled=dict(sha256=ps), verification={'A': dict(ok=True), 'B': dict(ok=True)}),
               certification=dict(battery=dict(status='populated', path=str(cert), sha256=CM.sha_file(cert)), forecast=dict(status='not_applicable', reason='fixture')))
    CM.save_json(rp, rec); ok, info = RL.verify_final(cfg, out, 'r', True); assert not ok and 'final.done' in info
    ok, info = RL.verify_final(cfg, out, 'r', True, check_marker=False); assert ok, info
    RL.write_final_marker(out); ok, info = RL.verify_final(cfg, out, 'r', True); assert ok, info
    def damage(path, fn, expect):
        orig = Path(path).read_bytes(); fn(Path(path)); ok, info = RL.verify_final(cfg, out, 'r', True); Path(path).write_bytes(orig); assert not ok and expect in info, info
    edit = lambda f: (lambda q: CM.save_json(q, f(json.loads(q.read_text()))))
    damage(rp, edit(lambda j: dict(j, mode='engineering')), 'not a production receipt')
    damage(rp, edit(lambda j: dict(j, release=dict(j['release'], pooled=dict(sha256='0' * 64)))), 'another pooled verdict')
    damage(rp, edit(lambda j: dict(j, recipe=dict(sha256='another'))), 'another recipe')
    damage(rp, edit(lambda j: dict(j, code=dict(package_and_dependencies={'x': 'y'}))), 'different code')
    damage(rp, edit(lambda j: dict(j, release=dict(j['release'], verification={'A': dict(ok=False)}))), 'verified lanes')
    damage(cert, lambda q: q.write_text('{"changed": 1}'), 'certification reference battery')
    damage(out / 'pooled/pooled.json', edit(lambda j: dict(j, accepted=not j['accepted'])), 'pooled:')
    damage(RL.final_marker_path(out), edit(lambda j: dict(j, receipt_sha256='0' * 64)), 'final.done does not match')
    rp.unlink(); ok, info = RL.verify_final(cfg, out, 'r', True); assert not ok and 'receipt missing' in info


def test_driver_stale_markers_are_retired_and_verify_is_the_authority(tmp_path):
    (tmp_path / 'logs').mkdir(); (tmp_path / 'logs' / 'lane_A.done').write_text('old')
    r, logs = _drive(tmp_path, MOCK_NOMARK='evaluate --protocol campaign_fold:1'); assert r.returncode == 1 and not (logs / 'lane_A.done').exists() and any((logs / 'stale').iterdir())


def test_driver_stall_watchdog_stops_a_silent_stage_and_the_retry_completes(tmp_path):
    r, logs = _drive(tmp_path, MOCK_STALL='overlap --protocol campaign_fold:0', STALL_S='3'); assert r.returncode == 0 and 'STALL' in (logs / 'lane_A.log').read_text()


# ---------------------------------------------------------------------------------------------------------------- forecast and receipt
def test_forecast_fails_closed_on_missing_invalid_and_unpriced_timings(tmp_path):
    sys.path.insert(0, str(R / 'scripts/biel_field_sc')); import forecast_sc as FC
    cfg = json.load(open(R / 'config/biel_field_sc_recipe_20261020.json')); M = FC.example_measurements(cfg); I = FC.example_identity(M)
    res = FC.forecast(cfg, M, I, 'example'); assert res['complete'] and res['two_lane_end_to_end_hours'] > 0
    for mut in (lambda m: m['epoch_seconds'].pop('sc'), lambda m: m['epoch_seconds'].__setitem__('control', float('nan')), lambda m: m['evaluation_seconds_per_row'].__setitem__('area', 0.0),
                lambda m: m.pop('finalisation'), lambda m: m['epoch_seconds'].pop('sc_weak'), lambda m: m['post_seconds'].__setitem__('export', -1.0),
                lambda m: m['pre_seconds']['overlap'].pop('descriptive_campaign'), lambda m: m['protocol_sizes'].pop('campaign_fold:3'), lambda m: m.pop('evaluation_reference_rows')):
        m2 = copy.deepcopy(M); mut(m2)
        with pytest.raises(FC.Incomplete): FC.forecast(cfg, m2, I, 'example')


def test_forecast_derives_required_work_from_the_registration_and_the_inputs_identity():
    """Review r1, R1-3: deleting, zeroing, negating, NaN-ing, fractional or string scored counts of ANY campaign fold refuse the forecast
    with and without the area timing (no total); fit / stop counts likewise; sizes must equal the authenticated inputs identity (bound by
    sha256); descriptive_campaign alone may have scored = 0; every plan protocol and role is priced."""
    sys.path.insert(0, str(R / 'scripts/biel_field_sc')); import forecast_sc as FC
    cfg = json.load(open(R / 'config/biel_field_sc_recipe_20261020.json')); M = FC.example_measurements(cfg); I = FC.example_identity(M); base = FC.forecast(cfg, M, I, 'example')
    folds = [p for p in cfg['protocol']['all'] if p.startswith('campaign_fold:')]; assert len(folds) == 5 and base['protocol_sizes']['roles']['descriptive_campaign'] == 'descriptive'
    values = ['delete', 0, -1, float('nan'), 35000.5, '35000', True, None]
    for g in folds:
        for key in ('scored', 'fit', 'stop'):
            for v in values:
                for drop_area in (False, True):
                    m2 = copy.deepcopy(M)
                    if v == 'delete': m2['protocol_sizes'][g].pop(key)
                    else: m2['protocol_sizes'][g][key] = v
                    if drop_area: m2['evaluation_seconds_per_row'].pop('area')
                    with pytest.raises(FC.Incomplete): FC.forecast(cfg, m2, I, 'example')
                    try: FC.forecast(cfg, m2, I, 'example')
                    except FC.Incomplete as e: assert any(g in x for x in e.args[0]), e.args[0]
    m2 = copy.deepcopy(M); m2['evaluation_seconds_per_row'].pop('area')
    with pytest.raises(FC.Incomplete, match='area'): FC.forecast(cfg, m2, I, 'example')
    m2 = copy.deepcopy(M); m2['protocol_sizes']['descriptive_campaign']['scored'] = 5
    with pytest.raises(FC.Incomplete): FC.forecast(cfg, m2, I, 'example')
    I2 = copy.deepcopy(I); I2['protocols']['campaign_fold:2']['sizes']['scored'] += 1
    with pytest.raises(FC.Incomplete, match='authenticated inputs identity'): FC.forecast(cfg, M, I2, 'example')
    with pytest.raises(FC.Incomplete, match='not bound'): FC.forecast(cfg, M, I, 'another identity')
    c2 = copy.deepcopy(cfg); c2['plan']['lanes']['A']['protocols'][0]['protocol'] = 'region_fold:3'
    with pytest.raises(FC.Incomplete, match='not a registered'): FC.forecast(c2, M, I, 'example')
    roles = {it['protocol']: it['evaluation_hours_by_role'] for v in base['lanes'].values() for it in v['items']}
    assert set(roles) == {p['protocol'] for L in cfg['plan']['lanes'].values() for p in L['protocols']} and all(roles[g]['preservation'] > 0 and roles[g]['primary_endpoint'] > 0 for g in folds)
    rc = subprocess.run([PY, str(R / 'scripts/biel_field_sc/forecast_sc.py'), '--measurements', str(R / 'scripts/biel_field_sc/forecast_sc.py')], capture_output=True, text=True); assert rc.returncode != 0   # the identity is a required argument


def test_receipt_requires_every_certification_reference_and_a_clean_battery(tmp_path):
    W = R / 'scripts/biel_field_sc/write_receipt_sc.py'; cert = tmp_path / 'cert'; (cert / 'certify').mkdir(parents=True); out = tmp_path / 'out'; out.mkdir()
    def run(*extra): return subprocess.run([PY, str(W), '--out', str(out), '--certify', str(cert), *extra], capture_output=True, text=True)
    r = run(); assert r.returncode == 1 and 'battery missing' in r.stdout
    (cert / 'certify' / 'cpu_tests_sc.xml').write_text('<testsuites><testsuite tests="3" failures="1" errors="0" skipped="0" time="1.0"/></testsuites>')
    for n in ('release_mutation_check', 'finalisation_timing', 'gpu_usage', 'bounded_checks', 'timing_measurements', 'r1_acceptance_checks'): (cert / 'certify' / f'{n}.json').write_text('{"ok": true}')
    (cert / 'forecast_sc.json').write_text('{"complete": true, "two_lane_end_to_end_hours": 9.0}')
    r = run(); assert r.returncode == 1 and 'battery not clean' in r.stdout
    (cert / 'certify' / 'cpu_tests_sc.xml').write_text('<testsuites><testsuite tests="3" failures="0" errors="0" skipped="0" time="1.0"/></testsuites>')
    r = run(); assert r.returncode == 0, r.stdout; rec = json.load(open(out / 'engineering_receipt.json'))
    assert rec['certification']['battery']['summary']['tests'] == 3 and all(v['status'] in ('populated', 'not_applicable') for v in rec['certification'].values())
    (cert / 'certify' / 'timing_measurements.json').unlink(); r = run(); assert r.returncode == 1 and 'timing_measurements missing' in r.stdout
    (cert / 'certify' / 'timing_measurements.json').write_text('{"ok": true}'); (cert / 'certify' / 'gpu_usage.json').unlink(); r = run(); assert r.returncode == 1 and 'gpu_usage missing' in r.stdout
    r = run('--not-applicable', 'gpu_usage=no card was used'); assert r.returncode == 0; assert json.load(open(out / 'engineering_receipt.json'))['certification']['gpu_usage'] == dict(status='not_applicable', reason='no card was used', expected_path=str(cert / 'certify' / 'gpu_usage.json'))


# ================================================================================================================ protocols, support, export
def test_descriptive_campaign_protocol_is_unit_disjoint_with_a_campaign_grouped_stop_slice():
    T, truth = SY.world('shared_shift', seed=2); pr = DA.resolve(T, 'descriptive_campaign', None, 0.1, 7); fit, stop, unit = pr['fit'], pr['stop'], pr['unit']
    assert not set(unit[fit].tolist()) & set(unit[stop].tolist()) and len(np.intersect1d(fit, stop)) == 0 and len(fit) + len(stop) == T.n
    caps = lambda r: len(np.unique(T.capture[r])); share = caps(stop) / (caps(fit) + caps(stop)); assert 0.05 <= share <= 0.2
    assert pr['sizes']['scored'] == 0 and DA.evaluated_rows(pr)[1] == 'stop'


def test_scored_support_counts_fit_campaigns_and_providers_within_the_radius():
    xy = np.array([[100., 100.], [120., 100.], [100., 130.], [600., 600.], [100., 110.], [600., 610.], [900., 900.]]); prov = np.array([0, 3, 0, 0, 2, 0, 0]); camp = np.array([0, 1, 2, 3, 9, 9, 9])
    T = SY.SynthTable(xy, np.arange(7), prov, camp, np.ones((7, 32)), D=8); fit = np.arange(4); rows = np.array([4, 5, 6])
    rep, arr = OV.inventory(T, fit, (50.0,), 3, 512, list(DA.PROVIDER_NAMES)); s = OV.scored_support(T, fit, rows, arr, 50.0)
    assert s['fit_campaigns'].tolist() == [3, 1, 0] and s['fit_providers'].tolist() == [2, 1, 0] and s['same_provider_fit'].tolist() == [0, 1, 0]


def test_export_and_query_round_trip_and_refuse_a_changed_file(tmp_path):
    from biel_field_sc import query as QY
    cfg = json.loads(json.dumps(SY.SYNTH_CFG)); cfg['field'].update(epochs=4, patience=50); cfg.update(export=dict(scales_m=[50.0, 200.0, 800.0], prior_sensitivity_fraction=0.25), overlap=dict(flag_radius_m=50.0))
    T, truth = SY.world('shared_shift', seed=0, D=1024); fit, stop, sc, unit = SY.split(T, truth); fits = {}
    for v in ('sc', 'sc_free', 'sc_weak'):
        S = SY.setup(T, fit, stop, unit, v, cfg=cfg); d = tmp_path / v; st = ST.train(S, cfg, d, 'cpu', LOG); fits[v] = (S['model'], st, S)
    rep, ov = OV.inventory(T, fit, (50.0,), 3, 512, list(DA.PROVIDER_NAMES)); S0 = fits['sc'][2]; pr = dict(S0['pr'], protocol='descriptive_campaign', disclosure='synthetic')
    out = QY.build_export(cfg, T, pr, S0['A'], S0['am'], fits, tmp_path / 'export' / 'x', LOG, 'cpu', ov, tmp_path / 'sc' / 'residuals.npz')
    q = QY.SCQuery(out); a = q.place(500.0, 250.0, 200.0); assert a['status'] == 'measured' and a['support']['captures'] > 0 and 'observed' in a and a['flag'] in OV.FLAGS
    assert (a['shared'].get('status') == 'withheld') == (a['flag'] in OV.WITHHELD)
    c = q.campaign(q.camp.key.iloc[0]); assert c['status'] == 'measured' and len(c['up_configurations']) > 0 and q.campaign('not_a_campaign')['status'] == 'unavailable'
    w = q.word(q.terms[0], 200.0); assert w['status'] == 'measured' and len(w['configurations']) > 0; assert q.word('surely not a measured term')['status'] == 'unavailable'
    p = q.photo(row=int(q.S['rows'][0])); assert p['status'] == 'measured' and len(p['nearest_configurations']) == 5
    nd = dict(np.load(out / 'nodes_r200.npz', allow_pickle=True)); assert np.allclose(nd['shared_weights'].sum(1) + nd['shared_rest'], 1.0, atol=1e-4) and nd['centres'].shape[1] == 2
    (out / 'campaigns.parquet').write_bytes((out / 'campaigns.parquet').read_bytes() + b'0')
    with pytest.raises(ValueError, match='changed since publication'): QY.SCQuery(out)
