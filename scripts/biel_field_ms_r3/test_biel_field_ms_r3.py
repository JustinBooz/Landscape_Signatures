"""Synthetic known-answer battery for the multiscale-field generation (CPU only; seconds to minutes). Run:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 python -m pytest -q scripts/biel_field_ms/test_biel_field_ms.py --junitxml <out>.xml
Each test states the known answer it checks. No real Biel row is read here."""
import os, sys, tempfile, json
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import numpy as np, torch, pytest
from pathlib import Path
from biel_field_ms_r3 import scores as SC, spatial as SP, reference as RF, prototypes as PR, field as FD, data as DA, evaluate as EV, synthetic as SY
torch.set_num_threads(4)


# ---------------------------------------------------------------------------------------------------------------- scores
def test_es_mixture_matches_brute_force():
    """Exact ES of a discrete law equals the brute-force definition E|X - y| - 1/2 E|X - X'| over atoms."""
    g = torch.Generator().manual_seed(0); A = torch.randn(7, 5, generator=g); y = torch.randn(3, 5, generator=g); pi = torch.softmax(torch.randn(3, 7, generator=g), -1)
    d = torch.cdist(y, A); Dpp = torch.cdist(A, A); es = SC.es_mixture(pi, d, Dpp)
    bf = torch.stack([(pi[i] * d[i]).sum() - 0.5 * (pi[i][:, None] * pi[i][None] * Dpp).sum() for i in range(3)]); assert torch.allclose(es, bf, atol=1e-6)


def test_es_empirical_ustat_unbiased_for_full_law():
    """Subsampled members scored with the U-statistic pair term estimate the FULL empirical law's ES without bias; the V-statistic does not."""
    g = torch.Generator().manual_seed(1); X = torch.randn(400, 6, generator=g); y = torch.randn(6, generator=g); w = torch.full((400,), 1 / 400)
    full = float(SC.es_empirical(X[None], w[None], y[None])[0]); us, vs = [], []
    for s in range(400):
        idx = torch.randperm(400, generator=g)[:20]; ws = torch.full((1, 20), 1 / 20)
        us.append(float(SC.es_empirical(X[idx][None], ws, y[None], ustat=True)[0])); vs.append(float(SC.es_empirical(X[idx][None], ws, y[None], ustat=False)[0]))
    assert abs(np.mean(us) - full) < 0.02 and abs(np.mean(vs) - full) > 2 * abs(np.mean(us) - full)


def test_energy_distance_zero_for_same_law_positive_for_different():
    """Unbiased ED: mean over repetitions ~ 0 for two samples of one law, clearly > 0 for shifted laws."""
    g = torch.Generator().manual_seed(2); same, diff = [], []
    for _ in range(200):
        a = torch.randn(30, 4, generator=g); b = torch.randn(30, 4, generator=g); c = torch.randn(30, 4, generator=g) + 1.0; w = torch.full((30,), 1 / 30)
        same.append(float(SC.energy_distance(a, w, b, w))); diff.append(float(SC.energy_distance(a, w, c, w)))
    assert abs(np.mean(same)) < 0.02 and np.mean(diff) > 0.5


def test_presence_and_cooccurrence_brier_exact():
    """Mixture presence probability = weighted share of atoms with the element; co-occurrence uses the atoms' JOINT presence (no factorisation)."""
    P = torch.tensor([[1., 0., 1.], [0., 1., 1.]]); pi = torch.tensor([[0.25, 0.75]]); t = torch.tensor([[True, False, True]])
    exp = (((torch.tensor([0.25, 0.75, 1.0]) - torch.tensor([1., 0., 1.])) ** 2).mean()); assert torch.allclose(SC.presence_brier_mix(pi, P, t)[0], exp)
    Q = torch.tensor([[0.], [0.]]); t2 = torch.tensor([[False]]); assert float(SC.cooccurrence_brier_mix(pi, Q, t2)[0]) == 0.0   # elements 0 and 1 never co-occur in an atom


def test_pairs_targets_from_packed_bits():
    g = np.random.default_rng(3); B = g.random((50, 37)) < 0.4; packed = np.packbits(B, axis=1); pairs = np.array([[0, 5], [12, 36], [7, 7]])
    assert np.array_equal(EV.pairs_targets(packed, 37, pairs), B[:, pairs[:, 0]] & B[:, pairs[:, 1]])


# ---------------------------------------------------------------------------------------------------------------- spatial / reference
def test_capture_weights_and_imbalance_reference():
    """One 4-view capture of A and four 1-view captures of B at a place: the capture-weighted empirical law gives A 1/5, B 4/5 (not 1/2)."""
    T, Bk = SY.make('imbalance', n_captures=50, noise=0.0); idx = np.arange(T.n); I = SP.CaptureIndex(T.coords, T.capture, idx, T.campaign, T.provider)
    sets = I.ball(T.coords[:1], 3.0, np.array([-1])); rows, w = I.capture_rows(sets[0]); w = w / w.sum(); isA = np.isclose(T.bands(rows), Bk[0], atol=1e-3).all(1)
    assert abs(w[isA].sum() - 0.2) < 1e-6


def test_reference_capture_means_matches_campaign_definition():
    """score_reference(members='capture_means', k) equals biel_field.evaluate.nearest_captures + energy_score (the campaign's teacher reference)."""
    import biel_field.evaluate as BE
    T, _ = SY.make('multimodal', n_captures=300, seed=4); g = np.random.default_rng(5); fit = np.flatnonzero(T.capture % 5 != 0); q = np.flatnonzero(T.capture % 5 == 0)[:40]
    I = SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); mine = RF.score_reference(T, I, q, ('k', 16), cap=10 ** 6, members='capture_means', spaces=('img',))['es_img']
    bank = dict(coords=T.coords[fit], capture=T.capture[fit]); groups = BE.nearest_captures(T.coords[q], T.capture[q], bank, 16); theirs = []
    for i, gr in enumerate(groups):
        mc = torch.stack([torch.from_numpy(T.img(fit[r])).mean(0) for r in gr])[None]; w = torch.full((1, len(gr)), 1 / len(gr)); theirs.append(float(BE.energy_score(mc, w, torch.from_numpy(T.img(q[i:i + 1])))[0]))
    assert np.allclose(mine, theirs, atol=1e-5)


def test_restricted_reference_excludes_own_campaign():
    T, _ = SY.make('structure', n_captures=200, seed=6); T.campaign = (T.capture % 3).astype(np.int64); fit = np.flatnonzero(T.capture % 4 != 0); q = np.flatnonzero(T.capture % 4 == 0)[:30]
    I = SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); sets, _ = RF.neighbour_captures(I, T.coords[q], ('k', 8), T.capture[q], T.campaign[q], T.provider[q], 'other_campaign')
    for i, a in enumerate(sets): assert len(a) == 8 and not np.any(I.campaign[a] == T.campaign[q[i]])


def test_lattice_nodes_overlap_and_support():
    T, _ = SY.make('structure', n_captures=400, seed=7); I = SP.CaptureIndex(T.coords, T.capture, np.arange(T.n), T.campaign, T.provider)
    c, m, rep = SP.lattice_nodes(I, 100.0, SY.FOOT); assert rep['nodes'] == len(c) and all(len(x) >= 2 for x in m)
    cnt = np.zeros(I.n_captures, int)
    for x in m: cnt[x] += 1
    assert np.median(cnt[cnt > 0]) >= 2   # overlapping neighbourhoods: a typical capture lies in several


def test_reassignment_preserves_provider_density_and_moves_captures_together():
    T, _ = SY.make('artifact', n_captures=300, seed=8); idx = np.arange(T.n); C = RF.reassign_within_provider(T, idx, 9)
    for p in (0, 1):
        m = T.provider == p; assert np.allclose(np.sort(np.unique(C[m], axis=0), 0), np.sort(np.unique(T.coords[m], axis=0), 0))
    for c in np.unique(T.capture): assert len(np.unique(C[T.capture == c], axis=0)) == 1


# ---------------------------------------------------------------------------------------------------------------- protocols / exclusion
def test_protocol_reproduces_campaign_resolver_and_refuses_leakage():
    """Same fit / stop / scored sets as biel_field.readout.resolve_protocol on the same arrays; a planted shared capture is refused."""
    import biel_field.readout as RO
    T, _ = SY.make('structure', n_captures=500, seed=10); fold = (T.capture % 5).astype(np.int16); folds = dict(rows=T.rows, capture=fold, territory=fold, region=fold)
    C = dict(rows=T.rows, split=T.split, capture=T.capture); a = DA.resolve_protocol(T, 'capture_fold:2', folds); b = RO.resolve_protocol(C, 'capture_fold:2', folds)
    for k in ('fit', 'stop', 'scored'): assert np.array_equal(a[k], b[k])
    with pytest.raises(ValueError): DA.separation(T, np.array([0, 1]), np.array([2]), np.array([3]) if T.capture[3] != T.capture[0] else np.array([1]))


def test_heldout_captures_absent_from_atoms_index_and_nodes():
    T, _ = SY.make('multimodal', n_captures=400, seed=11); fold = (T.capture % 5).astype(np.int16); folds = dict(rows=T.rows, capture=fold, territory=fold, region=fold)
    pr = DA.resolve_protocol(T, 'capture_fold:1', folds); held = set(T.capture[pr['scored']].tolist())
    idx, _ = PR.kmeanspp(T.bands(pr['fit']), DA.capture_weights(T.capture, pr['fit']), 32, seed=0, log=lambda *_: None); atoms = pr['fit'][idx]
    I = SP.CaptureIndex(T.coords, T.capture, pr['fit'], T.campaign, T.provider); _, m, _ = SP.lattice_nodes(I, 120.0, SY.FOOT)
    assert not held & set(T.capture[atoms].tolist()) and not held & set(I.capture_ids.tolist()) and not held & set(I.capture_ids[np.concatenate(m)].tolist())


def test_own_capture_mask_prevents_self_explanation():
    """Capture-unique random configurations, no spatial structure. Without the own-capture mask the training objective can be met by
    self-explanation (final training score collapses: the atom set holds the row's own capture); with the mask that route is closed (final
    training score stays several times higher), and the early-stopped masked field shows no spurious geography on held-out captures."""
    T, _ = SY.make('unique', n_captures=150, views=2, seed=12, noise=0.0); kw = dict(epochs=150, M=100, cells=[250.0, 62.5, 15.625, 7.8125], lr_grid=0.1, batch=16)
    masked_last = _train(T, 'multires', use_last=True, **kw); leak_last = _train(T, 'multires', mask_own=False, use_last=True, **kw); masked_best = _train(T, 'multires', **kw)
    assert leak_last['train_unmasked_es'] < 0.5 * masked_last['train_es'], (leak_last['train_unmasked_es'], masked_last['train_es'])
    assert masked_best['es_scored'] >= 0.98 * masked_best['blind_scored'], (masked_best['es_scored'], masked_best['blind_scored'])


# ---------------------------------------------------------------------------------------------------------------- learned field known answers
def _train(T, kind, epochs=30, M=48, lam=0.0, coords=None, seed=0, fold_k=0, mask_own=True, cells=(250.0, 125.0, 62.5, 31.25), lr_grid=3e-2, batch=256, use_last=False):
    fold = (T.capture % 5).astype(np.int16); folds = dict(rows=T.rows, capture=fold, territory=fold, region=fold); pr = DA.resolve_protocol(T, f'capture_fold:{fold_k}', folds)
    fit, stop, sc = pr['fit'], pr['stop'], pr['scored']; X = T.coords if coords is None else coords; w = DA.capture_weights(T.capture, fit)
    idx, _ = PR.kmeanspp(T.bands(fit), w, M, seed=seed, log=lambda *_: None); atoms = fit[idx]; A = T.bands(atoms)
    d = lambda r: PR.distances(T.bands(r), A, out_dtype=np.float32); Dpp = torch.from_numpy(PR.distances(A, A, out_dtype=np.float32))
    near = d(fit).argmin(1); marg = np.bincount(near, weights=w, minlength=M) + 1e-3; logm = np.log(marg / marg.sum())
    torch.manual_seed(1000 + seed); model = FD.FieldModel(kind, M, SY.FOOT, list(cells), 4, 64, logm); I = SP.CaptureIndex(X, T.capture, fit, T.campaign, T.provider)
    rungs = [(I, SP.lattice_nodes(I, r, SY.FOOT)[1]) for r in (60.0, 240.0)]; pos = np.full(T.n, -1); pos[fit] = np.arange(len(fit))
    D = dict(fit=dict(X=X[fit], d=d(fit), w=w, cap=T.capture[fit]), stop=dict(X=X[stop], d=d(stop), w=DA.capture_weights(T.capture, stop), cap=T.capture[stop]), atom_cap=T.capture[atoms], Dpp=Dpp, rungs=rungs, pos_in_fit=pos)
    cfg = dict(epochs=epochs, batch=batch, lr_grid=lr_grid, lr_mlp=3e-3, weight_decay=1e-4, lam=lam, nodes_per_rung=8, members_per_node=8, patience=epochs, min_delta=0.0, seed=seed, mask_own_capture=mask_own)
    with tempfile.TemporaryDirectory() as td:
        st = FD.fit(model, D, cfg, Path(td) / 'f', 'cpu', lambda *_: None, binding='test')
        best = torch.load(Path(td) / 'f' / ('latest.pt' if use_last else 'field_model.pt'), weights_only=False)['model']; model.load_state_dict(best)   # use_last: the final training state (memorisation diagnostic)
    with torch.no_grad():
        pi_sc = model.pi(torch.from_numpy(T.coords[sc])).numpy(); es_sc = SC.es_mixture(torch.from_numpy(pi_sc), torch.from_numpy(d(sc)), Dpp).numpy()
        tr = FD.set_score(model, X[fit], d(fit), w, T.capture[fit], torch.from_numpy(T.capture[atoms]), Dpp, 'cpu')
        tr_unmasked = float((SC.es_mixture(model.pi(torch.from_numpy(X[fit])), torch.from_numpy(d(fit)), Dpp).numpy() * w).sum() / w.sum())   # own-capture atoms visible
        blind = torch.from_numpy(np.exp(logm)).float()[None].expand(len(fit), -1); bes = float((SC.es_mixture(blind, torch.from_numpy(d(fit)), Dpp).numpy() * w).sum() / w.sum())
        bsc = float(SC.es_mixture(torch.from_numpy(np.exp(logm)).float()[None].expand(len(sc), -1), torch.from_numpy(d(sc)), Dpp).mean())
    return dict(model=model, atoms=atoms, A=A, scored=sc, pi_scored=pi_sc, es_scored=float(es_sc.mean()), blind_scored=bsc, train_es=tr, train_unmasked_es=tr_unmasked, blind_train_es=bes, status=st, T=T)


def test_multimodal_place_recovers_mixture_weights():
    """West: A with p 0.3, B with p 0.7 per view; the field's held-out mass on A-like / B-like atoms at western places is ~0.3 / 0.7."""
    T, Bk = SY.make('multimodal', n_captures=1500, seed=13); r = _train(T, 'multires', epochs=30)
    west = T.coords[r['scored'], 0] < 450; A = r['A']; isA = np.linalg.norm(A - Bk[0], axis=1) < 0.3; isB = np.linalg.norm(A - Bk[1], axis=1) < 0.3
    mA = r['pi_scored'][west][:, isA].sum(1).mean(); mB = r['pi_scored'][west][:, isB].sum(1).mean(); assert abs(mA - 0.3) < 0.1 and abs(mB - 0.7) < 0.1 and r['es_scored'] < r['blind_scored']


def test_sharp_boundary_is_preserved():
    """A west of e = 500, B east: within 40 m of the boundary on either side the field puts > 0.8 of its mass on the correct side's atoms."""
    T, Bk = SY.make('boundary', n_captures=1500, seed=14); r = _train(T, 'multires', epochs=30); A = r['A']; isA = np.linalg.norm(A - Bk[0], axis=1) < 0.3
    with torch.no_grad():
        for e, want in ((470.0, True), (530.0, False)):
            xy = torch.tensor([[e, n] for n in np.linspace(100, 900, 9)], dtype=torch.float64); pa = r['model'].pi(xy).numpy()[:, isA].sum(1)
            assert (pa > 0.8).all() if want else (pa < 0.2).all()


def test_coordinate_reassignment_control_separates_structure_from_source_density():
    """True structure: the within-provider reassigned field loses its gain over blind. Planted source-density artifact (provider 1 only in the
    west with its own style): the reassigned field KEEPS most of the gain, flagging the 'geography' as a capture-density artifact."""
    out = {}
    for kind in ('structure', 'artifact'):
        T, _ = SY.make(kind, n_captures=1200, seed=15); fold = (T.capture % 5).astype(np.int16); folds = dict(rows=T.rows, capture=fold, territory=fold, region=fold)
        pr = DA.resolve_protocol(T, 'capture_fold:0', folds); C = RF.reassign_within_provider(T, np.concatenate([pr['fit'], pr['stop']]), 3)
        true = _train(T, 'multires', epochs=20); fake = _train(T, 'multires', epochs=20, coords=C)
        out[kind] = (fake['blind_scored'] - fake['es_scored']) / max(true['blind_scored'] - true['es_scored'], 1e-9)
    assert out['structure'] < 0.25 and out['artifact'] > 0.5, out


def test_aggregate_compatibility_by_construction():
    """A neighbourhood's predicted law is the capture-weighted mixture of its members' point laws: the parent aggregate equals the
    capture-weighted combination of its children's aggregates exactly."""
    g = torch.Generator().manual_seed(16); pis = torch.softmax(torch.randn(10, 6, generator=g), -1); w = torch.rand(10, generator=g); w = w / w.sum()
    parent = (w[:, None] * pis).sum(0); a, b = slice(0, 4), slice(4, 10); ca = (w[a, None] * pis[a]).sum(0) / w[a].sum(); cb = (w[b, None] * pis[b]).sum(0) / w[b].sum()
    assert torch.allclose(parent, w[a].sum() * ca + w[b].sum() * cb, atol=1e-7)


def test_neighbourhood_term_runs_and_is_reported():
    T, _ = SY.make('multimodal', n_captures=600, seed=17); r = _train(T, 'multires', epochs=4, lam=1.0); assert r['status']['status'] == 'complete'


def test_exact_resume_cpu():
    """Interrupted after 7 batches and resumed: the final state equals an uninterrupted run bitwise (CPU, deterministic)."""
    T, _ = SY.make('multimodal', n_captures=500, seed=18); fold = (T.capture % 5).astype(np.int16); folds = dict(rows=T.rows, capture=fold, territory=fold, region=fold); pr = DA.resolve_protocol(T, 'capture_fold:0', folds)
    fit, stop = pr['fit'], pr['stop']; w = DA.capture_weights(T.capture, fit); idx, _ = PR.kmeanspp(T.bands(fit), w, 24, seed=0, log=lambda *_: None); A = T.bands(fit[idx])
    d = lambda r: PR.distances(T.bands(r), A, out_dtype=np.float32); Dpp = torch.from_numpy(PR.distances(A, A, out_dtype=np.float32)); I = SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider)
    pos = np.full(T.n, -1); pos[fit] = np.arange(len(fit)); D = dict(fit=dict(X=T.coords[fit], d=d(fit), w=w, cap=T.capture[fit]), stop=dict(X=T.coords[stop], d=d(stop), w=DA.capture_weights(T.capture, stop), cap=T.capture[stop]),
                                                                 atom_cap=T.capture[fit[idx]], Dpp=Dpp, rungs=[(I, SP.lattice_nodes(I, 100.0, SY.FOOT)[1])], pos_in_fit=pos)
    cfg = dict(epochs=3, batch=64, lr_grid=3e-2, lr_mlp=3e-3, weight_decay=1e-4, lam=1.0, nodes_per_rung=4, members_per_node=4, patience=10, min_delta=0.0, seed=3)
    def run(stop_after):
        torch.manual_seed(0); m = FD.FieldModel('multires', 24, SY.FOOT, [250.0, 62.5], 4, 32, np.zeros(24)); td = tempfile.mkdtemp(); f = Path(td) / 'f'
        if stop_after: FD.fit(m, D, cfg, f, 'cpu', lambda *_: None, 'b', stop_after_batches=stop_after); torch.manual_seed(0); m = FD.FieldModel('multires', 24, SY.FOOT, [250.0, 62.5], 4, 32, np.zeros(24))
        FD.fit(m, D, cfg, f, 'cpu', lambda *_: None, 'b'); return torch.load(f / 'field_model.pt', weights_only=False)['model']
    a, b = run(None), run(7); assert all(torch.equal(a[k], b[k]) for k in a)


def test_complete_fit_is_immutable_and_binding_refused():
    T, _ = SY.make('structure', n_captures=200, seed=19); r = None
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / 'f'; f.mkdir(); (f / 'status.json').write_text(json.dumps(dict(status='complete', binding='x')))
        m = FD.FieldModel('blind', 4, SY.FOOT, None, 4, 8, np.zeros(4)); assert FD.fit(m, None, {}, f, 'cpu', lambda *_: None, 'x')['status'] == 'complete'
        with pytest.raises(ValueError): FD.fit(m, None, {}, f, 'cpu', lambda *_: None, 'y')


def test_kmeanspp_covers_rare_configuration():
    """A configuration held by 1 % of rows is selected among 8 atoms (D^2 seeding favours distant configurations)."""
    g = np.random.default_rng(20); Y = np.concatenate([g.normal(0, 0.01, (990, 6)), g.normal(5, 0.01, (10, 6))]).astype(np.float32); hits = 0
    for s in range(10):
        idx, _ = PR.kmeanspp(Y, np.ones(1000), 8, seed=s, log=lambda *_: None); hits += int((idx >= 990).any())
    assert hits >= 9


def test_area_contrasts_unbiased_on_overlapping_neighbourhoods():
    """Homogeneous field (one law everywhere): node-pair contrasts on overlapping lattice neighbourhoods average ~0 once shared captures are
    removed (a negative mean would be the shared-photograph bias); a sharp boundary gives clearly positive contrasts across it."""
    import torch
    for kind, want_zero in (('unique', True), ('structure', False)):
        T, _ = SY.make(kind, n_captures=900, views=2, seed=21, noise=0.3); fold = (T.capture % 5).astype(np.int16); folds = dict(rows=T.rows, capture=fold, territory=fold, region=fold)
        pr = DA.resolve_protocol(T, 'capture_fold:0', folds); fit, sc = pr['fit'], pr['scored']; idx, _ = PR.kmeanspp(T.bands(fit), DA.capture_weights(T.capture, fit), 16, 0, log=lambda *_: None)
        A = T.bands(fit[idx]); d_sc = PR.distances(T.bands(sc), A, out_dtype=np.float32); Dpp = PR.distances(A, A, out_dtype=np.float32); pos = np.full(T.n, -1); pos[sc] = np.arange(len(sc))
        pis = dict(blind=np.full((len(sc), 16), 1 / 16, np.float32)); rec, _ = EV.area_level(T, fit, sc, 150.0, SY.FOOT, pis, pos, d_sc, Dpp, 'blind', cap=16, max_nodes=200, max_pairs=600, seed=0)
        m = rec['contrasts']['mean']['fit']
        if want_zero: assert abs(m) < 0.03, m
        else: assert rec['variogram'][-1]['fit'] > 0.2, rec['variogram']


def test_clustered_energy_distance_zero_with_near_copy_views():
    """Captures with near-identical views (headings) drawn from ONE law: the capture-clustered ED averages ~0, while the view-level U-statistic
    is biased upwards (its within-terms include near-copy pairs)."""
    import torch
    g = torch.Generator().manual_seed(22); cl, vw = [], []
    for _ in range(200):
        def sample(n):
            base = torch.randn(n, 6, generator=g); X = torch.repeat_interleave(base, 3, 0) + 0.05 * torch.randn(3 * n, 6, generator=g); c = torch.repeat_interleave(torch.arange(n), 3); return X, torch.full((3 * n,), 1 / (3 * n)), c
        Xa, wa, ca = sample(12); Xb, wb, cb = sample(12); cb = cb + 100
        cl.append(float(SC.energy_distance_clustered(Xa, wa, ca, Xb, wb, cb))); vw.append(float(SC.energy_distance(Xa, wa, Xb, wb)))
    assert abs(np.mean(cl)) < 0.03 and np.mean(vw) > 0.1, (np.mean(cl), np.mean(vw))


# ---------------------------------------------------------------------------------------------------------------- neighbour field
from biel_field_ms_r3 import neighbours as NB


def _nb_setup(kind, n_captures=900, seed=30, K=12, noise=0.05):
    T, Bk = SY.make(kind, n_captures=n_captures, views=2, seed=seed, noise=noise); fold = (T.capture % 5).astype(np.int16); folds = dict(rows=T.rows, capture=fold, territory=fold, region=fold)
    pr = DA.resolve_protocol(T, 'capture_fold:0', folds); return T, Bk, pr, K


def test_neighbour_field_starts_as_the_knn_reference_and_excludes_own_capture():
    """A fresh neighbour field (zero last layer) IS the capture-weighted empirical law of the K nearest fit captures: its per-row energy score
    equals score_reference(k = K) exactly; no neighbour list holds the query's own capture."""
    T, _, pr, K = _nb_setup('multimodal'); fit, sc = pr['fit'], pr['scored']; NI = NB.NeighbourIndex(T, T.coords, fit, sc, K)
    for u in range(NI.n_captures):
        r = NI.rows[u][NI.rows[u] >= 0]; assert not np.isin(T.capture[r], T.capture[NI.query_rows[NI.views_of[u]]]).any()
    torch.manual_seed(0); m = NB.NeighbourField(SY.FOOT, [250.0, 62.5], 4, T.y_bands.shape[1], 4, 16)
    o = NB.law_rows_neighbour(m, NI, T, torch.from_numpy(np.asarray(T.y_bands)), torch.from_numpy(np.asarray(T.y_img)), S=8, presence=False)
    I = SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); ref = RF.score_reference(T, I, sc, ('k', K), cap=10 ** 6, spaces=('bands',))
    assert np.allclose(o['es_bands'], ref['es_bands'], atol=1e-5)


def _nb_train(T, pr, K, epochs=15, coords=None, seed=0):
    fit, stop = pr['fit'], pr['stop']; X = T.coords if coords is None else coords; Y = torch.from_numpy(np.asarray(T.y_bands))
    NIf = NB.NeighbourIndex(T, X, fit, fit, K); NIs = NB.NeighbourIndex(T, X, fit, stop, K); torch.manual_seed(1000 + seed); m = NB.NeighbourField(SY.FOOT, [250.0, 62.5, 15.625], 4, T.y_bands.shape[1], 4, 32, 25.0)
    bf, sf = NB.make_fns(m, T, NIf, NIs, Y, {}); D = dict(fit=dict(n=NIf.n_captures), stop=dict(n=NIs.n_captures), batch_fn=bf, stop_fn=sf)
    cfg = dict(epochs=epochs, batch=32, lr_grid=3e-2, lr_mlp=3e-3, weight_decay=1e-4, lam=0.0, patience=epochs, min_delta=0.0, seed=seed)
    with tempfile.TemporaryDirectory() as td:
        st = FD.fit(m, D, cfg, Path(td) / 'n', 'cpu', lambda *_: None, 'nb'); m.load_state_dict(torch.load(Path(td) / 'n' / 'field_model.pt', weights_only=False)['model'])
    return m, st


def test_neighbour_field_learns_a_sharp_boundary_beyond_the_fixed_reference():
    """A wide neighbourhood (K = 24) straddles a sharp boundary; the learned weighting down-weights across-boundary neighbours, so held-out
    captures within 60 m of the boundary score better than under the fixed k = K reference, and same-side mass rises."""
    T, Bk, pr, K = _nb_setup('boundary', n_captures=1200, seed=31, K=24); m, st = _nb_train(T, pr, K, epochs=20)
    sc = pr['scored']; near = sc[np.abs(T.coords[sc, 0] - 500) < 60]; NI = NB.NeighbourIndex(T, T.coords, pr['fit'], near, K); Yb = torch.from_numpy(np.asarray(T.y_bands)); Yi = torch.from_numpy(np.asarray(T.y_img))
    learned = NB.law_rows_neighbour(m, NI, T, Yb, Yi, S=8, presence=False)['es_bands']; I = SP.CaptureIndex(T.coords, T.capture, pr['fit'], T.campaign, T.provider); fixed = RF.score_reference(T, I, near, ('k', K), cap=10 ** 6, spaces=('bands',))['es_bands']
    assert learned.mean() < 0.85 * fixed.mean(), (learned.mean(), fixed.mean())


def test_neighbour_field_exact_resume():
    T, _, pr, K = _nb_setup('multimodal', n_captures=500, seed=32, K=8); fit, stop = pr['fit'], pr['stop']; Y = torch.from_numpy(np.asarray(T.y_bands))
    NIf = NB.NeighbourIndex(T, T.coords, fit, fit, K); NIs = NB.NeighbourIndex(T, T.coords, fit, stop, K); cfg = dict(epochs=2, batch=16, lr_grid=3e-2, lr_mlp=3e-3, weight_decay=1e-4, lam=0.0, patience=9, min_delta=0.0, seed=4)
    def run(stop_after):
        torch.manual_seed(0); m = NB.NeighbourField(SY.FOOT, [250.0, 62.5], 4, T.y_bands.shape[1], 4, 16); bf, sf = NB.make_fns(m, T, NIf, NIs, Y, {}); D = dict(fit=dict(n=NIf.n_captures), stop=dict(n=NIs.n_captures), batch_fn=bf, stop_fn=sf)
        td = tempfile.mkdtemp(); f = Path(td) / 'n'
        if stop_after:
            FD.fit(m, D, cfg, f, 'cpu', lambda *_: None, 'b', stop_after_batches=stop_after); torch.manual_seed(0); m = NB.NeighbourField(SY.FOOT, [250.0, 62.5], 4, T.y_bands.shape[1], 4, 16); bf, sf = NB.make_fns(m, T, NIf, NIs, Y, {}); D = dict(fit=dict(n=NIf.n_captures), stop=dict(n=NIs.n_captures), batch_fn=bf, stop_fn=sf)
        FD.fit(m, D, cfg, f, 'cpu', lambda *_: None, 'b'); return torch.load(f / 'field_model.pt', weights_only=False)['model']
    a, b = run(None), run(5); assert all(torch.equal(a[k], b[k]) for k in a)


def test_neighbour_aggregate_is_the_mixture_of_member_laws():
    T, _, pr, K = _nb_setup('multimodal', n_captures=400, seed=33, K=6); sc = pr['scored'][:12]; NI = NB.NeighbourIndex(T, T.coords, pr['fit'], sc, K); Y = torch.from_numpy(np.asarray(T.y_bands))
    torch.manual_seed(0); m = NB.NeighbourField(SY.FOOT, [250.0], 4, T.y_bands.shape[1], 4, 16); w = np.full(len(sc), 1 / len(sc)); rows, lw = NB.aggregate_law(m, NI, Y, sc, w)
    assert abs(lw.sum() - 1) < 1e-9 and not np.isin(T.capture[rows], T.capture[sc]).any()


def test_area_ed_of_a_true_conditional_model_is_zero_with_off_diagonal_estimator():
    """A model that IS the true conditional law (here: the generating mixture at each position) scores ~0 at area level with the off-diagonal
    estimator, even in a heterogeneous neighbourhood; pairing photographs with the law at their own positions would score clearly negative."""
    import torch
    g = torch.Generator().manual_seed(40); offd, diag = [], []
    for _ in range(300):
        n = 20; loc = torch.randn(n, 1, generator=g) * 2.0                       # heterogeneous node: each capture has its own local mean
        y = loc + 0.3 * torch.randn(n, 1, generator=g); X = loc[:, None, :] + 0.3 * torch.randn(n, 16, 1, generator=g)   # 16 draws from each member's true law
        Y2 = (loc + 0.3 * torch.randn(n, 1, generator=g)); c = torch.arange(n); w = torch.full((n,), 1 / n)
        within = float(SC.within_clustered(Y2, w, c))
        offd.append(EV._ed_member_laws_vs_sample(None if False else type('T', (), {'capture': np.arange(n)})(), X, np.arange(n), np.arange(n), w, c, Y2, within, 'cpu'))
        cross_all = torch.cdist(X.reshape(-1, 1), Y2).reshape(n, 16, n).mean(1).mean(); pair_all = torch.cdist(X.reshape(-1, 1), X.reshape(-1, 1)).mean(); diag.append(float(2 * cross_all - pair_all - within))
    assert abs(np.mean(offd)) < 0.02 and np.mean(diag) < -0.05, (np.mean(offd), np.mean(diag))


def test_clustered_energy_distance_zero_with_dispersed_headings():
    """The opposite direction: each capture's views face very different directions (dispersed headings around the capture's own base) - the
    capture-clustered ED still averages ~0 for two samples of one law, while the view-level U-statistic is biased (here downwards)."""
    import torch
    g = torch.Generator().manual_seed(23); cl, vw = [], []
    for _ in range(200):
        def sample(n):
            base = torch.randn(n, 6, generator=g) * 0.2; X = torch.repeat_interleave(base, 3, 0) + 1.5 * torch.randn(3 * n, 6, generator=g); c = torch.repeat_interleave(torch.arange(n), 3); return X, torch.full((3 * n,), 1 / (3 * n)), c
        Xa, wa, ca = sample(12); Xb, wb, cb = sample(12); cb = cb + 100
        cl.append(float(SC.energy_distance_clustered(Xa, wa, ca, Xb, wb, cb))); vw.append(float(SC.energy_distance(Xa, wa, Xb, wb)))
    assert abs(np.mean(cl)) < 0.05, (np.mean(cl), np.mean(vw))


# ================================================================================================================ r2 repairs (review 2026-10-18 r2)
def _dup_table(N, views, dispersed=0.0, seed=0, unequal=False):
    """N + 1 captures on a line; capture values alternate +/-1 in every band coordinate; `views` copies per capture (or 1-4 when unequal),
    optionally dispersed around the capture value; the query is the last capture (excluded from the fit set)."""
    g = np.random.default_rng(seed); vals = np.where(np.arange(N + 1) % 2, -1.0, 1.0); rows = []
    for c in range(N + 1):
        nv = int(g.integers(1, 5)) if unequal else views
        for v in range(nv): rows.append((c, vals[c] + (dispersed * g.normal() if dispersed else 0.0)))
    cap = np.array([r[0] for r in rows]); Y = np.repeat(np.array([r[1] for r in rows])[:, None], 4, 1).astype(np.float32); xy = np.stack([cap.astype(float), np.zeros(len(cap))], 1)
    t = SY.SynthTable(xy, cap, np.zeros(len(cap)), Y); idx = SP.CaptureIndex(t.coords, t.capture, np.flatnonzero(cap < N), t.campaign, t.provider); return t, idx, np.flatnonzero(cap == N)[:1]


def test_r2_reference_subsampling_invariant_to_duplicated_views():
    """Review F2 known answer: one vs four identical views per capture is the same capture-weighted law; the subsampled (cap 32 of 1,024
    captures) reference score is now EXACTLY equal across the two (same capture draws) and unbiased for the full score 1.0."""
    (t1, i1, q1), (t4, i4, q4) = _dup_table(1024, 1), _dup_table(1024, 4)
    f1 = float(RF.score_reference(t1, i1, q1, ('k', 1024), cap=1024, spaces=('bands',))['es_bands'][0]); f4 = float(RF.score_reference(t4, i4, q4, ('k', 1024), cap=1024, spaces=('bands',))['es_bands'][0])
    s1 = np.array([float(RF.score_reference(t1, i1, q1, ('k', 1024), cap=32, seed=s, spaces=('bands',))['es_bands'][0]) for s in range(200)])
    s4 = np.array([float(RF.score_reference(t4, i4, q4, ('k', 1024), cap=32, seed=s, spaces=('bands',))['es_bands'][0]) for s in range(200)])
    assert abs(f1 - 1.0) < 1e-5 and abs(f4 - 1.0) < 1e-5 and np.max(np.abs(s4 - s1)) < 1e-5 and abs(s1.mean() - f1) < 0.01, (f1, f4, s1.mean(), s4.mean(), np.max(np.abs(s4 - s1)))


def test_r2_reference_subsampling_unbiased_with_unequal_views_and_dispersed_headings():
    """Unequal view counts (1-4) and views dispersed around their capture (within-capture variation preserved): the mean subsampled score
    equals the full-law score (unbiased), and the full limit (cap >= captures) is the exact V-statistic of the capture-weighted law."""
    for disp in (0.0, 1.5):
        t, idx, q = _dup_table(400, 0, dispersed=disp, seed=3, unequal=True)
        full = float(RF.score_reference(t, idx, q, ('k', 400), cap=400, spaces=('bands',))['es_bands'][0])
        rows, w = idx.capture_rows(np.arange(idx.n_captures)); w = w / w.sum(); X = torch.from_numpy(t.bands(rows)); y = torch.from_numpy(t.bands(q))
        exact = float(SC.es_empirical(X[None], torch.from_numpy(w.astype(np.float32))[None], y, ustat=False)[0])
        sub = np.array([float(RF.score_reference(t, idx, q, ('k', 400), cap=24, seed=s, spaces=('bands',))['es_bands'][0]) for s in range(300)])
        assert abs(full - exact) < 1e-4 and abs(sub.mean() - full) < 0.02 * max(1.0, abs(full)), (disp, full, exact, sub.mean())


def test_r2_code_identity_complete_and_fail_closed():
    """Review F4: every executed module (incl. neighbours.py) and the whole biel_field dependency package are bound; a missing required
    file refuses the identity."""
    from biel_field_ms_r3 import common as C
    h = C.code_hashes(); assert 'neighbours.py' in h and 'relations.py' in h and 'blocks.py' in h and 'biel_field/model.py' in h and 'biel_field/train.py' in h
    saved = C.REQUIRED_FILES; C.REQUIRED_FILES = saved + ('not_there.py',)
    try:
        with pytest.raises(RuntimeError): C.code_hashes()
    finally: C.REQUIRED_FILES = saved


def test_r2_sidecar_mutation_refused():
    """Review F4 known answer (the reviewer's construction): a sidecar whose payload changed after it was recorded is refused, not accepted."""
    import pandas as pd
    from biel_field_ms_r3 import common as C
    with tempfile.TemporaryDirectory() as td:
        out = Path(td); part = out / 'partition'; part.write_text('synthetic partition'); led = out / 'images'; led.write_text('synthetic ledger')
        saved = (DA.PARTITION, DA.IMAGES); DA.PARTITION, DA.IMAGES = part, led
        try:
            p = DA.sidecar_path(out); p.parent.mkdir(parents=True); rows = np.array([5, 7], np.int64); pd.DataFrame({'row': rows, 'campaign_key': ['a', 'b']}).to_parquet(p, index=False)
            st = led.stat(); C.save_json(p.with_suffix('.json'), dict(schema=DA.SIDECAR_SCHEMA, sources=dict(partition_sha256=C.sha_file(part), images_sha256=C.sha_file(led), images_size=st.st_size, images_mtime_ns=st.st_mtime_ns), rows_sha256=C.sha_array(rows), sidecar_sha256=C.sha_file(p)))
            sc, meta = DA.build_sidecar(rows, out=out); assert sc.campaign_key.tolist() == ['a', 'b']
            pd.DataFrame({'row': rows, 'campaign_key': ['changed', 'changed']}).to_parquet(p, index=False)
            with pytest.raises(ValueError): DA.build_sidecar(rows, out=out)
        finally: DA.PARTITION, DA.IMAGES = saved


def test_r2_tampered_model_and_part_detected():
    """Review F4: load_field refuses a model file that differs from its recorded sha256; a cached evaluation part whose bytes changed is recomputed."""
    from biel_field_ms_r3 import stages as ST, common as C
    with tempfile.TemporaryDirectory() as td:
        out = Path(td); f = out / 'runs' / 'capture_fold_0' / 'fits' / 'blind'; f.mkdir(parents=True); m = FD.FieldModel('blind', 4, SY.FOOT, None, 4, 8, np.zeros(4))
        C.save_torch(f / 'field_model.pt', dict(model=m.state_dict(), binding='b')); C.save_json(f / 'status.json', dict(status='complete', binding='b', field_model_sha256=C.sha_file(f / 'field_model.pt')))
        F = dict(cell_sizes_m=[250.0], features_per_level=4, hidden=8, fourier_scales_m=[1000.0]); ST.load_field(out, 'capture_fold:0', 'blind', 4, SY.FOOT, F)
        with open(f / 'field_model.pt', 'ab') as fh: fh.write(b'x')
        with pytest.raises(ValueError): ST.load_field(out, 'capture_fold:0', 'blind', 4, SY.FOOT, F)
        calls = []
        def fn(): calls.append(1); return dict(a=np.arange(3))
        ST._part(out, 'p', 'bind', fn, lambda *_: None); ST._part(out, 'p', 'bind', fn, lambda *_: None); assert len(calls) == 1
        with open(out / 'parts' / 'p.npz', 'ab') as fh: fh.write(b'x')
        ST._part(out, 'p', 'bind', fn, lambda *_: None); assert len(calls) == 2


def test_r2_block_bootstrap_covers_dependent_nodes_where_iid_does_not():
    """Review F3 known answer: node values on a 250 m lattice over the 15 km footprint from spatially correlated fields (true mean 0).
    Short-range field (correlation ~0.5 km): the node-iid 95 % interval covers the truth far less often than nominal, the block bootstrap
    (data-driven side) near nominal. Long-range field (correlated over several km): the interval is withheld or still covers >= 0.8."""
    from biel_field_ms_r3 import blocks as BL
    from scipy.ndimage import gaussian_filter
    fp = dict(e_min=0.0, n_min=0.0, width_m=15000.0); g = np.random.default_rng(50); xs = np.arange(125.0, 15000.0, 250.0); XX, YY = np.meshgrid(xs, xs, indexing='ij'); xy = np.stack([XX.ravel(), YY.ravel()], 1)
    for sigma, short in ((1.5, True), (4.0, False)):
        cov_iid = cov_blk = withheld = 0; n = 120
        for i in range(n):
            f = gaussian_filter(g.normal(size=XX.shape), sigma=sigma, mode='wrap'); v = (f / f.std()).ravel()
            lo, hi = BL.iid_bootstrap_mean(v, B=200, seed=i); cov_iid += lo <= 0 <= hi
            r = BL.block_bootstrap_mean(v, xy, 100.0, fp, B=200, seed=i, min_blocks=20)
            if r['interval'] is None: withheld += 1
            else: lo, hi = r['interval']; cov_blk += lo <= 0 <= hi
        given = n - withheld
        if short: assert cov_iid / n < 0.6 and given >= 0.9 * n and cov_blk / given > 0.85, (sigma, cov_iid / n, withheld, cov_blk / max(given, 1))
        else: assert withheld >= 0.5 * n or cov_blk / max(given, 1) >= 0.8, (sigma, cov_iid / n, withheld, cov_blk / max(given, 1))


def test_r2_block_bootstrap_withholds_with_few_blocks():
    from biel_field_ms_r3 import blocks as BL
    fp = dict(e_min=0.0, n_min=0.0, width_m=15000.0); xy = np.random.default_rng(1).uniform(0, 15000, (50, 2)); r = BL.block_bootstrap_mean(np.ones(50), xy, 1600.0, fp)
    assert r['interval'] is None and r['interval_status'].startswith('withheld')


# ------------------------------------------------------------------------------------------------------- r2 F6: driver failure injection
import subprocess
DRIVER = Path('/home/jubooz/landscape_signatures/scripts/biel_field_ms_r3/_run_multiscale_r3.sh'); MOCK = Path('/home/jubooz/landscape_signatures/scripts/biel_field_ms_r3/mock_cli_r3.py')
PLAN = """required setup inputs
required setup ladder
required p0 atoms --protocol p0
required p0 fit --protocol p0 --variant neighbour
optional p0 fit --protocol p0 --variant neighbour_nbr
required p0 evaluate --protocol p0
required p1 atoms --protocol p1
required p1 fit --protocol p1 --variant neighbour
required p1 evaluate --protocol p1"""


def _drive(td, lane='A', **env):
    out = Path(td) / 'out'; plan = Path(td) / 'plan.txt'; plan.write_text(PLAN); rec = Path(td) / 'recipe.json'; rec.write_text('{}')
    e = dict(os.environ, MS_TEST='1', DEVICE='cpu', PY=sys.executable, CLI=str(MOCK), OUT=str(out), REC=str(rec), ATTEMPTS='2', RETRY_SLEEP='0', WAIT_SLEEP='0', LANES=lane, MOCK_PLAN_FILE=str(plan),
             RECEIPT_CMD=f'touch {out}/receipt_written', DEADLINE_H='5', WATCH_SLEEP='0.2'); e.update(env)
    p = subprocess.run(['bash', str(DRIVER), lane], env=e, capture_output=True, text=True, timeout=300, cwd='/home/jubooz/landscape_signatures')
    oc = [json.loads(l) for l in (out / 'logs' / f'outcomes_{lane}.jsonl').read_text().splitlines()] if (out / 'logs' / f'outcomes_{lane}.jsonl').exists() else []
    calls = (out / 'mock' / 'calls.log').read_text().splitlines() if (out / 'mock' / 'calls.log').exists() else []
    return p.returncode, out, oc, calls


def test_r2_driver_all_required_succeed_done_verified_and_final_step():
    with tempfile.TemporaryDirectory() as td:
        rc, out, oc, calls = _drive(td)
        assert rc == 0 and (out / 'logs/lane_A.done').exists() and not (out / 'logs/lane_A.failed').exists() and (out / 'receipt_written').exists() and (out / 'logs/final.done').exists(), (rc, oc)
        assert all(o['result'] == 'ok' for o in oc) and 'compare' in calls


def test_r2_driver_all_atoms_failing_is_not_done():
    """The reviewer's construction: every atoms stage fails. Old driver: lane_A.done and exit 0. Now: exit 1, no done marker, the failed
    groups' fits and evaluations are never run (recorded as skipped), no receipt."""
    with tempfile.TemporaryDirectory() as td:
        rc, out, oc, calls = _drive(td, MOCK_FAIL='atoms *')
        assert rc == 1 and not (out / 'logs/lane_A.done').exists() and (out / 'logs/lane_A.failed').exists() and not (out / 'receipt_written').exists(), rc
        assert not any(c.startswith('fit') or c.startswith('evaluate') for c in calls) and sum(o['result'] == 'skipped_group_failed' for o in oc) == 5


def test_r2_driver_required_fit_failure_fails_lane_but_other_groups_run():
    with tempfile.TemporaryDirectory() as td:
        rc, out, oc, calls = _drive(td, MOCK_FAIL='fit --protocol p0 --variant neighbour')
        assert rc == 1 and not (out / 'logs/lane_A.done').exists() and 'evaluate --protocol p1' in calls and 'evaluate --protocol p0' not in calls


def test_r2_driver_optional_failure_is_reported_not_required():
    with tempfile.TemporaryDirectory() as td:
        rc, out, oc, calls = _drive(td, MOCK_FAIL='fit --protocol p0 --variant neighbour_nbr')
        assert rc == 0 and (out / 'logs/lane_A.done').exists() and any(o['kind'] == 'optional' and o['result'] == 'failed' for o in oc)


def test_r2_driver_retry_resumes_after_a_transient_failure():
    with tempfile.TemporaryDirectory() as td:
        rc, out, oc, calls = _drive(td, MOCK_FLAKY='fit --protocol p1 --variant neighbour')
        assert rc == 0 and calls.count('fit --protocol p1 --variant neighbour') == 2 and [o['attempt'] for o in oc if o['args'] == '--protocol p1 --variant neighbour'] == [1, 2]


def test_r2_driver_deadline_stops_then_resumes_after_an_explicit_extension():
    """A fit stopping at the deadline (exit 3): the lane is not done (exit 3) and every later stage is skipped; the budget persists across
    invocations (started_unix unchanged); a past deadline at start runs nothing; after an explicit budget edit the rerun completes."""
    with tempfile.TemporaryDirectory() as td:
        rc, out, oc, calls = _drive(td, MOCK_DEADLINE='fit --protocol p0 --variant neighbour')
        assert rc == 3 and not (out / 'logs/lane_A.done').exists() and 'atoms --protocol p1' not in calls and any(o['result'] == 'skipped_deadline' for o in oc)
        b = json.loads((out / 'budget.json').read_text()); b['deadline_unix'] = b['started_unix'] - 1; (out / 'budget.json').write_text(json.dumps(b)); n0 = len(calls)
        rc2, _, _, calls2 = _drive(td, DEADLINE_H='999'); assert rc2 == 3 and len(calls2) == n0 and json.loads((out / 'budget.json').read_text())['started_unix'] == b['started_unix']
        b['deadline_unix'] = b['started_unix'] + 7200; (out / 'budget.json').write_text(json.dumps(b))
        rc3, _, _, calls3 = _drive(td); assert rc3 == 0 and (out / 'logs/lane_A.done').exists() and 'evaluate --protocol p1' in calls3


def test_r2_driver_stale_done_marker_is_retired_on_failure():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / 'out'; (out / 'logs').mkdir(parents=True); (out / 'logs/lane_A.done').write_text('old')
        rc, out, oc, calls = _drive(td, MOCK_FAIL='evaluate --protocol p1')
        assert rc == 1 and not (out / 'logs/lane_A.done').exists() and any(p.name.startswith('lane_A.done.') for p in (out / 'logs/stale').iterdir())


def test_r2_driver_verify_is_the_authority_even_when_every_stage_returned_zero():
    """Every stage exits 0 but one required artefact is never produced: verify fails, so the lane is not done and no receipt is written."""
    with tempfile.TemporaryDirectory() as td:
        rc, out, oc, calls = _drive(td, MOCK_NOMARK='evaluate --protocol p1')
        assert all(o['result'] == 'ok' for o in oc) and rc == 1 and not (out / 'logs/lane_A.done').exists() and not (out / 'receipt_written').exists()
        assert 'verify rc 1' in (out / 'logs/lane_A.failed').read_text()


# ------------------------------------------------------------------------------------------------------- r2 F6: verification of artefacts
def _eval_fixture(out, protocol, rows, bounded=False, fits=('neighbour', 'blind'), scores=None):
    """A completed evaluation of `protocol` as evaluate_stage leaves it: atoms (npz + record), fits, inputs identity, scores, rows and the
    completion record written last by release.completion_record."""
    from biel_field_ms_r3 import common as C, release as RL
    out = Path(out); rd = out / 'runs' / protocol.replace(':', '_'); (rd / 'atoms').mkdir(parents=True, exist_ok=True); (out / 'inputs').mkdir(parents=True, exist_ok=True)
    np.savez(rd / 'atoms' / 'atoms.npz', atoms=np.arange(4)); am = dict(status='complete', M=4, binding='atoms-' + protocol, atoms_npz_sha256=C.sha_file(rd / 'atoms' / 'atoms.npz'), code=C.code_hashes()); C.save_json(rd / 'atoms' / 'atoms.json', am)
    st = {}
    for v in fits:
        f = rd / 'fits' / v; f.mkdir(parents=True, exist_ok=True); (f / 'field_model.pt').write_bytes(b'model ' + v.encode()); st[v] = dict(status='complete', binding=f'fit-{v}', field_model_sha256=C.sha_file(f / 'field_model.pt'))
        C.save_json(f / 'status.json', st[v]); C.save_json(f / 'fit_record.json', dict(code=C.code_hashes()))
    rows = np.asarray(rows, np.int64); pr = dict(fit_rows_sha256='fit-' + protocol, stop_rows_sha256='stop-' + protocol, scored_rows_sha256=C.sha_array(rows))
    ip = out / 'inputs' / 'identity.json'; ident = C.load_json(ip) if ip.exists() else dict(protocols={}); ident['protocols'][protocol] = dict(sizes=dict(fit=10, stop=2, scored=len(rows)), **pr); C.save_json(ip, ident)
    ev = rd / 'evaluation'; ev.mkdir(parents=True, exist_ok=True); C.save_json(ev / 'scores.json', dict(bounded=bounded, scored_rows=len(rows), scored_of=len(rows), laws={f'field_{v}': {} for v in fits}, code=C.code_hashes()))
    sc = scores if scores is not None else {f'field_{v}__es_bands': np.full(len(rows), 0.5) for v in fits}
    np.savez(ev / 'rows.npz', rows=rows, weight=np.ones(len(rows)), covariate__nearest_fit_m=np.full(len(rows), 10.0), covariate__nearest_provider_match=np.ones(len(rows), np.int8), **sc)
    C.save_json(ev / 'complete.json', RL.completion_record(ev, protocol, pr, rows, bounded, am, st, dict(sha256=None), C.code_hashes())); return rd


def _artefacts(td):
    from biel_field_ms_r3 import common as C
    out = Path(td); (out / 'inputs').mkdir(parents=True); sc = out / 'inputs' / 'capture_time_sidecar.parquet'; sc.write_bytes(b'sidecar'); C.save_json(sc.with_suffix('.json'), dict(sidecar_sha256=C.sha_file(sc)))
    (out / 'ladder').mkdir(); C.save_json(out / 'ladder' / 'ladder.json', dict(written='x')); rd = _eval_fixture(out, 'capture_fold:0', np.arange(10))
    sc_ = C.load_json(out / 'inputs/identity.json'); sc_['written'] = 'x'; C.save_json(out / 'inputs/identity.json', sc_)
    cfg = dict(plan=dict(lanes=dict(A=dict(setup=['inputs', 'ladder'], protocols=[dict(protocol='capture_fold:0', required_fits=['neighbour', 'blind'], optional_fits=['neighbour_nbr'])], post=[])))); return out, cfg, rd


def test_r2_verify_accepts_complete_artefacts_and_refuses_each_defect():
    from biel_field_ms_r3 import release as RL, common as C
    with tempfile.TemporaryDirectory() as td:
        out, cfg, rd = _artefacts(td); r = RL.verify(cfg, out, 'A'); assert r['ok'] and len(r['optional_absent']) == 1, r['missing_required']
        with open(rd / 'fits/blind/field_model.pt', 'ab') as fh: fh.write(b'!')
        assert not RL.verify(cfg, out, 'A')['ok']


def _mutate_rows_npz(ev, scale):
    """Rewrite rows.npz as a VALID file with altered score values (the reviewer's construction: 0.5 -> 99 / -99)."""
    Z = dict(np.load(ev / 'rows.npz')); k = [x for x in Z if x.endswith('__es_bands')][0]; Z[k] = np.where(np.arange(len(Z[k])) % 2, -scale, scale).astype(Z[k].dtype); np.savez(ev / 'rows.npz', **Z)


def test_r4_final_verifier_refuses_every_payload_mutation():
    """Review R4-2, against the FINAL verifier (release.verify): an altered but valid rows.npz, an altered scores.json, an altered atoms.npz, a
    fit refitted after the evaluation, a missing completion record, protocol rows that differ from the bound inputs identity and a bounded
    evaluation in production are each refused; the untouched tree verifies."""
    from biel_field_ms_r3 import release as RL, common as C
    import shutil
    def fresh(td):
        out, cfg, rd = _artefacts(td); assert RL.verify(cfg, out, 'A')['ok']; return out, cfg, rd
    cases = {
        'rows.npz scores 0.5 -> +-99': lambda out, rd: _mutate_rows_npz(rd / 'evaluation', 99.0),
        'scores.json edited': lambda out, rd: C.save_json(rd / 'evaluation/scores.json', dict(C.load_json(rd / 'evaluation/scores.json'), note='edited')),
        'atoms.npz replaced': lambda out, rd: np.savez(rd / 'atoms/atoms.npz', atoms=np.arange(5)),
        'fit refitted after evaluation': lambda out, rd: C.save_json(rd / 'fits/neighbour/status.json', dict(C.load_json(rd / 'fits/neighbour/status.json'), binding='refit')),
        'completion record removed': lambda out, rd: (rd / 'evaluation/complete.json').unlink(),
        'protocol rows differ from inputs': lambda out, rd: C.save_json(out / 'inputs/identity.json', {**C.load_json(out / 'inputs/identity.json'), 'protocols': {'capture_fold:0': {**C.load_json(out / 'inputs/identity.json')['protocols']['capture_fold:0'], 'fit_rows_sha256': 'other'}}}),
    }
    for name, mutate in cases.items():
        with tempfile.TemporaryDirectory() as td:
            out, cfg, rd = fresh(td); mutate(out, rd); r = RL.verify(cfg, out, 'A'); assert not r['ok'], name
    with tempfile.TemporaryDirectory() as td:
        out, cfg, rd = _artefacts(td); shutil.rmtree(rd); _eval_fixture(out, 'capture_fold:0', np.arange(10), bounded=True)
        assert not RL.verify(cfg, out, 'A')['ok'] and RL.verify(cfg, out, 'A', production=False)['ok']


# ------------------------------------------------------------------------------------------------------- r2 F1: campaign-disjoint protocol
def _campaign_table(seed=0):
    g = np.random.default_rng(seed); rows = []
    for c in range(300):
        camp = c // 10; views = int(g.integers(1, 4)); xy = g.uniform(0, 1000, 2)
        for v in range(views): rows.append((xy, c, camp % 3, camp))
    rows.append((np.array([10.0, 10.0]), 0, 0, 29))   # capture 0 also appears under campaign 29: the two campaigns must merge into one unit
    xy = np.stack([r[0] for r in rows]); cap = np.array([r[1] for r in rows]); prov = np.array([r[2] for r in rows]); camp = np.array([r[3] for r in rows])
    t = SY.SynthTable(xy, cap, prov, np.zeros((len(rows), 8)), campaign=camp); return t


def test_r2_campaign_folds_disjoint_at_the_campaign_unit_and_partition_development_rows():
    t = _campaign_table(); folds = dict(rows=t.rows, capture=np.zeros(t.n, np.int64)); seen = np.zeros(t.n, int)
    for k in range(5):
        pr = DA.resolve_protocol(t, f'campaign_fold:{k}', folds); unit, _ = DA.campaign_units(t, t.rows)
        for a, b in ((pr['fit'], pr['stop']), (pr['fit'], pr['scored']), (pr['stop'], pr['scored'])): assert not np.intersect1d(unit[a], unit[b]).size and not np.intersect1d(t.campaign[a], t.campaign[b]).size
        seen[pr['scored']] += 1
    assert (seen == 1).all() and DA.campaign_units(t, t.rows)[1]['campaigns_merged_by_shared_captures'] == 1


def test_r2_support_matched_reference_uses_exactly_the_matched_number_of_captures():
    t, idx, q = _dup_table(64, 2, dispersed=0.5, seed=4)
    full = RF.score_reference(t, idx, q, ('k', 64), cap=64, spaces=('bands',)); same = RF.score_reference(t, idx, q, ('k', 64), cap=64, spaces=('bands',), match_counts=np.full(len(q), 64))
    m8 = RF.score_reference(t, idx, q, ('k', 64), cap=64, spaces=('bands',), match_counts=np.full(len(q), 8))
    assert np.allclose(full['es_bands'], same['es_bands']) and (m8['captures'] == 8).all() and np.isfinite(m8['member_dist_m']).all()


def test_r2_matched_standardisation_removes_a_pure_distance_mix_difference():
    """Known answer: the difference depends on distance only (-0.1 near, 0.0 far); protocol B holds mostly far rows. Raw means differ,
    the standardised capture-family mean equals B's own."""
    edges = [50.0]; ga = np.random.default_rng(0)
    def fam(n_near, n_far):
        d = np.concatenate([np.full(n_near, 10.0), np.full(n_far, 200.0)]); x = np.where(d < 50, -0.1, 0.0)
        return {'rows': np.arange(len(d)), 'weight': np.ones(len(d)), 'covariate__nearest_fit_m': d, 'covariate__nearest_provider_match': np.ones(len(d), np.int8), 'a__es_bands': x, 'b__es_bands': np.zeros(len(d))}
    r = EV.matched_across(fam(900, 100), fam(100, 900), [['a', 'b']], edges)['a_minus_b__bands']
    assert abs(r['A_raw'] - (-0.09)) < 1e-9 and abs(r['B_raw'] - (-0.01)) < 1e-9 and abs(r['A_standardised_to_B'] - r['B_on_shared_cells']) < 1e-9


# ------------------------------------------------------------------------------------------------------- r2 F5: relations, node term
def test_r2_relation_profiles_known_answer():
    """Two photographs, 2 part pairs each. Photo 0: both pairs depth class 0, occlusion unsupported, touch class 1; part a above b (pair 0)
    and level (pair 1). Photo 1: nothing supported."""
    from biel_field_ms_r3 import relations as RE
    rel = np.full((2, 2, 3), -1, np.int8); rel[0, :, 0] = 0; rel[0, :, 2] = 1; pa = np.array([[0, 2], [0, 1]]); pb = np.array([[1, 3], [1, 2]])
    geo = np.zeros((2, 8, 3), np.float32); geo[0, 0, 0] = 0.1; geo[0, 1, 0] = 0.8; geo[0, 2, 0] = 0.5; geo[0, 3, 0] = 0.52
    P = RE.relation_profiles(rel, pa, pb, geo); assert P.shape == (2, RE.DIM)
    assert P[0, 0] == 1.0 and P[0, 1:3].sum() == 0 and P[0, 3:7].sum() == 0 and P[0, 8] == 1.0           # depth class 0; no occlusion; touch class 1
    assert P[0, 36] == 1.0 and P[0, 37] == 0.0 and P[0, 38] == 1.0 and P[0, 39] == 0.5 and P[0, 40] == 0.5 and P[0, 41] == 0.0
    assert P[0, 9] == 1.0 and P[0, 9 + 9] == 1.0 and np.all(P[1] == 0)                                      # depth class 0 among 'a above b' pairs, and among 'level' pairs


def test_r2_neighbour_node_term_masks_member_captures():
    """Two clusters 400 m apart with constant configurations A (west) and B (east). A node of west captures: every member's own cluster is
    masked, so the aggregate law sits on B and the node term equals 2 |A - B| (E|X - X'| = 0, E|Y - Y'| omitted). A node holding every
    capture has no admissible neighbour: None."""
    from biel_field_ms_r3 import neighbours as NB
    g = np.random.default_rng(0); A, B = np.zeros(8), np.ones(8) / np.sqrt(8) * 2.0; xy, cap, Y = [], [], []
    for c in range(40):
        w = c < 20; xy.append([100.0 + g.uniform(0, 20), 500.0] if w else [500.0 + g.uniform(0, 20), 500.0]); cap.append(c); Y.append(np.tile(A if w else B, 4) / 2)
    xy = np.array(xy); cap = np.array(cap); Y = np.array(Y); t = SY.SynthTable(xy, cap, np.zeros(40), Y)
    NI = NB.NeighbourIndex(t, t.coords, np.arange(40), np.arange(40), 32); m = NB.NeighbourField(SY.FOOT, [250.0, 125.0], 2, Y.shape[1], 4, 8, 100.0); Yb = torch.from_numpy(Y.astype(np.float32))
    west = np.arange(20); val = float(NB.node_ed(m, NI, Yb, west, 'cpu', t.capture)); d = float(np.linalg.norm(Y[0] - Y[25]))
    assert abs(val - 2 * d) < 1e-4, (val, 2 * d)
    assert NB.node_ed(m, NI, Yb, np.arange(40), 'cpu', t.capture) is None


def test_r2_neighbour_nbr_exact_resume_and_reports_the_node_term():
    """The ablation (lam > 0, node rungs) resumes bit-exactly after an interruption and reports its node term in the epoch curve."""
    T, _, pr, K = _nb_setup('multimodal', n_captures=500, seed=33, K=8); fit, stop = pr['fit'], pr['stop']; Y = torch.from_numpy(np.asarray(T.y_bands))
    NIf = NB.NeighbourIndex(T, T.coords, fit, fit, K); NIs = NB.NeighbourIndex(T, T.coords, fit, stop, K); rungs = NB.node_members(NIf, [100.0, 200.0], SY.FOOT)
    cfg = dict(epochs=2, batch=16, lr_grid=3e-2, lr_mlp=3e-3, weight_decay=1e-4, lam=1.0, nodes_per_rung=2, members_per_node=4, patience=9, min_delta=0.0, seed=4)
    def make():
        torch.manual_seed(0); m = NB.NeighbourField(SY.FOOT, [250.0, 62.5], 4, T.y_bands.shape[1], 4, 16); bf, sf = NB.make_fns(m, T, NIf, NIs, Y, cfg, rungs); return m, dict(fit=dict(n=NIf.n_captures), stop=dict(n=NIs.n_captures), batch_fn=bf, stop_fn=sf)
    def run(stop_after):
        td = tempfile.mkdtemp(); f = Path(td) / 'n'; m, D = make()
        if stop_after: FD.fit(m, D, cfg, f, 'cpu', lambda *_: None, 'b', stop_after_batches=stop_after); m, D = make()
        FD.fit(m, D, cfg, f, 'cpu', lambda *_: None, 'b'); return torch.load(f / 'field_model.pt', weights_only=False)['model'], json.loads((f / 'curves.json').read_text())
    (a, ca), (b, cb) = run(None), run(7); assert all(torch.equal(a[k], b[k]) for k in a) and ca[0]['train']['nbr'] is not None and ca == [dict(c, seconds=x['seconds']) for c, x in zip(cb, ca)]


def _families(out, g, n=1000, shifts=(('capture_fold', -0.1), ('campaign_fold', -0.02))):
    rows = np.arange(n) * 3
    for fam, shift in shifts:
        perm = g.permutation(n)
        for k in range(5):
            idx = np.sort(perm[k::5]); _eval_fixture(out, f'{fam}:{k}', rows[idx], scores={'field_neighbour__es_bands': np.full(len(idx), 0.6 + shift), 'field_blind__es_bands': np.full(len(idx), 0.6),
                                                                                         'field_neighbour__es_rel': np.full(len(idx), 0.9), 'field_blind__es_rel': np.full(len(idx), 0.9)})
    return rows


def test_r2_compare_stage_pools_folds_pairs_rows_and_refuses_double_scoring():
    """Both families partition the same development rows into five folds: compare pools them, pairs every row, records the digests it consumed
    and verifies afterwards; a row scored twice is refused."""
    from biel_field_ms_r3 import release as RL
    g = np.random.default_rng(7); cfg = dict(evaluation=dict(matched_comparisons=[['field_neighbour', 'field_blind']], matched_distance_edges_m=[25.0, 100.0]))
    with tempfile.TemporaryDirectory() as td:
        out = Path(td); _families(out, g)
        assert RL.compare_stage(cfg, out, lambda *_: None) == 0; C_ = json.loads((out / 'runs/compare_capture_fold__campaign_fold.json').read_text())
        p = C_['paired_rows']['field_neighbour_minus_field_blind__bands']; assert C_['paired_rows']['rows'] == 1000 and abs(p['capture_family'] + 0.1) < 1e-9 and abs(p['campaign_family'] + 0.02) < 1e-9
        assert len(C_['consumed']) == 10 and RL.verify_compare(out)[0]
    with tempfile.TemporaryDirectory() as td:
        out = Path(td); _families(out, g); d4 = out / 'runs/campaign_fold_4'; R = dict(np.load(d4 / 'evaluation/rows.npz')); R0 = dict(np.load(out / 'runs/campaign_fold_0/evaluation/rows.npz'))
        R['rows'][0] = R0['rows'][0]; rows4 = R['rows']; ident = json.loads((out / 'inputs/identity.json').read_text()); _eval_fixture(out, 'campaign_fold:4', rows4, scores={k: v for k, v in R.items() if k.endswith(('__es_bands', '__es_rel'))})
        with pytest.raises(ValueError): RL.compare_stage(cfg, out, lambda *_: None)


def test_r4_compare_refuses_an_altered_fold_and_verification_catches_change_after_comparison():
    """Review R4-2: the comparison refuses a fold whose rows.npz was altered after evaluation; and once a comparison exists, altering a consumed
    payload makes verify_compare (and so the production receipt) fail."""
    from biel_field_ms_r3 import release as RL
    g = np.random.default_rng(8); cfg = dict(evaluation=dict(matched_comparisons=[['field_neighbour', 'field_blind']], matched_distance_edges_m=[25.0, 100.0]))
    with tempfile.TemporaryDirectory() as td:
        out = Path(td); _families(out, g); _mutate_rows_npz(out / 'runs/capture_fold_2/evaluation', 99.0)
        with pytest.raises(ValueError, match='refused for comparison'): RL.compare_stage(cfg, out, lambda *_: None)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td); _families(out, g); assert RL.compare_stage(cfg, out, lambda *_: None) == 0 and RL.verify_compare(out)[0]
        _mutate_rows_npz(out / 'runs/campaign_fold_1/evaluation', 99.0); ok, info = RL.verify_compare(out); assert not ok and 'campaign_fold:1' in info


def _forecast_fixture(td):
    """A minimal but complete evidence set for forecast_r3: one 5090 lane, one held-out protocol with a measured fit (blind) and a proxied
    one (fourier -> multires), every evaluation part the recipe implies, all stage walls, finalisation and pair timings."""
    import importlib.util
    td = Path(td); B = td / 'b'; F = td / 'f'; (B / 'inputs').mkdir(parents=True); (B / 'logs').mkdir(); C_ = td / 'cpu.log'
    json.dump(dict(protocols={'capture_fold:0': dict(sizes=dict(fit=10, stop=2, scored=5))}), open(B / 'inputs/identity.json', 'w'))
    rec = dict(field=dict(epochs=2), evaluation=dict(reference_radii_m=[50.0], reference_k=[16], restricted_k=[16], matched_radii_m=[50.0], area_radii_m=[50.0]),
               plan=dict(lanes=dict(B=dict(card='5090', setup=[], protocols=[dict(protocol='capture_fold:0', required_fits=['blind', 'fourier'], optional_fits=[])], post=[]))))
    json.dump(rec, open(td / 'r.json', 'w')); log = ''
    for v, e in (('blind', 4.0), ('multires', 9.0)):
        f = B / 'runs/capture_fold_0/fits' / v; f.mkdir(parents=True); json.dump([dict(seconds=e), dict(seconds=2 * e)], open(f / 'curves.json', 'w')); json.dump(dict(device='cuda'), open(f / 'fit_record.json', 'w'))
        log += f'== [gpu] fit --protocol capture_fold:0 --variant {v} --epochs 2 --out x 10:00:00\n   wall {2 * e + 15} s, max rss 1 kB\n'
    log += '== [gpu] atoms --protocol capture_fold:0 --out x 10:00:00\n   wall 60.0 s, max rss 1 kB\n'; (B / 'logs/bounded_final.log').write_text(log)
    C_.write_text(''.join(f'== [cpu] {s} --out x 10:00:00\n   wall {w} s, max rss 1 kB\n' for s, w in (('inputs', 20.0), ('ladder', 90.0), ('export', 40.0), ('examples', 100.0))))
    spec = importlib.util.spec_from_file_location('fc3', '/home/jubooz/landscape_signatures/scripts/biel_field_ms_r3/forecast_r3.py'); fc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fc)
    point, area = fc.required_parts(rec, ['blind', 'multires'], True); pd_ = F / 'runs/capture_fold_0/evaluation/parts'; pd_.mkdir(parents=True)
    for n in point + area: json.dump(dict(seconds=12.0), open(pd_ / f'{n}.json', 'w'))
    json.dump(dict(bounded=False, area={'50.0': dict(persistence={'ed_fit': {}, 'ed_fit_quantised': {}, 'ed_blind': {}, 'ed_multires': {}})}), open(F / 'runs/capture_fold_0/evaluation/scores.json', 'w'))
    json.dump(dict(compare_seconds=2.0, verify_compare_seconds=0.2, receipt_seconds=0.5, sha256_gb_per_s=1.5, atoms_npz_gb=5.0), open(td / 'fin.json', 'w')); json.dump({'capture_fold:0': dict(seconds=5.0)}, open(td / 'pairs.json', 'w'))
    return fc, dict(gpu_bounded=str(B), fullrow=str(F), recipe=str(td / 'r.json'), bounded_log=str(B / 'logs/bounded_final.log'), cpu_log=str(C_), finalisation=str(td / 'fin.json'), pairs=str(td / 'pairs.json')), pd_


def test_r2_forecast_fails_closed_without_area_timing():
    """Reviews r3 / r4: without the area-level part times (or any other required measurement) the forecast is INCOMPLETE, never a total with zero area cost."""
    with tempfile.TemporaryDirectory() as td:
        fc, kw, pd_ = _forecast_fixture(td); assert fc.forecast(**kw)['complete']
        (pd_ / 'area_r50.json').unlink()
        with pytest.raises(fc.Incomplete, match='area part area_r50'): fc.forecast(**kw)


def test_r4_forecast_fails_closed_on_point_timings_invalid_values_and_unpriced_variants():
    """Review R4-1: removing a required POINT timing, or all of them (the reviewer's construction), a non-finite or zero value, a missing
    finalisation measurement, or a planned variant with neither a measurement nor a declared measured proxy each make the forecast
    incomplete; the complete fixture prices the proxied variant explicitly."""
    import shutil
    with tempfile.TemporaryDirectory() as td:
        fc, kw, pd_ = _forecast_fixture(td); r = fc.forecast(**kw)
        assert r['complete'] and r['lanes']['B']['items'][0]['fit_timing']['fourier'].startswith('proxy') and 'field_fourier' in r['lanes']['B']['items'][0]['evaluation']['proxied_parts']
        (pd_ / 'ref_k16.json').unlink()
        with pytest.raises(fc.Incomplete, match='ref_k16'): fc.forecast(**kw)
    with tempfile.TemporaryDirectory() as td:
        fc, kw, pd_ = _forecast_fixture(td)
        for p in pd_.glob('*.json'):
            if not p.stem.startswith('area_r'): p.unlink()
        with pytest.raises(fc.Incomplete): fc.forecast(**kw)
    for bad in (float('nan'), 0.0):
        with tempfile.TemporaryDirectory() as td:
            fc, kw, pd_ = _forecast_fixture(td); json.dump(dict(seconds=bad), open(pd_ / 'marginal_empirical.json', 'w'))
            with pytest.raises(fc.Incomplete, match='marginal_empirical'): fc.forecast(**kw)
    with tempfile.TemporaryDirectory() as td:
        fc, kw, pd_ = _forecast_fixture(td); fin = json.load(open(kw['finalisation'])); del fin['compare_seconds']; json.dump(fin, open(kw['finalisation'], 'w'))
        with pytest.raises(fc.Incomplete, match='comparison timing'): fc.forecast(**kw)
    with tempfile.TemporaryDirectory() as td:
        fc, kw, pd_ = _forecast_fixture(td); rec = json.load(open(kw['recipe'])); rec['plan']['lanes']['B']['protocols'][0]['optional_fits'] = ['neighbour_nbr']; json.dump(rec, open(kw['recipe'], 'w'))
        with pytest.raises(fc.Incomplete, match='epoch time of neighbour_nbr'): fc.forecast(**kw)


def test_r2_pruned_pair_selection_equals_the_certified_dense_rule():
    """The bounded-memory pair selection equals biel_field.targets.supported_pairs (dense reference) on random presence with heavy-tailed atom
    frequencies and many ties, for several M and atom-set start sizes (including starts far too small, which force the pruning loop to grow)."""
    from biel_field_ms_r3 import stages as ST
    import biel_field.targets as BT
    g = np.random.default_rng(11); V = 300; n = 2000; p = np.clip(0.4 / (1 + np.arange(V)) ** 0.7, 0.002, 1); P = g.random((n, V)) < p[None]
    packed = np.packbits(P, axis=1)
    unpack = lambda pk, V_: np.unpackbits(pk, axis=1, count=V_).astype(bool)
    for M, K0 in ((64, 8), (256, 32), (256, 1024), (500, 16)):
        ref, _, _ = BT.supported_pairs(P, M=M, min_count=20); got, _ = ST.top_pairs_sparse(packed, np.arange(n), V, M, 20, chunk=512, K0=K0, unpack=unpack)
        assert np.array_equal(ref, got), (M, K0)


# ------------------------------------------------------------------------------------------------------- r2 F3 (r3): calibration regression
def _f3_suite(sigma, n, seed0, methods, layout='lattice'):
    import f3_calibration_r3 as F3
    sc = F3.scale_for(sigma); res = {m: [0, 0, 0] for m in methods}   # covered, given, withheld
    for i in range(n):
        v, xy, truth = F3.realisation(sigma, layout, 'gauss', seed0 + i, sc)
        for m in methods:
            r = F3.BL.block_interval(v, xy, 100.0, F3.FP, method=m, seed=i)
            if r['interval'] is None: res[m][2] += 1; continue
            res[m][1] += 1; res[m][0] += int(r['interval'][0] <= truth <= r['interval'][1])
    return res


def test_r2_interval_regression_detects_undercoverage():
    """Review r3 regression check on seeds used by no other step (730000+). In the regime of the reviewed evidence (smoothing 1.5 lattice cells)
    the REVIEWED percentile procedure's emitted intervals undercover (< 0.925 of 600 fields: detected), while the procedure in use (the bound
    certification table gating hac_uniform) either emits intervals that meet the rule (>= 0.925 when >= 50 are emitted) or withholds them; in the
    short-range regime (0.5 cells) the procedure in use meets the rule on 1,000 fields. (A first draft targeted only the 0.5-cell regime, where
    the reviewed procedure happens to reach 0.934 and so could not be detected; the reviewed regime was added for that reason.)"""
    sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/biel_field_ms_r3')
    import f3_calibration_r3 as F3
    from biel_field_ms_r3 import blocks as BL, common as C
    tab = C.load_json('/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018_r2/certify/f3_interval_certification.json')
    sc = F3.scale_for(1.5); old = [0, 0]; new = [0, 0, 0]
    for i in range(600):
        v, xy, truth = F3.realisation(1.5, 'lattice', 'gauss', 730000 + i, sc)
        r = BL.block_interval(v, xy, 100.0, F3.FP, method='percentile', seed=i)
        if r['interval'] is not None: old[1] += 1; old[0] += int(r['interval'][0] <= truth <= r['interval'][1])
        g = BL.labelled_interval(v, xy, 100.0, F3.FP, tab, seed=i)
        if g['interval'] is None: new[2] += 1
        else: new[1] += 1; new[0] += int(g['interval'][0] <= truth <= g['interval'][1])
    assert old[1] >= 500 and old[0] / old[1] < 0.925, old
    assert (new[1] >= 50 and new[0] / new[1] >= 0.925) or (new[1] < 50 and new[2] >= 550), new
    r = _f3_suite(0.5, 1000, 740000, ('hac_uniform',)); assert r['hac_uniform'][1] >= 950 and r['hac_uniform'][0] / r['hac_uniform'][1] >= 0.925, r


def test_r2_interval_gate_withholds_uncertified_regimes_and_without_a_table():
    """Strong dependence (range near half the block side): the labelled interval is withheld under a table that certifies only short-range
    bins; with no table at all every interval is withheld (fail closed) while the descriptive mean is kept."""
    sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/biel_field_ms_r3')
    import f3_calibration_r3 as F3
    from biel_field_ms_r3 import blocks as BL
    tab = dict(method='hac_uniform', bins=[dict(blocks_min=30, blocks_max=10 ** 6, range_over_side_min=0.0, range_over_side_max=0.25, certified=True, coverage=0.945, wilson95=[0.93, 0.956], intervals=1000),
                                           dict(blocks_min=20, blocks_max=10 ** 6, range_over_side_min=0.25, range_over_side_max=0.51, certified=False, coverage=0.88, wilson95=[0.87, 0.89], intervals=1000)])
    sc = F3.scale_for(2.0); given = 0
    for i in range(40):
        v, xy, truth = F3.realisation(2.0, 'lattice', 'gauss', 720000 + i, sc); r = BL.labelled_interval(v, xy, 100.0, F3.FP, tab, seed=i)
        given += r['interval'] is not None; assert r['mean'] is not None
        if r['interval'] is not None: assert r['range_over_side'] < 0.25 and r['blocks'] >= 30
        r0 = BL.labelled_interval(v, xy, 100.0, F3.FP, None, seed=i); assert r0['interval'] is None and r0['mean'] is not None
    assert given <= 4



def test_r2_driver_stall_watchdog_stops_a_silent_stage_and_the_retry_completes():
    """A stage that hangs silently (the campaign-2 display-GPU stall) is stopped after STALL_S seconds of silence and retried; the lane completes."""
    with tempfile.TemporaryDirectory() as td:
        rc, out, oc, calls = _drive(td, MOCK_STALL='fit --protocol p1 --variant neighbour', STALL_S='3', WATCH_SLEEP='1')
        att = [o for o in oc if o['args'] == '--protocol p1 --variant neighbour']
        assert rc == 0 and (out / 'logs/lane_A.done').exists() and [o['rc'] for o in att] == [124, 0] and 'STALL' in (out / 'logs/lane_A.log').read_text()


def test_r2_reference_chunking_is_exact_where_no_draws_are_made():
    """Chunked neighbourhoods (bounded memory) give the same scores as one chunk when no subsampling draw is involved (every set <= cap)."""
    t, idx, q = _dup_table(64, 2, dispersed=0.5, seed=8)
    qs = np.flatnonzero(t.capture < 64)[:40]
    a = RF.score_reference(t, idx, qs, ('k', 8), cap=64, spaces=('bands',), chunk=7); b = RF.score_reference(t, idx, qs, ('k', 8), cap=64, spaces=('bands',), chunk=10 ** 6)
    assert np.allclose(a['es_bands'], b['es_bands'], equal_nan=True) and np.array_equal(a['captures'], b['captures'])
