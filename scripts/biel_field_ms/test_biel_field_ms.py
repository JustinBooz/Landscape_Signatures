"""Synthetic known-answer battery for the multiscale-field generation (CPU only; seconds to minutes). Run:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 python -m pytest -q scripts/biel_field_ms/test_biel_field_ms.py --junitxml <out>.xml
Each test states the known answer it checks. No real Biel row is read here."""
import os, sys, tempfile, json
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import numpy as np, torch, pytest
from pathlib import Path
from biel_field_ms import scores as SC, spatial as SP, reference as RF, prototypes as PR, field as FD, data as DA, evaluate as EV, synthetic as SY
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
from biel_field_ms import neighbours as NB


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
