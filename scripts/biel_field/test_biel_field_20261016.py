"""Engineering battery of the 2026-10-16 improvement generation (CPU, synthetic known-answer world; brief `v2/biel_field_improvement_handoff_20261016.md`).
Run: /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m pytest -q scripts/biel_field/test_biel_field_20261016.py
Each test states what it measures. Passing establishes software behaviour only; nothing here validates a geographic field or a concept."""
import copy, os, sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # the stages establish the deterministic runtime (review note); set before CUDA initialisation
from pathlib import Path
import numpy as np, pytest, torch, torch.nn.functional as F
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field.synthetic import SyntheticData, SMALL_CFG, PART_MAP, L0, L1, L2, R0, R1, R2, N, V, G
from biel_field.train import fit, build_model, step_batch, batch_gen, apply_variant, make_optimizer, clip_groups, objective, VARIANTS
from biel_field.model import field_losses, weighted_total, family_values
from biel_field import codes as CD, readout as RO, targets as TG, calibration as CAL, guarded as GD, evaluate as EV
torch.set_num_threads(4); DEV = torch.device('cpu'); quiet = lambda m: None
CFG16 = dict(SMALL_CFG, diversity=dict(gamma=0.3, min_captures=64, bank_size=512), align=dict(K=8, kappa=16.0, grad_scale=1.0, weights='uniform'), stop_families=list(GD.FIXED_TARGET_FAMILIES), loss_weights=dict(align=1.0, diversity=1.0))


@pytest.fixture(scope='session')
def data(): return SyntheticData(n_captures=900, seed=0, val_captures=200)


@pytest.fixture(scope='session')
def fitted(data, tmp_path_factory):
    cfg = dict(SMALL_CFG, epochs=20); model, state = fit(data, cfg, tmp_path_factory.mktemp('fit'), DEV, 300, None, quiet); return model, state, cfg


@pytest.fixture(scope='session')
def cache(fitted, data, tmp_path_factory):
    model, _, _ = fitted; folder = tmp_path_factory.mktemp('cache'); CD.build_cache(model, data, data.tr, data.va, folder, DEV, quiet, chunk_rows=512); return CD.Cache(folder).load(), folder


def batch_of(data, rows):
    bn = next(iter(data.batches([np.asarray(rows)], 'test'))); return bn, data.to_device(bn, DEV)


@torch.no_grad()
def encode(model, data, rows, chunk=256):
    model.eval(); zs = []
    for s in range(0, len(rows), chunk):
        bn, b = batch_of(data, rows[s:s + chunk]); zs.append(model(data.frozen_forward(b), b)['scene'])
    return torch.cat(zs)


def rows_where(data, pred): return np.array([i for i in data.tr if pred(data.all['coords'][i], data.all['proto'][i])])


def synth_folds(data):
    """Development-style folds over the synthetic TRAINING rows: capture folds by capture id, territory folds by a 2 x 2 tiling, region = quadrant."""
    tr = data.tr; cap = data.all['capture'][tr]; x = data.all['coords'][tr]; u, inv = np.unique(cap, return_inverse=True)
    cx = np.stack([np.bincount(inv, weights=x[:, 0]) / np.bincount(inv), np.bincount(inv, weights=x[:, 1]) / np.bincount(inv)], 1)   # capture-level position: folds are assigned per capture (capture-safe, as the bound development folds are)
    quad = (cx[:, 0] >= 0).astype(int) * 2 + (cx[:, 1] >= 0).astype(int)
    return dict(rows=tr, capture=(u % 5)[inv].astype(np.int16), territory=(quad % 5)[inv].astype(np.int16), region=quad[inv].astype(np.int16))


# ------------------------------------------------------------------------------------------------------------ WP1: cache
def test_cache_build_resume_refuse_and_identity(fitted, data, tmp_path):
    """The cache completes in chunks, resumes from a partial build, refuses a different model on the same folder, binds the rows and the split."""
    model, _, _ = fitted; folder = tmp_path / 'c'; man = CD.build_cache(model, data, data.tr[:600], data.va[:100], folder, DEV, quiet, chunk_rows=256, max_chunks=1)
    assert man['status'] == 'partial' and len(man['chunks']) == 1 and man['estimate']['bytes_per_row'] > 0 and not CD.Cache(folder).complete()
    man2 = CD.build_cache(model, data, data.tr[:600], data.va[:100], folder, DEV, quiet, chunk_rows=256); assert man2['status'] == 'complete' and len(man2['chunks']) == 3 and [c['index'] for c in man2['chunks']] == [0, 1, 2]
    C = CD.Cache(folder).load(); assert len(C['rows']) == 700 and (C['split'] == 1).sum() == 100 and np.array_equal(C['rows'], np.sort(np.concatenate([data.tr[:600], data.va[:100]]))) and C['z'].shape[1] == model.d_z and C['y_bands'].shape[1] == 4 * 1024
    torch.manual_seed(99); other = build_model(SMALL_CFG, data, DEV)
    with pytest.raises(ValueError, match='CACHE REFUSED'): CD.build_cache(other, data, data.tr[:600], data.va[:100], folder, DEV, quiet, chunk_rows=256)   # a different model: same folder refused (manifest binds model identity)
    with pytest.raises(ValueError, match='CACHE REFUSED'): CD.build_cache(model, data, data.tr[:600], data.va[:101], folder, DEV, quiet, chunk_rows=256)   # different rows refused
    with pytest.raises(ValueError): CD.build_cache(model, data, data.tr[:600], data.tr[:10], folder / 'x', DEV, quiet)   # overlapping train / val rows refused
    chunk0 = np.load(folder / 'chunks' / '00000.npz'); bad = dict(chunk0); bad['rows'] = bad['rows'] + 1; np.savez(folder / 'chunks' / '00000.npz', **bad)
    with pytest.raises(ValueError): CD.Cache(folder).load()   # a chunk whose rows differ from the manifest is refused


def test_fixed_targets_match_the_bound_measurement_space(fitted, data, cache):
    """The cache's image target equals evaluate.collect's y_img for the same rows (one measurement space); band means recompute from unit cells;
    the presence bitset round-trips and equals any-cell presence."""
    model, _, cfg = fitted; C, _ = cache; rows = data.va[:12]; P = EV.collect(model, data, rows, DEV, cfg, None, quiet); i = np.searchsorted(C['rows'], rows)
    assert np.abs(C['y_img'][i].astype(np.float32) - P['y_img'].astype(np.float32)).max() < 2e-3
    bn, b = batch_of(data, rows); T = TG.fixed_targets(b, rows, G, V); U = EV.unit_cells(b['aligned'][torch.arange(len(rows))[:, None], T['cells']], T['cells_ok'])
    for band in range(4):
        m = T['cells_ok'] & (T['bands'] == band); ref = (U * m.float()[..., None]).sum(1) / m.float().sum(1, keepdim=True).clamp(min=1); assert torch.allclose(T['y_bands'][:, band * 1024:(band + 1) * 1024], ref, atol=1e-6)
    pres = T['presence'].numpy(); assert np.array_equal(TG.unpack_bits(TG.pack_bits(pres), V), pres)
    ids = b['atom_ids'][torch.arange(len(rows))[:, None], T['cells']].numpy(); ok = T['cells_ok'].numpy()
    for r in range(len(rows)):
        present = set(ids[r][ok[r]].reshape(-1).tolist()) - {0}; assert set(np.flatnonzero(pres[r]) + 1) == present


# ------------------------------------------------------------------------------------------------------------ WP1: diagnostics
def test_diagnostics_read_structure_not_only_spread(fitted, cache):
    """Diagnostics report the centred spectrum, effective rank, bounded pair distances, decoder amplification and retrieval agreement; a uniformly
    collapsed copy of the codes keeps its neighbour structure (retrieval agreement unchanged) while z_std falls: spread alone is not the verdict."""
    model, _, _ = fitted; C, _ = cache; d = CD.diagnose(C, model, DEV, n_sample=400, seed=0, log=quiet)
    assert 1.0 <= d['effective_rank']['participation_ratio'] <= C['z'].shape[1] and d['covariance_spectrum']['dims_for_90pct'] >= 1 and d['pair_distances']['nearest_neighbour']['mean'] > 0
    assert d['retention_retrieval']['content_agreement'] > d['retention_retrieval']['chance'] * 2 and d['decoder_sensitivity']['random']['amplification_mean'] > 0
    Cc = dict(C); mu = C['z'][C['split'] == 0].mean(0); zc = mu + 0.02 * (C['z'] - mu); Cc['z'] = (zc / np.linalg.norm(zc, axis=1, keepdims=True) * np.sqrt(C['z'].shape[1])).astype(np.float32)
    dc = CD.diagnose(Cc, model, DEV, n_sample=400, seed=0, log=quiet); assert dc['per_dim_std']['mean'] < 0.1 * d['per_dim_std']['mean'] and abs(dc['retention_retrieval']['content_agreement'] - d['retention_retrieval']['content_agreement']) < 0.15


# ------------------------------------------------------------------------------------------------------------ WP4: configuration-sensitive scores
def test_configuration_scores_detect_arrangement_and_penalise_smoothing():
    """Identical element marginals with changed arrangement: the image-mean energy score cannot tell the right arrangement from the swapped one, the
    band (configuration) energy score orders correct < bimodal < smoothed < swapped, and the contrast score penalises a no-contrast forecast but is
    blind to the swap (as documented)."""
    g = torch.Generator().manual_seed(0); B, D, S = 16, 32, 16; u = F.normalize(torch.randn(B, D, generator=g), dim=-1); v = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    yb = torch.cat([u, u, v, v], -1); swapped = torch.cat([v, v, u, u], -1); m = (u + v) / 2; smooth = torch.cat([m, m, m, m], -1); noise = lambda: 1e-4 * torch.randn(B, S, 4 * D, generator=g)
    Xc, Xs, Xm = yb[:, None, :] + noise(), swapped[:, None, :] + noise(), smooth[:, None, :] + noise(); Xbi = torch.cat([Xc[:, :S // 2], Xs[:, :S // 2]], 1)
    img = lambda X: X.reshape(B, -1, 4, D).mean(2); y_img = yb.reshape(B, 4, D).mean(1)
    assert abs(float(EV.energy_score_mc(img(Xc), y_img).mean() - EV.energy_score_mc(img(Xs), y_img).mean())) < 1e-3   # image mean: blind to the arrangement
    ec, ebi, em, es = (float(TG.configuration_energy(X, yb).mean()) for X in (Xc, Xbi, Xm, Xs)); assert ec < ebi < em < es, (ec, ebi, em, es)
    cc, cm, cs = (float(TG.contrast_variogram(X, yb, D).mean()) for X in (Xc, Xm, Xs)); assert cc < 1e-4 and cm > 0.1 and cs < 1e-4


def test_presence_cooccurrence_and_relations_from_decoded_samples(fitted, data, cache):
    """Presence / co-occurrence Brier scores and relation log scores computed from decoded codes reward the row's own code over a foreign code; the
    supported pair list is a training-side statistic (changing scored-side presence leaves it unchanged)."""
    model, _, _ = fitted; C, _ = cache; i = np.flatnonzero(C['split'] == 1)[:64]; j = np.roll(i, 7); dev = DEV
    T = dict(cells=torch.from_numpy(C['cells'][i].astype(np.int64)), cells_ok=torch.from_numpy(C['cells_ok'][i]), pos=torch.from_numpy(C['pos'][i].astype(np.float32)), bands=TG.band_of(torch.from_numpy(C['cells'][i].astype(np.int64)), G), y_img=torch.from_numpy(C['y_img'][i].astype(np.float32)), y_bands=torch.from_numpy(C['y_bands'][i].astype(np.float32)),
             presence=torch.from_numpy(TG.unpack_bits(C['presence'][i], V)), relations=torch.from_numpy(C['relations'][i].astype(np.int64)), pair_a=torch.from_numpy(C['pair_a'][i].astype(np.int64)), pair_b=torch.from_numpy(C['pair_b'][i].astype(np.int64)), part_geometry=torch.from_numpy(C['part_geometry'][i].astype(np.float32)))
    tr = C['split'] == 0; pairs, cnt, rec = TG.supported_pairs(TG.unpack_bits(C['presence'][tr], V), M=32, min_count=5); assert 0 < len(pairs) <= 32 and rec['training_rows'] == int(tr.sum())
    own = TG.panel_reference_point(model, torch.from_numpy(C['z'][i]), T, pairs); foreign = TG.panel_reference_point(model, torch.from_numpy(C['z'][j]), T, pairs)
    assert float(own['presence_brier'].mean()) < float(foreign['presence_brier'].mean()) and float(own['cooccurrence_brier'].mean()) < float(foreign['cooccurrence_brier'].mean()) and float(own['es_bands'].mean()) < float(foreign['es_bands'].mean())
    assert float(torch.nanmean(own['relation_depth_order_accuracy'])) > float(torch.nanmean(foreign['relation_depth_order_accuracy'])) and float(torch.nanmean(own['relation_depth_order_logscore'])) < float(torch.nanmean(foreign['relation_depth_order_logscore']))
    Cx = dict(C); Cx['presence'] = C['presence'].copy(); Cx['presence'][C['split'] == 1] = 0; pairs2, _, _ = TG.supported_pairs(TG.unpack_bits(Cx['presence'][tr], V), M=32, min_count=5); assert np.array_equal(pairs, pairs2)


# ------------------------------------------------------------------------------------------------------------ WP2: predictive law and estimator
def test_mixture_energy_matches_enumeration_and_carries_weight_gradients(fitted, cache):
    """The stratified energy estimator equals the exact energy score of the decoded component atoms when the components are degenerate; with
    spread it agrees with a plain Monte Carlo estimate from many samples; the mixture weights receive a non-zero gradient (a categorical draw would
    lose it); one-component and equal-component cases behave as required; the ambient comparator is the inherited law."""
    model, _, _ = fitted; C, _ = cache; i = np.flatnonzero(C['split'] == 0)[:24]; D = RO.CachedRows(C, i, DEV); bt = D.batch(slice(0, 24)); d_z = C['z'].shape[1]
    head = RO.head_from_spec(dict(name='t', kind='conditional', K=3, sigma_min=1e-6, sigma_max=2e-6, scales_m=[15000., 5000.]), d_z); gen = torch.Generator().manual_seed(1)
    es = RO.mixture_energy(head, model, bt['x'], bt['cells'], bt['pos'], bt['ok'], bt['bands'], bt['y_img'], bt['y_bands'], 1, gen, 'image', True)
    with torch.no_grad():
        logpi, mu, _ = head.params(bt['x']); Um = EV._decode_unit(model, EV._project(mu, True), bt['cells'], bt['pos'], bt['ok']); Xm = EV.image_mean(Um, bt['ok']).numpy(); pi = logpi.exp().numpy(); y = bt['y_img'].numpy()
    exact = np.array([RO.enumerate_energy(pi[b], [Xm[b, k:k + 1] for k in range(3)], y[b]) for b in range(24)]); assert np.abs(es.detach().numpy() - exact).max() < 1e-4
    wide = RO.head_from_spec(dict(name='w', kind='conditional', K=3, sigma_min=0.5, sigma_max=1.0, scales_m=[15000., 5000.]), d_z); g2 = torch.Generator().manual_seed(2)
    es_strat = RO.mixture_energy(wide, model, bt['x'], bt['cells'], bt['pos'], bt['ok'], bt['bands'], bt['y_img'], bt['y_bands'], 64, g2, 'image', True)
    with torch.no_grad(): Zs = RO.sample_mixture(wide, bt['x'], 1024, g2, True); Xs = EV.image_mean(EV._decode_unit(model, Zs, bt['cells'], bt['pos'], bt['ok']), bt['ok']); es_mc = EV.energy_score_mc(Xs, bt['y_img'])
    d_ = (es_strat.detach() - es_mc); assert abs(float(d_.mean())) < 0.01 * float(es_mc.mean()) and float(d_.abs().mean()) < 0.03 * float(es_mc.mean()), (float(es_strat.mean()), float(es_mc.mean()))   # no systematic difference between the stratified and the plain estimator (both carry Monte Carlo noise per row)
    es_strat.sum().backward(); last = wide.net[-1]; gl = last.bias.grad[:3]; gmu = last.bias.grad[3:3 + 3 * d_z]; gs = last.bias.grad[3 + 3 * d_z:]
    assert float(gl.abs().sum()) > 0 and float(gmu.abs().sum()) > 0 and float(gs.abs().sum()) > 0   # weights, means and scales all receive gradient
    one = RO.head_from_spec(dict(name='o', kind='conditional', K=1, sigma_min=0.5, sigma_max=1.0, scales_m=[15000.]), d_z); e1 = RO.mixture_energy(one, model, bt['x'], bt['cells'], bt['pos'], bt['ok'], bt['bands'], bt['y_img'], bt['y_bands'], 8, torch.Generator().manual_seed(3), 'image', True); assert torch.isfinite(e1).all()
    # equal components: a K = 2 head whose two components are identical copies of a K = 1 head's component (same prototype, same net block, equal
    # weights) gives the SAME energy score as the K = 1 head (degenerate components, S_k = 1: exact, no sampling noise)
    one_d = RO.head_from_spec(dict(name='o1', kind='conditional', K=1, sigma_min=1e-6, sigma_max=2e-6, scales_m=[15000.]), d_z); two_d = RO.head_from_spec(dict(name='o2', kind='conditional', K=2, sigma_min=1e-6, sigma_max=2e-6, scales_m=[15000.]), d_z)
    with torch.no_grad():
        for la, lb in zip(one_d.net[:-1], two_d.net[:-1]):
            if hasattr(la, 'weight'): lb.weight.copy_(la.weight); lb.bias.copy_(la.bias)
        W1, b1 = one_d.net[-1].weight, one_d.net[-1].bias; W2, b2 = two_d.net[-1].weight, two_d.net[-1].bias   # layout: [K logits | K*d means | K*d scales]
        W2[:2].zero_(); b2[:2].zero_(); W2[2:2 + d_z].copy_(W1[1:1 + d_z]); W2[2 + d_z:2 + 2 * d_z].copy_(W1[1:1 + d_z]); b2[2:2 + d_z].copy_(b1[1:1 + d_z]); b2[2 + d_z:2 + 2 * d_z].copy_(b1[1:1 + d_z])
        W2[2 + 2 * d_z:2 + 3 * d_z].copy_(W1[1 + d_z:]); W2[2 + 3 * d_z:].copy_(W1[1 + d_z:]); b2[2 + 2 * d_z:2 + 3 * d_z].copy_(b1[1 + d_z:]); b2[2 + 3 * d_z:].copy_(b1[1 + d_z:]); two_d.mu0[0].copy_(one_d.mu0[0]); two_d.mu0[1].copy_(one_d.mu0[0])
        e_one = RO.mixture_energy(one_d, model, bt['x'], bt['cells'], bt['pos'], bt['ok'], bt['bands'], bt['y_img'], bt['y_bands'], 1, torch.Generator().manual_seed(4), 'image', True); e_two = RO.mixture_energy(two_d, model, bt['x'], bt['cells'], bt['pos'], bt['ok'], bt['bands'], bt['y_img'], bt['y_bands'], 1, torch.Generator().manual_seed(4), 'image', True)
    assert torch.allclose(e_one, e_two, atol=1e-5) and float((e_one - e_two).abs().max()) < 1e-5
    nll = RO.ambient_nll(head, bt['z'], bt['x']); assert torch.allclose(nll, -head.log_prob(bt['z'], bt['x']) / d_z)


def test_calibration_known_answers_and_corrected_interpretation():
    """Too-narrow and shifted forecasts put the mass at rank 0, a too-wide forecast at rank S (NOT underdispersion); a calibrated forecast is
    uniform; strata below the support floor are reported as unsupported."""
    ka = CAL.known_answer(S=32, n=1500, D=256, seed=1)
    assert abs(ka['calibrated']['mean_rank_fraction'] - 0.5) < 0.03 and abs(ka['calibrated']['share_rank0'] - 1 / 33) < 0.02
    assert ka['too_narrow']['share_rank0'] > 0.95 and ka['shifted']['share_rank0'] > 0.95 and ka['too_wide']['share_rankS'] > 0.95 and ka['too_wide']['mean_rank_fraction'] > 0.95
    assert ka['too_narrow']['spread_ratio_mean'] > 1 and ka['shifted']['spread_ratio_mean'] > 1 and ka['too_wide']['spread_ratio_mean'] < 1
    assert 'overdispersed' in CAL.INTERPRETATION['rank_S'] and 'not underdispersed' in CAL.INTERPRETATION['rank_S']
    r = np.random.default_rng(0).integers(0, 33, 300); st = CAL.by_strata(r, 32, np.array([0] * 280 + [1] * 20), ['big', 'small']); assert st['big']['rows'] == 280 and 'histogram' in st['big'] and st['small']['status'].startswith('unsupported')
    h = CAL.histogram(r, 32); assert abs(sum(h['histogram']) - 1) < 1e-3 and len(h['histogram']) == 33   # shares are rounded to 5 decimals for the JSON


# ------------------------------------------------------------------------------------------------------------ WP1 / WP4: read-out trainer, protocols, evaluation, export
def test_protocols_are_capture_safe_and_scored_never_stops(cache, data):
    C, _ = cache; folds = synth_folds(data)
    for prot in ('readout_only', 'capture_fold:0', 'territory_fold:1', 'region_fold:2'):
        pr = RO.resolve_protocol(C, prot, folds, 0.1, 5); cap = C['capture']; f, s, sc = pr['fit'], pr['stop'], pr['scored']
        assert not (set(f) & set(s)) and not (set(f) & set(sc)) and not (set(s) & set(sc)) and not (set(cap[f]) & set(cap[s]))
        if prot == 'readout_only': assert (C['split'][sc] == 1).all() and (C['split'][f] == 0).all()
        else:
            kind, k = prot.split(':'); ids = folds[kind.replace('_fold', '')]; held = folds['rows'][ids == int(k)]; assert set(C['rows'][sc]) == set(held) & set(C['rows']) and not (set(cap[f]) & set(cap[sc]))
    with pytest.raises(ValueError): RO.resolve_protocol(C, 'capture_fold:0', None)


def test_readout_head_exact_resume_and_binding(fitted, cache, tmp_path):
    """Interrupted versus uninterrupted head fitting (through a stop-set pass and the next epoch) leaves bitwise-equal head, optimiser, RNG and
    curves; a changed spec is refused."""
    model, _, _ = fitted; C, _ = cache; pr = RO.resolve_protocol(C, 'readout_only', None, 0.2, 1); spec = dict(name='r', kind='conditional', K=2, sigma_min=0.05, sigma_max=2.0, scales_m=[15000., 5000.], objective='decoded_energy', samples_per_component=2, batch=128, epochs=2, patience=8, lr=1e-3)
    assert RO.fit_head(spec, C, pr['fit'], pr['stop'], model, tmp_path / 'whole', DEV, quiet, 300, 30) is None
    n_fit, n_stop = len(pr['fit']), len(pr['stop']); per_epoch = -(-n_fit // 128) + -(-n_stop // 128)
    assert RO.fit_head(spec, C, pr['fit'], pr['stop'], model, tmp_path / 'r', DEV, quiet, 300, per_epoch - 1) is None; st = torch.load(tmp_path / 'r/latest.pt', map_location='cpu', weights_only=False); assert st['phase'] == 'stop'
    assert RO.fit_head(spec, C, pr['fit'], pr['stop'], model, tmp_path / 'r', DEV, quiet, 300, 30 - (per_epoch - 1)) is None
    A, B_ = (torch.load(tmp_path / p / 'latest.pt', map_location='cpu', weights_only=False) for p in ('whole', 'r'))
    from biel_field.realcheck import _exact
    for f in ('binding', 'model', 'optimizer', 'torch_rng', 'numpy_rng', 'epoch', 'phase', 'cursor', 'k', 'batches', 'total', 'n', 'best', 'best_epoch', 'bad', 'reference'): _exact(A[f], B_[f], f)
    _exact([{k: c[k] for k in ('epoch', 'train', 'stop')} for c in A['curves']], [{k: c[k] for k in ('epoch', 'train', 'stop')} for c in B_['curves']], 'curves')   # wall-clock seconds legitimately differ
    assert A['epoch'] == 1 and len(A['curves']) == 1
    with pytest.raises(SystemExit): RO.fit_head(dict(spec, lr=2e-3), C, pr['fit'], pr['stop'], model, tmp_path / 'r', DEV, quiet, 300, 1)
    head, state = RO.fit_head(spec, C, pr['fit'], pr['stop'], model, tmp_path / 'r', DEV, quiet, 300, None); assert state['done'] and (tmp_path / 'r/head.pt').exists() and state['best_epoch'] >= 0


def test_readout_heads_fit_evaluate_reproduce_export_parity(fitted, cache, data, tmp_path):
    """Four heads with independent stopping on fixed codes; evaluation on scored rows never used for stopping; on the synthetic field the decoded
    conditional head beats the unconditional and single references and the panel, strata, paired differences and full histograms are present;
    the saved predictions reproduce; the exported read-out samples bitwise-equal codes for the same seed (one law for evaluation and export)."""
    model, _, _ = fitted; C, folder = cache; pr = RO.resolve_protocol(C, 'readout_only', None, 0.15, 3); base = dict(scales_m=[15000., 5000., 2000.], samples_per_component=3, batch=128, epochs=12, patience=3, min_delta=1e-4, lr=2e-3)
    specs = [dict(base, name='decoded_k4', kind='conditional', K=4, sigma_min=0.05, sigma_max=2.0, objective='decoded_energy'), dict(base, name='ambient_k4', kind='conditional', K=4, sigma_min=0.05, sigma_max=2.0, objective='ambient_nll', patience=2),
             dict(base, name='uncond', kind='unconditional', K=4, sigma_min=0.05, sigma_max=2.0, objective='decoded_energy'), dict(base, name='single', kind='single', K=1, sigma_min=0.05, sigma_max=2.0, objective='decoded_energy')]
    heads = {}; states = {}
    for s in specs: heads[s['name']], states[s['name']] = RO.fit_head(s, C, pr['fit'], pr['stop'], model, tmp_path / s['name'], DEV, quiet, 300, None)
    assert all(st['done'] for st in states.values()) and states['ambient_k4']['spec']['patience'] == 2 and len({st['best_epoch'] for st in states.values()}) >= 1
    tr = C['split'] == 0; pairs, _, _ = TG.supported_pairs(TG.unpack_bits(C['presence'][pr['fit']], V), M=32, min_count=5)
    P = RO.evaluate_heads(heads, C, pr['scored'][:160], pr['train_side'], model, DEV, pairs, quiet, 16, 2000, True, 64); np.savez(tmp_path / 'p.npz', **P); S = RO.scores(P, list(heads))
    e = {n: S['heads'][n]['es_image']['mean'] for n in heads}; assert e['decoded_k4'] < e['uncond'] and e['decoded_k4'] < e['single'], e   # location adds information on the synthetic field
    assert S['heads']['decoded_k4']['es_bands']['mean'] < S['heads']['uncond']['es_bands']['mean'] and S['paired_differences']['decoded_k4_minus_uncond__es_image']['hi'] < 0
    cal = S['heads']['decoded_k4']['calibration']; assert abs(sum(cal['histogram']) - 1) < 1e-3 and len(cal['histogram']) == 17 and 'capture_multiplicity' in S['heads']['decoded_k4']['calibration_by_stratum'] and 'spread_ratio' in S['heads']['decoded_k4']['geometry']
    assert 'presence_brier' in S['heads']['decoded_k4'] and S['heads']['decoded_k4']['cooccurrence_brier'] is not None and 'relation_depth_order_logscore' in S['heads']['decoded_k4']['relations'] and S['references']['nearest_captures_teacher']['es_image']['mean'] > 0
    R = RO.reproduce(tmp_path / 'p.npz'); assert abs(R['heads']['decoded_k4']['es_image_wmean'] - e['decoded_k4']) < 1e-6 and R['heads']['decoded_k4']['es_image_recomputed_from_samples']['max_abs_difference_to_saved'] < 5e-3 and abs(R['heads']['decoded_k4']['rank0_share_recomputed'] - R['heads']['decoded_k4']['rank0_share_saved_first_rows']) < 1e-9
    assert abs(R['heads']['decoded_k4']['rank0_share_weighted'] - cal['share_rank0']) < 1e-6   # reproduce compares the WEIGHTED rank-0 share with the weighted histogram (review note)
    # export parity: the same sampling routine; an exported head reproduces the evaluation's first-batch samples for the same seed
    from biel_field.export import ReadoutInference
    import json; (tmp_path / 'ro').mkdir(); torch.save(dict(generation='test', readout='t', protocol=dict(cache_model=dict(scene_norm_option='sphere'), code_support='sphere'), code_support='sphere', heads={'decoded_k4': torch.load(tmp_path / 'decoded_k4/head.pt', map_location='cpu', weights_only=False)}, footprint=dict(center=[2586652.75, 1221366.125], width_m=15000.0)), tmp_path / 'ro/readout_export.pt')
    inf = ReadoutInference(tmp_path / 'ro/readout_export.pt'); x0 = C['coords'][pr['scored'][0]]; e_, n_ = x0[0] * 7500 + 2586652.75, x0[1] * 7500 + 1221366.125
    zs = inf.sample(e_, n_, 16, EV.CELL_SEED * 7919 + 0); zs2 = RO.sample_mixture(heads['decoded_k4'], torch.from_numpy(np.asarray([x0], np.float32)), 16, torch.Generator().manual_seed(EV.CELL_SEED * 7919 + 0), True); assert torch.equal(zs, zs2)
    assert inf.location(e_, n_)['status'] == 'available' and inf.location(2586652.75 + 9000, 1221366.125)['status'] == 'unavailable'


def test_provider_confound_is_visible_in_strata(fitted, cache, tmp_path):
    """When provider coincides with geography (west = provider 0, east = provider 1), the pooled conditional-minus-unconditional gain can be positive
    while the strata report it per provider: the panel exposes the confound rather than hiding it."""
    model, _, _ = fitted; C, _ = cache; Cx = dict(C); Cx['provider'] = (C['coords'][:, 0] > 0).astype(np.int16); pr = RO.resolve_protocol(Cx, 'readout_only', None, 0.15, 3)
    spec = dict(name='d', kind='conditional', K=4, sigma_min=0.05, sigma_max=2.0, scales_m=[15000., 5000.], objective='decoded_energy', samples_per_component=2, batch=128, epochs=3, patience=3, lr=2e-3)
    head, _ = RO.fit_head(spec, Cx, pr['fit'], pr['stop'], model, tmp_path / 'd', DEV, quiet, 300, None); P = RO.evaluate_heads({'d': head}, Cx, pr['scored'][:96], pr['train_side'], model, DEV, np.zeros((0, 2), np.int64), quiet, 8, 0, True, 48)
    S = RO.scores(P, ['d'], ['west', 'east']); assert set(S['heads']['d']['es_image_by_provider']) == {'west', 'east'} and set(S['heads']['d']['calibration_by_stratum']['provider']) == {'west', 'east'}


# ------------------------------------------------------------------------------------------------------------ WP3: guarded joint learning
def test_diversity_terms_gate_gradient_and_rank(data):
    """Below the support floor the terms are absent (reported); above it a collapsed batch gets a variance loss whose gradient widens the codes while
    an isotropic pool gets a vanishing covariance term; the effective rank is reported from the pool."""
    d = 16; z = (torch.randn(32, d) * 0.01 + 1.0).requires_grad_(True); cap = torch.arange(32); w = torch.ones(32)
    L, D = GD.diversity_terms(z, cap, w, None, 0.3, 512); assert not L and D.get('diversity_inactive') == 1.0 and 'diversity_effective_rank' in D
    bank = GD.CodeBank(d, 1024); bank.push(torch.randn(600, d) * 0.01 + 1.0, torch.arange(600) + 100, torch.ones(600)); assert bank.distinct_captures() == 600
    L, D = GD.diversity_terms(z, cap, w, bank, 0.3, 512); assert float(L['diversity_variance']) > 0.2; L['diversity_variance'].backward(); step = z.detach() - 1.0 * z.grad; assert float(step.std(0).mean()) > float(z.detach().std(0).mean())
    iso = GD.CodeBank(d, 4096); iso.push(torch.randn(4000, d), torch.arange(4000), torch.ones(4000)); zi = torch.randn(32, d, requires_grad=True); L2, D2 = GD.diversity_terms(zi, torch.arange(32) + 9000, w, iso, 0.3, 512)
    assert float(L2['diversity_variance']) < 1e-3 and float(L2['diversity_covariance']) < 0.01 and D2['diversity_effective_rank'] > 0.8 * d
    s = bank.state_dict(); b2 = GD.CodeBank(d, 1024); b2.load_state_dict(s); assert torch.equal(b2.z, bank.z) and b2.count == bank.count and b2.ptr == bank.ptr


def test_stop_objective_reads_only_fixed_target_families(data):
    torch.manual_seed(0); cfg = apply_variant(CFG16, 'aligned'); model = build_model(cfg, data, DEV); bn, _ = batch_of(data, data.tr[:16]); aux = dict(bank=None)
    L, D, _ = step_batch(model, data, bn, DEV, cfg, np.random.default_rng(0), batch_gen(1, 0, 0, False), True, aux=aux)
    assert 'align_vmf' in L and 'geo_nll' in L; fv = family_values(L, cfg); obj = objective(L, cfg); fixed = sum(cfg['loss_weights'].get(f, 1.0) * v for f, v in fv.items() if f in GD.FIXED_TARGET_FAMILIES)
    assert abs(float(obj) - float(fixed)) < 1e-6 and float(obj) != float(weighted_total(L, cfg, exclude=('comparator',)))
    old = objective(L, dict(cfg, stop_families=None)); assert abs(float(old) - float(weighted_total(L, cfg, exclude=('comparator',)))) < 1e-6   # 2026-10-14 behaviour without the key


def test_aligned_gradients_reach_image_route_and_density_is_detached(data):
    torch.manual_seed(0); cfg = apply_variant(CFG16, 'aligned'); model = build_model(cfg, data, DEV); bn, b = batch_of(data, data.tr[:16]); fo = data.frozen_forward(b); ex = data.extras(bn['rows'])
    o = model(fo, b); L, D = field_losses(model, fo, o, b, torch.from_numpy(ex['coords']), torch.ones(16, dtype=torch.bool), torch.from_numpy(ex['weight']), batch_gen(1, 0, 0, False), cfg, data.m3, aux=dict(bank=None, capture=torch.from_numpy(ex['capture'])))
    img = model.image_parameters(); reach = lambda t: any(g is not None and float(g.abs().sum()) > 0 for g in torch.autograd.grad(t, img, retain_graph=True, allow_unused=True))
    assert reach(L['align_vmf']) and not reach(L['geo_nll']) and not reach(L['geo_single_nll'] + L['geo_uncond_nll'])
    assert not any(n.startswith('align_proto') for n, p in model.named_parameters() if any(p is q for q in img)) and 'align' in model.parameter_groups()
    with pytest.raises(ValueError): apply_variant(SMALL_CFG, 'aligned')   # the new variants need the 2026-10-16 recipe keys


def test_guarded_variants_fit_resume_exactly_with_bank(tmp_path):
    """joint_regularized and aligned fit on the synthetic world; the interrupted / uninterrupted continuation is bitwise equal including the code bank."""
    d = SyntheticData(n_captures=160, seed=3, val_captures=30, imbalance=False); d.tr, d.va = d.tr[:128], d.va[:33]
    for v in ('joint_regularized', 'aligned'):
        cfg = apply_variant(dict(CFG16, epochs=2, density_refit_epochs=1, diversity=dict(gamma=0.3, min_captures=8, bank_size=256)), v)
        assert fit(d, cfg, tmp_path / f'{v}_whole', DEV, 300, 7, quiet) is None; assert fit(d, cfg, tmp_path / f'{v}_r', DEV, 300, 3, quiet) is None; assert fit(d, cfg, tmp_path / f'{v}_r', DEV, 300, 4, quiet) is None
        A, B_ = (torch.load(tmp_path / f'{v}_{p}/latest.pt', map_location='cpu', weights_only=False) for p in ('whole', 'r'))
        from biel_field.realcheck import _exact, COMPARED
        for f in COMPARED: _exact(A[f], B_[f], f)
        _exact(A['code_bank'], B_['code_bank'], 'code_bank'); assert A['code_bank']['count'] > 0
        res = fit(d, cfg, tmp_path / f'{v}_r', DEV, 300, None, quiet); assert res is not None and res[1]['done'] and 'diversity_pool_captures' in res[1]['curves'][-1]['train_diag']


def test_aligned_keeps_two_configurations_and_the_distant_analogue(data, tmp_path):
    """On the synthetic world the aligned variant holds BOTH configurations at L0 in its prototypes (not a smoothed one) and keeps the distant
    analogue (C at L1) close to C at L0 in code space: the alignment has no negatives that would push analogues apart."""
    cfg = apply_variant(dict(CFG16, epochs=14, patience=8, density_refit_epochs=2, diversity=dict(gamma=0.3, min_captures=64, bank_size=1024)), 'aligned'); model, state = fit(data, cfg, tmp_path / 'al', DEV, 300, None, quiet); world = data.world
    rows = rows_where(data, lambda x, p: np.linalg.norm(x - L0) < R0); protos = data.proto(rows); z = encode(model, data, rows); x = torch.from_numpy(data.all['coords'][rows])
    with torch.no_grad(): resp = model.align_proto.responsibilities(z, x).argmax(1).numpy()
    rc, rd = resp[protos == 'C'], resp[protos == 'D']; assert np.bincount(rc).argmax() != np.bincount(rd).argmax()   # the two configurations at one location take different prototypes
    c1 = rows_where(data, lambda x, p: np.linalg.norm(x - L1) < R1 and p == 'C'); c0 = rows_where(data, lambda x, p: np.linalg.norm(x - L0) < R0 and p == 'C'); a = rows_where(data, lambda x, p: p == 'A' and np.linalg.norm(x - L1) < 0.5)
    z1, z0, za = encode(model, data, c1), encode(model, data, c0), encode(model, data, a); m = encode(model, data, data.tr[::7]).mean(0, keepdim=True); cs = lambda u, v: float(F.cosine_similarity(u.mean(0, keepdim=True) - m, v.mean(0, keepdim=True) - m))
    assert cs(z1, z0) > cs(z1, za) + 0.2, (cs(z1, z0), cs(z1, za))
    assert state['curves'][-1]['train_diag']['diversity_pool_captures'] >= 64 and state['curves'][-1]['train_diag']['z_std'] > 0.05


# ------------------------------------------------------------------------------------------------------------ review 2026-10-16 (Codex): R1-R5 regressions
@pytest.fixture(scope='session')
def fitted_frozen(data, tmp_path_factory):
    cfg = apply_variant(dict(SMALL_CFG, epochs=4), 'frozen_v3_heads'); model, state = fit(data, cfg, tmp_path_factory.mktemp('fit_frozen'), DEV, 300, None, quiet); return model, state, cfg


def test_R1_code_support_from_the_route_and_preserved_evaluator_parity(fitted, fitted_frozen, data, tmp_path):
    """The frozen-v3 route has no normalisation: its cache binds support 'ambient' and nothing is projected; the adapter route binds 'sphere'. For both,
    the new read-out path's own-code point reference equals the preserved evaluator's own-code energy score on the same rows; a head fitted under the
    wrong support is refused; the exported inference reads the support from the export."""
    for (model, _, _), want in ((fitted_frozen[0], None, None), 'ambient'), ((fitted[0], None, None), 'sphere'):
        assert model.code_support() == want and CD.support_of(model) == want
        folder = tmp_path / want; CD.build_cache(model, data, data.tr[:300], data.va[:64], folder, DEV, quiet, chunk_rows=128); C = CD.Cache(folder).load(); assert C['manifest']['code_support'] == want and C['manifest']['model']['code_support'] == want
        rows = data.va[:64]; P_old = EV.collect(model, data, rows, DEV, dict(SMALL_CFG), None, quiet); i = np.searchsorted(C['rows'], rows); pairs = np.zeros((0, 2), np.int64)
        head = RO.head_from_spec(dict(name='h', kind='conditional', K=2, sigma_min=0.05, sigma_max=2.0, scales_m=[15000.]), int(C['manifest']['d_z']))
        P_new = RO.evaluate_heads({'h': head}, C, i, np.searchsorted(C['rows'], data.tr[:300]), model, DEV, pairs, quiet, 8, 0, None, 32)
        assert np.abs(P_new['own_code__es_image'] - P_old['es_image_own_code']).max() < 1e-4, want   # the same law as the preserved evaluator (unprojected for frozen codes)
        meta = __import__('json').loads(str(P_new['_meta'])); assert meta['support'] == want
        with pytest.raises(ValueError): RO.evaluate_heads({'h': head}, C, i, i, model, DEV, pairs, quiet, 4, 0, want != 'sphere', 32)   # the other support is refused
        with pytest.raises(ValueError): RO.fit_head(dict(name='h', kind='single', K=1, sigma_min=0.05, sigma_max=2.0, scales_m=[15000.], epochs=1, batch=64), C, i, i, model, tmp_path / f'{want}_bad', DEV, quiet, 300, None, sphere=(want != 'sphere'))
    zf = torch.from_numpy(CD.Cache(tmp_path / 'ambient').load()['z'][:8]); gen = torch.Generator().manual_seed(0); hf = RO.head_from_spec(dict(name='f', kind='unconditional', K=2, sigma_min=0.05, sigma_max=2.0, scales_m=[15000.]), zf.shape[1])
    zs = RO.sample_mixture(hf, torch.zeros(8, 2), 4, gen, False); assert not torch.allclose(torch.linalg.vector_norm(zs, dim=-1), torch.full((8, 4), zf.shape[1] ** 0.5))   # ambient samples are not projected
    from biel_field.export import ReadoutInference
    torch.save(dict(generation='t', readout='t', protocol=dict(code_support='ambient'), code_support='ambient', heads={'f': dict(spec=dict(name='f', kind='unconditional', K=2, sigma_min=0.05, sigma_max=2.0, scales_m=[15000.]), state=hf.state_dict(), support='ambient')}, footprint=dict(center=[2586652.75, 1221366.125], width_m=15000.0)), tmp_path / 'ro_amb.pt')
    assert ReadoutInference(tmp_path / 'ro_amb.pt').sphere is False


def test_R2_run_binding_refuses_changed_protocol_spec_or_cache(fitted, cache, data, tmp_path):
    """The stage orchestration: a completed run is reused only when its binding recomputes identically; a changed stop share, spec or cache content
    is refused BEFORE any metadata is written; a complete head whose binding differs is refused; registry shared defaults are merged explicitly."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from biel_field import stages_20261016 as S16
    from biel_field.common import sha_file
    model, _, _ = fitted; C, folder = cache; out = tmp_path / 'out'; (out / 'cache').mkdir(parents=True); (out / 'cache' / 'syn').symlink_to(folder)
    base = dict(device='cpu', cache='syn', campaign=tmp_path, protocol='readout_only', stop_share=0.1, seed=5, out_name='r', heads='decoded_k1', registry='/home/jubooz/landscape_signatures/config/biel_field_readout_registry_20261016.json', pairs=32, pair_min_count=5, epochs=2, checkpoint_seconds=300, stop_after_batches=None, rows=None, bank_rows=None, samples=8)
    args = lambda **kw: SimpleNamespace(**(base | kw))
    with patch.object(S16, 'decoder_from_cache', return_value=(model, None)):
        assert S16.readout_fit_stage(args(), out, quiet) == 0; prot = __import__('json').loads((out / 'readout/r/protocol.json').read_text()); before = sha_file(out / 'readout/r/protocol.json')
        assert prot['effective_specs']['decoded_k1']['hidden'] == 256 and prot['effective_specs']['decoded_k1']['batch'] == 256 and 'run_binding' in prot and prot['code_support'] == 'sphere' and prot['cache_content_sha256'] == C['content_sha256']
        logs = []; assert S16.readout_fit_stage(args(), out, logs.append) == 0 and any('binding verified' in m for m in logs) and sha_file(out / 'readout/r/protocol.json') == before   # identical rerun: skip after verification
        with pytest.raises(SystemExit, match='RUN REFUSED'): S16.readout_fit_stage(args(stop_share=0.2), out, quiet)
        assert sha_file(out / 'readout/r/protocol.json') == before   # nothing written on refusal
        with pytest.raises(SystemExit, match='RUN REFUSED'): S16.readout_fit_stage(args(heads='decoded_k4'), out, quiet)
        st = out / 'readout/r/heads/decoded_k1/status.json'; j = __import__('json').loads(st.read_text()); j['binding'] = '0' * 64; st.write_text(__import__('json').dumps(j))
        with pytest.raises(SystemExit, match='HEAD REFUSED'): S16.readout_fit_stage(args(), out, quiet)
        j['binding'] = prot and __import__('json').loads((out / 'readout/r/heads/decoded_k1/status.json').read_text())['binding']; 
        # restore the true binding from head.pt, then evaluate: a tampered protocol cache identity is refused, the intact one evaluates
        hb = torch.load(out / 'readout/r/heads/decoded_k1/head.pt', map_location='cpu', weights_only=False)['binding']; j['binding'] = hb; st.write_text(__import__('json').dumps(j))
        assert S16.readout_evaluate_stage(args(), out, quiet) == 0 and (out / 'readout/r/evaluation/scores.json').exists()
        pj = out / 'readout/r/protocol.json'; pd_ = __import__('json').loads(pj.read_text()); pd_['cache_content_sha256'] = '1' * 64; pj.write_text(__import__('json').dumps(pd_))
        with pytest.raises(SystemExit, match='RUN REFUSED'): S16.readout_evaluate_stage(args(), out, quiet)


def test_R3_stop_mean_is_weight_mass_and_batching_invariant(tmp_path):
    """Capture weights [1, 1, 0.1, 0.1] with losses A = [0, 0, 1, 1] and B = [0.2]*4: the correct weighted means are A = 0.0909 < B = 0.2 for ANY
    batching, including a partial batch (batch 3 over 4 rows)."""
    from unittest.mock import patch
    w = np.array([1., 1., .1, .1]); loss_a = np.array([0., 0., 1., 1.]); loss_b = np.full(4, .2); got = {}
    class TinyRows:
        def __init__(self, C, idx, device): self.z = torch.from_numpy(C['losses'][idx, None]).float(); self.w = torch.from_numpy(C['weight'][idx]).float(); self.n = len(idx)
        def batch(self, sl): return {'z': self.z[sl], 'w': self.w[sl], 'x': torch.zeros(len(self.z[sl]), 2)}
    for label, values in (('A', loss_a), ('B', loss_b)):
        for batch in (2, 3, 4):
            C = {'rows': np.arange(8), 'losses': np.tile(values, 2), 'weight': np.tile(w, 2), 'manifest': {'rows': {'n': 8}, 'model': {'review': 'fixed loss'}, 'd_z': 1, 'code_support': 'sphere'}, 'content_sha256': 'x'}
            spec = {'name': 'wc', 'K': 1, 'kind': 'conditional', 'hidden': 2, 'layers': 1, 'batch': batch, 'epochs': 1, 'lr': 0., 'objective': 'ambient_nll', 'sigma_min': 0.05, 'sigma_max': 2.0, 'scales_m': [15000.]}
            with patch.object(RO, 'CachedRows', TinyRows), patch.object(RO, 'ambient_nll', lambda h, z, x: z[:, 0] + next(h.parameters()).sum() * 0):
                _, state = RO.fit_head(spec, C, np.arange(4), np.arange(4, 8), torch.nn.Identity(), tmp_path / f'{label}{batch}', 'cpu', quiet)
            got[f'{label}_batch{batch}'] = state['best']
    assert all(abs(got[f'A_batch{b}'] - 1 / 11) < 1e-6 for b in (2, 3, 4)) and all(abs(got[f'B_batch{b}'] - 0.2) < 1e-6 for b in (2, 3, 4)), got


def test_R5_cache_payload_mutation_is_refused_and_content_identity_binds(fitted, data, cache, tmp_path):
    """A valid chunk whose codes changed by one value (rows unchanged) is refused at load; the content identity differs between caches of different
    models over the same rows and enters the head binding."""
    import shutil
    model, _, _ = fitted; C, folder = cache; cp = tmp_path / 'c'; shutil.copytree(folder, cp); ch = cp / 'chunks/00000.npz'; d = dict(np.load(ch)); d['z'][0, 0] += 1.0; np.savez(ch, **d)
    with pytest.raises(ValueError, match='CACHE REFUSED'): CD.Cache(cp).load()
    d = dict(np.load(folder / 'chunks/00000.npz')); d['y_img'][0, 0] += 1e-2; np.savez(ch, **d)
    with pytest.raises(ValueError, match='CACHE REFUSED'): CD.Cache(cp).load()
    torch.manual_seed(3); other = build_model(SMALL_CFG, data, DEV); CD.build_cache(other, data, data.tr[:200], data.va[:40], tmp_path / 'o1', DEV, quiet, chunk_rows=100); CD.build_cache(model, data, data.tr[:200], data.va[:40], tmp_path / 'o2', DEV, quiet, chunk_rows=100)
    C1, C2 = CD.Cache(tmp_path / 'o1').load(), CD.Cache(tmp_path / 'o2').load(); assert C1['content_sha256'] != C2['content_sha256'] and np.array_equal(C1['rows'], C2['rows'])
    spec = dict(name='s', kind='single', K=1, sigma_min=0.05, sigma_max=2.0, scales_m=[15000.]); i = np.arange(10); j = np.arange(10, 20)
    assert RO.head_binding(spec, C1, i, j) != RO.head_binding(spec, C2, i, j) and RO.head_binding(spec, C1, i, j) == RO.head_binding(dict(spec), C1, i, j)


def test_worker_lock_excludes_a_second_readout_worker(fitted, cache, tmp_path):
    import fcntl
    model, _, _ = fitted; C, _ = cache; pr = RO.resolve_protocol(C, 'readout_only', None, 0.2, 1); folder = tmp_path / 'h'; folder.mkdir(); held = (folder / 'worker.lock').open('w'); fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with pytest.raises(SystemExit, match='another worker'): RO.fit_head(dict(name='l', kind='single', K=1, sigma_min=0.05, sigma_max=2.0, scales_m=[15000.], epochs=1, batch=128), C, pr['fit'], pr['stop'], model, folder, DEV, quiet, 300, None)
    held.close()


# ------------------------------------------------------------------------------------------------------------ review r2 (Codex): follow-ups
def _fit_stage_run(fitted, cache, tmp_path, name='r'):
    from types import SimpleNamespace
    from unittest.mock import patch
    from biel_field import stages_20261016 as S16
    model, _, _ = fitted; C, folder = cache; out = tmp_path / 'out'; (out / 'cache').mkdir(parents=True, exist_ok=True)
    if not (out / 'cache' / 'syn').exists(): (out / 'cache' / 'syn').symlink_to(folder)
    base = dict(device='cpu', cache='syn', campaign=tmp_path, protocol='readout_only', stop_share=0.1, seed=5, out_name=name, heads='decoded_k1', registry='/home/jubooz/landscape_signatures/config/biel_field_readout_registry_20261016.json', pairs=32, pair_min_count=5, epochs=2, checkpoint_seconds=300, stop_after_batches=None, rows=None, bank_rows=None, samples=8)
    args = lambda **kw: SimpleNamespace(**(base | kw))
    with patch.object(S16, 'decoder_from_cache', return_value=(model, None)): assert S16.readout_fit_stage(args(), out, quiet) == 0
    return out, args, model


def test_R2b_consumers_recompute_the_canonical_binding(fitted, cache, tmp_path):
    """Evaluate / export recompute the run binding record from the artefacts: a zeroed run_binding, scored rows replaced by fit rows (declared hashes
    unchanged), a changed effective spec, a changed pair artefact, and forged stop rows sharing captures with the fit rows are all refused before any
    write; the intact run evaluates."""
    import json, shutil
    from unittest.mock import patch
    from biel_field import stages_20261016 as S16, export as EX
    from biel_field.common import digest, sha_array
    out, args, model = _fit_stage_run(fitted, cache, tmp_path); run = out / 'readout/r'; pj = run / 'protocol.json'; prot = json.loads(pj.read_text()); rows = dict(np.load(run / 'protocol_rows.npz')); pairs = np.load(run / 'supported_pairs.npy')
    def restore(): pj.write_text(json.dumps(prot)); np.savez(run / 'protocol_rows.npz', **rows); np.save(run / 'supported_pairs.npy', pairs)
    with patch.object(S16, 'decoder_from_cache', return_value=(model, None)):
        bad = dict(prot, run_binding='0' * 64); pj.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match='RUN REFUSED'): S16.readout_evaluate_stage(args(), out, quiet)
        restore(); np.savez(run / 'protocol_rows.npz', **dict(rows, scored=rows['fit'][:len(rows['scored'])].copy()))
        with pytest.raises(SystemExit, match='RUN REFUSED'): S16.readout_evaluate_stage(args(), out, quiet)
        with pytest.raises(SystemExit, match='RUN REFUSED'): EX.export_readout(args(), out, quiet)
        restore(); bad = json.loads(json.dumps(prot)); bad['run_binding_inputs']['effective_specs']['decoded_k1']['epochs'] = 99; pj.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match='RUN REFUSED'): S16.readout_evaluate_stage(args(), out, quiet)
        restore(); np.save(run / 'supported_pairs.npy', pairs[:max(len(pairs) - 1, 0)])
        with pytest.raises(SystemExit, match='RUN REFUSED'): S16.readout_evaluate_stage(args(), out, quiet)
        # forged stop rows that share captures with the fit rows, WITH a consistently forged record: the separation check must refuse
        restore(); C, _ = cache; fit_i = np.searchsorted(C['rows'], rows['fit']); same_cap_rows = C['rows'][np.isin(C['capture'], C['capture'][fit_i[:5]])]; forged_stop = np.unique(np.concatenate([rows['stop'], same_cap_rows]))
        forged_fit = np.setdiff1d(rows['fit'], same_cap_rows); bad = json.loads(json.dumps(prot)); inp = bad['run_binding_inputs']; inp['stop_rows_sha256'] = bad['stop_rows_sha256'] = sha_array(forged_stop); inp['fit_rows_sha256'] = bad['fit_rows_sha256'] = sha_array(forged_fit); inp['sizes'] = dict(inp['sizes'], stop=int(len(forged_stop)), fit=int(len(forged_fit)))
        bad['run_binding'] = digest(inp); pj.write_text(json.dumps(bad)); np.savez(run / 'protocol_rows.npz', fit=forged_fit, stop=forged_stop, scored=rows['scored'])
        with pytest.raises(SystemExit, match='RUN REFUSED'): S16.readout_evaluate_stage(args(), out, quiet)   # (a capture spans fit and stop, or the head binding no longer recomputes)
        restore(); assert S16.readout_evaluate_stage(args(), out, quiet) == 0 and json.loads((run / 'evaluation/scores.json').read_text())['scored_is_full_protocol_set']


def test_R4b_one_run_lock_across_stages_and_atomic_export(fitted, cache, tmp_path):
    from unittest.mock import patch
    from biel_field import stages_20261016 as S16, export as EX
    out, args, model = _fit_stage_run(fitted, cache, tmp_path, 'l'); run = out / 'readout/l'
    with patch.object(S16, 'decoder_from_cache', return_value=(model, None)):
        held = S16._lock(run)
        with pytest.raises(SystemExit, match='another worker'): S16.readout_evaluate_stage(args(out_name='l'), out, quiet)
        with pytest.raises(SystemExit, match='another worker'): EX.export_readout(args(out_name='l'), out, quiet)
        with pytest.raises(SystemExit, match='another worker'): S16.readout_reproduce_stage(args(out_name='l'), out, quiet)
        held.close()
        assert S16.readout_evaluate_stage(args(out_name='l'), out, quiet) == 0 and EX.export_readout(args(out_name='l'), out, quiet) == 0
        ex = out / 'export' / 'readout_l'; assert (ex / 'readout_export.pt').exists() and (ex / 'api.json').exists() and not list(ex.glob('*.tmp'))
        held = S16._lock(run)
        with pytest.raises(SystemExit, match='another worker'): EX.export_readout(args(out_name='l'), out, quiet)   # a simultaneous export is excluded
        held.close()
        p = torch.load(ex / 'readout_export.pt', map_location='cpu', weights_only=False); assert p['code_support'] == 'sphere' and 'verified_on_export' in p['field_model'] and p['runtime']['deterministic'] and all(h['support'] == 'sphere' for h in p['heads'].values())   # synthetic in-memory model: identity by parameter hash


def test_R1b_export_support_must_be_valid_and_consistent(tmp_path):
    from biel_field.export import ReadoutInference
    hf = RO.head_from_spec(dict(name='f', kind='unconditional', K=2, sigma_min=0.05, sigma_max=2.0, scales_m=[15000.]), 8); fp = dict(center=[2586652.75, 1221366.125], width_m=15000.0)
    def payload(top, prot, head): return dict(generation='t', readout='t', protocol=dict(code_support=prot), code_support=top, heads={'f': dict(spec=dict(name='f', kind='unconditional', K=2, sigma_min=0.05, sigma_max=2.0, scales_m=[15000.]), state=hf.state_dict(), support=head)}, footprint=fp)
    for i, (top, prot, head) in enumerate(((None, 'ambient', 'ambient'), ('foo', 'ambient', 'ambient'), ('sphere', 'ambient', 'ambient'), ('ambient', 'ambient', 'sphere'), ('ambient', 'sphere', 'ambient'))):
        torch.save(payload(top, prot, head), tmp_path / f'e{i}.pt')
        with pytest.raises(ValueError): ReadoutInference(tmp_path / f'e{i}.pt')
    torch.save(payload('ambient', 'ambient', 'ambient'), tmp_path / 'ok.pt'); assert ReadoutInference(tmp_path / 'ok.pt').sphere is False


def test_bank_rows_override_is_bound_to_the_recovery_mapping(tmp_path):
    import json
    from biel_field.export import bind_bank_rows
    from biel_field.common import sha_file
    bank = tmp_path / 'bank.npz'; np.savez(bank, rows=np.arange(5), z=np.zeros((5, 4), np.float16)); rec = tmp_path / 'rec.npy'; np.save(rec, np.array([10, 11, 12, 13, 14])); other = tmp_path / 'other.npy'; np.save(other, np.array([1, 2, 3, 4, 5]))
    mp = tmp_path / 'mapping.json'; json.dump(dict(files={'run/bank.npz': dict(original_sha256=sha_file(bank), recovered_rows_sha256=sha_file(rec))}), open(mp, 'w'))
    rows, src = bind_bank_rows(bank, rec, mp, 5); assert rows.tolist() == [10, 11, 12, 13, 14] and 'F54' in src
    with pytest.raises(ValueError): bind_bank_rows(bank, other, mp, 5)
    with pytest.raises(ValueError): bind_bank_rows(bank, rec, None, 5)
    with pytest.raises(ValueError): bind_bank_rows(bank, rec, mp, 6)


def test_apply_fold_independent_stop_slice(data, tmp_path):
    """With a stop share the held fold is excluded from fitting AND stopping, the stop set is a capture-grouped slice of the kept rows, and the roles are
    recorded in the configuration (hence the binding); without it the 2026-10-14 convention (held fold = stop set) is unchanged."""
    import copy
    from biel_field.train import apply_fold
    folds = synth_folds(data); np.savez(tmp_path / 'development_folds.npz', **folds); d = copy.copy(data); cfg = dict(SMALL_CFG)
    apply_fold(d, cfg, tmp_path, 'region', 2, quiet, 0.1); held = folds['rows'][folds['region'] == 2]
    assert not np.intersect1d(d.tr, held).size and not np.intersect1d(d.va, held).size and not np.intersect1d(d.tr, d.va).size and cfg['development_fold']['stop_share'] == 0.1 and 'excluded from fitting and stopping' in cfg['development_fold']['stop_rule_set']
    cap = data.all['capture']; assert not np.intersect1d(cap[d.tr], cap[d.va]).size and len(d.tr) + len(d.va) + len(held) == len(folds['rows'])
    d2 = copy.copy(data); cfg2 = dict(SMALL_CFG); apply_fold(d2, cfg2, tmp_path, 'region', 2, quiet); assert np.array_equal(np.sort(d2.va), np.sort(held)) and 'stop_share' not in cfg2['development_fold']
