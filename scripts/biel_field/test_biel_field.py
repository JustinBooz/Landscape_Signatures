"""Engineering battery of the Biel field (CPU, synthetic known-answer world; handoff 2026-10-14 "Required checks"). Run:
    /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m pytest -q scripts/biel_field/test_biel_field.py
Each test states what it measures. Passing establishes software behaviour only."""
import copy, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, torch, torch.nn.functional as F
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field.synthetic import SyntheticData, SMALL_CFG, PART_MAP, L0, L1, L2, R0, R1, R2, N, V
from biel_field.train import fit, build_model, step_batch, batch_gen, sample_masks, apply_variant, make_optimizer, clip_groups, grad_scales, VARIANTS
from biel_field.model import GeoDensity, field_losses, weighted_total, family_values, part_geometry, RELATION_SLICES
from biel_field.contract import Contract, ForbiddenSplitRead, development_folds
from biel_field import evaluate as EV
torch.set_num_threads(4); DEV = torch.device('cpu')
FLIP_DEPTH = {0: 1, 1: 0, 2: 2}


@pytest.fixture(scope='session')
def data(): return SyntheticData(n_captures=900, seed=0, val_captures=200)


@pytest.fixture(scope='session')
def fitted(data, tmp_path_factory):
    cfg = dict(SMALL_CFG, epochs=20); model, state = fit(data, cfg, tmp_path_factory.mktemp('fit'), DEV, 300, None, lambda m: None); return model, state, cfg


@pytest.fixture(scope='session')
def fitted_uniform(tmp_path_factory):
    d = SyntheticData(n_captures=900, seed=0, val_captures=200, uniform_weights=True); cfg = dict(SMALL_CFG, epochs=20); model, _ = fit(d, cfg, tmp_path_factory.mktemp('fit_u'), DEV, 300, None, lambda m: None); return model, d, cfg


def batch_of(data, rows):
    bn = next(iter(data.batches([np.asarray(rows)], 'test'))); return bn, data.to_device(bn, DEV)


@torch.no_grad()
def encode(model, data, rows, chunk=256):
    model.eval(); zs = []
    for s in range(0, len(rows), chunk):
        bn, b = batch_of(data, rows[s:s + chunk]); zs.append(model(data.frozen_forward(b), b)['scene'])
    return torch.cat(zs)


def rows_where(data, pred): return np.array([i for i in data.tr if pred(data.all['coords'][i], data.all['proto'][i])])


@torch.no_grad()
def proto_cos(model, code, proto, world, cells=None):
    """Cosine between the decoder's aligned read-out of `code` (1, d_z) at every cell and the prototype's teacher-like aligned targets."""
    cells = torch.arange(N) if cells is None else cells; pos = torch.stack([cells // 5, cells % 5], -1).float() / 4
    hid = model.decoder.cells(code, cells[None], pos[None]); tgt = torch.from_numpy(world.aligned[proto][PART_MAP[cells.numpy()]])
    return float(F.cosine_similarity(model.decoder.aligned(hid)[0], tgt, dim=-1).mean())


# ------------------------------------------------------------------------------------------------------------ contract
def synthetic_partition(n=400, seed=0):
    g = np.random.default_rng(seed); split = np.array(['train'] * (6 * n // 10) + ['val'] * (2 * n // 10) + ['test'] * (15 * n // 100) + ['excluded'] * (n - 6 * n // 10 - 2 * n // 10 - 15 * n // 100)); cap = np.array([f'cap{i // 3}' for i in range(n)], dtype=object); cap[5] = ''; cap[6] = None
    blocks = [f'{5000 + (i // 3) % 17}:{2400 + ((i // 3) // 17) % 13}' for i in range(n)]   # 500 m block ids as E:N indices; views of one capture share a block
    ce, cn = g.uniform(-7500, 7500, n), g.uniform(-7500, 7500, n); ce, cn = ce[np.arange(n) // 3 * 3], cn[np.arange(n) // 3 * 3]   # views of one capture share its position, as in the bundle
    return pd.DataFrame(dict(observation_id=[f'{i:064x}' for i in range(n)], camera_e=2586652.75 + ce, camera_n=1221366.125 + cn, source_capture_group=cap, block=blocks,
                             provider=g.choice(['apple', 'google', 'flickr'], n), split=split, recorded_sequence_group=[None] * n, sequence_known=[False] * n, block_m=500, global_index=np.arange(n), student_row_id=np.arange(n), native_global_index=[None] * n, pixel_sha256=[f'{i:064x}' for i in range(n)]))


def test_contract_guard_weights_and_coordinates():
    part = synthetic_partition(); tr, va = np.flatnonzero(part.split == 'train'), np.flatnonzero(part.split == 'val'); c = Contract(part, tr, va)
    with pytest.raises(ForbiddenSplitRead): c.guard(np.flatnonzero(part.split == 'test')[:3], 'x')
    with pytest.raises(ForbiddenSplitRead): c.guard(np.flatnonzero(part.split == 'excluded')[:3], 'x')
    with pytest.raises(ForbiddenSplitRead): c.guard(np.array([0, 10 ** 6]), 'x')
    c.guard(tr[:10], 'stage_a'); led = c.ledger_record(); assert led['stage_a']['train_rows_read'] == 10 and led['stage_a']['test_rows_read'] == 0
    w = c.capture_weights(tr); codes = c.capture_code[tr]; tot = np.bincount(np.unique(codes, return_inverse=True)[1], weights=w); assert np.allclose(tot, tot[0]) and abs(w.mean() - 1) < 1e-6
    assert c.capture_unknown[5] and c.capture_unknown[6] and c.capture_code[5] != c.capture_code[6]
    rep = c.weight_report(tr, 'train'); assert rep['unknown_capture_rows'] == 2 and rep['weight_total_per_capture']['min'] == pytest.approx(rep['weight_total_per_capture']['max'])
    c2 = Contract(part, tr, va[:10]); assert np.array_equal(c.coords, c2.coords) and c.coords_ok.all() and np.abs(c.coords).max() <= 1   # normalisation is a registered constant, untouched by the row sets


def test_masks_sized_from_batch(data):
    bn, b = batch_of(data, data.tr[:8]); mc, mp, mg, s = sample_masks(b, 0.3, [1 / 3, 1 / 3, 1 / 3, 0.0], np.random.default_rng(0)); assert mc.shape == b['e_cell'].shape and not (mc & ~b['e_cell']).any()


# ------------------------------------------------------------------------------------------------------------ model semantics
def test_image_route_ignores_coordinates_and_withheld_labels(data):
    torch.manual_seed(0); model = build_model(SMALL_CFG, data, DEV).eval(); bn, b = batch_of(data, data.tr[:16]); fo = data.frozen_forward(b)
    with torch.no_grad():
        o1 = model(fo, b); b2 = dict(b); b2['rel_depth'] = torch.full_like(b['rel_depth'], -1); b2['rel_occl'] = torch.randint(0, 4, b['rel_occl'].shape); b2['rel_touch'] = 1 - b['rel_touch'].clamp(0, 1); o2 = model(fo, b2)
    for k in ('local', 'part', 'scene', 'relation'): assert torch.equal(o1[k], o2[k])
    assert part_geometry(b).shape == (16, 8, 3) and torch.equal(part_geometry(b), part_geometry(dict(b, aligned=torch.zeros_like(b['aligned']), atom_ids=torch.zeros_like(b['atom_ids']))))   # positions / extents only
    ex = data.extras(bn['rows']); x = torch.from_numpy(ex['coords']); w = torch.from_numpy(ex['weight']); ok = torch.ones(16, dtype=torch.bool); perm = torch.randperm(16, generator=torch.Generator().manual_seed(3))
    L1, _ = field_losses(model, fo, o1, b, x, ok, w, batch_gen(1, 0, 0, True), SMALL_CFG, data.m3); L2, _ = field_losses(model, fo, o1, b, x[perm], ok, w, batch_gen(1, 0, 0, True), SMALL_CFG, data.m3)
    assert all(float(L1[k]) == float(L2[k]) for k in L1 if not k.startswith('geo')) and float(L1['geo_nll']) != float(L2['geo_nll'])
    L3, _ = field_losses(model, fo, o1, b2, x, ok, w, batch_gen(1, 0, 0, True), SMALL_CFG, data.m3); assert 'relation_local_depth_order' not in L3 and 'relation_scene_depth_order' not in L3   # unsupported labels: no term


def test_density_bounds_and_finite_gradients():
    g = GeoDensity(32, K=4, sigma_min=0.05, sigma_max=2.0); x = torch.rand(64, 2) * 2 - 1; _, mu, sigma = g.params(x); assert float(sigma.min()) >= 0.05 and float(sigma.max()) <= 2.0
    z = torch.cat([torch.randn(32, 32) * 1e3, torch.zeros(32, 32)]).requires_grad_(True); lp = g.log_prob(z, x); assert torch.isfinite(lp).all(); lp.sum().backward(); assert torch.isfinite(z.grad).all() and all(torch.isfinite(p.grad).all() for p in g.parameters())
    u = GeoDensity(32, K=4, conditional=False); assert torch.allclose(u.log_prob(z[:2].detach(), x[:2]), u.log_prob(z[:2].detach(), x[2:4]))   # unconditional ignores x


def test_joint_versus_detached_gradients(data):
    for detach in (False, True):
        cfg = dict(SMALL_CFG, geo_detach=detach); torch.manual_seed(0); model = build_model(cfg, data, DEV); bn, b = batch_of(data, data.tr[:16]); fo = data.frozen_forward(b); ex = data.extras(bn['rows'])
        o = model(fo, b); L, _ = field_losses(model, fo, o, b, torch.from_numpy(ex['coords']), torch.ones(16, dtype=torch.bool), torch.from_numpy(ex['weight']), batch_gen(1, 0, 0, False), cfg, data.m3)
        grads = torch.autograd.grad(L['geo_nll'], model.image_parameters(), allow_unused=True); reached = any(g is not None and float(g.abs().sum()) > 0 for g in grads)
        assert reached == (not detach)
        grads = torch.autograd.grad(L['geo_single_nll'] + L['geo_uncond_nll'], model.image_parameters(), allow_unused=True); assert not any(g is not None and float(g.abs().sum()) > 0 for g in grads)   # comparators never touch the image route
    assert not any(n.startswith('geo') for n, _ in [(n, p) for n, p in model.named_parameters() if any(p is q for q in model.image_parameters())])


def test_variants_build_and_step(data):
    for v in VARIANTS:
        cfg = apply_variant(SMALL_CFG, v); torch.manual_seed(0); model = build_model(cfg, data, DEV); bn, _ = batch_of(data, data.tr[:8]); L, D, n = step_batch(model, data, bn, DEV, cfg, np.random.default_rng(0), batch_gen(1, 0, 0, False), True)
        assert all(np.isfinite(list(grad_scales(model, L, cfg).values()))); weighted_total(L, cfg).backward()
        assert n == 8 and all(torch.isfinite(v_) for v_ in L.values())
        if v == 'frozen_v3_heads': assert model.adapter is None and model.retain is None and model.d_z == data.d_scene3
        if v in ('geo_detached', 'no_geography'): assert cfg['geo_detach']
        if v == 'no_language_distillation': assert cfg['loss_weights']['language'] == 0.0 and 'scene_content_aligned' in L and 'language_local' in L   # distillation off, the fixed visual target stays
    with pytest.raises(ValueError): apply_variant(SMALL_CFG, 'no_language')


# ------------------------------------------------------------------------------------------------------------ known answers
def test_shared_code_intervention_changes_decoder_output(fitted, data):
    model, _, cfg = fitted; rows = data.va[:64]; bn, b = batch_of(data, rows); fo = data.frozen_forward(b); z = encode(model, data, rows); cells = b['cell_index'][:, :N]; pos = b['pos']
    with torch.no_grad():
        own = F.cosine_similarity(model.decoder.aligned(model.decoder.cells(z, cells, pos)), b['aligned'], dim=-1)[b['e_cell']].mean(); sw = F.cosine_similarity(model.decoder.aligned(model.decoder.cells(z.roll(1, 0), cells, pos)), b['aligned'], dim=-1)[b['e_cell']].mean()
    assert float(own) > float(sw) + 0.1 and float(own) > 0.6, (float(own), float(sw))


def test_pair_direction_and_missing_relation_semantics(fitted, data):
    model, _, cfg = fitted; rows = data.va[:128]; bn, b = batch_of(data, rows); fo = data.frozen_forward(b); model.eval()
    with torch.no_grad():
        o = model(fo, b); pl = model.rel_head(o['relation']); bf = dict(b, pair_a=b['pair_b'], pair_b=b['pair_a']); of = model(fo, bf); pf = model.rel_head(of['relation'])
    t = b['rel_depth']; sup = t >= 0; acc = float((pl[..., 0:3].argmax(-1) == t)[sup].float().mean()); flipped = torch.tensor([FLIP_DEPTH[int(v)] if v >= 0 else -1 for v in t.reshape(-1)]).reshape(t.shape); accf = float((pf[..., 0:3].argmax(-1) == flipped)[sup].float().mean())
    assert acc > 0.8 and abs(acc - accf) < 0.05, (acc, accf)   # (b, a) carries the mirrored label with the same accuracy
    tt = b['rel_touch']; acct = float((pl[..., 7:9].argmax(-1) == tt).float().mean()); assert acct > 0.9, acct


def test_multimodal_location_recovery_not_smoothing(fitted, data):
    """At L0 two configurations (C, D) share one location: the mixture must hold both, the single Gaussian cannot, and a kernel-smoothed code decodes to neither."""
    model, _, cfg = fitted; world = data.world; rows = rows_where(data, lambda x, p: np.linalg.norm(x - L0) < R0); protos = data.proto(rows); z = encode(model, data, rows); x = torch.from_numpy(data.all['coords'][rows])
    with torch.no_grad():
        gap = float(((model.geo.log_prob(z, x) - model.geo_single.log_prob(z, x)) / model.d_z).mean()); resp = model.geo.responsibilities(z, x).argmax(1).numpy()
    assert gap > 0.02, gap
    rc, rd = resp[protos == 'C'], resp[protos == 'D']; share = max(np.mean(rc == np.bincount(rc).argmax()), np.mean(rd == np.bincount(rd).argmax())); assert np.bincount(rc).argmax() != np.bincount(rd).argmax() and share > 0.6
    with torch.no_grad():
        _, mu, _ = model.geo.params(torch.tensor([[float(L0[0]), float(L0[1])]])); best_c = max(proto_cos(model, mu[:, k], 'C', world) for k in range(mu.shape[1])); best_d = max(proto_cos(model, mu[:, k], 'D', world) for k in range(mu.shape[1]))
        smooth = z.mean(0, keepdim=True); sc, sd = proto_cos(model, smooth, 'C', world), proto_cos(model, smooth, 'D', world)
    assert min(best_c, best_d) > min(sc, sd) + 0.15 and min(best_c, best_d) > 0.5, (best_c, sc, best_d, sd)   # the mixture holds BOTH configurations; one smoothed code can hold at most the majority one


def test_sharp_boundary(fitted, data):
    model, _, _ = fitted; world = data.world
    with torch.no_grad():
        for xe, want, other in ((-0.06, 'A', 'B'), (0.06, 'B', 'A')):
            logpi, mu, _ = model.geo.params(torch.tensor([[xe, 0.1]])); k = int(logpi.argmax()); assert proto_cos(model, mu[:, k], want, world) > proto_cos(model, mu[:, k], other, world) + 0.2, (xe, want)


def test_distant_analogue(fitted, data):
    model, _, _ = fitted; c1 = rows_where(data, lambda x, p: np.linalg.norm(x - L1) < R1 and p == 'C'); c0 = rows_where(data, lambda x, p: np.linalg.norm(x - L0) < R0 and p == 'C'); a = rows_where(data, lambda x, p: p == 'A' and np.linalg.norm(x - L1) < 0.5)
    z1, z0, za = encode(model, data, c1), encode(model, data, c0), encode(model, data, a); m = encode(model, data, data.tr[::7]).mean(0, keepdim=True)   # centred on the training mean: the shared component is not the question
    cs = lambda u, v: float(F.cosine_similarity(u.mean(0, keepdim=True) - m, v.mean(0, keepdim=True) - m))
    assert cs(z1, z0) > cs(z1, za) + 0.3 and cs(z1, z0) > 0.8, (cs(z1, z0), cs(z1, za))   # the same configuration far away stays close in scene space


def test_capture_imbalance_weighting(fitted, fitted_uniform, data):
    """At L2 one capture holds 40 views of E beside six single-view captures of F. Equal weight per capture favours F; uniform weights favour E."""
    model_w, _, _ = fitted; model_u, data_u, _ = fitted_uniform
    def pref(model, d):
        """Mixture MASS at L2 on the components that explain F rows minus the mass on those that explain E rows (a density VALUE would reward the
        40 near-identical E views for their tight cluster regardless of weighting; mass is what capture weighting is meant to set)."""
        e_rows = rows_where(d, lambda x, p: np.linalg.norm(x - L2) < R2 and p == 'E'); f_rows = rows_where(d, lambda x, p: np.linalg.norm(x - L2) < R2 and p == 'F'); xc = torch.tensor([[float(L2[0]), float(L2[1])]])
        with torch.no_grad():
            ze, zf = encode(model, d, e_rows), encode(model, d, f_rows); re_ = model.geo.responsibilities(ze, xc.expand(len(ze), -1)).mean(0); rf = model.geo.responsibilities(zf, xc.expand(len(zf), -1)).mean(0); pi = model.geo.params(xc)[0].exp()[0]
        f_comp = rf > re_; return float(pi[f_comp].sum() - pi[~f_comp & (re_ > 0.01)].sum())
    pw, pu = pref(model_w, data), pref(model_u, data_u); assert pw > pu and pw > 0 and pu < 0, (pw, pu)


# ------------------------------------------------------------------------------------------------------------ training mechanics
def test_interrupted_equals_uninterrupted(tmp_path):
    d = SyntheticData(n_captures=120, seed=3, val_captures=30, imbalance=False); d.tr, d.va = d.tr[:96], d.va[:33]; cfg = dict(SMALL_CFG, epochs=3); quiet = lambda m: None
    assert fit(d, cfg, tmp_path / 'whole', DEV, 300, 9, quiet) is None
    assert fit(d, cfg, tmp_path / 'resumed', DEV, 300, 4, quiet) is None; first = torch.load(tmp_path / 'resumed/latest.pt', map_location='cpu', weights_only=False); assert first['phase'] == 'val' and first['cursor'] == 32
    assert fit(d, cfg, tmp_path / 'resumed', DEV, 300, 5, quiet) is None
    A = torch.load(tmp_path / 'whole/latest.pt', map_location='cpu', weights_only=False); B = torch.load(tmp_path / 'resumed/latest.pt', map_location='cpu', weights_only=False)
    from biel_field.realcheck import _exact, COMPARED
    for f in COMPARED: _exact(A[f], B[f], f)
    assert A['epoch'] == 1 and A['phase'] == 'val' and A['cursor'] == 32 and len(A['curves']) == 1   # crossed epoch 0's partial validation batch, the next epoch's training and its first validation batch
    with pytest.raises(SystemExit): fit(d, dict(cfg, lr=cfg['lr'] * 2), tmp_path / 'resumed', DEV, 300, 1, quiet)   # binding refusal
    sig = fit(d, cfg, tmp_path / 'resumed', DEV, 300, None, quiet); assert sig is not None and (tmp_path / 'resumed/field_model.pt').exists() and sig[1]['done'] and sig[1]['refit_done'] and len(sig[1]['refit_curves']) == cfg['density_refit_epochs']
    # interruption inside the density refit: 3 epochs x 5 batches = 15 main batches, then refit batches of 3 per epoch
    assert fit(d, cfg, tmp_path / 'whole', DEV, 300, None, quiet) is not None
    assert fit(d, cfg, tmp_path / 'r2', DEV, 300, 17, quiet) is None; st = torch.load(tmp_path / 'r2/latest.pt', map_location='cpu', weights_only=False); assert st['phase'] == 'refit' and st['refit_epoch'] == 0 and st['cursor'] == 64
    assert fit(d, cfg, tmp_path / 'r2', DEV, 300, None, quiet) is not None
    A, B = torch.load(tmp_path / 'whole/field_model.pt', map_location='cpu', weights_only=False), torch.load(tmp_path / 'r2/field_model.pt', map_location='cpu', weights_only=False); _exact(A['state'], B['state'], 'export'); assert A['refit_curves'] == B['refit_curves']


def test_text_pair_loss_learns_and_is_absent_without_pairs(fitted, data):
    torch.manual_seed(3); model = build_model(SMALL_CFG, data, DEV); cfg = dict(SMALL_CFG); world = data.world;   # an untrained model: learning must be visible
    terms = torch.from_numpy(np.stack([world.aligned[p].mean(0) for p in 'ABCDEF'])); terms = F.normalize(terms, dim=-1); rows = data.tr[:256]
    bn, b = batch_of(data, rows); fo = data.frozen_forward(b); ex = data.extras(bn['rows']); x = torch.from_numpy(ex['coords']); w = torch.from_numpy(ex['weight']); ok = torch.ones(len(rows), dtype=torch.bool)
    pid = torch.tensor(['ABCDEF'.index(p) for p in data.proto(rows)]); pairs = torch.stack([torch.arange(len(rows)), pid], 1); text = dict(vectors=terms, pairs=pairs)
    o = model(fo, b); L0_, _ = field_losses(model, fo, o, b, x, ok, w, batch_gen(1, 0, 0, True), cfg, data.m3); assert 'text_pair' not in L0_
    opt = torch.optim.Adam(list(model.lang_scene.parameters()) + list(model.text_proj.parameters()), lr=1e-2); first = None
    for it in range(60):
        o = model(fo, b); L, _ = field_losses(model, fo, o, b, x, ok, w, batch_gen(1, 0, it, True), cfg, data.m3, text=text); first = float(L['text_pair']) if first is None else first; opt.zero_grad(); L['text_pair'].backward(); opt.step()
    with torch.no_grad(): s = F.normalize(model.text_proj(terms), dim=-1) @ F.normalize(model.lang_scene(model(fo, b)['scene']), dim=-1).t(); acc = float((s.argmax(0) == pid).float().mean())
    assert float(L['text_pair']) < first and acc > 0.8, (first, float(L['text_pair']), acc)


def test_evaluate_scores_and_reproduce(fitted, data, tmp_path):
    model, _, cfg = fitted; bank = EV.bank_collect(model, data, data.tr[:400], DEV, cfg, lambda m: None); P = EV.collect(model, data, data.va[:160], DEV, cfg, bank, lambda m: None); np.savez(tmp_path / 'p.npz', **P)
    S = EV.scores(P); R = EV.reproduce(tmp_path / 'p.npz')
    assert abs(R['scene_aligned_cosine_mean'] - S['scene_content']['aligned_cosine']['mean']) < 1e-6 and abs(R['es_image_conditional_wmean'] - S['geography_energy_score']['image_conditional']['mean']) < 1e-6
    assert abs(R['geo_nll_wmean'] - S['geography_density_diagnostics']['nll']['mean']) < 1e-6 and abs(R['coverage_best_component_cos_wmean'] - S['geography_coverage_diagnostic']['best_component']['mean']) < 1e-6 and S['relations']['local_depth_order']['supported_pairs'] > 0
    es = S['geography_energy_score']; assert es['image_conditional']['mean'] < es['image_unconditional']['mean'] and es['cell_conditional']['mean'] < es['cell_unconditional']['mean']   # the primary (MC) score: location adds information on the synthetic field
    assert es['image_conditional']['mean'] < es['image_single']['mean'] and es['image_conditional_mc_error_mean'] < 0.1 * es['image_conditional']['mean'] and abs(es['image_conditional_s32_minus_s16']) < 3 * es['image_conditional_mc_error_mean'] + 1e-3   # MC error small; S = 16 and 32 agree within it
    assert R['es_image_conditional_recomputed_from_samples']['max_abs_difference_to_saved'] < 5e-3 and abs(R['rank0_share_recomputed'] - R['rank0_share_saved']) < 1e-9   # independent recomputation from the saved predictive samples
    cal = S['geography_calibration']['conditional']; assert abs(sum(cal['histogram']) - 1) < 1e-3 and cal['ensemble_size'] == 32 and cal['null_rank0'] == 1 / 33
    assert S['geography_density_diagnostics']['location_information']['mean'] > 0 and len(S['worst_reconstructed_rows']) == 20 and 'best_component' in S['geography_coverage_diagnostic'] and 'image_conditional' in S['geography_discrete_summary']


# ------------------------------------------------------------------------------------------------------------ Codex review 2026-10-14 corrections
def test_withheld_positions_do_not_reenter_through_adapter(data):
    """Correction 1: with the position mask propagated, perturbing the positions of withheld cells leaves every code unchanged (the frozen
    outputs are held fixed); perturbing visible cells still changes the codes; without propagation the leak is visible."""
    torch.manual_seed(0); model = build_model(SMALL_CFG, data, DEV).eval(); bn, b = batch_of(data, data.tr[:16]); mc, mp, mg, _ = sample_masks(b, 0.4, [0.0, 1.0, 0.0, 0.0], np.random.default_rng(1)); fo = data.frozen_forward(b, mc, mp, mg)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(2)); ci = b['cell_index'].clone(); ci[mp] = perm[b['cell_index']][mp]; pert = dict(b, cell_index=ci, pos=torch.stack([ci // 5, ci % 5], -1).float() / 4)
    with torch.no_grad(): o, op, leak = model(fo, b, mp), model(fo, pert, mp), model(fo, pert)
    assert torch.equal(o['scene'], op['scene']) and torch.equal(o['local'], op['local']) and torch.equal(o['part'], op['part'])
    assert not torch.equal(o['scene'], leak['scene'])   # the pre-review behaviour: positions re-entered
    vis = ~mp & b['e_cell']; ci2 = b['cell_index'].clone(); ci2[vis] = perm[b['cell_index']][vis]; pert2 = dict(b, cell_index=ci2, pos=torch.stack([ci2 // 5, ci2 % 5], -1).float() / 4)
    with torch.no_grad(): ov = model(fo, pert2, mp)
    assert not torch.equal(o['scene'], ov['scene'])
    # the synthetic frozen stand-in honours the masks itself (it must not certify mask semantics it ignores)
    fo2 = data.frozen_forward(pert, mc, mp, mg); assert torch.equal(fo['cells'], fo2['cells']) and torch.equal(fo['scene'], fo2['scene'])


def test_comparator_scale_cannot_touch_image_update(data):
    """Correction 3: disjoint optimiser groups and per-group clipping; scaling the comparator losses by 1000 leaves the image route's update bitwise equal."""
    def one_step(scale):
        torch.manual_seed(0); model = build_model(SMALL_CFG, data, DEV); opt, groups = make_optimizer(model, SMALL_CFG); cfg = dict(SMALL_CFG, loss_weights=dict(comparator_single=scale, comparator_uncond=scale))
        bn, _ = batch_of(data, data.tr[:16]); L, _, _ = step_batch(model, data, bn, DEV, cfg, np.random.default_rng(0), batch_gen(1, 0, 0, False), True); opt.zero_grad(); weighted_total(L, cfg).backward(); clip_groups(groups, 1.0); opt.step()
        return {n: p.detach().clone() for n, p in model.named_parameters()}
    a, b_ = one_step(1.0), one_step(1000.0)
    assert all(torch.equal(a[n], b_[n]) for n in a if not n.startswith('geo_')) and any(not torch.equal(a[n], b_[n]) for n in a if n.startswith('geo_single'))
    model = build_model(SMALL_CFG, data, DEV); g = model.parameter_groups(); assert sum(len(v) for v in g.values()) == len(list(model.parameters())) and all(len(v) for v in g.values())


def test_family_aggregation_is_per_family(data):
    torch.manual_seed(0); model = build_model(SMALL_CFG, data, DEV); bn, _ = batch_of(data, data.tr[:8]); L, _, _ = step_batch(model, data, bn, DEV, SMALL_CFG, np.random.default_rng(0), batch_gen(1, 0, 0, False), True)
    fv = family_values(L, SMALL_CFG); sg = [k for k in L if k.startswith('scene_geometry')]
    assert abs(float(fv['scene_geometry']) - float(sum(L[k] for k in sg) / len(sg))) < 1e-6 and abs(float(fv['geo']) - float(L['geo_nll'])) < 1e-6
    assert abs(float(weighted_total(L, dict(SMALL_CFG, loss_weights=dict(scene_geometry=0.0))) - weighted_total(L, SMALL_CFG)) + float(fv['scene_geometry'])) < 1e-5


def test_nearest_distinct_captures_count_once(fitted, data):
    """Correction 4: the nearest-location reference uses k nearest DISTINCT captures; the 40-view capture at L2 counts once."""
    model, _, cfg = fitted; bank = EV.bank_collect(model, data, data.tr, DEV, cfg, lambda m: None); q = rows_where(data, lambda x, p: np.linalg.norm(x - L2) < R2 and p == 'F')[:3]
    groups = EV.nearest_captures(data.all['coords'][q], data.all['capture'][q], bank, 8)
    for gs in groups:
        caps = [np.unique(bank['capture'][g]) for g in gs]; assert len(gs) == 8 and all(len(c) == 1 for c in caps) and len(np.unique(np.concatenate(caps))) == 8
        assert max(len(g) for g in gs) >= 40 and sum(len(g) for g in gs) > 8   # the heavy capture is one group with ALL its views
    P = EV.collect(model, data, q, DEV, cfg, bank, lambda m: None); assert (P['nearest_captures_used'] == 16).all() and (P['nearest_rows_used'] > 16).all() and (P['nearest_multi_view_captures'] >= 1).all()


def test_energy_score_mc_is_proper_variance_sensitive_and_stable():
    """R2-2: Monte Carlo energy score of a continuous law: sharp-at-target < diffuse < displaced; it SEES the variance (inflating sigma around the
    right centre raises it; around a wrong centre it changes too); the U-statistic estimate is stable as S grows and its two-half MC error is honest."""
    g = torch.Generator().manual_seed(0); B, D = 64, 1024; y = F.normalize(torch.randn(B, D, generator=g), dim=-1); far = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    draw = lambda c, s, S: c[:, None, :] + s * torch.randn(B, S, D, generator=g) / D ** 0.5
    es = lambda X: EV.energy_score_mc(X, y).mean()
    assert es(draw(y, 0.05, 32)) < es(draw(y, 0.5, 32)) < es(draw(far, 0.05, 32))
    assert es(draw(y, 0.05, 32)) < es(draw(y, 0.3, 32)) < es(draw(y, 1.0, 32))   # variance sensitivity at a correct centre
    assert abs(float(es(draw(far, 0.05, 32)) - es(draw(far, 0.5, 32)))) > 1e-3   # and at a wrong centre
    X = draw(y, 0.5, 256); e16, e32, e256 = EV.energy_score_mc(X[:, :16], y), EV.energy_score_mc(X[:, :32], y), EV.energy_score_mc(X, y)
    err = (EV.energy_score_mc(X[:, :16], y) - EV.energy_score_mc(X[:, 16:32], y)).abs() / 2 ** 0.5
    assert abs(float(e32.mean() - e256.mean())) < 3 * float(err.mean()) / 64 ** 0.5 + 1e-3 and float((e32 - e256).abs().mean()) <= 3 * float(err.mean()) + 1e-3
    # the discrete (weighted atoms) score is exact for a discrete law and rewards mass on the right atom
    w = torch.full((B, 8), 1 / 8); atoms = torch.cat([draw(y, 0.01, 1), draw(far, 0.01, 7)], 1); w2 = torch.tensor([[0.9] + [0.1 / 7] * 7] * B); assert EV.energy_score(atoms, w2, y).mean() < EV.energy_score(atoms, w, y).mean()


def test_ensemble_rank_calibration_null_at_real_sizes():
    """R2-1: the exchangeable leave-one-out rank is uniform under a correctly specified predictive at the production ensemble size S = 16 and the
    measurement dimensions 1, 64 and 1024 (2,000 independent queries each): the rank-0 share sits at its discrete null 1 / 17 within the
    binomial interval, the chi-square against uniform is unremarkable; an overconfident or misplaced ensemble puts nearly all mass at rank 0, an
    underdispersed observation at rank S. Ties are exercised explicitly."""
    g = torch.Generator().manual_seed(20261014); S, n = 16, 2000; p0 = 1 / (S + 1); se = (p0 * (1 - p0) / n) ** 0.5
    for D in (1, 64, 1024):
        a = torch.randn(n, S + 1, D, generator=g); rank, pit = EV.ensemble_rank(a[:, :S], a[:, S], g); cal = EV.rank_calibration(rank.numpy(), S)
        assert abs(cal['share_rank0'] - p0) < 3 * se, (D, cal['share_rank0']); assert cal['chi2_uniform'] < 2.5 * S, (D, cal['chi2_uniform']); assert 0.45 < cal['mean_rank_fraction'] < 0.55
        assert float(pit.min()) >= 0 and float(pit.max()) < 1 and abs(float(pit.mean()) - 0.5) < 0.03
    y = F.normalize(torch.randn(n, 1024, generator=g), dim=-1); far = F.normalize(torch.randn(n, 1024, generator=g), dim=-1)
    over = far[:, None, :] + 0.001 * torch.randn(n, S, 1024, generator=g); rank_o, _ = EV.ensemble_rank(over, y, g); assert float((rank_o == 0).float().mean()) > 0.99
    under = y[:, None, :] + 1.0 * torch.randn(n, S, 1024, generator=g) / 32; rank_u, _ = EV.ensemble_rank(under, y + 0.0 * y, g); assert float((rank_u == S).float().mean()) > 0.99   # the observation at the centre: nearer than every sample
    tied = torch.zeros(n, S + 1, 4); rank_t, pit_t = EV.ensemble_rank(tied[:, :S], tied[:, S], g); h = np.bincount(rank_t.numpy(), minlength=S + 1) / n; assert abs(h[0] - p0) < 3 * se and abs(float(pit_t.mean()) - 0.5) < 0.03   # all-ties: random break keeps uniformity


def test_measurement_space_identical_view_zero_error(fitted, data):
    """R2-4: the target, the teacher bank summary and the decoded predictive share one definition (unit cell vectors over the row's own seeded cells,
    mean without renormalisation): a bank member that IS the query has exactly zero point-predictive error, and row-seeded cells are reproducible."""
    model, _, cfg = fitted; rows = data.va[:6]; bank = EV.bank_collect(model, data, rows, DEV, cfg, lambda m: None); P = EV.collect(model, data, rows, DEV, cfg, None, lambda m: None)
    assert np.array_equal(bank['rows'], rows) and np.abs(bank['unit_mean'].astype(np.float32) - P['y_img'].astype(np.float32)).max() < 1e-3   # same cells, same definition (float16 storage)
    bn, b = batch_of(data, rows); top1, ok1 = EV.query_cells(rows, b['e_cell']); top2, ok2 = EV.query_cells(rows, b['e_cell']); assert torch.equal(top1, top2) and bool((ok1.sum(1) == b['e_cell'].sum(1)).all())   # reproducible; every exterior cell selected when N <= Q
    y = torch.from_numpy(P['y_img'].astype(np.float32)); assert float(EV.energy_score(y[:, None, :], torch.ones(len(rows), 1), y).max()) == 0.0


def test_refit_uses_clean_inference_codes_and_independent_heads(data, tmp_path):
    """R2-3: the density refit's codes are the clean inference route (no masks, exactly the evaluation / export codes); heads are optimised and
    clipped as separate groups; exact resume through the refit still holds (covered by test_interrupted_equals_uninterrupted)."""
    from biel_field.train import refit_codes
    torch.manual_seed(0); model = build_model(SMALL_CFG, data, DEV); bn, b = batch_of(data, data.tr[:16]); zr = refit_codes(model, data, b); model.eval()
    with torch.no_grad(): zi = model(data.frozen_forward(b), b)['scene']
    assert torch.equal(zr, zi) and model.training is False
    mc, mp, mg, _ = sample_masks(b, 0.4, [0.0, 1.0, 0.0, 0.0], np.random.default_rng(1)); perm = torch.randperm(N, generator=torch.Generator().manual_seed(2)); ci = b['cell_index'].clone(); ci[mp] = perm[b['cell_index']][mp]
    pert = dict(b, cell_index=ci, pos=torch.stack([ci // 5, ci % 5], -1).float() / 4); assert not torch.equal(refit_codes(model, data, pert), zr)   # clean codes legitimately depend on every position: nothing is withheld in inference
    def step(scale):
        torch.manual_seed(0); m = build_model(SMALL_CFG, data, DEV); g = {n: ps for n, ps in m.parameter_groups().items() if n != 'image'}; ro = torch.optim.Adam([dict(params=ps) for ps in g.values()], lr=1e-2); z = refit_codes(m, data, b); ex = data.extras(bn['rows']); x = torch.from_numpy(ex['coords'])
        loss = -m.geo.log_prob(z, x).mean() - m.geo_single.log_prob(z, x).mean() - scale * m.geo_uncond.log_prob(z, x).mean(); ro.zero_grad(); loss.backward(); clip_groups(g, 1.0); ro.step(); return {n: p.detach().clone() for n, p in m.named_parameters()}
    a, b_ = step(1.0), step(1000.0); assert all(torch.equal(a[n], b_[n]) for n in a if not n.startswith('geo_uncond')) and any(not torch.equal(a[n], b_[n]) for n in a if n.startswith('geo_uncond'))


def test_development_folds_are_capture_safe_and_regions_connected():
    part = synthetic_partition(n=600); tr = np.flatnonzero(part.split == 'train'); folds, rec = development_folds(part, tr, seed=1, n_folds=5, super_block_m=2000)
    assert set(folds) == {'territory', 'capture', 'region'} and all(len(v) == len(tr) for v in folds.values()) and all(rec[k]['captures_spanning_folds'] == 0 for k in ('territory', 'capture', 'region')) and sum(rec['territory']['rows_per_fold']) == len(tr)
    cap = part.source_capture_group.iloc[tr].astype(str).to_numpy(); assert pd.DataFrame(dict(c=cap, f=folds['territory'])).groupby('c').f.nunique().max() == 1
    e, n_ = part.camera_e.iloc[tr].to_numpy(), part.camera_n.iloc[tr].to_numpy(); r = folds['region']; assert set(r.tolist()) <= {0, 1, 2, 3} and all(((e[r == q] >= 2586652.75) == (q >= 2)).all() and ((n_[r == q] >= 1221366.125) == (q % 2 == 1)).all() for q in range(4))   # each region is one quadrant: connected
    folds2, rec2 = development_folds(part, tr, seed=1); assert np.array_equal(folds['territory'], folds2['territory']) and rec2['territory']['sha256'] == rec['territory']['sha256'] and 'NOT one connected region' in rec['territory']['kind']
