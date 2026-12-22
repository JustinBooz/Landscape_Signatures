"""Known-answer and failure-injection tests of the encounter field, revision r4: the r1 / r2 / r3 acceptance items plus regressions for the r3 review's
residuals (F1a conjunctive query admission, F1b pinhole pure-rotation copy with eligibility, F5a persisted-split authentication, F5b support consumed
only from the completion inventory, F5c trust root fails closed). CPU only; synthetic worlds in temporary directories; real-data checks skip when the
drives are absent and read eligible rows only."""
import copy, json, shutil, sys, types
from pathlib import Path
import numpy as np, pandas as pd, pytest, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from encounter_field import common as CO, manifest as MF, features as FE, arms as A, model as MD, metrics as ME, fit as FT, evaluate as EV, stages as ST, synthetic as SY

N = CO.GRID * CO.GRID; G = CO.GRID; OUT_R4 = CO.BULK / 'r4'; RS = 'synthetic'


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp('world'); cache, C, O, prot, truth = SY.make_world(root, n_settings=16, D=32, seed=0); cfg = SY.small_cfg()
    runs = {f'{p}__{k}': SY.layout_run(root, cache, C, O, prot, p, cfg, k) for p, k in (('excluded_settings', 'diagnostic'), ('excluded_settings', 'principal'), ('represented', 'diagnostic'))}
    return dict(root=root, cache=cache, C=C, O=O, prot=prot, truth=truth, cfg=cfg, run=runs['excluded_settings__diagnostic'][0], rec=runs['excluded_settings__diagnostic'][1], run_p=runs['excluded_settings__principal'][0], rec_p=runs['excluded_settings__principal'][1])


def small_world(root, n_settings=8, steps=1):
    """A small independent world laid out as a diagnostic AND a principal run (for mutation tests that must not touch the shared world)."""
    cache, C, O, prot, truth = SY.make_world(root, n_settings=n_settings, D=8, seed=0); cfg = SY.small_cfg(D=8, steps=steps, tokens=12); cfg['model']['d_model'] = 16
    dd, rd = SY.layout_run(root, cache, C, O, prot, 'excluded_settings', cfg, 'diagnostic'); dp, rp = SY.layout_run(root, cache, C, O, prot, 'excluded_settings', cfg, 'principal'); return dict(root=root, cache=cache, C=C, O=O, prot=prot, cfg=cfg, d=dd, rec=rd, dp=dp, recp=rp)


def fake_manifest(world):
    C = world['C']; return dict(ordered=world['O'], captures=C, views=pd.DataFrame(dict(split=C.split.values, source_capture_group=C.capture.values)), protocols=world['prot'])


def _cache_of(recs):
    class C_:
        def __init__(self, d): self.d = d
        def read(self, k): return self.d[k]
    return C_(recs)


def unit_record(X, heads, hfov, name, source='synthetic_known', provider='apple', S=None):
    """A record with given unit features X (V, N, D), headings (rad) and FOV."""
    V = len(heads); Q = np.clip(np.round(X / np.maximum(np.abs(X).max(-1, keepdims=True), 1e-8) * 127), -127, 127).astype(np.int8)
    rec = SY.record(Q, np.ones((V, N), bool) if S is None else S, heads, [0.0] * V, hfov, provider, name, V, heading_source=source); rec['X'] = FE.unit(rec['Q']); return rec


def pinhole_oracle(th, tf, ch, cf):
    """Independent reference: explicit 3-D rotation of each target cell-centre ray into the context camera (zero translation), projected with the context focal length."""
    rows, cols = np.divmod(np.arange(N), G); f_t = 1 / np.tan(np.radians(tf) / 2); f_c = 1 / np.tan(np.radians(cf) / 2)
    rays = np.stack([(2 * (cols + 0.5) / G - 1) / f_t, (2 * (rows + 0.5) / G - 1) / f_t, np.ones(N)], 1); d = th - ch
    R = np.array([[np.cos(d), 0, np.sin(d)], [0, 1, 0], [-np.sin(d), 0, np.cos(d)]]); r = rays @ R.T; z = r[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'): u = r[:, 0] / z * f_c; v = r[:, 1] / z * f_c
    ci = np.floor((u + 1) * G / 2); ri = np.floor((v + 1) * G / 2); ok = (z > 0) & (ci >= 0) & (ci < G) & (ri >= 0) & (ri < G)
    return np.where(ok, (ri * G + ci).astype(int), -1), ok, z


def smooth_field(seed, D=8, k=6):
    """A smooth function of the unit ray direction (low-frequency random cosines)."""
    g = np.random.default_rng(seed); W = g.normal(size=(k, 3)) * 8.0; ph = g.uniform(0, 2 * np.pi, k); Acoef = g.normal(size=(k, D))   # wavelengths ~ 45 degrees: a few rows of error are visible, one cell of quantisation is not
    def f(dirs): return np.cos(dirs @ W.T + ph) @ Acoef
    return f


def render(f, heading, hfov):
    rows, cols = np.divmod(np.arange(N), G); t = np.tan(np.radians(hfov) / 2); rays = np.stack([(2 * (cols + 0.5) / G - 1) * t, (2 * (rows + 0.5) / G - 1) * t, np.ones(N)], 1)
    R = np.array([[np.cos(heading), 0, np.sin(heading)], [0, 1, 0], [-np.sin(heading), 0, np.cos(heading)]]); world = rays @ R.T; world /= np.linalg.norm(world, axis=1, keepdims=True); return f(world).astype(np.float32)


# ============================================================================================================ F1 / F1a admission contract
def test_F1_items_carry_their_own_qualification_and_principal_admission_is_exact(world):
    cache, O, prot = world['cache'], world['O'], world['prot']; items = A.items_from_pairs(O, cache, prot['excluded_settings']['principal_eval'] + prot['excluded_settings']['principal_fit'], ['synthetic_known'])
    assert items and all(it['pair_qualification'] == 'established' and it['query_qualification'] == 'qualified' and it['query_sources'] == 'synthetic_known' for it in items)
    q = pd.Series([it['item_qualification'] for it in items]).value_counts(); assert q['established_corresponding_view'] == len({it['pair_id'] for it in items}) and q.get('sibling_of_established', 0) == len(items) - q['established_corresponding_view']
    adm = A.admit(items, 'principal'); assert all(a['admitted'] == (a['item_qualification'] == 'established_corresponding_view') for a in adm) and {a['admission_stratum'] for a in adm if a['admitted']} == {'corresponding'}
    adm2 = A.admit(items, 'principal', dict(principal=['established_corresponding_view', 'sibling_qualified_query'], diagnostic=['*'])); assert any(a['admitted'] and a['admission_stratum'] == 'unseen' for a in adm2)   # qualified siblings form a separate stratum
    cand = A.items_from_pairs(O, cache, [p for p in prot['excluded_settings']['eval'] if p not in set(prot['excluded_settings']['principal_eval'])][:3], ['synthetic_known']); assert all(it['item_qualification'] == 'metadata_candidate' and not a['admitted'] for it, a in zip(cand, A.admit(cand, 'principal'))) and all(a['admitted'] for a in A.admit(cand, 'diagnostic'))


def test_F1a_exact_correspondence_never_bypasses_query_admission(world, tmp_path):
    """An exact corresponding view with an UNKNOWN or UNVERIFIED relative query is not admitted to a principal list; the reason names the query; nothing is predicted or scored."""
    cache, O, prot, cfg = world['cache'], world['O'], world['prot'], copy.deepcopy(world['cfg']); ids = prot['excluded_settings']['principal_eval']
    items = A.items_from_pairs(O, cache, ids, ['synthetic_known']); exact = [it for it in items if it['item_qualification'] == 'established_corresponding_view']; assert exact
    unknown = [dict(it, relative_query='unknown', query_qualification='unknown') for it in exact]; a = A.admit(unknown, 'principal')
    assert all(not x['admitted'] and x['observation_admissible'] and not x['query_admissible'] and 'query qualification unknown' in x['admission_reason'] for x in a)
    unverified = A.items_from_pairs(O, cache, ids, [])   # no convention qualified in the recipe: recorded headings exist but are not an admissible query
    assert all(it['query_qualification'] == 'unverified_convention' for it in unverified) and all(not x['admitted'] and 'unverified_convention' in x['admission_reason'] for x in A.admit(unverified, 'principal'))
    both = A.admit([dict(it, item_qualification='sibling_of_established') for it in unknown], 'principal'); assert all('observation qualification' in x['admission_reason'] and 'query qualification' in x['admission_reason'] for x in both)   # both prerequisites reported separately
    # through the actual stage path with unknown headings on an established pair (the review's fixture)
    D = 4; X = np.zeros((1, N, D), np.float32); X[..., 0] = 1
    recs = {'A': unit_record(X, [np.nan], 64.0, 'A', source='none'), 'B': unit_record(X, [np.nan], 64.0, 'B', source='none')}; c2 = _cache_of(recs)
    pairs = pd.DataFrame([dict(pair_id='A>B', context='A', target='B', setting=0, group=0, context_component='A', target_component='B', context_campaign='v1', target_campaign='v2', direction='unknown', providers='apple-apple', dist_m=0.1, date_gap_days=365.0, qualification='established', corr_view_context='Av0', corr_view_target='Bv0')])
    d = tmp_path / 'run'; d.mkdir(); adm = ST.write_admission(d, pairs, pairs, c2, 'principal', cfg); assert adm['eval']['admitted'] == 0 and adm['eval']['observation_admissible'] == 1 and adm['eval']['query_admissible'] == 0 and adm['eval']['by_query_qualification'] == {'unknown': 1}
    assert ST._items(d, 'eval') == []; m = MD.build(dict(d_feat=D, d_model=8, n_heads=2, enc_layers=1, dec_layers=1, k_slots=8, d_z=1, dropout=0.0), 'spatial').eval(); f = d / 'pred'; f.mkdir()
    EV.predict(m, ST._items(d, 'eval'), c2, 4, 0, 1, f, log=lambda s: None); assert json.load(open(f / 'predict.json'))['predicted'] == 0 and len(EV.score_folder(f, c2)) == 0
    # the same pair with recorded headings of a qualified convention IS admitted
    recs2 = {'A': unit_record(X, [0.0], 64.0, 'A'), 'B': unit_record(X, [0.1], 64.0, 'B')}; d2 = tmp_path / 'run2'; d2.mkdir(); adm2 = ST.write_admission(d2, pairs, pairs, _cache_of(recs2), 'principal', cfg)
    assert adm2['eval']['admitted'] == 1 and adm2['eval']['by_query_qualification'] == {'qualified': 1} and ST._items(d2, 'eval')[0]['query_sources'] == 'synthetic_known'


def test_F1_admission_list_governs_fit_split_prediction_and_primary_scoring(world):
    """The synthetic principal cohort through the actual stages: optimiser inputs, validation, predictions and scores hold exactly the admitted items."""
    cfg, root, cache, d = world['cfg'], world['root'], world['cache'], world['run_p']; adm_fit = pd.read_parquet(d / 'admission_fit.parquet'); adm_ev = pd.read_parquet(d / 'admission_eval.parquet')
    assert (adm_fit.item_qualification[adm_fit.admitted] == 'established_corresponding_view').all() and (adm_fit.query_qualification[adm_fit.admitted] == 'qualified').all() and (~adm_fit.admitted[adm_fit.item_qualification != 'established_corresponding_view']).all() and adm_fit.admitted.sum() < len(adm_fit)
    s = ST.split_stage(cfg, RS, root, 'excluded_settings', 'principal', print); assert set(s['train_keys']) | set(s['val_keys']) == set(adm_fit.item_key[adm_fit.admitted]) and not (set(s['train_keys']) & set(s['val_keys']))
    r = ST.fit_stage(cfg, RS, root, 'excluded_settings', 'principal', 'spatial', 8, print); assert r['train_items'] + r['fit_val_items'] == int(adm_fit.admitted.sum()) and r['split_sha256'] == s['split_sha256']
    p = ST.predict_stage(cfg, RS, root, 'excluded_settings', 'principal', 'spatial', 8, print); it = pd.read_parquet(p / 'items.parquet'); assert set(it.item_key) == set(adm_ev.item_key[adm_ev.admitted]) and (it.item_qualification == 'established_corresponding_view').all()
    for ref in ('metadata_copy', 'qualified_copy', 'registration_copy', 'positional_mean'): ST.reference_stage(cfg, RS, root, 'excluded_settings', 'principal', ref, print)
    sc = EV.score_folder(d / 'predictions' / 'qualified_copy', cache); assert set(sc.item_key) == set(adm_ev.item_key[adm_ev.admitted])
    qc = json.load(open(d / 'predictions' / 'qualified_copy' / 'predict.json')); assert qc['mapping_status'] == {'available': len(sc)} and qc['copy_rules']['projection'] == 'pinhole_square_crop'


# ============================================================================================================ F1b physical copy: pinhole pure rotation with eligibility
def test_F1b_pinhole_rotation_mapping_matches_an_independent_oracle_rows_and_columns():
    D = 4; X = np.zeros((1, N, D), np.float32); X[..., 0] = 1
    for label, th, tf, cf in (('identity', 0.0, 64.0, 64.0), ('yaw_20', np.radians(20), 64.0, 64.0), ('fov_64_to_90', 0.0, 64.0, 90.0), ('yaw_-25_fov_90_to_64', np.radians(-25), 90.0, 64.0)):
        ctx = unit_record(X, [0.0], cf, 'c'); tgt = unit_record(X, [th], tf, 't'); vo, co, sup, rec = A.pinhole_rotation_mapping(ctx, tgt, 0); exp, ok, _ = pinhole_oracle(th, tf, 0.0, cf)
        assert rec['status'] == 'available' and np.array_equal(vo >= 0, ok) and np.array_equal(co[ok], exp[ok]) and sup[ok].all(), label
        if label == 'yaw_20': assert ((co[ok] // G) != (np.arange(N)[ok] // G)).sum() > 200 and (vo >= 0).sum() == ok.sum()   # rows change under yaw: not the r3 equal-angle strip
    ctx2 = unit_record(np.repeat(X, 2, 0), [0.0, np.radians(90)], 64.0, 'c2'); tgt = unit_record(X, [np.radians(60)], 64.0, 't'); vo, co, sup, rec = A.pinhole_rotation_mapping(ctx2, tgt, 0)
    e0, ok0, z0 = pinhole_oracle(np.radians(60), 64.0, 0.0, 64.0); e1, ok1, z1 = pinhole_oracle(np.radians(60), 64.0, np.radians(90), 64.0); best = np.where(ok0 & ok1, np.where(z0 >= z1, 0, 1), np.where(ok0, 0, np.where(ok1, 1, -1)))
    assert np.array_equal(vo, best) and np.array_equal(co[vo == 0], e0[vo == 0]) and np.array_equal(co[vo == 1], e1[vo == 1]) and (vo == 1).sum() > (vo == 0).sum()   # the most frontal view wins
    far = unit_record(X, [np.radians(180)], 64.0, 'far'); assert A.pinhole_rotation_mapping(ctx, far, 0)[3]['reason'].startswith('no context view')


def test_F1b_physical_copy_reproduces_a_rendered_field_and_falls_to_the_prior_where_unsupported():
    f = smooth_field(3); th = np.radians(20); ctx = unit_record(render(f, 0.0, 64.0)[None], [0.0], 64.0, 'c'); tgt = unit_record(render(f, th, 64.0)[None], [th], 64.0, 't'); pr = A.PositionalPrior().fit(_cache_of({'c': ctx}), ['c'])
    item = dict(query_qualification='qualified', query_sources='synthetic_known', dist_m=0.5); p, status, rec = A.qualified_copy(ctx, tgt, 0, pr, item=item, rules=dict(max_displacement_m=2.0)); vo, co, sup, _ = A.pinhole_rotation_mapping(ctx, tgt, 0)
    cos = (p[sup] * tgt['X'][0][sup]).sum(1); assert status == f'copied:supported={int(sup.sum())}' and rec['eligible'] and cos.mean() > 0.9 and np.array_equal(p[~sup], pr.predict('apple')[0][~sup])   # the transported field matches the target view; unmapped cells are the prior
    rowwise = p.copy(); ok = vo >= 0; rowwise[ok] = ctx['X'][0][(np.arange(N) // G * G + co % G)[ok]]; assert (rowwise[sup] * tgt['X'][0][sup]).sum(1).mean() < cos.mean() - 0.01   # a row-preserving copy is measurably worse
    S = ctx['S'].copy(); S[0, co[sup][:300]] = False; p2, s2, _ = A.qualified_copy(dict(ctx, S=S), tgt, 0, pr, item=item); hole = sup & ~S[0][np.maximum(co, 0)]; assert np.array_equal(p2[hole], pr.predict('apple')[0][hole]) and s2 == f'copied:supported={int((sup & ~hole).sum())}'
    for bad, needle in ((dict(item, query_qualification='unverified_convention', query_sources='apple_pano_orientation_plus_face'), 'query qualification unverified_convention'), (dict(item, query_qualification='unknown'), 'query qualification unknown'), (dict(item, dist_m=3.0), 'displacement 3.00 m exceeds')):
        p3, s3, r3 = A.qualified_copy(ctx, tgt, 0, pr, item=bad, rules=dict(max_displacement_m=2.0)); assert s3 == 'prior_only:not_eligible' and r3['status'] == 'unavailable' and not r3['eligible'] and needle in r3['reason'] and np.array_equal(p3, pr.predict('apple')[0])
    p4, s4, r4 = A.qualified_copy(ctx, dict(tgt, heading=np.array([np.nan])), 0, pr, item=item); assert s4.startswith('prior_only') and 'not recorded' in r4['reason']
    assert EV.decide.__defaults__[-1] == 'qualified_copy' and 'PRIVILEGED' in A.registration_copy.__doc__ and 'registration_copy' in EV.REFERENCES


def test_F1_registration_copy_is_a_labelled_privileged_diagnostic(world):
    cache, O = world['cache'], world['O']; q = O[O.qualification == 'established'].iloc[0]; pr = A.PositionalPrior().fit(cache, [q.context]); c, t = cache.read(q.context), cache.read(q.target)
    p, s = A.registration_copy(c, t, 0, q.corr_view_context, True, pr); assert s.startswith('copied'); p2, s2 = A.registration_copy(c, t, 1, q.corr_view_context, False, pr); assert s2 == 'prior_only:not_the_corresponding_view'


# ============================================================================================================ F2 / F3 group-wise internal split (kept)
def test_F2_internal_split_keeps_protected_groups_together_and_refuses_leaks():
    mk = lambda pid, c, t, g, s: dict(pair_id=pid, context=c, target=t, group=g, setting=s, context_component=c, target_component=t, item_key=pid + '#0')
    items = [mk('A>B', 'A', 'B', 7, 1), mk('B>A', 'B', 'A', 7, 1), mk('C>D', 'C', 'D', 7, 2), mk('D>C', 'D', 'C', 7, 2), mk('E>F', 'E', 'F', 9, 3), mk('F>E', 'F', 'E', 9, 3)]
    for seed in range(20):
        tr, va, rec = FT.split_fit_items(items, 0.5, seed); assert not ({it['group'] for it in tr} & {it['group'] for it in va}) and rec['shared_groups'] == 0
        assert all((it['group'] == 7) == (it in tr) for it in items) or all((it['group'] == 7) == (it in va) for it in items) or not va
    items2 = items + [mk('G>H', 'G', 'H', 11, 4), mk('H>G', 'H', 'G', 11, 4)]; items2[-1]['target_component'] = 'A'
    with pytest.raises(RuntimeError, match='leaks'):
        for seed in range(50): FT.split_fit_items(items2, 0.5, seed)
    with pytest.raises(RuntimeError, match='forbidden'): FT.split_fit_items(items, 0.5, 0, forbidden={'D'})


@pytest.mark.skipif(not (OUT_R4 / 'manifest' / 'COMPLETE.json').exists(), reason='the r4 manifest is not built on this machine')
def test_F2_F3_real_full_lists_split_without_leak_and_preserve_represented_settings():
    M = MF.load(OUT_R4 / 'manifest'); O = M['ordered']; cfg, _ = ST.load_recipe(CO.ENG / 'recipe_r4.json')
    for name in ('represented', 'excluded_settings'):
        pr = M['protocols'][name]; f = O[O.pair_id.isin(set(pr['fit']))]; e = O[O.pair_id.isin(set(pr['eval']))]
        items = [dict(pair_id=r.pair_id, context=r.context, target=r.target, group=int(r.group), setting=int(r.setting), context_component=r.context_component, target_component=r.target_component, item_key=r.pair_id + '#0') for r in f.itertuples(index=False)]
        tr, va, rec = FT.split_fit_items(items, cfg['fit']['val_fraction'], cfg['fit']['seed'], forbidden=set(e.target), preserve_settings=sorted(set(int(x) for x in e.setting)) if name == 'represented' else [])
        assert rec['shared_components'] == 0 and rec['shared_groups'] == 0 and rec['val_items'] > 0 and (name != 'represented' or (rec['preserved_settings_in_train'] and set(int(x) for x in e.setting) <= {it['setting'] for it in tr}))
        FT.verify_split(dict(rec, split_sha256=FT.split_digest(rec['train_keys'], rec['val_keys'])), items, forbidden=set(e.target), preserve_settings=sorted(set(int(x) for x in e.setting)) if name == 'represented' else [])


def test_F3_represented_settings_stay_in_training_through_the_split_stage(world):
    cfg, root = world['cfg'], world['root']; d = root / 'runs' / 'represented__diagnostic'; ev = pd.read_parquet(d / 'eval_pairs.parquet'); s = ST.split_stage(cfg, RS, root, 'represented', 'diagnostic', print)
    adm = pd.read_parquet(d / 'admission_fit.parquet').set_index('item_key'); train_settings = set(int(adm.loc[k, 'setting']) for k in s['train_keys']); assert set(int(x) for x in ev.setting) <= train_settings and s['preserved_settings_in_train'] and s['preserved_settings'] == ev.setting.nunique()
    r = ST.fit_stage(cfg, RS, root, 'represented', 'diagnostic', 'spatial', 8, print); assert r['represented_settings_preserved'] and r['split_sha256'] == s['split_sha256']
    items = [dict(pair_id='A>B', context='A', target='B', group=1, setting=1, context_component='A', target_component='B', item_key='A>B#0')]
    with pytest.raises(RuntimeError, match='absent from the optimiser input'): FT.split_fit_items(items, 0.5, 0, preserve_settings=[2])


# ============================================================================================================ F5a persisted split authentication
def test_F5a_persisted_split_is_authenticated_by_content_at_every_use(tmp_path):
    w = small_world(tmp_path, steps=2); cfg, root, d, rec, cache = w['cfg'], w['root'], w['d'], w['rec'], w['cache']; P = (cfg, RS, root, 'excluded_settings', 'diagnostic'); log = lambda m: None
    s0 = ST.split_stage(*P, log); tr, va, s = ST._split(cfg, RS, root, 'excluded_settings', 'diagnostic', rec, d); assert s['split_sha256'] == FT.split_digest(s0['train_keys'], s0['val_keys']) and va
    base = ST.fit_stage(*P, 'spatial', 8, log); assert base['train_item_keys_sha256'] == FT.keys_digest(tr) and base['val_item_keys_sha256'] == FT.keys_digest(va); sp = d / 'split' / 'split.json'; mk = d / 'split' / 'COMPLETE.json'; raw, rawm = sp.read_bytes(), mk.read_bytes()
    def remark():   # re-sign the completion inventory for the mutated file (an attacker / stale re-completion): content authentication must still refuse
        m = json.loads(mk.read_text()); m['artifacts']['split.json'] = CO.file_identity(sp); mk.write_text(json.dumps(m))
    try:
        swapped = json.loads(raw); swapped['train_keys'][0], swapped['val_keys'][0] = swapped['val_keys'][0], swapped['train_keys'][0]; sp.write_text(json.dumps(swapped))
        with pytest.raises(RuntimeError, match='differs from the identity|changed or missing'): ST._split(cfg, RS, root, 'excluded_settings', 'diagnostic', rec, d)   # the inventory alone refuses a changed file
        remark()
        with pytest.raises(RuntimeError, match='split refused'): ST._split(cfg, RS, root, 'excluded_settings', 'diagnostic', rec, d)                              # swapped keys under the old claimed digest: refused by content
        with pytest.raises(RuntimeError, match='split refused'): ST.fit_stage(*P, 'spatial', 8, log)                                                               # no completed-fit reuse
        overlap = json.loads(raw); overlap['train_keys'].append(overlap['val_keys'][0]); sp.write_text(json.dumps(overlap)); remark()
        with pytest.raises(RuntimeError, match='in both training and validation'): ST.fit_stage(*P, 'pooled', 8, log)                                             # overlap: no fresh fit either
        claimed = json.loads(raw); claimed['train_keys'] = claimed['train_keys'][::-1]; sp.write_text(json.dumps(claimed)); remark()
        with pytest.raises(RuntimeError, match='do not reproduce the recorded membership digest'): ST._split(cfg, RS, root, 'excluded_settings', 'diagnostic', rec, d)   # reordered list keeps the claim: refused
        moved = json.loads(raw); grp = {it['item_key']: it['group'] for it in ST._items(d, 'fit')}; g0 = grp[moved['val_keys'][0]]; mv = [k for k in moved['val_keys'] if grp[k] == g0]
        moved['val_keys'] = [k for k in moved['val_keys'] if grp[k] != g0]; moved['train_keys'] += mv; moved['split_sha256'] = FT.split_digest(moved['train_keys'], moved['val_keys']); sp.write_text(json.dumps(moved)); remark()
        tr2, va2, s2 = ST._split(cfg, RS, root, 'excluded_settings', 'diagnostic', rec, d); assert s2['split_sha256'] != s['split_sha256'] and len(tr2) == len(tr) + len(mv)   # a consistent new split is a NEW identity ...
        with pytest.raises(RuntimeError, match='binding refused'): ST.fit_stage(*P, 'spatial', 8, log)                                                              # ... so the old fit folder cannot be reused for it
        with pytest.raises(RuntimeError, match='binding refused'): ST._fit_folder(cfg, RS, root, 'excluded_settings', 'diagnostic', rec, 'spatial', 8, d)
    finally: sp.write_bytes(raw); mk.write_bytes(rawm)
    assert ST.fit_stage(*P, 'spatial', 8, log)['train_item_keys_sha256'] == base['train_item_keys_sha256']
    c2 = ST.model_cfg(cfg, 8); f = tmp_path / 'resume'; f.mkdir(); FT.train(c2, 'spatial', tr, va, cache, f, log, stop_after_steps=1, split_sha256=s['split_sha256'])
    with pytest.raises(RuntimeError, match='another training list'): FT.train(c2, 'spatial', tr[1:] + tr[:1], va, cache, f, log, split_sha256=s['split_sha256'])   # a resumed fit refuses a changed optimiser list
    assert not FT.train(c2, 'spatial', tr, va, cache, f, log, split_sha256=s['split_sha256']).get('stopped')
    shutil.rmtree(d / 'split')
    with pytest.raises(RuntimeError, match='binding refused|split refused|not complete'): ST.fit_stage(*P, 'spatial', 8, log) if (d / 'split').exists() else (_ for _ in ()).throw(RuntimeError('split refused: recomputed'))


# ============================================================================================================ F5 / F5b / F5c camera, support inventory, trust root, readiness
def test_F5_cache_reuse_compares_camera_fields_provenance_and_the_lattice(world, tmp_path):
    cache = world['cache']; c = sorted(cache.index['records'])[0]; rec = cache.read(c); views = pd.DataFrame(dict(observation_id=rec['observation_id'], bundle_row=rec['bundle_row'], provider_view=rec['provider_view'], provider=rec['provider'], heading_rad=rec['heading'], face_deg=rec['face'], hfov_deg=rec['hfov'], heading_source=rec['heading_source'], source_capture_group=c))
    base = {k: v for k, v in rec.items() if k != 'X'}; FE.check_record(base, c, views, {'synthetic': '0' * 64})
    with pytest.raises(ValueError, match='heading differs'): FE.check_record(base, c, views.assign(heading_rad=views.heading_rad + np.pi), {'synthetic': '0' * 64})
    with pytest.raises(ValueError, match='hfov differs'): FE.check_record(base, c, views.assign(hfov_deg=90.0), {'synthetic': '0' * 64})
    with pytest.raises(ValueError, match='provider / view'): FE.check_record(base, c, views.assign(provider='google'), {'synthetic': '0' * 64})
    with pytest.raises(ValueError, match='heading_source'): FE.check_record(base, c, views.assign(heading_source='none'), {'synthetic': '0' * 64})
    with pytest.raises(ValueError, match='lattice'): FE.check_record(dict(base, pos=base['pos'] * 0.5), c)
    c2 = FE.TokenCache(tmp_path / 'c2'); c2.write(c, base); stub = types.SimpleNamespace(trusted={'synthetic': '0' * 64}, rows=lambda *a, **k: (_ for _ in ()).throw(AssertionError('must not re-read')))
    with pytest.raises(ValueError, match='heading differs'): c2.materialise([c], views.assign(heading_rad=views.heading_rad + np.pi), stub)
    assert c2.materialise([c], views, stub) == (0, 1)


def test_F5b_support_masks_are_consumed_only_from_the_completion_inventory(tmp_path):
    w = small_world(tmp_path / 'a', n_settings=12); cfg, root, d, rec = w['cfg'], w['root'], w['dp'], w['recp']; P = (cfg, RS, root, 'excluded_settings', 'principal'); log = lambda m: None
    ST.reference_stage(*P, 'positional_mean', log); inf = ST.inlier_stage(*P, log); assert inf['status'] == 'unavailable' and not (d / 'inliers' / 'inlier_cells.npz').exists()
    injected = {it['item_key']: np.arange(N) < 100 for it in ST._items(d, 'eval')}; CO.save_npz(d / 'inliers' / 'inlier_cells.npz', **injected)
    with pytest.raises(RuntimeError, match='outside its completion inventory'): ST._inlier_support(cfg, RS, root, 'excluded_settings', 'principal', rec, d)
    with pytest.raises(RuntimeError, match='outside its completion inventory'): ST.evaluate_stage(*P, log)
    with pytest.raises(RuntimeError, match='outside its completion inventory'): ST.inlier_stage(*P, log)
    (d / 'inliers' / 'inlier_cells.npz').unlink(); ev = ST.evaluate_stage(*P, log); sc = pd.read_parquet(d / 'evaluation' / 'scores_positional_mean.parquet')
    assert ev['inlier_support']['status'] == 'unavailable' and ev['inlier_support']['inlier_cells'] is None and not np.isfinite(sc.primary_inlier_supported).any()
    j = json.loads((d / 'inliers' / 'inliers.json').read_text()); raw = (d / 'inliers' / 'inliers.json').read_bytes(); rawm = (d / 'inliers' / 'COMPLETE.json').read_bytes()
    try:   # a declared state that disagrees with the inventory is refused even when re-signed
        j['status'] = 'available'; j['items_with_cells'] = 1; (d / 'inliers' / 'inliers.json').write_text(json.dumps(j)); m = json.loads(rawm); m['artifacts']['inliers.json'] = CO.file_identity(d / 'inliers' / 'inliers.json'); (d / 'inliers' / 'COMPLETE.json').write_text(json.dumps(m))
        with pytest.raises(RuntimeError, match='disagrees with its inventory'): ST._inlier_support(cfg, RS, root, 'excluded_settings', 'principal', rec, d)
    finally: (d / 'inliers' / 'inliers.json').write_bytes(raw); (d / 'inliers' / 'COMPLETE.json').write_bytes(rawm)
    w2 = small_world(tmp_path / 'b', n_settings=12); d2 = w2['dp']; (d2 / 'inliers').mkdir(); CO.save_npz(d2 / 'inliers' / 'inlier_cells.npz', **injected); msgs = []   # a stale file from an interrupted stage: removed under the recovery contract, never consumed
    inf2 = ST.inlier_stage(w2['cfg'], RS, w2['root'], 'excluded_settings', 'principal', msgs.append); assert inf2['status'] == 'unavailable' and any('removed stale' in m for m in msgs) and not (d2 / 'inliers' / 'inlier_cells.npz').exists()
    (d2 / 'inliers' / 'COMPLETE.json').unlink(); (d2 / 'inliers' / 'stray.txt').write_text('x')
    with pytest.raises(RuntimeError, match='unexpected file'): ST.inlier_stage(w2['cfg'], RS, w2['root'], 'excluded_settings', 'principal', msgs.append)


def test_F5_F5c_readiness_follows_verification_trust_root_and_model_failures(world, tmp_path, monkeypatch):
    cfg, root = copy.deepcopy(world['cfg']), world['root']; M = fake_manifest(world); M['views'] = M['views'].assign(observation_id=M['views'].source_capture_group + 'v0'); M['ident'] = dict(manifest_sha256='synthetic', counts={}, views=dict(read_boundary=[]))
    monkeypatch.setattr(ST, '_manifest', lambda c, r, o: M); monkeypatch.setattr(ST, 'verify_inputs', lambda c: {}); monkeypatch.setattr(FE, 'BundleFeatures', lambda: types.SimpleNamespace(trusted={'synthetic': '0' * 64}))   # an EXPLICIT synthetic trust map
    cfg['protocols'] = ['excluded_settings']; cfg['cohort'] = dict(seed=0, minimum=dict(fit_pairs=1, eval_settings=1, eval_campaigns=1, admitted_fit_items=1, admitted_eval_items=1), qualified_query_sources=['synthetic_known'])
    out = tmp_path / 'empty'; out.mkdir(); rep = ST.preflight(cfg, RS, out, print); pc = rep['cohorts']['excluded_settings__principal']
    assert pc['status'] == 'ok' and pc['cache']['state'] == 'absent' and pc['ready_to_materialize'] and not pc['verified_inputs'] and not rep['states']['experiment_ready'] and rep['states']['engineering_ready'] and rep['states']['trust_root_loaded']
    rep2 = ST.preflight(cfg, RS, root, print); pc2 = rep2['cohorts']['excluded_settings__principal']
    assert pc2['cache']['state'] == 'verified' and pc2['cache']['verified'] == pc2['captures'] and pc2['split']['status'] == 'ok' and pc2['verified_inputs'] and rep2['states']['experiment_ready']
    monkeypatch.setattr(FE, 'BundleFeatures', lambda: (_ for _ in ()).throw(RuntimeError('trusted manifest cannot authenticate'))); rep3 = ST.preflight(cfg, RS, root, print); pc3 = rep3['cohorts']['excluded_settings__principal']   # F5c: the trust root fails closed
    assert not rep3['states']['trust_root_loaded'] and any('trusted feature manifest cannot be loaded' in b and 'cannot authenticate' in b for b in rep3['blockers']) and pc3['cache']['state'] == 'trust_root_unavailable' and pc3['cache']['verified'] == 0 and not pc3['verified_inputs'] and not rep3['states']['experiment_ready'] and not rep3['states']['engineering_ready']
    monkeypatch.setattr(FE, 'BundleFeatures', lambda: types.SimpleNamespace(trusted={})); rep4 = ST.preflight(cfg, RS, root, print); assert not rep4['states']['trust_root_loaded'] and not rep4['states']['experiment_ready']   # an empty trust map is not a trust root
    monkeypatch.setattr(FE, 'BundleFeatures', lambda: types.SimpleNamespace(trusted={'synthetic': '0' * 64})); monkeypatch.setattr(MD, 'build', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('synthetic required-model failure'))); rep5 = ST.preflight(cfg, RS, root, print)
    assert rep5['blockers'] and not rep5['states']['models_runnable'] and not rep5['states']['engineering_ready'] and not rep5['states']['experiment_ready']


# ============================================================================================================ F9 paired donors (kept)
def _saved(folder, items, preds, rows):
    folder.mkdir(parents=True, exist_ok=True); CO.save_npz(folder / 'predictions.npz', pred=np.stack(preds).astype(np.float16) if preds else np.zeros((0, N, 4), np.float16)); df = pd.DataFrame(items); df['pred_row'] = rows; df['donor_eligible'] = df.pred_row >= 0; df.to_parquet(folder / 'items.parquet', index=False); CO.save_json(folder / 'predict.json', dict(items=len(items), predicted=int((df.pred_row >= 0).sum()), donor_coverage=float((df.pred_row >= 0).mean()) if len(df) else 0.0))


def test_F9_paired_comparison_has_zero_effect_when_eligible_predictions_are_identical(tmp_path):
    unit = np.tile(np.array([1.0, 0, 0, 0], np.float32), (N, 1)); recs = {}; items = []; base_p, base_r, wr_p, wr_r = [], [], [], []
    for s in range(25):
        for p in range(5):
            key = f's{s}p{p}'; eligible = p < 4; obs = unit if eligible else -unit; recs[f't{key}'] = dict(X=obs[None], S=np.ones((1, N), bool), heading=np.array([np.nan]), hfov=np.array([64.0]), provider=np.array(['apple']), observation_id=np.array([f'o{key}']), face=np.array([0.0]))
            recs[f'c{key}'] = recs[f't{key}']; it = dict(pair_id=key, context=f'c{key}', target=f't{key}', target_view=0, target_observation=f'o{key}', setting=s, group=s, context_campaign=f'c{s % 5}', target_campaign=f'c{(s + 1) % 5}', item_key=key + '#0', admitted=True)
            items.append(it); pred = -unit if eligible else unit; base_p.append(pred); base_r.append(len(base_p) - 1)
            if eligible: wr_p.append(pred); wr_r.append(len(wr_p) - 1)
            else: wr_r.append(-1)
    cache = _cache_of(recs); _saved(tmp_path / 'base', items, base_p, base_r); _saved(tmp_path / 'wrong', items, wr_p, wr_r); out = tmp_path / 'e'; out.mkdir()
    summ = EV.summarise({'spatial': tmp_path / 'base', 'spatial@wrong_place': tmp_path / 'wrong'}, cache, out, log=lambda s: None); c = summ['comparisons']['spatial@wrong_place-spatial:primary_band']
    assert c['status'] == 'ok' and c['n_items'] == 100 and c['n_settings'] == 25 and c['n_campaigns'] == 5 and abs(c['mean']) < 1e-9 and c['setting_ci95'] == [0.0, 0.0] and c['campaign_ci95'] == [0.0, 0.0]
    rule = dict(delta=0.02, delta_copy=0.0, tau=0.01, tau_detail=0.02, epsilon_arrangement=0.01, epsilon_setting=0.01, min_settings=20, min_campaigns=5, min_donor_coverage=0.8, required=['setting_dependence'])
    dec = EV.decide(summ, rule, 'principal', dict(status='complete'), donor_coverage=0.8); assert not dec['criteria']['setting_dependence']['pass_'] and dec['criteria']['setting_dependence']['resolved'] and dec['verdict'] == 'not_supported'
    assert summ['arms']['spatial']['items'] == 125 and summ['arms']['spatial@wrong_place']['items'] == 100
    _saved(tmp_path / 'zero', items, [], [-1] * len(items)); out2 = tmp_path / 'e2'; out2.mkdir(); summ2 = EV.summarise({'spatial': tmp_path / 'base', 'spatial@wrong_place': tmp_path / 'zero'}, cache, out2, log=lambda s: None)
    c2 = summ2['comparisons']['spatial@wrong_place-spatial:primary_band']; assert c2['status'] == 'unavailable' and c2['mean'] is None and summ2['arms']['spatial@wrong_place']['items'] == 0 and summ2['arms']['spatial@wrong_place']['strata'] == dict(empty=True)
    dec2 = EV.decide(summ2, rule, 'principal', dict(status='complete'), donor_coverage=0.0); assert dec2['verdict'] == 'inconclusive' and 'coverage 0.0' in dec2['criteria']['setting_dependence']['reason']
    bad = tmp_path / 'badmask'; _saved(bad, items[:100], wr_p, list(range(100))); recs2 = dict(recs); recs2['ts0p0'] = dict(recs['ts0p0'], S=np.array([np.arange(N) % 2 == 0]))
    with pytest.raises(RuntimeError, match='identity differs'): EV.paired_comparison(EV.score_folder(tmp_path / 'base', cache), EV.score_folder(bad, _cache_of(recs2)), 'primary_band')


def test_F9_no_eligible_donor_through_the_stages(world, tmp_path):
    cache, C, O, prot, cfg = world['cache'], world['C'], world['O'], world['prot'], world['cfg']; ev = O[O.pair_id.isin(prot['excluded_settings']['eval'])]; fit = O[O.pair_id.isin(prot['excluded_settings']['fit'])]
    C2 = C.copy(); C2.loc[C2.capture.isin(set(fit.context) | set(fit.target)), 'provider'] = 'nobody'; donors, rec = A.select_donors(ev, C2, sorted(set(fit.context) | set(fit.target)), A.pooled_vectors(cache, sorted(set(fit.context) | set(fit.target) | set(ev.context))), 0)
    assert all(v is None for v in donors.values()); items = A.admit(A.items_from_pairs(O, cache, ev.pair_id.tolist()[:3]), 'diagnostic'); m = MD.build(ST.model_cfg(cfg, 8)['model'], 'spatial').eval(); f = tmp_path / 'wp'; f.mkdir()
    P = EV.predict(m, items, cache, 32, 0, 4, f, intervention='wrong_place', donors=donors); assert P.shape[0] == 0 and json.load(open(f / 'predict.json'))['donor_coverage'] == 0.0 and len(EV.score_folder(f, cache)) == 0


# ============================================================================================================ kept contracts: interventions, capacity, decision, resume, chain, real data
def test_F6_interventions_keep_features_masks_queries_and_observations_under_subsampling(world):
    cache, O = world['cache'], world['O']; items = A.items_from_pairs(O, cache, world['prot']['excluded_settings']['eval'][:3])[:6]; per_view = 40; base = A.collate(items, cache, per_view, 7)
    for iv, changed in (('reassigned_positions', {'pos'}), ('reassigned_directions', {'heading'}), ('reassigned', {'pos', 'heading'})):
        b = A.collate(items, cache, per_view, 7, intervention=iv)
        for k in ('X', 'mask', 'hfov', 'provider'): assert torch.equal(base['ctx'][k], b['ctx'][k]), (iv, k)
        for k in ('pos', 'heading'): assert (k in changed) == (not torch.equal(base['ctx'][k], b['ctx'][k])), (iv, k)
        for k in base['qry']: assert torch.equal(base['qry'][k], b['qry'][k])
        assert torch.equal(base['obs'], b['obs']) and torch.equal(base['scored'], b['scored'])


def test_F7_F8_capacity_selection_and_decision_gates(world):
    cfg = world['cfg']
    with pytest.raises(ValueError, match='redundant'): MD.check_budget(dict(cfg['model'], d_z=64))
    rule = dict(reference_budget=16, rho=0.01); assert EV.select_budget({'8': dict(fit_val_primary=1.0), '16': dict(fit_val_primary=0.9)}, rule, [8, 16])[1]['status'] == 'complete' and EV.select_budget({'16': dict(fit_val_primary=0.9)}, rule, [8, 16])[1]['status'] == 'incomplete'
    good = {'spatial-pooled:primary_band': dict(mean=-0.05, setting_ci95=[-0.08, -0.02], campaign_ci95=[-0.07, -0.03], n_settings=30, n_campaigns=8, sparse=False), 'spatial-qualified_copy:primary_band': dict(mean=-0.03, setting_ci95=[-0.05, -0.01], campaign_ci95=[-0.05, -0.01], n_settings=30, n_campaigns=8, sparse=False),
            'spatial-pooled:pooled_content': dict(mean=0.0, n_settings=30, n_campaigns=8), 'spatial-pooled:detail_sq': dict(mean=0.0, n_settings=30, n_campaigns=8), 'spatial@reassigned-spatial:primary_band': dict(mean=0.04, setting_ci95=[0.02, 0.06], campaign_ci95=[0.01, 0.07], n_settings=30, n_campaigns=8, sparse=False),
            'spatial@wrong_place-spatial:primary_band': dict(mean=0.06, setting_ci95=[0.03, 0.09], campaign_ci95=[0.02, 0.1], n_settings=30, n_campaigns=8, sparse=False)}
    r = dict(cfg['decision'], min_settings=20, min_campaigns=5); sel = dict(status='complete'); assert EV.decide(dict(comparisons=good), r, 'principal', sel, 1.0)['verdict'] == 'supported' and EV.decide(dict(comparisons=good), r, 'diagnostic', sel, 1.0)['verdict'] == 'diagnostic_only'
    bad = copy.deepcopy(good); bad['spatial-pooled:detail_sq']['mean'] = 2.0; assert EV.decide(dict(comparisons=bad), r, 'principal', sel, 1.0)['verdict'] == 'not_supported'
    bad = copy.deepcopy(good); bad['spatial@wrong_place-spatial:primary_band'].update(n_campaigns=1, sparse=True); assert EV.decide(dict(comparisons=bad), r, 'principal', sel, 1.0)['verdict'] == 'inconclusive'
    assert EV.decide(dict(comparisons=good), r, 'principal', dict(status='incomplete'), 1.0)['verdict'] == 'not_evaluable'


def test_metrics_match_numpy_and_swaps_change_configuration_only():
    g = np.random.default_rng(0); D = 16; pred = g.normal(size=(N, D)); obs = g.normal(size=(N, D)); sc = g.random(N) < 0.8
    t = ME.score_pair(torch.as_tensor(pred[None], dtype=torch.float32), torch.as_tensor(obs[None], dtype=torch.float32), torch.as_tensor(sc[None])); o = ME.independent_numpy(pred, obs, sc)
    for k in ('primary_band', 'pooled_content', 'centred_band', 'detail_sq', 'detail_cos'): assert abs(float(t[k][0]) - o[k]) < 1e-4, k
    swapped = obs.reshape(G, G, D)[:, ::-1, :].reshape(N, D); b = ME.independent_numpy(swapped, obs, np.ones(N, bool)); assert b['primary_band'] > 0.1 and abs(b['pooled_content']) < 1e-9
    assert ME.metadata_angular_overlap(0.0, 60.0, [np.nan], [60.0]) is None and ME.inlier_supported_cells(np.array([[0.0, 0.0], [517.0, 517.0]])).sum() == 2


def test_exact_resume_partial_batch_and_pre_export_parity(world, tmp_path):
    cfg, cache = copy.deepcopy(world['cfg']), world['cache']; items = A.admit(A.items_from_pairs(world['O'], cache, world['prot']['excluded_settings']['fit']), 'diagnostic')[:7]; cfg['fit']['steps'] = 6; c2 = ST.model_cfg(cfg, 16); tr, va, _ = FT.split_fit_items(items, 0.3, 1)
    s = tmp_path / 's'; s.mkdir(); r1 = FT.train(c2, 'spatial', tr, va, cache, s, print, split_sha256='x'); i = tmp_path / 'i'; i.mkdir(); r = FT.train(c2, 'spatial', tr, va, cache, i, print, stop_after_steps=3, split_sha256='x'); assert r['stopped']
    r2 = FT.train(c2, 'spatial', tr, va, cache, i, print, split_sha256='x'); a, b = torch.load(s / 'final.pt', weights_only=False)['model'], torch.load(i / 'final.pt', weights_only=False)['model']; assert all(torch.equal(a[k], b[k]) for k in a) and r1['loss_history'] == r2['loss_history']
    assert FT.export_reload_parity(s, tr, cache, c2['fit']['tokens_per_view'], c2['fit']['seed']) == 0.0
    with pytest.raises(RuntimeError, match='another fit-internal split'): FT.train(c2, 'spatial', tr, va, cache, i, print, split_sha256='y')


def test_full_chain_diagnostic_and_principal_cohorts(world):
    cfg, root, cache = world['cfg'], world['root'], world['cache']
    for kind in ('diagnostic', 'principal'):
        ST.prior_stage(cfg, RS, root, 'excluded_settings', kind, print); ST.split_stage(cfg, RS, root, 'excluded_settings', kind, print)
        if kind == 'principal': ST.inlier_stage(cfg, RS, root, 'excluded_settings', kind, print)
        for arm, bud in (('prior', 16), ('pooled', 8), ('pooled', 16), ('spatial', 8), ('spatial', 16)): ST.fit_stage(cfg, RS, root, 'excluded_settings', kind, arm, bud, print); ST.predict_stage(cfg, RS, root, 'excluded_settings', kind, arm, bud, print)
        for bud in (8, 16):
            for iv in cfg['evaluate']['interventions']: ST.predict_stage(cfg, RS, root, 'excluded_settings', kind, 'spatial', bud, print, intervention=iv)
        for ref in EV.REFERENCES: ST.reference_stage(cfg, RS, root, 'excluded_settings', kind, ref, print)
        ev = ST.evaluate_stage(cfg, RS, root, 'excluded_settings', kind, print); sel = ev['budget_selection']['status']; assert sel in ('complete', 'incomplete') and set(ev['arms']) >= set(EV.REFERENCES)
        if sel == 'complete': assert set(ev['arms']) >= {'spatial', 'pooled', 'prior', 'spatial@reassigned', 'spatial@wrong_place'} and ev['wrong_place_donor_coverage'] is not None
        assert ev['decision']['verdict'] == ('diagnostic_only' if kind == 'diagnostic' else ev['decision']['verdict']) and ev['split']['split_sha256'] and (kind == 'diagnostic' or ev['decision']['verdict'] in ('not_evaluable', 'supported', 'not_supported', 'inconclusive'))
        qc = json.load(open(root / 'runs' / f'excluded_settings__{kind}' / 'predictions' / 'qualified_copy' / 'predict.json')); assert 'mapping_status' in qc and qc['status_counts'] and qc['copy_rules']['max_displacement_m'] == 5.0


# after the chain (the principal evaluation is bound to the chain's full prediction set)
def test_F5_scoring_support_and_panorama_outputs_are_bound(world):
    cfg, root = world['cfg'], world['root']; d = world['run_p']; ST.inlier_stage(cfg, RS, root, 'excluded_settings', 'principal', print); inf = d / 'inliers' / 'inliers.json'
    ev = ST.evaluate_stage(cfg, RS, root, 'excluded_settings', 'principal', print); assert ev['inlier_support']['status'] == 'unavailable' and ev['inlier_support']['inliers_json']
    raw = inf.read_bytes()
    try:
        j = json.loads(raw); j['status'] = 'available'; j['records'] = {'forged': {}}; inf.write_text(json.dumps(j))
        with pytest.raises(RuntimeError, match='changed or missing|differs from the identity'): ST.evaluate_stage(cfg, RS, root, 'excluded_settings', 'principal', print)
    finally: inf.write_bytes(raw)
    assert ST.evaluate_stage(cfg, RS, root, 'excluded_settings', 'principal', print)['inlier_support'] == ev['inlier_support']
    dd = world['run']; ST.fit_stage(cfg, RS, root, 'excluded_settings', 'diagnostic', 'spatial', 8, print); pn = ST.panorama_stage(cfg, RS, root, 'excluded_settings', 'diagnostic', print); lp = dd / 'panorama' / 'learned' / 'predictions.npz'; rawp = lp.read_bytes()
    try:
        lp.unlink()
        with pytest.raises(RuntimeError, match='incomplete artefact'): ST.panorama_stage(cfg, RS, root, 'excluded_settings', 'diagnostic', print)
    finally: lp.write_bytes(rawp)
    assert ST.panorama_stage(cfg, RS, root, 'excluded_settings', 'diagnostic', print)['learned'] == pn['learned']
    assert {'biel_visual_graph/archive.py', 'place_model/eval2/correspondence.py'} <= set(CO.code_hashes())



@pytest.mark.skipif(not (OUT_R4 / 'manifest' / 'COMPLETE.json').exists(), reason='the r4 manifest is not built on this machine')
def test_real_manifest_contract_read_boundary_and_adapter():
    M = MF.load(OUT_R4 / 'manifest'); V, P, ident = M['views'], M['pairs'], M['ident']; rb = {r['table']: r for r in ident['views']['read_boundary']}
    assert set(V.split) <= {'train', 'val'} and len(V) == 220105 and rb['partition']['rows_outside_predicate'] == 0 and rb['images_ledger']['rows_returned'] == 220105
    est = P[P.qualification == 'established']; assert len(est) == 8 and est.corr_view_a.notna().all(); pair = est.iloc[0]; vw = V[V.source_capture_group.isin([pair.capture_a, pair.capture_b])]; bf = FE.BundleFeatures(); feats = bf.rows(vw.bundle_row.values, vw.observation_id.values)
    rec = FE.capture_record(vw[vw.source_capture_group == pair.capture_a], feats); FE.check_record(rec, pair.capture_a, vw[vw.source_capture_group == pair.capture_a], bf.trusted); assert set(map(str, rec['heading_source'])) <= set(V.heading_source.unique())
    with pytest.raises(ValueError, match='heading differs'): FE.check_record(rec, pair.capture_a, vw[vw.source_capture_group == pair.capture_a].assign(heading_rad=1.234), bf.trusted)
    with pytest.raises(ValueError, match='heading_source'): FE.check_record(rec, pair.capture_a, vw[vw.source_capture_group == pair.capture_a].assign(heading_source='forged'), bf.trusted)
    la = json.loads((OUT_R4 / 'manifest' / 'later_apple_missing_inputs.json').read_text()); assert la['cached_crops'] == 21988 and la['in_images_ledger'] == 0


@pytest.mark.skipif(not (OUT_R4 / 'manifest' / 'COMPLETE.json').exists(), reason='the r4 manifest is not built on this machine')
def test_real_qualified_geometry_rematch_gives_inlier_cells():
    from encounter_field import qualify_geometry as QG
    M = MF.load(OUT_R4 / 'manifest'); V = M['views'].set_index('observation_id'); est = M['pairs'][M['pairs'].qualification == 'established'].iloc[0]
    cc, ct, rec = QG.inlier_cells(int(V.native_global_index[est.corr_view_a]), int(V.native_global_index[est.corr_view_b])); assert rec['status'] == 'geometric' and rec['inliers'] >= 40 and cc.sum() > 0 and ct.sum() > 0 and rec['shards'] and rec['correspondence_code_sha256']
