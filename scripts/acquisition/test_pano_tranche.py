"""Certification of the pano tranche driver and the `principal-correspondence-v1` registration rule (a36; NOT executed on real pixels).
Synthetic world: three capture pairs (two places whose rings truly overlap, one unrelated pair), a fake producer that writes real-format feature
shards with synthetic keypoints / descriptors and reuses through the real shard audit, an injected depth check, a scratch exposure history.
  * the rule: incomplete entries, a missing method-development declaration, a changed protected set and protected units refuse; exact recovery;
  * preflight registers nothing; a run without release or with a drifted base refuses before registration;
  * the run registers BEFORE the first pixel, aligns (two pairs aligned_translation, one not aligned), labels every output registration_derived,
    writes the method-development record;
  * completed reuse is read-only and refuses a tampered output or a missing feature shard;
  * resume after a crash reuses the feature shards and the finished alignment chunks; a chunk bound to other features refuses;
  * the attempt cap refuses a new attempt; a view without a teacher row ends depth_unavailable."""
import copy, json, math, shutil, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, exposure_principal as EP, pano_align as PA, pano_tranche as PT
import test_pano_align as TA

QUIET = lambda *a: None


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setattr(CM, 'produce_features', lambda *a, **k: (_ for _ in ()).throw(AssertionError('the real producer was called')))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def _world(tmp, max_attempts=3, no_teacher=()):
    H = EX.History(tmp / 'h', [tmp / 'anchor.json']); H.__enter__(); H.initialize(dict(authorization='scratch', statement='pano test', imports=[])); hstate = H.state(); H.__exit__()
    places = [TA.scene(31), TA.scene(32), TA.scene(33)]; feats, rows, P = {}, [], []
    spec = [('a1', 'google', np.zeros(3), TA.rot(0), 0), ('b1', 'apple', np.array([1.4, 2.2, 0.1]), TA.rot(70, 1.0, 0.5), 0), ('a2', 'apple', np.zeros(3), TA.rot(10), 1), ('b2', 'google', np.array([-2.0, 1.0, 0.0]), TA.rot(-120, 0.5, 0.0), 1),
            ('a3', 'google', np.zeros(3), TA.rot(0), 2), ('b3', 'google', np.array([1.0, 1.0, 0.0]), TA.rot(40), 0)]   # b3 sees place 0 while a3 sees place 2: unrelated
    for k, (c, prov, centre, Rw, pl) in enumerate(spec):
        X, D = places[pl]; views = TA.GOOGLE if prov == 'google' else TA.APPLE; vs, _ = TA.render(views, centre, Rw, X, D, 100 + k)
        for v in vs:
            o = f'{c}_{v["view"]}'; feats[o] = (v['kp'].astype(np.float32), v['desc'].astype(np.float32))
            rows.append(dict(observation_id=o, capture=c, provider=prov, provider_view=str(v['view']), generation='acquisition_20260930', face=v['view'], fov_deg=v['fov_deg'], azimuth_deg=v['azimuth_deg'], layout_state='renderer_defined' if prov == 'google' else 'source_template', layout_reason='', pooled=True,
                             bundle_row=k * 4 + v['view'], teacher_row=o not in set(no_teacher), payload_archive='a.tar', payload_offset=0, payload_size=100, pixel_sha256=CO.digest(o), jpeg_sha256=CO.digest('j' + o), item_face_name='front', item_pitch=0.0, item_roll=0.0, recorded_query_source='m6_x'))
    for i, (a, b) in enumerate((('a1', 'b1'), ('a2', 'b2'), ('a3', 'b3'))): P.append(dict(unordered=f'u{i}', context=a, target=b, setting=i, providers='apple-google', relationship='different_providers_and_dates', roles='represented.fit' if i else 'represented.eval|excluded_settings.eval', stratum_role='represented.fit', selection_key=f'{i:064d}'))
    V = pd.DataFrame(rows); P = pd.DataFrame(P); items = PT.items_of(V, tmp); caps = sorted(set(V.capture)); units = sorted(f'capture:{c}' for c in caps); protected = {'capture:other'}
    R = pd.DataFrame([dict(unordered=f'u{i}', protocol='represented', pair_id=f'p{i}', context=r.context, target=r.target, role='fit', routed=True, target_held_out_in_protocol=False, context_forbidden=False, target_forbidden=False, violations='') for i, r in enumerate(P.itertuples())])
    recipe = dict(pano=dict(stage='preflight', pixels_released=False, params=dict(seed=1, link_radius_m=15.0, align=dict(PA.PARAMS)), resources=dict(caps=dict(cpu_seconds=600.0, wall_seconds=600.0, storage_bytes=2 ** 30, max_attempts=max_attempts), ram_gate_gib=2,
                                                                                                                                cost_basis=dict(production_cpu_s_per_crop=0.08, feature_bytes_per_crop=1000, output_bytes_per_pair=1000, alignment_safety_factor=1.0))), exposure_history=dict(root=str(tmp / 'h'), anchors=[str(tmp / 'anchor.json')], expected=hstate))
    summary = dict(pairs=3, settings=3, captures=len(caps), views=int(len(V)), pooled_views=int(V.pooled.sum()), items=len(items), scope_digest=CO.digest(P.unordered.tolist()), roles_digest=CO.digest(R.astype(str).to_dict(orient='records')), views_digest=CO.digest(V.astype(str).to_dict(orient='records')),
                   items_digest=CO.digest([CM.item_identity(it) for it in items]), units_digest=CO.digest(units), protected_digest=EX.entry_digest(sorted(protected)), params_digest=CO.digest('params'))
    holds = dict(captures=len(caps), units=len(units), units_digest=CO.digest(units), protected=dict(count=1, digest=EX.entry_digest(sorted(protected)), sources=dict(holdout_captures=1)), protected_overlap=0)
    inv = tmp / 'inventory.json'; CO.save_json(inv, dict(pair_supply={}, google_full_tiles={}, apple_source_faces={}))
    ctx = dict(recipe=recipe, g=recipe['pano'], P=P, R=R, V=V, teacher_plan=V[~V.teacher_row], items=items, units=units, protected=protected, holds=holds, layouts=dict(ok=True), binding=CM.feature_binding(), summary=summary, caps=caps, ledger_root=tmp, allocation_state=dict(events=0),
               history=recipe['exposure_history'], workers=1, chunk=2, lock_timeout_s=5.0, measured=dict(cpu_seconds_per_pair=0.5, outcome='synthetic', trials=0), inventory_src={}, ident={}, paths=dict(inventory=inv), inputs=dict(summary=summary, history=hstate))
    return ctx, feats


def _producer(ctx, feats, calls):
    b = ctx['binding']; root = Path(ctx['history']['root'])
    def prod(items, folder, workers, log):
        names = [json.loads(l).get('name', '') for l in (root / 'chain.jsonl').read_text().splitlines()]; assert any(n.startswith('pano_tranche_') for n in names), 'producer ran before registration'
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); want = {it['key']: CM.item_identity(it) for it in items}; have, audit = CM.audit_shards(folder, set(want), want, b, QUIET); todo = [k for k in want if k not in have]; calls.append(len(todo))
        if todo:
            ex = sorted(int(f.stem.split('_')[1]) for f in folder.glob('features_*.npz')); name = f'features_{(ex[-1] + 1) if ex else 0:03d}.npz'; kp = [feats[k][0] for k in todo]; d = [feats[k][1] for k in todo]
            off = np.r_[0, np.cumsum([len(x) for x in kp])].astype(np.int64); n = len(todo)
            np.savez(folder / name, keys=np.array(todo, dtype=str), ok=np.ones(n, bool), errors=np.array([''] * n, dtype=str), offsets=off, kp=np.concatenate(kp).astype(np.float32), desc=np.concatenate(d).astype(np.float32), size=np.ones(int(off[-1]), np.float32), runtime=np.array(json.dumps(b['runtime'])), item_sha=np.array([want[k] for k in todo], dtype=str))
            (folder / name).with_suffix('.json').write_text(json.dumps(dict(schema='encounter-feature-shard-binding-v2', shard=name, sha256=CO.sha(folder / name), binding=b, producer_sha256=b['code']['scripts/encounter_data/feature_produce.py'], runtime=b['runtime'], keys=todo, items={k: want[k] for k in todo})))
        return {}, dict(produced=len(todo), reused=len(want) - len(todo), audit={k: len(v) if isinstance(v, list) else v for k, v in audit.items()}, runtime=b['runtime'], binding=b)
    return prod


def _flow(tmp, ctx, feats, calls, depth_check=None):
    ctx['producer'] = _producer(ctx, feats, calls); ctx['depth_check'] = depth_check or PT.teacher_gated(TA.OK_DEPTH, set(ctx['V'].observation_id[ctx['V'].teacher_row]))
    base = copy.deepcopy(ctx['recipe']); bp = tmp / 'base.json'; CO.save_json(bp, base); over = lambda r: dict(ctx, recipe=r, g=r['pano'])
    pre = PT.run(base, CO.sha(bp), tmp / 'out', log=QUIET, context_override=over); pr = tmp / 'out' / PT.S_PRE.name / f'{PT.S_PRE.name}.json'
    ex = copy.deepcopy(base); ex['pano'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(bp), sha256=CO.sha(bp)), preflight_record=dict(path=str(pr), sha256=CO.sha(pr))); ep = tmp / 'exec.json'; CO.save_json(ep, ex)
    return pre, ex, ep, over


def _go(tmp, ex, ep, over): return PT.run(ex, CO.sha(ep), tmp / 'out', log=QUIET, context_override=over)
def _events(ctx): H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load(); n = H.state()['events']; H.__exit__(); return n


def test_rule_refusals_and_exact_recovery(tmp_path):
    ctx, _ = _world(tmp_path); e = PT.entry_of(ctx, ctx['recipe'])
    for k in ('method_development', 'protected_units'):
        with pytest.raises(EX.HistoryRefused): EP.validate({x: v for x, v in e.items() if x != k})
    with pytest.raises(EX.HistoryRefused, match='method_development'): EP.validate(dict(e, method_development=dict(e['method_development'], params_digest='x')))
    with pytest.raises(EX.HistoryRefused, match='protected unit set differs'): EP.check(e, {'capture:other', 'capture:new'})
    with pytest.raises(EX.HistoryRefused, match='are protected'): EP.check(dict(e, protected_units=dict(e['protected_units'], digest=EX.entry_digest(sorted({e['units'][0]})), count=1)), {e['units'][0]})
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load()
    try:
        assert EP.register(H, e, ctx['protected'])[1] == 'registered' and EP.register(H, e, ctx['protected'])[1] == 'recovered'
        with pytest.raises(EX.HistoryRefused, match='another identity'): EP.register(H, dict(e, new_pixel_reads=e['new_pixel_reads'] + 1), ctx['protected'])
    finally: H.__exit__()


def test_preflight_registers_nothing_and_run_refuses_before_registration(tmp_path):
    ctx, feats = _world(tmp_path); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, feats, calls)
    assert _events(ctx) == 1 and CO.load_json(tmp_path / 'out' / PT.S_PRE.name / 'preflight.json')['passed'] and calls == []
    bad = copy.deepcopy(ex); bad['pano']['pixels_released'] = False; bp = tmp_path / 'bad.json'; CO.save_json(bp, bad)
    with pytest.raises(PT.Refused, match='not released'): PT.run(bad, CO.sha(bp), tmp_path / 'out', log=QUIET, context_override=over)
    drift = copy.deepcopy(ex); drift['pano']['params']['seed'] = 2; dp = tmp_path / 'drift.json'; CO.save_json(dp, drift)
    with pytest.raises(PT.Refused, match='differs from the reviewed preflight-only base'): PT.run(drift, CO.sha(dp), tmp_path / 'out', log=QUIET, context_override=over)
    assert _events(ctx) == 1 and calls == []


def test_run_registers_first_aligns_labels_and_reuses(tmp_path):
    ctx, feats = _world(tmp_path); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, feats, calls)
    rec = _go(tmp_path, ex, ep, over); sd = tmp_path / 'out' / PT.S_RUN.name; A = pd.read_parquet(sd / 'alignments.parquet').set_index('unordered'); VP = pd.read_parquet(sd / 'view_pairs.parquet')
    assert A.at['u0', 'outcome'] == 'aligned_translation' and A.at['u1', 'outcome'] == 'aligned_translation' and A.at['u2', 'outcome'] == 'not_aligned'
    assert (A.label == PA.LABEL).all() and (VP.label == PA.LABEL).all() and (VP.state == 'established').sum() >= 2 and _events(ctx) == 2 and calls == [len(ctx['items'])]
    md = CO.load_json(sd / 'method_development.json'); assert md['pairs'] == ['u0', 'u1', 'u2'] and 'tuned-on' in md['state']
    res = CO.load_json(sd / 'results.json'); assert res['usable_pairs'] == 2 and res['metric_scale'] == 'not estimated'
    again = _go(tmp_path, ex, ep, over); assert calls == [len(ctx['items'])] and _events(ctx) == 2 and again['receipt'] == rec['receipt']   # completed reuse: read-only
    (sd / 'results.json').write_text('{}')
    with pytest.raises(RuntimeError, match='differs from its receipt'): _go(tmp_path, ex, ep, over)


def test_completed_reuse_refuses_a_missing_feature_shard(tmp_path):
    ctx, feats = _world(tmp_path); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, feats, calls); _go(tmp_path, ex, ep, over)
    for f in (tmp_path / 'out' / PT.S_RUN.name / 'features').glob('features_*.npz'): f.unlink()
    with pytest.raises(PT.Refused, match='feature shard'): _go(tmp_path, ex, ep, over)


def test_resume_after_a_crash_reuses_features_and_chunks(tmp_path):
    ctx, feats = _world(tmp_path); ctx['chunk'] = 1; calls = []; state = dict(n=0)   # one pair per chunk: u0 completes, u1 crashes
    def flaky(ka, kb, pts, seed):
        if ka.startswith('a2') and state['n'] == 0: state['n'] = 1; raise RuntimeError('simulated crash in alignment')
        return TA.OK_DEPTH(ka, kb, pts, seed)
    pre, ex, ep, over = _flow(tmp_path, ctx, feats, calls, depth_check=flaky)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    sd = tmp_path / 'out' / PT.S_RUN.name; assert (sd / 'chunks' / 'chunk_000.json').exists() and not (sd / 'chunks' / 'chunk_001.json').exists()
    _go(tmp_path, ex, ep, over); assert calls == [len(ctx['items']), 0] and _events(ctx) == 2   # features reused, chunk 0 reused, one registration
    att = PT.attempts(sd); assert [a['event'] for a in att] == ['start', 'end', 'start', 'end'] and att[1]['status'].startswith('RuntimeError')


def test_chunk_bound_to_other_features_refuses_and_attempt_cap(tmp_path):
    ctx, feats = _world(tmp_path, max_attempts=1); calls = []
    def crash(ka, kb, pts, seed): raise RuntimeError('simulated crash in alignment')
    pre, ex, ep, over = _flow(tmp_path, ctx, feats, calls, depth_check=crash)
    with pytest.raises(RuntimeError): _go(tmp_path, ex, ep, over)
    with pytest.raises(PT.CapReached, match='attempts already made'): _go(tmp_path, ex, ep, over)
    ctx2, feats2 = _world(tmp_path / 'b'); calls2 = []; pre2, ex2, ep2, over2 = _flow(tmp_path / 'b', ctx2, feats2, calls2); _go(tmp_path / 'b', ex2, ep2, over2)
    cj = tmp_path / 'b' / 'out' / PT.S_RUN.name / 'chunks' / 'chunk_000.json'; j = CO.load_json(cj); j['binding'] = '0' * 64; CO.save_json(cj, j)
    shutil.rmtree(tmp_path / 'b' / 'out' / PT.S_RUN.name / 'features'); (tmp_path / 'b' / 'out' / PT.S_RUN.name / 'pano_tranche.json').unlink()
    with pytest.raises(PT.Refused, match='not bound to these features'): _go(tmp_path / 'b', ex2, ep2, over2)


def test_view_without_teacher_row_is_depth_unavailable(tmp_path):
    ctx, feats = _world(tmp_path, no_teacher=('b1_0', 'b1_1', 'b1_2', 'b1_3')); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, feats, calls); _go(tmp_path, ex, ep, over)
    VP = pd.read_parquet(tmp_path / 'out' / PT.S_RUN.name / 'view_pairs.parquet'); u0 = VP[VP.unordered == 'u0']
    assert len(u0) and not (u0.state == 'established').any() and (u0.state == 'depth_unavailable').any()
