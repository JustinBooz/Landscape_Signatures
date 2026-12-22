"""Certification of the a37 tranche driver pano_tranche_v2 (Codex a36 review; NOT executed on real pixels). Synthetic world as in the a36 driver
tests (two places whose rings overlap, one unrelated pair, a fake producer writing real-format feature shards through the real shard audit, a
scratch exposure history), now with synthetic teacher depth for the pooled-pose depth check. Checks only what a37 changes:
  * preflight registers nothing; a run without release or with a drifted base refuses before registration;
  * the run registers BEFORE the first pixel; alignment rows persist the cheirality evidence; view pairs carry pooled-pose-depth-v1 with the legacy
    per-crop status beside it, and the legacy status decides nothing; completed reuse is read-only and refuses a tampered output;
  * the resource caps are checked after EVERY alignment chunk: a cap reached after the first chunk stops the attempt with that chunk persisted
    and the next one not started; the resumed attempt reuses the features and the finished chunk;
  * the attempt cap still refuses; a view without teacher depth ends depth_unavailable."""
import copy, json, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, pano_align_v2 as PA2, pano_tranche_v2 as PT
import test_pano_align as TA

QUIET = lambda *a: None


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setattr(CM, 'produce_features', lambda *a, **k: (_ for _ in ()).throw(AssertionError('the real producer was called')))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def _world(tmp, max_attempts=3, no_teacher=()):
    H = EX.History(tmp / 'h', [tmp / 'anchor.json']); H.__enter__(); H.initialize(dict(authorization='scratch', statement='pano v2 test', imports=[])); hstate = H.state(); H.__exit__()
    places = [TA.scene(31), TA.scene(32), TA.scene(33)]; feats, rows, P, depth = {}, [], [], {}
    spec = [('a1', 'google', np.zeros(3), TA.rot(0), 0), ('b1', 'apple', np.array([1.4, 2.2, 0.1]), TA.rot(70, 1.0, 0.5), 0), ('a2', 'apple', np.zeros(3), TA.rot(10), 1), ('b2', 'google', np.array([-2.0, 1.0, 0.0]), TA.rot(-120, 0.5, 0.0), 1),
            ('a3', 'google', np.zeros(3), TA.rot(0), 2), ('b3', 'google', np.array([1.0, 1.0, 0.0]), TA.rot(40), 0)]   # b3 sees place 0 while a3 sees place 2: unrelated
    for k, (c, prov, centre, Rw, pl) in enumerate(spec):
        X, D = places[pl]; vs, dm = TA.render(TA.GOOGLE if prov == 'google' else TA.APPLE, centre, Rw, X, D, 100 + k)
        for v in vs:
            o = f'{c}_{v["view"]}'; feats[o] = (v['kp'].astype(np.float32), v['desc'].astype(np.float32)); teacher = o not in set(no_teacher)
            if teacher: depth[o] = dm[v['key']]
            rows.append(dict(observation_id=o, capture=c, provider=prov, provider_view=str(v['view']), generation='acquisition_20260930', face=v['view'], fov_deg=v['fov_deg'], azimuth_deg=v['azimuth_deg'], layout_state='renderer_defined' if prov == 'google' else 'source_template', layout_reason='', pooled=True,
                             bundle_row=k * 4 + v['view'], teacher_row=teacher, payload_archive='a.tar', payload_offset=0, payload_size=100, pixel_sha256=CO.digest(o), jpeg_sha256=CO.digest('j' + o), item_face_name='front', item_pitch=0.0, item_roll=0.0, recorded_query_source='m6_x'))
    for i, (a, b) in enumerate((('a1', 'b1'), ('a2', 'b2'), ('a3', 'b3'))): P.append(dict(unordered=f'u{i}', context=a, target=b, setting=i, providers='apple-google', relationship='different_providers_and_dates', roles='represented.fit' if i else 'represented.eval|excluded_settings.eval', stratum_role='represented.fit', selection_key=f'{i:064d}'))
    V = pd.DataFrame(rows); P = pd.DataFrame(P); items = PT.items_of(V, tmp); caps = sorted(set(V.capture)); units = sorted(f'capture:{c}' for c in caps); protected = {'capture:other'}
    R = pd.DataFrame([dict(unordered=f'u{i}', protocol='represented', pair_id=f'p{i}', context=r.context, target=r.target, role='fit', routed=True, target_held_out_in_protocol=False, context_forbidden=False, target_forbidden=False, violations='') for i, r in enumerate(P.itertuples())])
    recipe = dict(pano=dict(stage='preflight', pixels_released=False, params=dict(seed=1, link_radius_m=15.0, align=dict(PA2.PARAMS)), resources=dict(caps=dict(cpu_seconds=600.0, wall_seconds=600.0, storage_bytes=2 ** 30, max_attempts=max_attempts), ram_gate_gib=2,
                                                                                                                                 cost_basis=dict(production_cpu_s_per_crop=0.08, feature_bytes_per_crop=1000, output_bytes_per_pair=1000, alignment_safety_factor=1.0))), exposure_history=dict(root=str(tmp / 'h'), anchors=[str(tmp / 'anchor.json')], expected=hstate))
    summary = dict(pairs=3, settings=3, captures=len(caps), views=int(len(V)), pooled_views=int(V.pooled.sum()), items=len(items), scope_digest=CO.digest(P.unordered.tolist()), roles_digest=CO.digest(R.astype(str).to_dict(orient='records')), views_digest=CO.digest(V.astype(str).to_dict(orient='records')),
                   items_digest=CO.digest([CM.item_identity(it) for it in items]), units_digest=CO.digest(units), protected_digest=EX.entry_digest(sorted(protected)), params_digest=CO.digest('params'))
    holds = dict(captures=len(caps), units=len(units), units_digest=CO.digest(units), protected=dict(count=1, digest=EX.entry_digest(sorted(protected)), sources=dict(holdout_captures=1)), protected_overlap=0)
    inv = tmp / 'inventory.json'; CO.save_json(inv, dict(pair_supply={}, google_full_tiles={}, apple_source_faces={}))
    ctx = dict(recipe=recipe, g=recipe['pano'], P=P, R=R, V=V, teacher_plan=V[~V.teacher_row], items=items, units=units, protected=protected, holds=holds, layouts=dict(ok=True), binding=CM.feature_binding(), summary=summary, caps=caps, ledger_root=tmp, allocation_state=dict(events=0),
               history=recipe['exposure_history'], workers=1, chunk=2, lock_timeout_s=5.0, measured=dict(cpu_seconds_per_pair=0.5, outcome='synthetic', trials=0), inventory_src={}, ident={}, paths=dict(inventory=inv), inputs=dict(summary=summary, history=hstate), depth=depth)
    return ctx, feats


def _producer(ctx, feats, calls):
    b = ctx['binding']; root = Path(ctx['history']['root'])
    def prod(items, folder, workers, log):
        names = [json.loads(l).get('name', '') for l in (root / 'chain.jsonl').read_text().splitlines()]; assert any(n.startswith('pano_tranche2_') for n in names), 'producer ran before registration'
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); want = {it['key']: CM.item_identity(it) for it in items}; have, audit = CM.audit_shards(folder, set(want), want, b, QUIET); todo = [k for k in want if k not in have]; calls.append(len(todo))
        if todo:
            ex = sorted(int(f.stem.split('_')[1]) for f in folder.glob('features_*.npz')); name = f'features_{(ex[-1] + 1) if ex else 0:03d}.npz'; kp = [feats[k][0] for k in todo]; d = [feats[k][1] for k in todo]
            off = np.r_[0, np.cumsum([len(x) for x in kp])].astype(np.int64); n = len(todo)
            np.savez(folder / name, keys=np.array(todo, dtype=str), ok=np.ones(n, bool), errors=np.array([''] * n, dtype=str), offsets=off, kp=np.concatenate(kp).astype(np.float32), desc=np.concatenate(d).astype(np.float32), size=np.ones(int(off[-1]), np.float32), runtime=np.array(json.dumps(b['runtime'])), item_sha=np.array([want[k] for k in todo], dtype=str))
            (folder / name).with_suffix('.json').write_text(json.dumps(dict(schema='encounter-feature-shard-binding-v2', shard=name, sha256=CO.sha(folder / name), binding=b, producer_sha256=b['code']['scripts/encounter_data/feature_produce.py'], runtime=b['runtime'], keys=todo, items={k: want[k] for k in todo})))
        return {}, dict(produced=len(todo), reused=len(want) - len(todo), audit={k: len(v) if isinstance(v, list) else v for k, v in audit.items()}, runtime=b['runtime'], binding=b)
    return prod


def _flow(tmp, ctx, feats, calls, legacy=None):
    ctx['producer'] = _producer(ctx, feats, calls); ctx['legacy_depth_check'] = legacy
    base = copy.deepcopy(ctx['recipe']); bp = tmp / 'base.json'; CO.save_json(bp, base); over = lambda r: dict(ctx, recipe=r, g=r['pano'])
    PT.run(base, CO.sha(bp), tmp / 'out', log=QUIET, context_override=over); pr = tmp / 'out' / PT.S_PRE.name / f'{PT.S_PRE.name}.json'
    ex = copy.deepcopy(base); ex['pano'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(bp), sha256=CO.sha(bp)), preflight_record=dict(path=str(pr), sha256=CO.sha(pr))); ep = tmp / 'exec.json'; CO.save_json(ep, ex)
    return ex, ep, over


def _go(tmp, ex, ep, over): return PT.run(ex, CO.sha(ep), tmp / 'out', log=QUIET, context_override=over)
def _events(ctx): H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load(); n = H.state()['events']; H.__exit__(); return n


def test_preflight_registers_nothing_and_run_refuses_before_registration(tmp_path):
    ctx, feats = _world(tmp_path); calls = []; ex, ep, over = _flow(tmp_path, ctx, feats, calls)
    pre = CO.load_json(tmp_path / 'out' / PT.S_PRE.name / 'preflight.json'); assert _events(ctx) == 1 and pre['passed'] and pre['geometry']['depth'] == PA2.POOLED_DEPTH and 'EVERY alignment chunk' in pre['plan']['cap_checks'] and calls == []
    bad = copy.deepcopy(ex); bad['pano']['pixels_released'] = False; bp = tmp_path / 'bad.json'; CO.save_json(bp, bad)
    with pytest.raises(PT.Refused, match='not released'): PT.run(bad, CO.sha(bp), tmp_path / 'out', log=QUIET, context_override=over)
    drift = copy.deepcopy(ex); drift['pano']['params']['seed'] = 2; dp = tmp_path / 'drift.json'; CO.save_json(dp, drift)
    with pytest.raises(PT.Refused, match='differs from the reviewed preflight-only base'): PT.run(drift, CO.sha(dp), tmp_path / 'out', log=QUIET, context_override=over)
    assert _events(ctx) == 1 and calls == []


def test_run_persists_cheirality_and_pooled_pose_depth(tmp_path):
    ctx, feats = _world(tmp_path); calls = []; legacy_calls = []
    def legacy(ka, kb, pts, seed): legacy_calls.append((ka, kb)); return dict(depth_status='depth_failed')   # the legacy status never decides a state
    ex, ep, over = _flow(tmp_path, ctx, feats, calls, legacy=legacy); rec = _go(tmp_path, ex, ep, over); sd = tmp_path / 'out' / PT.S_RUN.name
    A = pd.read_parquet(sd / 'alignments.parquet').set_index('unordered'); VP = pd.read_parquet(sd / 'view_pairs.parquet')
    assert list(A.loc[['u0', 'u1', 'u2'], 'outcome']) == ['aligned_translation', 'aligned_translation', 'not_aligned'] and _events(ctx) == 2 and calls == [len(ctx['items'])]
    for c in ('epipolar_inliers', 'valid_inliers', 'cheirality_rejected', 'cheirality_rejected_by_reason', 'cheirality_refits'): assert c in A.columns
    al = A.loc[['u0', 'u1']]; assert (al.inliers == al.valid_inliers).all() and (al.cheirality_rejected == al.epipolar_inliers - al.valid_inliers).all() and (A.version == PA2.VERSION).all() and (A.label == PA2.LABEL).all()
    est = VP[VP.state == 'established']; assert len(est) >= 2 and (est.depth_version == PA2.POOLED_DEPTH).all() and (est.legacy_depth_status == 'depth_failed').all() and (est.pose_inconsistent_points == 0).all() and legacy_calls
    res = CO.load_json(sd / 'results.json'); assert res['usable_pairs'] == 2 and res['depth_version'] == PA2.POOLED_DEPTH and res['cheirality']['rejected'] == int(A.cheirality_rejected.sum()) and any(k.startswith('established|depth_failed') for k in res['pooled_vs_legacy_depth']['counts'])
    assert len(res['usage']['alignment_chunks']) == 2 and [c['after'] for c in res['usage']['alignment_chunks']] == ['chunk_000', 'chunk_001']
    again = _go(tmp_path, ex, ep, over); assert calls == [len(ctx['items'])] and _events(ctx) == 2 and again['receipt'] == rec['receipt']
    (sd / 'results.json').write_text('{}')
    with pytest.raises(RuntimeError, match='differs from its receipt'): _go(tmp_path, ex, ep, over)


def test_caps_are_checked_between_alignment_chunks(tmp_path, monkeypatch):
    ctx, feats = _world(tmp_path); ctx['chunk'] = 1; calls = []; ex, ep, over = _flow(tmp_path, ctx, feats, calls); n = dict(k=0); real = PT.Usage.now
    def now(self):
        u = real(self); n['k'] += 1
        return dict(u, cpu_seconds=10 ** 6) if n['k'] == 2 else u   # call 1: after production; call 2: after chunk_000 -> over the CPU cap
    monkeypatch.setattr(PT.Usage, 'now', now)
    with pytest.raises(PT.CapReached, match='after alignment chunk_000'): _go(tmp_path, ex, ep, over)
    sd = tmp_path / 'out' / PT.S_RUN.name; assert (sd / 'chunks' / 'chunk_000.json').exists() and not (sd / 'chunks' / 'chunk_001.json').exists() and not (sd / 'results.json').exists()
    att = PT.attempts(sd); assert att[-1]['event'] == 'end' and att[-1]['status'].startswith('CapReached')
    monkeypatch.setattr(PT.Usage, 'now', real); _go(tmp_path, ex, ep, over); assert calls == [len(ctx['items']), 0] and _events(ctx) == 2   # resumed: features and chunk_000 reused, one registration
    assert [a['event'] for a in PT.attempts(sd)] == ['start', 'end', 'start', 'end'] and CO.load_json(sd / 'results.json')['pairs'] == 3


def test_attempt_cap_and_missing_teacher_depth(tmp_path):
    ctx, feats = _world(tmp_path, max_attempts=1); calls = []
    def crash(*a): raise RuntimeError('simulated crash in alignment')
    ex, ep, over = _flow(tmp_path, ctx, feats, calls, legacy=crash)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    with pytest.raises(PT.CapReached, match='attempts already made'): _go(tmp_path, ex, ep, over)
    ctx2, feats2 = _world(tmp_path / 'b', no_teacher=('b1_0', 'b1_1', 'b1_2', 'b1_3')); ex2, ep2, over2 = _flow(tmp_path / 'b', ctx2, feats2, [])
    _go(tmp_path / 'b', ex2, ep2, over2); VP = pd.read_parquet(tmp_path / 'b' / 'out' / PT.S_RUN.name / 'view_pairs.parquet'); u0 = VP[VP.unordered == 'u0']
    assert len(u0) and not (u0.state == 'established').any() and (u0.state == 'depth_unavailable').any() and u0.legacy_depth_status.isna().all()
