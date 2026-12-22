"""Tests of the a21 metadata-only preparation and the two plan-only executor recipes (Codex a20 review). No pixel, no tile, no request, no exposure or
authorization registration; the executors are NOT run on real data.

  * the executed G2-D evidence:
    - the run record, the execution recipe and the ledger answers authenticate;
    - completed reuse sends nothing;
    - the closed P1 is unchanged;
  * prep_a21: the G2-DX membership / pairs equal an independent recomputation and the G2-DX recipe's expected digests; the rule core (0 new
    units); the zero-noise separability of the TE readings (reading-selection-v2 separates, the a19 statistic does not); the G2-P tile list and
    stored views;
  * the recipes:
    - plan-only, unregistered, no ledger;
    - the G2-P development entry validates and passes the rule core read-only;
    - prior phases at their live final states;
  * stage reuse / tamper refusals; the live history, ledgers, registry and reviews unchanged."""
import copy, json, shutil, signal, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, prep_a21 as PA, g2_dev as GD, g2_parity as GP, screen_budget as SB

W, B = CO.WORK, CO.BULK; RECIPE = W / 'acquisition_recipe_a21_prep.json'; G2DX = W / 'acquisition_recipe_a21_g2dx.json'; G2P = W / 'acquisition_recipe_a21_g2p.json'
OUT = B / 'a21/prep_a21'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _guarded():
    r = CO.load_json(RECIPE); h = Path(r['exposure_history']['root']); fs = [h / 'chain.jsonl', h / 'anchor.json', *map(Path, r['exposure_history']['anchors'])] + [p for p in (W / 'provider_ledger').iterdir() if p.suffix == '.jsonl']
    out = {str(f): CO.sha(f) for f in fs}
    for d in ('reviews', 'provider_authorizations'): out[d] = sorted(str(p.relative_to(W)) for p in (W / d).rglob('*'))
    return out


def _o(k): rec = CO.load_json(OUT / 'prep_a21.json')['receipt']; p = OUT / rec['outputs'][k]['path']; return pd.read_parquet(p) if p.suffix == '.parquet' else CO.load_json(p)


def test_executed_g2d_evidence_authenticates_and_p1_is_unchanged():
    x = CO.load_json(W / 'a21_g2d_execution_record.json'); r = CO.load_json(W / 'acquisition_recipe_a21_g2_d_execution.json')
    assert CO.sha(W / 'acquisition_recipe_a19_g2_d.json') == '58ad9c8a28b0d51d1b17543c788d8674e1658a994db86ee7b1070b6cde39828f' and r['g2']['expected']['digest'] == '58321221c76c0950f1c9cd31901dd91379cd6e90093703457d436c972252ee52'
    assert x['outcome'] == dict(keys=299, states=dict(ok=299), admitted=299, attempts=299, retries=0, slack_left=30, redirects=0, exact_id_refusals=0, envelope_refusals=0) and x['completed_reuse'] == dict(requests=0, record_equal=True)
    rec, K, rep, ident = GD.g2d_outcome(CO.load_json(G2DX)['g2dx']['g2d']); assert ident['admitted'] == 299 and ident['sources_digest'] == x['sources']['digest'] and len(rec) == 299 and all(v['image_sizes'] and v['tile_size'] for v in rec.values())
    with SB.ledger_for(CO.load_json(r['g2']['prior_phases'][0]['recipe']['path'])) as L: assert L.state() == dict(events=807, head='bb14bc82097a132659eb80175f4e534d96300f5409dfebef375d9cfa29108bf6')
    b = x['budget']['this_phase']; c = r['provider_screen']['caps']; assert b['attempts'] <= c['total']['attempts'] and b['decoded_bytes'] <= c['total']['decoded_bytes'] and b['wire_bytes'] <= c['total']['wire_bytes'] and b['active_s'] <= c['total']['active_s']


def test_g2dx_membership_matches_recipe_and_independent_recomputation():
    g = CO.load_json(G2DX)['g2dx']; s = _o('g2dx'); V = _o('g2dx_views'); P = _o('g2dx_pairs')
    ctx = GD.context(CO.load_json(G2DX))   # the executor's own context: authenticated inputs and the expected-digest check, no pixel read
    assert len(ctx['V']) == len(V) == s['views'] == g['expected']['views'] == 686 and len(ctx['P']) == len(P) == s['pairs'] == g['expected']['pairs'] == 595 and ctx['V'].observation_id.tolist() == V.observation_id.tolist()
    assert s['development_entry_rule_core'] == dict(parents=[next(iter(s['development_entry_rule_core']['parents']))], captures=299, units=s['development_entry_rule_core']['units'], new_units=0) and s['resource_ledger']['network'] == 0 and s['resource_ledger']['gpu'] == 0
    assert set(P.group) <= set(V.group) and (P.capture_a != P.capture_b).all() and ((P.dist_m >= 2) & (P.dist_m <= 15)).all() and V.capture.nunique() == 299
    bad = copy.deepcopy(CO.load_json(G2DX)); bad['g2dx']['expected']['pairs_digest'] = '0' * 64
    with pytest.raises(RuntimeError, match='membership differs from the reviewed recipe'): GD.context(bad)


def test_reading_separability_on_real_tilts_motivates_selection_v2():
    sp = _o('separability'); v2, a19 = sp['te_v2_worst_face'], sp['te_a19_pooled']
    assert v2['applied: R = Ry(-h) Rx(-pitch) Rz(-roll) (Apple composition)'] == 0.0 and sp['te_v2_margin'] > 1.0 and sp['te_a19_margin'] < 1.0   # the a19 statistic could not select even with a perfect estimator
    assert min(v for k, v in v2.items() if not k.startswith('applied: R')) == pytest.approx(sp['te_v2_margin'], abs=1e-3) and 'not a result' in sp['statement']


def test_g2p_tiles_views_and_recipes_are_plan_only_and_unregistered():
    gp = _o('g2p'); T = _o('g2p_tiles'); PV = _o('g2p_views'); r = CO.load_json(G2P); x = CO.load_json(G2DX)
    assert gp['tiles'] == len(T) == r['g2p']['expected']['tiles'] == 240 <= 256 and CO.digest(T.key.tolist()) == r['g2p']['expected']['tiles_digest'] and gp['panoramas'] == 8 and not gp['refusals'] and gp['zoom'] == [3]
    assert len(PV) == 32 and PV.jpeg_sha256.str.len().eq(64).all() and sorted(r['g2p']['views']) == sorted(PV.capture.unique())
    assert x['g2dx']['stage'] == 'preflight' and x['g2dx']['pixels_released'] is False and r['g2p']['stage'] == 'plan' and r['provider_screen']['network'] is False
    pre = W / 'generations/a21/records/provider_authorizations'; assert r['provider_screen']['authorization']['phase'] == 'G2-P' and not (pre / SB.files(r)[0].name).exists() and r['provider_screen']['caps']['total']['attempts'] == 240   # unregistered as frozen in a21
    if SB.files(r)[0].exists(): assert CO.load_json(SB.files(r)[0]) == SB.binding(r) and CO.load_json(W / 'a22_g2p_preregistration_check.json')['binding_to_register']['content'] == SB.binding(r)   # a22: registered (only this authorization) for its no-network plan
    assert not (W / 'generations/a23/records/provider_ledger' / Path(r['provider_screen']['ledger']['path']).name).exists()   # no G2-P event before the released a24 fetch (frozen a23 records)
    e = r['g2p']['development_entry']; XD2.validate(e)
    h = CO.load_json(RECIPE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); assert XD2.check(H, e) == e['reuses'] and not any(n['name'] == e['name'] for n in H.entries())
    finally: H.__exit__()
    live = [GP.GR.prior_phases(dict(r, g2=dict(prior_phases=r['g2p']['prior_phases'])))]; assert [p['ledger']['events'] for p in live[0]] == [807, 895] and GP.pinned_headers_ok()


def _pre_a24_history(tmp):
    """a24 registered the released G2-P development entry, so the live history (10 events) no longer sits at this stage's pin (9). The stage replays
    against a writable scratch copy of the history frozen in generations/a23 (its pinned state); the live history is never touched."""
    src = W / 'generations/a23/records'; d = tmp / 'pre_a24'; shutil.copytree(src / 'exposure_history', d / 'exposure_history'); shutil.copy2(src / 'exposure_history_external_anchor.json', d / 'external_anchor.json')
    for f in [d / 'exposure_history', *(d / 'exposure_history').rglob('*'), d / 'external_anchor.json']: f.chmod(0o755 if f.is_dir() else 0o644)
    return dict(root=str(d / 'exposure_history'), anchors=[str(d / 'external_anchor.json')])


def test_stage_reuse_tamper_and_no_side_effects(tmp_path):
    before = _guarded(); r = CO.load_json(RECIPE); r['exposure_history'] = dict(r['exposure_history'], **_pre_a24_history(tmp_path)); rp = tmp_path / 'r.json'; CO.save_json(rp, r)
    a = PA.run(r, CO.sha(RECIPE), B / 'a21', log=lambda *x: None); assert a['receipt'] == CO.load_json(OUT / 'prep_a21.json')['receipt']   # completed reuse
    fresh = PA.run(r, CO.sha(RECIPE), tmp_path / 'out', log=lambda *x: None); assert {k: e['sha256'] for k, e in fresh['receipt']['outputs'].items()} == {k: e['sha256'] for k, e in a['receipt']['outputs'].items()}   # deterministic
    f = tmp_path / 'out/prep_a21' / PA.OUTPUTS['g2p']; d = CO.load_json(f); d['tiles'] = 1; CO.save_json(f, d)
    with pytest.raises(RuntimeError, match='differs from its receipt'): PA.run(r, CO.sha(RECIPE), tmp_path / 'out', log=lambda *x: None)
    r2 = copy.deepcopy(r); r2['exposure_history']['expected'] = dict(events=8, head='0' * 64)
    with pytest.raises(EX.HistoryRefused, match='pinned state'): PA.run(r2, 'x', tmp_path / 'o2', log=lambda *x: None)
    r3 = copy.deepcopy(r); r3['prep21']['g2d']['run_record']['sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='differs from its pin'): PA.run(r3, 'x', tmp_path / 'o3', log=lambda *x: None)
    assert _guarded() == before
