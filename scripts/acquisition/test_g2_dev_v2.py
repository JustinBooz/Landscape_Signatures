"""Certification of the G2-DX executor v2 (a22; the Codex a21 completed-reuse / identity binding applied to G2-DX; NOT executed beyond the
preflight). Fixtures are the a21 ones, unchanged: a fake producer (bound shard format), a scripted matcher, a scratch exposure history with a
T1b-like parent entry and synthetic captures / views / records. No corpus pixel, no network.

  * the a21 known answers hold under v2:
      - the generating readings are selected and registration precedes the first pixel;
      - yields are recorded;
      - the documented power gap of the a19 statistic;
  * completed reuse is read-only: an absent registration refuses, is never registered, and nothing is produced;
  * the gate authenticates the preflight record before use, refusing:
      - a missing output;
      - a tampered output;
      - a preflight made from other inputs;
      - a tampered base;
  * the history rule: a later fresh registration refuses before registration; a later development-only one does not."""
import copy, importlib.util, json, shutil, socket, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_dev_v2 as GD2, google_ta as GT

_spec = importlib.util.spec_from_file_location('g2dx_a21_test_helpers', Path(__file__).with_name('test_g2_dev.py')); H21 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(H21)   # the a21 world, producer and matcher, unchanged


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setattr(CM, 'produce_features', lambda *a, **k: (_ for _ in ()).throw(AssertionError('the real producer was called')))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def _flow(tmp, ctx, calls=None, mcalls=None):
    calls = [] if calls is None else calls; ctx['producer'] = H21._producer(H21._te_truth(ctx, GT.TE_PREDECLARED), calls, (ctx['history']['root'], ctx['history']['anchors'])); ctx['pool_factory'] = H21._matches(ctx, GT.PREDECLARED, mcalls)
    base = copy.deepcopy(ctx['recipe']); bp = tmp / 'base.json'; CO.save_json(bp, base); over = lambda r: dict(ctx, recipe=r, g=r['g2dx'])
    GD2.run(base, CO.sha(bp), tmp / 'out', log=lambda *a: None, context_override=over); pr = tmp / 'out' / GD2.S_PRE.name / f'{GD2.S_PRE.name}.json'
    ex = copy.deepcopy(base); ex['g2dx'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(bp), sha256=CO.sha(bp)), preflight_record=dict(path=str(pr), sha256=CO.sha(pr))); ep = tmp / 'exec.json'; CO.save_json(ep, ex)
    return ex, ep, over, calls


def _go(tmp, ex, ep, over): return GD2.run(ex, CO.sha(ep), tmp / 'out', log=lambda *a: None, context_override=over)


def _names(ctx):
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__()
    try: H.load(); return [e['name'] for e in H.entries()]
    finally: H.__exit__()


def _snapshot(ctx, d):
    h = ctx['history']; shutil.copytree(h['root'], d / 'h'); shutil.copy2(h['anchors'][0], d / 'anchor.json')


def _restore(ctx, d):
    h = ctx['history']; shutil.rmtree(h['root']); shutil.copytree(d / 'h', h['root']); shutil.copy2(d / 'anchor.json', h['anchors'][0])


def test_known_answers_hold_and_completed_reuse_is_read_only(tmp_path):
    ctx = H21._world(tmp_path); ex, ep, over, calls = _flow(tmp_path, ctx); snap = tmp_path / 'snap'; _snapshot(ctx, snap)
    rec = _go(tmp_path, ex, ep, over); res = CO.load_json(tmp_path / 'out/g2dx/results.json'); exp = CO.load_json(tmp_path / 'out/g2dx/exposure.json')
    assert calls == [80] and res['te']['selected'] == GT.TE_PREDECLARED and res['ta']['selected'] == GT.PREDECLARED and exp['registration'] == 'registered' and res['te']['a19_statistic']['selected'] is None and 'development instrument' in res['statement']
    assert _go(tmp_path, ex, ep, over)['receipt'] == rec['receipt'] and calls == [80]   # completed reuse: exact registration present, nothing produced
    _restore(ctx, snap)   # the history as it was before the registration (a valid earlier state)
    with pytest.raises(EX.HistoryRefused, match='no exact registration'): _go(tmp_path, ex, ep, over)
    assert not any(n.startswith('g2dx_dev2_') for n in _names(ctx)) and calls == [80]   # reuse never registers and never produces


def test_gate_authenticates_the_preflight_before_use(tmp_path):
    ctx = H21._world(tmp_path); ex, ep, over, calls = _flow(tmp_path, ctx); sd = tmp_path / 'out/g2dx_preflight'
    f = sd / 'pairs.parquet'; good = f.read_bytes(); f.unlink()
    with pytest.raises(RuntimeError, match='output pairs is missing or differs'): _go(tmp_path, ex, ep, over)
    f.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(RuntimeError, match='output pairs is missing or differs'): _go(tmp_path, ex, ep, over)
    f.write_bytes(good); ctx2 = dict(ctx, items=ctx['items'][:-1])   # live inputs differ from the preflight's
    with pytest.raises(RuntimeError, match='other inputs'): GD2.run(ex, CO.sha(ep), tmp_path / 'out', log=lambda *a: None, context_override=lambda r: dict(ctx2, recipe=r, g=r['g2dx']))
    bp = Path(ex['g2dx']['reviewed_base']['path']); b = bp.read_bytes(); bp.write_bytes(b + b' ')
    with pytest.raises(RuntimeError, match='reviewed base recipe is missing or differs'): _go(tmp_path, ex, ep, over)
    bp.write_bytes(b); assert calls == [] and not any(n.startswith('g2dx_dev2_') for n in _names(ctx))   # nothing produced, nothing registered


def test_history_rule_admits_only_development_registrations(tmp_path):
    ctx = H21._world(tmp_path); ex, ep, over, calls = _flow(tmp_path, ctx); snap = tmp_path / 'snap'; _snapshot(ctx, snap); h = ctx['history']
    H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load(); EX.register(H, dict(schema=EX.SCHEMA, name='fresh_later', test_identity='fl', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['z9'], units=['capture:z9'], closure={})); H.__exit__()
    with pytest.raises(EX.HistoryRefused, match='not a development-only entry'): _go(tmp_path, ex, ep, over)
    assert calls == []
    _restore(ctx, snap); c0 = sorted(ctx['V'].capture)[0]; u0 = sorted(ctx['closure'].units(c0, float(ctx['pos'].at[c0, 'e']), float(ctx['pos'].at[c0, 'n'])))
    other = dict(schema=EX.SCHEMA, name='g2p_dev2_other', test_identity=CO.digest('other'), mode=XD2.MODE, role=XD2.ROLE, rule=XD2.RULE, reuses=['t1b_front_synthetic'], captures=[c0], units=u0, new_pixel_reads=4, reanalysis_of=None, recipe_sha256=CO.digest('r'), source_identity=CO.digest('s'), closure=dict(m6='synthetic'))
    H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load(); XD2.register(H, other); H.__exit__()
    _go(tmp_path, ex, ep, over); names = _names(ctx); assert calls == [80] and names[-2] == 'g2p_dev2_other' and names[-1].startswith('g2dx_dev2_')
    with pytest.raises(EX.HistoryRefused):
        H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load()
        try: GD2.dev_history_extension(H, dict(events=0, head='f' * 64), 'x')
        finally: H.__exit__()
