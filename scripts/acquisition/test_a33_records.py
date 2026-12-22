"""Tests of the ACTUAL executed a33 G2-DX2 run (Codex a32 review). No request; no new pixel (completed reuse only). The tests check:
  * release: the run record authenticates (g2_dev3 code, the checked execution recipe, every output). The recipe differs from the unchanged base
    (6211b3b0...) only in the four release fields and pins the reviewed a32 preflight (97871936...);
  * scope and registration: exactly the preflighted 800 views / 482 pairs / strata under the same inputs. The registered entry equals the
    preflight entry (443 captures / 873 units); the history is the pin plus exactly that registration, made before the first feature production;
  * evidence: the full feature store and match cache re-authenticate read-only, and their trees equal the execution record;
  * resources: one completed attempt within every per-attempt cap; the central 8 GiB gate START / END rc 0;
  * outcome: the fresh-panel decision, the secondary strata and the pooled diagnostic are recorded apart, with unchanged thresholds and a
    development-only statement;
  * completed reuse: the recorded proof (in-process counters and the no-pixel guard), and a fresh in-process reuse here, identical and
    read-only;
  * live state: only the one registration and the run directory were added; closed ledgers and the allocation register are unchanged."""
import json, os, re, signal, socket, sys, tarfile
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, dev_allocation_v2 as DA, t1b_front as TB, g2_dev3 as M3
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33

W, B = CO.WORK, CO.BULK; EXE = W / 'acquisition_recipe_a33_g2dx2_execution.json'; BASE = W / 'acquisition_recipe_a31_g2dx2.json'; PRE = B / 'a32_g2dx2/g2dx2_preflight'; SD = B / 'a33_g2dx2' / M3.S_RUN.name; XR = W / 'a33_g2dx2_execution_record.json'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


@pytest.fixture(scope='module')
def ctx():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; return M3.context(CO.load_json(EXE))


def _hist():
    h = CO.load_json(EXE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load(); return H


def test_release_and_run_record_authenticate():
    assert CO.sha(BASE) == '6211b3b081ef6aa94b3d4fa215a596b689c3d08d56cf2e7c42fa92e2d872ae51' and CO.sha(PRE / 'g2dx2_preflight.json') == '978719369d658cb7f409738d5869f23b6a6f76956c2810185af27f9d8678b5e9'
    x, b = CO.load_json(EXE), CO.load_json(BASE); assert M3.recipe_core(x) == M3.recipe_core(b) and {k for k in x['g2dx2'] if x['g2dx2'].get(k) != b['g2dx2'].get(k)} == set(M3.EXECUTION_FIELDS)
    assert x['g2dx2']['reviewed_base']['sha256'] == CO.sha(BASE) and x['g2dx2']['preflight_record']['sha256'] == CO.sha(PRE / 'g2dx2_preflight.json') and x['g2dx2']['pixels_released'] is True
    rc = CO.load_json(SD / 'g2dx2.json')['receipt']; assert rc['stage'] == M3.S_RUN.name and rc['code'] == CO.code_hashes(M3.CODE) and rc['recipe_sha256'] == CO.sha(EXE) and set(rc['outputs']) == set(M3.RUN_OUTPUTS)
    assert all(CO.sha(SD / e['path']) == e['sha256'] for e in rc['outputs'].values())
    pi = CO.load_json(PRE / 'g2dx2_preflight.json')['receipt']['inputs']; assert {k: v for k, v in rc['inputs'].items() if k != 'release'} == pi   # the same frozen views / items / pairs / strata / binding / pins
    assert rc['inputs']['release']['preflight_record']['sha256'] == CO.sha(PRE / 'g2dx2_preflight.json')


def test_exact_scope_registration_and_order():
    res = CO.load_json(SD / 'results.json'); assert (res['views'], res['pairs']) == (800, 482) and len(pd.read_parquet(SD / 'matches.parquet')) == 482
    entry, xo = CO.load_json(PRE / 'entry.json'), CO.load_json(SD / 'exposure.json'); assert {k: xo[k] for k in entry} == entry and xo['registration'] == 'registered' and (len(entry['captures']), len(entry['units'])) == (443, 873)
    H = _hist()
    try: assert A33.released(H) and H.entries()[-1] == entry and H.state() == xo['history']['state'] and H.events[-1]['seq'] == 13
    finally: H.__exit__()
    xr = CO.load_json(XR); t = lambda l: re.search(r'\d\d:\d\d:\d\d', l).group(0)
    reg, feat, ev = t(xr['registration']['order']['registered']), t(xr['registration']['order']['first_feature_production_reported']), xr['registration']['history']['event']['at'][11:19]
    assert ev <= reg <= feat   # the history event, then its log line, then the first feature production (same day)
    A = M3.attempt_log(SD, entry); assert [a['event'] for a in A] == ['start', 'end'] and A[0]['state'] == 'fresh' and A[1]['status'] == 'completed'


def test_evidence_reauthenticates_read_only(ctx):
    t0 = M3.tree(SD.parent); v = M3.verify_completed(ctx, SD); assert v == dict(shards=1, feature_files=2, views=800, verified=800, chunks=5, cache_files=10) and M3.tree(SD.parent) == t0
    xr = CO.load_json(XR); assert xr['evidence']['features']['tree'] == M3.tree(SD / 'features') and xr['evidence']['matches']['tree'] == M3.tree(SD / 'matches_chunks') and xr['evidence']['run_record']['sha256'] == CO.sha(SD / 'g2dx2.json')


def test_resources_within_caps_and_the_gate():
    res = CO.load_json(SD / 'results.json'); caps = CO.load_json(EXE)['g2dx2']['resources']['caps']
    for phase in ('production', 'matching', 'scoring'):
        u = res['usage'][phase]; assert u['cpu_seconds'] <= caps['cpu_seconds'] and u['wall_seconds'] <= caps['wall_seconds'] and u['storage_bytes'] <= caps['storage_bytes']
    xr = CO.load_json(XR); q = xr['gate']['queue']; assert len(q) == 3 and 'queued (need 8G)' in q[0] and 'START' in q[1] and q[2].endswith('END rc=0') and xr['gate']['time']['exit_status'] == 0 and xr['gate']['time']['max_rss_kib'] < 8 * 2 ** 20
    assert xr['gate']['workers'] == dict(producer=4, matcher=4) and res['attempt'] == 1


def test_development_outcome_recorded_apart_with_unchanged_thresholds():
    res, dg, xr = CO.load_json(SD / 'results.json'), CO.load_json(SD / 'diagnostics.json'), CO.load_json(XR)
    x = CO.load_json(EXE)['g2dx2']; assert x['te_selection'] == dict(rule='reading-selection-v2', margin_deg=1.0, max_median_deg=1.0) and x['ta_selection'] == dict(rule='reading-selection-v2', margin_deg=10.0) and x['tilt_strata_deg'] == [1.0, 1.5, 2.0, 3.0]
    o = xr['outcome']; assert o['fresh_panel']['te']['selected'] == res['te']['selected'] and o['fresh_panel']['ta']['selected'] == res['ta']['selected'] is None and 'development only' in o['role'] and 'no face is qualified' in o['role']
    assert res['te']['readings'][res['te']['selected']]['worst_face'] <= 1.0 and res['te']['margin_deg'] >= 1.0   # the frozen rule's own criteria, as computed
    assert set(dg) == {'strata', 'pooled'} and 'diagnostic only' in dg['pooled']['role'] and o['pooled_diagnostic'] == dg['pooled'] and 'no G2-V sizing here' in res['statement']


def test_completed_reuse_identical_and_read_only(monkeypatch):
    ru = CO.load_json(W / 'a33_reuse_evidence.json'); assert ru['ok'] and not any(ru['in_process']['calls'].values()) and ru['guarded']['guard']['refused_attempts'] == [] and ru['run_record']['sha256'] == CO.sha(SD / 'g2dx2.json')
    def no(*a, **k): raise AssertionError('production / matching / pixel read on completed reuse')
    monkeypatch.setattr(CM, 'produce_features', no); monkeypatch.setattr(TB, 'match_pairs', no); monkeypatch.setattr(tarfile, 'open', no)
    import PIL.Image as PI; monkeypatch.setattr(PI, 'open', no)
    t0, H = M3.tree(SD.parent), _hist()
    try: h0 = H.state()
    finally: H.__exit__()
    assert M3.run(CO.load_json(EXE), CO.sha(EXE), B / 'a33_g2dx2', log=lambda *a: None) == CO.load_json(SD / 'g2dx2.json') and M3.tree(SD.parent) == t0
    H = _hist()
    try: assert H.state() == h0
    finally: H.__exit__()


def test_live_state_moved_only_by_the_release():
    b, a = CO.load_json(W / 'a33_before_state.json'), CO.load_json(W / 'a33_after_state.json'); assert a['delta']['changed'] == ['history', 'history_entries'] and a['history_entries'] == b['history_entries'] + [CO.load_json(PRE / 'entry.json')['name']]
    assert all(p.startswith('a33_g2dx2/') for p in a['delta']['bulk_added']) and {k: a[k] == b[k] for k in ('allocation_register', 'registry', 'raw_files', 'p1', 'g2d', 'g2p', 'image_pilot', 'g2d2')} == {k: True for k in ('allocation_register', 'registry', 'raw_files', 'p1', 'g2d', 'g2p', 'image_pilot', 'g2d2')}
    st, s, ents = DA.peek(CO.load_json(EXE)['g2dx2']['allocation']['register']); assert st == 'present' and s == b['allocation_register']['register'] and len(ents) == 1
    for g, m in (('a31', '4daa11ba6a4e4026149436b11bbc186eddadfa611fdc1403d2711b508c4e6a17'), ('a32', '190309eeef5aea977bc519c24edcd58a8a446ff5e68e66ad6692e0989bd7ef91')): assert CO.sha(W / f'generations/{g}/source_manifest.json') == m
