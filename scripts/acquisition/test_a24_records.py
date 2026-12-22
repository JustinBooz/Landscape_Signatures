"""Tests of the ACTUAL a24 execution (Codex a23 review release): the G2-P fetch of exactly 240 planned tiles and the local development comparison
of the 32 pinned crops, both with g2_parity_v3. No request, crop read or registration happens in these tests: completed reuse runs with a
refusing transport and refusing crop / render readers.

  * fetch:
      - the record authenticates;
      - the report equals the live ledger: 240 bodies bound by verify_bodies, at most 1 attempt per tile;
      - totals within every cap; the ledger extends its empty registered state only by the planned tiles;
      - completed reuse sends nothing and returns the same record;
  * compare:
      - the record authenticates;
      - the exposure output is the exact a23 development entry, registered;
      - the history is the pin plus exactly that registration;
      - one metric row per pinned view; the verdict is consistent with the rows; failures are recorded, never dropped;
      - completed reuse reads no crop, renders nothing, registers nothing and returns the same record;
  * the closed P1 and G2-D ledgers, the registry and the raw source records are unchanged since the a24 before-state."""
import copy, signal, socket, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, screen_budget as SB, exposure as EX, raw_records as RR, p4_refresh as PR, g2_parity_v3 as GP3

sys.path.insert(0, str(Path(__file__).resolve().parent)); import a30_release_state as A30   # the reviewed a30 release: the only accepted later additions
import a33_release_state as A33   # a33: the one accepted later registration
W, B = CO.WORK, CO.BULK; BASE = W / 'acquisition_recipe_a23_g2p.json'; FX = W / 'acquisition_recipe_a24_g2p_fetch_execution.json'; CX = W / 'acquisition_recipe_a24_g2p_compare_execution.json'
OUT = B / 'a24_g2p'; FREC = OUT / 'g2p_fetch/g2p_fetch.json'; CREC = OUT / 'g2p_compare/g2p_compare.json'; PLAN = B / 'a23_g2p/g2p_plan'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _live():
    r = CO.load_json(BASE); h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); hs = H.state(); ev = list(H.events)
    finally: H.__exit__()
    return dict(history=hs, events=ev, registry=sorted(p.name for p in (W / 'provider_authorizations').iterdir()), ledgers={p.name: CO.sha(p) for p in (W / 'provider_ledger').iterdir() if p.suffix == '.jsonl'})


def _auth(rec, stage, recipe):
    r = CO.load_json(rec); rc = r['receipt']
    assert rc['stage'] == stage and rc['code'] == CO.code_hashes(GP3.CODE) and rc['recipe_sha256'] == CO.sha(recipe) == r['recipe_sha256'] and all(CO.sha(rec.parent / e['path']) == e['sha256'] for e in rc['outputs'].values())
    return r


def _no(*a, **k): raise AssertionError('a request / crop read / render was attempted on completed reuse')


def test_fetch_report_equals_the_ledger_within_caps():
    _auth(FREC, GP3.S_FETCH.name, FX); rep = CO.load_json(OUT / 'g2p_fetch/report.json'); r = CO.load_json(FX); c = r['provider_screen']['caps']
    T = pd.read_parquet(PLAN / 'tiles.parquet'); cfg = r['provider_screen']
    deps = CO.digest(dict(code=CO.code_hashes(GP3.CODE), streetlevel=cfg['streetlevel_pins'], headers=GP3.TILE_HEADERS, timeouts=cfg['timeouts'], retry=cfg['retry']))
    with SB.ledger_for(r) as L:
        assert L.state() == rep['ledger_after'] and PR.own_extension(L, dict(events=0, head='0' * 64), set(T.key))
        got = GP3.verify_bodies(L, T, RR.Store(cfg['raw_store_root']), deps); assert CO.digest(got) == rep['bodies_digest'] and len(got) == rep['bodies']
        per = [L.totals('google', key=k)[0] for k in T.key]; n, d, w = L.totals(); act = L.active_seconds()
    assert set(rep['states']) == set(T.key) and max(per) <= 1 and sum(per) == n <= c['total']['attempts'] and d <= c['total']['decoded_bytes'] and w <= c['total']['wire_bytes'] and act <= c['total']['active_s']
    assert rep['totals_after']['attempts'] == n and rep['slack_left'] == 0 and [p['ledger']['events'] for p in rep['prior']] == [807, 895]
    assert all(v == 'ok' for v in rep['states'].values()) == (len(got) == 240)   # every non-ok tile is recorded as such, never replaced


def test_completed_fetch_reuse_sends_nothing(tmp_path):
    before = _live(); done = CO.load_json(FREC)
    assert GP3.run(CO.load_json(FX), CO.sha(FX), OUT, log=lambda *a: None, http=_no) == done and _live() == before


def test_compare_registration_history_and_per_view_metrics():
    _auth(CREC, GP3.S_CMP.name, CX); base = CO.load_json(BASE); e = base['g2p']['development_entry']; pin = base['exposure_history']['expected']
    xo = CO.load_json(OUT / 'g2p_compare/exposure.json'); assert {k: xo[k] for k in e} == e and xo['registration'] == 'registered'
    live = _live(); later = live['events'][pin['events']:]
    assert later[0]['event'] == 'register' and EX.entry_digest(later[0]['entry']) == EX.entry_digest(e)   # the a24 registration, first after the pin
    g2dx = EX.entry_digest(CO.load_json(B / 'a22_g2dx/g2dx_preflight/entry.json')); g2pj = EX.entry_digest(CO.load_json(B / 'a26_g2pj/g2pj_preflight/entry.json'))
    assert all(ev['event'] == 'register' for ev in later[1:]) and [EX.entry_digest(ev['entry']) for ev in later[1:]] in ([], [g2dx], [g2dx, g2pj], [g2dx, g2pj, A33.digest()])   # then only the released a25 G2-DX, a27 G2-PJ and a33 G2-DX2 registrations, in order
    M = pd.read_parquet(OUT / 'g2p_compare/metrics.parquet'); vd = CO.load_json(OUT / 'g2p_compare/verdict.json'); views = {v['observation_id'] for c in base['g2p']['views'].values() for v in c}
    measured = M[M.observation_id != '']; missing = M[M.observation_id == '']
    assert set(measured.observation_id) <= views and measured.observation_id.is_unique and len(measured) + 4 * len(missing) == 32   # one row per pinned view, or one row per capture whose tile is missing
    assert vd['views'] == len(M) and vd['failed'] == int((~M.passed).sum()) and vd['recovered'] == bool(len(M) and M.passed.all()) and vd['criterion'] == GP3.CRITERION and 'never camera qualification' in vd['scope']
    rec = CO.load_json(CREC)['receipt']; assert rec['inputs']['ledger'] == CO.load_json(OUT / 'g2p_fetch/report.json')['ledger_after'] and rec['inputs']['fetch_record'] == CO.sha(FREC)


def test_completed_compare_reuse_reads_nothing_and_registers_nothing(tmp_path):
    before = _live(); done = CO.load_json(CREC); r = CO.load_json(CX)
    if _a33_released():   # A33 released: the frozen dev_history_extension rule refuses the later development-fresh-v1 registration; the recorded completed-reuse proof stays authenticated in its frozen generation, and the live re-run refuses before any work (the executor binds the recipe, history paths included, so no scratch replay exists)
        with pytest.raises(EX.HistoryRefused, match=A33.entry()['name']): GP3.run(r, CO.sha(CX), OUT, log=lambda *a: None, render=_no, read_crop=_no)
        assert _live() == before and CO.sha(W / 'a24_reuse_evidence.json') == CO.load_json(W / 'generations/a24/source_manifest.json')['files']['config/a24_reuse_evidence.json']
        ru = CO.load_json(W / 'a24_reuse_evidence.json'); assert ru['compare']['identical_record'] and ru['compare']['before'] == ru['compare']['after'] and not any(ru['calls'].values()); return
    assert GP3.run(r, CO.sha(CX), OUT, log=lambda *a: None, render=_no, read_crop=_no) == done and _live() == before


def _a33_released():
    h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); return A33.released(H)
    finally: H.__exit__()


def test_closed_ledgers_registry_and_raw_records_unchanged():
    a = CO.load_json(W / 'a24_before_state.json'); live = _live()
    assert live['ledgers'][Path(a['p1']['path']).name] == a['p1']['sha256'] and live['ledgers'][Path(a['g2d']['path']).name] == a['g2d']['sha256'] and sorted(set(live['registry']) - A30.extras()['registry']) == a['registry']
    srcs = sorted(p for p in (W / 'raw_source_records').rglob('*') if p.is_file() and 'bytes' not in p.parts); assert len(srcs) == a['raw_records'] + A30.extras()['raw']   # the tile bodies are byte objects; the source records are unchanged


def test_maker_pins_absolute_paths_and_the_a24_recipes_resolve_from_the_repository_root(tmp_path, monkeypatch):
    """a24 finding: the executed recipes pin the base as a repository-relative path (the maker stored its argument as given). The digest pin keeps them
    exact, and every a24 run started from the repository root. The maker now stores resolved absolute paths; checked here on scratch output."""
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import make_g2_dev_parity_execution_recipe as MK
    for p in (FX, CX):
        rb = CO.load_json(p)['g2p']['reviewed_base']; assert not Path(rb['path']).is_absolute() and CO.sha(W.parents[1] / rb['path']) == rb['sha256'] == CO.sha(BASE)
    monkeypatch.chdir(W.parents[1]); rel_base, rel_plan = BASE.relative_to(W.parents[1]), PLAN / 'g2p_plan.json'   # the repository root every a24 run started from
    out, _ = MK.make('g2p', 'compare', rel_base, rel_plan, tmp_path / 'c.json'); e = CO.load_json(out)
    assert Path(e['g2p']['reviewed_base']['path']).is_absolute() and Path(e['g2p']['preflight_record']['path']).is_absolute() and e['g2p']['reviewed_base']['sha256'] == CO.sha(BASE)
