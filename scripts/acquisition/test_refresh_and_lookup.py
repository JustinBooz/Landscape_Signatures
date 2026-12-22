"""Tests of the exact-id refresh stage (A1-P1 plan) and the guarded legacy lookup (protected-read follow-up of the a2 review). A separate process from
test_provider_screen.py: each stage's import-closure guard refuses modules outside its own code identity, so stages with different identities are tested
in separate processes. CPU; scratch copies of the authorization ledger; fake connections behind the real transport; real sockets refused."""
import gzip, json, re, shutil, socket, sys
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, provider_screen as PS, screen_budget as SB, transport as TR


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)


class Router:
    def __init__(self): self.calls = []
    def respond(self, host, target, headers): raise AssertionError('no route')
    def factory(self, host, timeout):
        router = self
        class Resp:
            def __init__(s, status, body, hdrs): s.status = status; s.data = gzip.compress(body, mtime=0) if status == 200 else body; s.h = {'content-length': str(len(s.data)), **({'content-encoding': 'gzip'} if status == 200 else {}), **hdrs}; s.length = len(s.data)
            def getheader(s, k): return s.h.get(k.lower())
            def read1(s, n): c = s.data[:n]; s.data = s.data[n:]; s.length = len(s.data); return c
        class Conn:
            sock = None; raw = None; deadline = None
            def request(s, method, target, headers=None): router.calls.append((host, target)); s.r = Resp(*router.respond(host, target, headers or {}))
            def getresponse(s): return s.r
            def close(s): pass
        return Conn()


class Clock:
    def __init__(self): self.t = 1.8e9
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


REFRESH_KEY = 'a2refresh_pano_nEzPKPFj3q61J9AsxHGB3Q'


def _refresh_env(tmp, network, full_ledger=False):
    """A scratch copy of the authorization ledger. By default it is cut before the first event of the refresh key, i.e. the state before the
    released a5 refresh was executed, so the request path itself is exercised; full_ledger=True keeps the executed refresh (replay)."""
    from acquisition import exact_refresh as XR
    r = CO.load_json(CO.WORK / 'acquisition_recipe_a2_refresh.json'); pin = r['provider_screen']['ledger']
    led = tmp / 'ledger.jsonl'; lines = Path(pin['path']).read_bytes().splitlines(keepends=True)
    if not full_ledger: lines = lines[:next((i for i, l in enumerate(lines) if json.loads(l).get('key') == REFRESH_KEY), len(lines))]
    led.write_bytes(b''.join(lines))
    with SB.ScreenLedger(led, caps=r['provider_screen']['caps'], anchor=tmp / 'tmp_anchor.json') as L0: st = L0.state()   # a fresh anchor for the scratch copy
    (tmp / 'tmp_anchor.json').unlink(missing_ok=True)
    r['provider_screen']['ledger'] = dict(path=str(led), registered_state=st); r['provider_screen']['network'] = network; r['provider_screen']['raw_store_root'] = str(tmp / 'raw')
    rp = tmp / 'refresh.json'; CO.save_json(rp, r); SB.register(r, lambda *a: None, tmp / 'reg'); return XR, r, CO.sha(rp), st


def test_exact_refresh_plans_without_network(tmp_path):
    XR, r, rsha, st = _refresh_env(tmp_path, False)
    XR.run(r, rsha, tmp_path / 'out', log=lambda *a: None, registry=tmp_path / 'reg')
    plan = CO.load_json(tmp_path / 'out/exact_refresh/refresh_plan.json'); rep = CO.load_json(tmp_path / 'out/exact_refresh/refresh_report.json')
    assert rep['items'][0]['state'] == 'planned_not_executed' and plan['items'][0]['linkage']['a1_attempt'] == 307 and plan['shared_allowance']['remaining_attempts'] == 512 - plan['shared_allowance']['before']['attempts']
    with SB.ledger_for(r, tmp_path / 'reg') as L: assert L.state() == st   # nothing reserved


def test_exact_refresh_stores_new_evidence_linked_to_its_a1_attempt(tmp_path):
    XR, r, rsha, st = _refresh_env(tmp_path, True); router = Router()
    def detail(host, target, headers):
        assert host == 'www.google.com' and '2snEzPKPFj3q61J9AsxHGB3Q' in target
        msg = [[1], [None, 'nEzPKPFj3q61J9AsxHGB3Q'], [None, None, None, [[[[256, 512]], [[2048, 4096]]], [512, 512]]], None, None, [[None, [[None, None, 47.114239, 7.26026], [430.0], [40.0, 90.0, 0.0]]]], [None] * 7 + [[2024, 8]]]
        return 200, (")]}'\n" + json.dumps([None, [msg]])).encode(), {}
    router.respond = detail; http = lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory); clock = Clock()
    XR.run(r, rsha, tmp_path / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp_path / 'reg')
    rep = CO.load_json(tmp_path / 'out/exact_refresh/refresh_report.json'); it = rep['items'][0]
    from acquisition import raw_records as RR
    rec = RR.Store(tmp_path / 'raw').get(it['source_record_sha256'])
    assert len(router.calls) == 1 and it['state'] == 'ok' and it['image_sizes'] == [[512, 256], [4096, 2048]] and it['tile_size'] == [512, 512] and 'NEW a2 response' in it['evidence']
    assert rec['request']['key'] == 'a2refresh_pano_nEzPKPFj3q61J9AsxHGB3Q' and rep['ledger_after']['attempts'] == rep['ledger_before']['attempts'] + 1
    with SB.ledger_for(r, tmp_path / 'reg') as L: assert len(L.history('google', 'pano_nEzPKPFj3q61J9AsxHGB3Q')) == 1   # the a1 attempt is untouched


def test_the_executed_a5_refresh_replays_from_the_ledger_with_zero_requests(tmp_path):
    from acquisition import raw_records as RR
    XR, r, rsha, st = _refresh_env(tmp_path, True, full_ledger=True)
    with SB.ledger_for(r, tmp_path / 'reg') as L: H = L.history('google', REFRESH_KEY)
    done = [c for q, c in H if c is not None]; assert len(H) == 1 and done[0]['attempt'] == 324 and done[0]['record']['state'] == 'ok'   # one attempt of the two allowed
    d = done[0]['result']['records'][0]['source_record_sha256']; real = RR.Store(CO.load_json(CO.WORK / 'acquisition_recipe_a2_refresh.json')['provider_screen']['raw_store_root']); st2 = RR.Store(tmp_path / 'raw'); st2._atomic(st2.path(d), real.path(d).read_bytes())
    router = Router(); http = lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory); clock = Clock()
    XR.run(r, rsha, tmp_path / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp_path / 'reg')
    it = CO.load_json(tmp_path / 'out/exact_refresh/refresh_report.json')['items'][0]
    assert router.calls == [] and it['state'] == 'ok' and it['attempt'] == 324 and it['source_record_sha256'] == d and it['tile_size'] == [512, 512] and it['image_sizes'][3] == [4096, 2048]
    with SB.ledger_for(r, tmp_path / 'reg') as L: assert L.state() == st   # nothing reserved on replay




def test_legacy_lookup_never_returns_held_rows(tmp_path):
    import pyarrow as pa, pyarrow.parquet as pq
    from acquisition import legacy_lookup as LL
    df = pd.DataFrame(dict(source=['google', 'google', 'apple'], source_id=['CAND', 'HELDONLY', 'CAND'], status=['candidate', 'held', 'held'], notes=['ok', 'HELD_CANARY', 'HELD_CANARY2']))
    for c in PS.LEGACY_PAYLOAD:
        if c not in df: df[c] = None
    p = tmp_path / 'ledger.parquet'; pq.write_table(pa.Table.from_pandas(df[PS.LEGACY_PAYLOAD]), p); seen = []
    def spy(path, cols, flt): seen.append(str(flt)); return PS._read(path, cols, flt)
    assert LL.lookup(p, [('google', 'HELDONLY')], reader=spy).empty and 'status' in seen[0] and 'candidate' in seen[0]
    T = LL.lookup(p, [('google', 'CAND'), ('apple', 'CAND')], reader=spy); assert list(zip(T.source, T.source_id)) == [('google', 'CAND')] and 'HELD_CANARY' not in ' '.join(T.notes.astype(str))
    leaky = lambda path, cols, flt: pa.Table.from_pandas(df[PS.LEGACY_PAYLOAD])
    with pytest.raises(RuntimeError, match='non-admitted row'): LL.lookup(p, [('google', 'CAND')], reader=leaky)
