"""Tests of the a20 repairs (Codex a19 review). No pixel, no network, no exposure or authorization registration on the live history, no review written.

  * A19-P1 (exposure_dev_v2):
    - the reviewer's probe reproduced: changed role / rule / parent / reanalysis claim now refuse;
    - on scratch histories, every identity field mutated refuses, an undeclared, missing or non-canonical field refuses, and the identical entry
      recovers;
    - a reused name refuses, a fresh unit refuses, and a later validation over development units refuses.
  * A19-C1 (g2_sizing):
    - views_needed_exact equals a brute-force minimum;
    - the deff-inflated requirement is never below it;
    - cluster statistics on known group tables, with deff floored at 1;
    - v_prefix_v2 is monotone in yield and in design effect, capped, and does not proceed without TA evidence;
    - every output carries the working-model label.
  * The prep_a20 stage on frozen post-a17 copies (and, after the a21 G2-D release, the registry / ledger directory frozen in a20):
    - G2-D unchanged (and refused when its recipe differs from the a19 frozen copy);
    - the exact cap <= the a19 cap; the max keys a prefix of the a19 order;
    - the development entry template's rule core;
    - the executor plan; reuse / tamper / pin refusals; the live state byte-identical."""
import copy, json, math, shutil, signal, socket, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from scipy.stats import binom
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD, g2_plan as G2, g2_sizing as GS, prep_a20 as PA, screen_budget as SB

RECIPE = CO.WORK / 'acquisition_recipe_a20_prep.json'; FROZEN = CO.WORK / 'generations/a17/records'; PRE = {}
H64 = lambda c: (c * 64)[:64]


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


@pytest.fixture(scope='session', autouse=True)
def frozen_post_a17_states(tmp_path_factory):
    d = tmp_path_factory.mktemp('post_a17'); shutil.copytree(FROZEN / 'exposure_history', d / 'exposure_history'); shutil.copy2(FROZEN / 'exposure_history_external_anchor.json', d / 'external_anchor.json')
    for f in [d / 'exposure_history', *(d / 'exposure_history').rglob('*'), d / 'external_anchor.json']: f.chmod(0o755 if f.is_dir() else 0o644)
    led = d / 'a1_screen_ledger.jsonl'; shutil.copy2(FROZEN / 'provider_ledger/a1_screen_ledger.jsonl', led); led.chmod(0o644)
    r = CO.load_json(CO.WORK / 'acquisition_recipe_a17_p4_refresh_execution.json'); ps = r['provider_screen']; live = ps['ledger']['path']
    with SB.ScreenLedger(led, caps=ps['caps'], anchor=d / 'tmp_anchor.json') as L0: st = L0.state()
    (d / 'tmp_anchor.json').unlink(missing_ok=True); ps['ledger'] = dict(path=str(led), registered_state=st); SB.register(r, lambda *a: None, d / 'reg')
    PRE.update(root=str(d / 'exposure_history'), anchors=[str(d / 'external_anchor.json')], led=str(led), state=st, reg=d / 'reg', live=live); real = SB.ledger_for
    def ledger_for(recipe, registry=None):
        if recipe['provider_screen']['ledger']['path'] == PRE['live']:
            recipe = copy.deepcopy(recipe); recipe['provider_screen']['ledger'] = dict(path=PRE['led'], registered_state=PRE['state']); registry = PRE['reg']
        return real(recipe, registry)
    SB.ledger_for = ledger_for
    try: yield
    finally: SB.ledger_for = real


# ------------------------------------------------------------------------------------------------ A19-P1: exposure_dev_v2
def _dev(**kw):
    e = dict(schema=EX.SCHEMA, name='dev', test_identity=H64('a'), mode=XD.MODE, role=XD.ROLE, rule=XD.RULE, reuses=['A'], captures=['c1'], units=['capture:c1', 'component:x:1'], new_pixel_reads=4, reanalysis_of=None,
             recipe_sha256=H64('b'), source_identity=H64('c'), closure=dict(m6='m', link_radius_m=15.0))
    e.update(kw); return e


def test_reviewer_probe_now_refuses_every_changed_field():
    base = _dev()
    class H:
        def entries(self): return [base]
    for k, v in (('role', 'validation'), ('rule', 'other'), ('reuses', ['missing']), ('reanalysis_of', 'other')):
        e = copy.deepcopy(base); e[k] = v
        with pytest.raises(EX.HistoryRefused): XD.register(H(), e)


@pytest.fixture
def scratch(tmp_path):
    H = EX.History(tmp_path / 'h', [tmp_path / 'anchor.json']); H.__enter__(); H.initialize(dict(authorization='scratch', statement='test', imports=[]))
    EX.register(H, dict(schema=EX.SCHEMA, mode='test', reanalysis_of=None, new_pixel_reads=4, closure={}, name='A', test_identity='tA', captures=['c1', 'c2'], units=['capture:c1', 'capture:c2', 'component:x:1']))
    EX.register(H, dict(schema=EX.SCHEMA, mode='test', reanalysis_of=None, new_pixel_reads=2, closure={}, name='B', test_identity='tB', captures=['c7'], units=['capture:c7']))
    yield H
    H.__exit__()


@pytest.mark.parametrize('field, value', [('role', 'validation'), ('rule', 'development-on-exposed-v1'), ('mode', 'test'), ('reuses', ['A', 'B']), ('reuses', ['B']), ('reanalysis_of', 'A'), ('recipe_sha256', H64('d')), ('source_identity', H64('e')),
                                          ('new_pixel_reads', 5), ('closure', dict(m6='other', link_radius_m=15.0)), ('captures', ['c2']), ('units', ['capture:c1']), ('name', 'dev_other'), ('schema', 'other')])
def test_recovery_requires_the_exact_canonical_entry(scratch, field, value):
    e = _dev(); assert XD.register(scratch, e)[1] == 'registered' and XD.register(scratch, copy.deepcopy(e))[1] == 'recovered'
    n = len(scratch.events); m = copy.deepcopy(e); m[field] = value
    with pytest.raises(EX.HistoryRefused): XD.register(scratch, m)
    assert len(scratch.events) == n   # nothing appended


@pytest.mark.parametrize('mutate, w', [(lambda e: e.pop('recipe_sha256'), 'lacks'), (lambda e: e.update(extra=1), 'undeclared fields'), (lambda e: e.update(units=['component:x:1', 'capture:c1']), 'sorted list'),
                                       (lambda e: e.update(captures=[]), 'non-empty'), (lambda e: e.update(new_pixel_reads=-1), 'non-negative'), (lambda e: e.update(new_pixel_reads=True), 'non-negative'),
                                       (lambda e: e.update(recipe_sha256='x'), 'sha256'), (lambda e: e.update(closure={}), 'closure'), (lambda e: e.update(rule='other'), 'needs mode')])
def test_incomplete_or_noncanonical_entries_refuse_before_anything(scratch, mutate, w):
    e = _dev(); mutate(e); n = len(scratch.events)
    with pytest.raises(EX.HistoryRefused, match=w): XD.register(scratch, e)
    assert len(scratch.events) == n


def test_rule_core_name_reuse_fresh_units_and_later_validation(scratch):
    with pytest.raises(EX.HistoryRefused, match='not yet exposed'): XD.register(scratch, _dev(units=['capture:c1', 'component:x:9']))
    with pytest.raises(EX.HistoryRefused, match='does not name'): XD.register(scratch, _dev(reuses=['A'], captures=['c7'], units=['capture:c7']))
    with pytest.raises(EX.HistoryRefused, match='must name registered'): XD.register(scratch, _dev(reuses=['Z']))
    assert XD.register(scratch, _dev())[1] == 'registered'
    with pytest.raises(EX.HistoryRefused, match='registered for another test'): XD.register(scratch, _dev(test_identity=H64('f')))   # a new test under a used name
    with pytest.raises(EX.HistoryRefused, match='exposed by another test'): EX.register(scratch, dict(schema=EX.SCHEMA, mode='test', reanalysis_of=None, new_pixel_reads=1, closure={}, name='V', test_identity='tV', captures=['c1'], units=['capture:c1']))
    assert XD.check(scratch, _dev()) == ['A'] and XD.check_units(scratch, ['c1'], ['capture:c1'], ['A']) == ['A']


# ------------------------------------------------------------------------------------------------ A19-C1: g2_sizing
def test_views_needed_exact_is_the_brute_force_minimum():
    for p in (0.05, 0.17, 0.3, 0.5, 0.83):
        for t in (1, 3, 10, 25):
            n = GS.views_needed_exact(p, t, 0.95); b = next(m for m in range(t, 5000) if binom.sf(t - 1, m, p) >= 0.95); assert n == b, (p, t, n, b)
    for p in (0.1635, 0.39):
        n = GS.views_needed_exact(p, 100); assert binom.sf(99, n, p) >= 0.95 and binom.sf(99, n - 1, p) < 0.95
    assert GS.views_needed_exact(0.0, 100) is None and GS.views_needed_exact(0.2, 100) > GS.views_needed_exact(0.4, 100) and GS.views_needed_exact(0.1635, 100) == 707   # a19 searched 708 here
    assert all(GS.needed_with_deff(p, 100, 0.95, d) >= GS.views_needed_exact(p, 100) for p in (0.2, 0.4) for d in (1.0, 2.0, 5.0)) and GS.needed_with_deff(0.4, 100, 0.95, 5.0) > GS.needed_with_deff(0.4, 100, 0.95, 1.0)


def test_cluster_statistics_known_answers():
    hom = GS.cluster_rate([(8, 20), (8, 20), (8, 20), (8, 20)]); assert hom['p_hat'] == 0.4 and hom['deff'] == 1.0 and hom['lower'] == pytest.approx(G2.wilson_low(32, 80), abs=1e-6)   # no between-group variation: deff floored at 1
    het = GS.cluster_rate([(20, 20), (0, 20), (20, 20), (0, 20)]); assert het['p_hat'] == 0.5 and het['deff'] > 10 and het['lower'] < GS.cluster_rate([(10, 20)] * 4)['lower'] and het['n_eff'] < 10
    assert GS.cluster_rate([])['lower'] == 0.0 and 'working model' in het['model']
    c = GS.cluster_count_rate([(5, 10), (5, 10), (5, 10)]); assert c['rate'] == 0.5 and c['deff'] == 1.0 and 0 < c['lower'] < 0.5
    assert GS.cluster_count_rate([(10, 10), (0, 10), (10, 10)])['deff'] > 1 and GS.cluster_count_rate([])['lower'] == 0.0


def test_v_prefix_v2_monotone_capped_and_gated():
    O = pd.read_parquet(Path(CO.load_json(RECIPE)['prep20']['prep_a19']['record']).parent / 'g2v_order.parquet'); cap = 586; ta = dict(min_pairs_per_face=10, min_pairs=30)
    def dev(p, spread=0.0, tao=12, groups=32, n=20):
        rows = [(int(round(n * min(1.0, max(0.0, p + (spread if i % 2 else -spread))))), n) for i in range(groups)]
        return dict(faces={f: rows for f in G2.FACES}, meta=[(9, 10)] * groups, ta={f: [(tao, 10)] * groups for f in G2.FACES})
    hi, mid, lo = GS.v_prefix_v2(O, dev(0.5), cap, ta), GS.v_prefix_v2(O, dev(0.4), cap, ta), GS.v_prefix_v2(O, dev(0.25), cap, ta)
    assert 0 < hi['groups'] <= mid['groups'] <= lo['groups'] <= cap and hi['proceed'] and 'working model' in mid['model']
    spread = GS.v_prefix_v2(O, dev(0.4, spread=0.3), cap, ta); assert spread['estimator_ok']['0']['deff'] > 1 and spread['groups'] >= mid['groups']   # between-group variation lengthens it
    assert not GS.v_prefix_v2(O, dev(0.4, tao=0), cap, ta)['proceed'] and GS.v_prefix_v2(O, dev(0.4), 5, ta)['groups'] <= 5


# ------------------------------------------------------------------------------------------------ the prep_a20 stage
def _recipe():
    r = copy.deepcopy(CO.load_json(RECIPE)); r['exposure_history'] = dict(r['exposure_history'], root=PRE['root'], anchors=PRE['anchors']); return r


def _guarded():
    r = CO.load_json(RECIPE); h = Path(r['exposure_history']['root']); fs = [h / 'chain.jsonl', h / 'anchor.json', *map(Path, r['exposure_history']['anchors']), Path(PRE['live']), CO.WORK / 'generations/a19/source_manifest.json', CO.WORK / 'acquisition_recipe_a19_g2_d.json']
    out = {str(f): CO.sha(f) for f in fs}
    for d in ('reviews', 'provider_authorizations', 'provider_ledger'): out[d] = sorted(str(p.relative_to(CO.WORK)) for p in (CO.WORK / d).rglob('*') if not p.name.endswith('.lock'))
    return out


def _run(tmp, r):
    rp = tmp / 'recipe.json'; rp.parent.mkdir(parents=True, exist_ok=True); CO.save_json(rp, r); return PA.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None)


@pytest.fixture(scope='module', autouse=True)
def frozen_pre_g2d_registry(tmp_path_factory):
    """a21: the G2-D authorization was registered and executed after a20 (as released). The a20 stage certifies G2-D as it stood BEFORE that
    release (unregistered, no ledger), so it replays against the registry and ledger directory frozen in generations/a20/records: a scratch copy of
    the frozen registry, and the G2-D ledger absent exactly as frozen there. The live files are never touched (_guarded)."""
    pre = CO.WORK / 'generations/a20/records'; r = CO.load_json(CO.WORK / 'acquisition_recipe_a19_g2_d.json'); led = r['provider_screen']['ledger']['path']
    assert not (pre / 'provider_ledger' / Path(led).name).exists() and not (pre / 'provider_authorizations' / SB.files(r)[0].name).exists()
    d = tmp_path_factory.mktemp('pre_g2d'); shutil.copytree(pre / 'provider_authorizations', d / 'reg')
    class PrePath(type(Path())):
        def exists(self, *a, **k): return False if str(self) == led else super().exists(*a, **k)
    mp = pytest.MonkeyPatch(); mp.setattr(SB, 'REGISTRY', d / 'reg'); mp.setattr(PA, 'Path', PrePath)
    try: yield
    finally: mp.undo()


@pytest.fixture(scope='module')
def prod(tmp_path_factory, frozen_pre_g2d_registry):
    before = _guarded(); tmp = tmp_path_factory.mktemp('prep20'); mp = pytest.MonkeyPatch()
    def nopix(*a, **k): raise AssertionError('a corpus pixel / archive read was attempted')
    mp.setattr(tarfile, 'open', nopix); import PIL.Image as PI; mp.setattr(PI, 'open', nopix)
    try: rec = _run(tmp, _recipe())
    finally: mp.undo()
    sd = tmp / 'out' / PA.STAGE; o = {k: (pd.read_parquet(sd / v) if v.endswith('.parquet') else CO.load_json(sd / v)) for k, v in PA.OUTPUTS.items()}
    return dict(tmp=tmp, sd=sd, rec=rec, o=o, before=before)


def test_g2d_scope_unchanged(prod, tmp_path):
    u = prod['o']['g2d_unchanged']; assert all(u['checks'].values()) and u['keys']['n'] == 299 and u['caps']['total']['attempts'] == 329 and u['p1_final_state']['events'] == 807
    f = tmp_path / 'g2d.json'; r = CO.load_json(CO.WORK / 'acquisition_recipe_a19_g2_d.json'); r['provider_screen']['caps']['total']['attempts'] = 330; CO.save_json(f, r)
    rr = _recipe(); rr['prep20']['g2d_recipe']['path'] = str(f)
    with pytest.raises(RuntimeError, match='not byte-identical'): _run(tmp_path / 'x', rr)


def test_sizing_v2_exact_labelled_and_prefix_of_a19(prod):
    s = prod['o']['sizing']; c = s['frozen_cap_v2']; a = s['frozen_cap_a19']
    assert c['groups'] <= a['groups'] and c['groups'] == 586 and c['needed_views_by_face']['0'] == 707 and int(a['needed_views']['0']) == 708 and s['exact_minimum']['a19_overshoot_at_floor'] == 1
    assert 'working model' in s['model'] and 'working model' in c['model'] and 'working model' in s['table']['model'] and 'not a verified guarantee' in s['model'] and s['prefix_rule']['function'] == 'g2_sizing.v_prefix_v2'
    V = prod['o']['g2v_keys_max']; V19 = pd.read_parquet(Path(CO.load_json(RECIPE)['prep20']['prep_a19']['record']).parent / 'g2v_keys_max.parquet'); assert V.equals(V19[V19['rank'] < c['groups']].reset_index(drop=True)) and len(V) == s['keys_max_v2']['n'] == 1903


def test_dev_entry_template_and_executor_plan(prod):
    d = prod['o']['dev_entry']; t = d['template']; p = prod['o']['executor_plan']
    assert t['rule'] == XD.RULE and t['mode'] == XD.MODE and t['reuses'][0].startswith('t1b_front_') and t['recipe_sha256'] is None and d['rule_core']['new_units'] == 0 and d['rule_core']['captures'] == 299
    with pytest.raises(EX.HistoryRefused, match='sha256'): XD.validate(dict(t, test_identity=H64('a'), new_pixel_reads=686))   # an incomplete template can never register
    assert p['g2dx']['module'] == 'acquisition/g2_dev.py' and p['g2p']['module'] == 'acquisition/g2_parity.py' and p['g2dx']['views_max'] == 686 and p['g2p']['panoramas'] == 8 and (CO.WORK / p['document']).exists()


def test_stage_reuse_tamper_and_no_side_effects(prod, tmp_path):
    r = _recipe(); assert _run(prod['tmp'], r)['receipt'] == prod['rec']['receipt']
    f = prod['sd'] / PA.OUTPUTS['sizing']; keep = f.read_bytes(); d = CO.load_json(f); d['model'] = 'guaranteed'; CO.save_json(f, d)
    try:
        with pytest.raises(RuntimeError, match='differs from its receipt'): _run(prod['tmp'], r)
    finally: f.write_bytes(keep)
    r2 = _recipe(); r2['exposure_history']['expected'] = dict(events=8, head='0' * 64)
    with pytest.raises(EX.HistoryRefused, match='not at its pinned state'): _run(tmp_path / 'b', r2)
    r3 = _recipe(); r3['prep20']['prep_a19']['manifest_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='generation manifest differs'): _run(tmp_path / 'c', r3)
    assert _guarded() == prod['before']
