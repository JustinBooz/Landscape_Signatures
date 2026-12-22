"""Synthetic certification of prep_a27 (a27; Codex a26 review A26-P1), plus refusals on the real pins before any compute. No pixel, request or
registration.
  * the vectorised formulas equal g2_sizing on random group lists:
      - TA bound, including a variance ratio below 1;
      - estimator-ok bound;
      - the views rule (needed_with_deff <= N);
      - the TA rule;
  * te_select equals g2_dev.te_tables on synthetic captures;
  * te_bootstrap: a resolvable panel (large recorded tilts) is accepted nearly always, an unresolvable one (zero tilt) never;
  * certify_forecast: huge rates certify, zero evidence never;
  * dev_plan:
      - takes whole tail groups from the END, outside the buffer;
      - is the smallest set reaching the panel's capture pairs;
      - excludes existing records;
      - reports NO TRANCHE when the tail is too small;
  * stage refusals: a changed a19 recipe, a changed G2-DX recipe and a moved history pin all refuse before compute."""
import copy, math, signal, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, prep_a27 as P27, g2_sizing as GS, g2_dev as GD, google_ta as GT, exposure as EX

FACES = P27.FACES


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 600 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(600)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def test_vectorised_bounds_equal_g2_sizing():
    rng = np.random.default_rng(1)
    for trial in range(200):
        G = int(rng.integers(2, 40)); C = rng.integers(1, 30, G); lam = rng.uniform(0.0, 0.2); O = rng.poisson(lam * C * rng.uniform(0.2, 3.0, G))
        groups = list(zip(O.tolist(), C.tolist())); ref = GS.cluster_count_rate(groups); q = P27.raw_count(groups)
        assert abs(float(P27.ta_lower_vec(np.array([q['O']], float), float(q['C']), q['deff'], q['ratio'], 0.95)[0]) - ref['lower']) <= 1e-6, (trial, groups)
        N = rng.integers(1, 40, G); K = rng.binomial(N, rng.uniform(0.05, 0.95, G)); g2 = list(zip(K.tolist(), N.tolist())); r2 = GS.cluster_rate(g2); e = P27.raw_rate(g2)
        assert abs(float(P27.est_lower_vec(np.array([e['K']], float), float(e['N']), e['deff'], 0.95)[0]) - r2['lower']) <= 1e-6, (trial, g2)
    assert any(P27.raw_count([(0, 5), (1, 5), (0, 5), (1, 5)])['ratio'] < 1 for _ in [0])   # the unfloored ratio case is exercised


def test_views_rule_and_ta_rule_equal_their_definitions():
    for p in (0.01, 0.05, 0.2, 0.47, 0.8):
        for deff in (1.0, 2.5, 9.24):
            n = GS.needed_with_deff(p, 100, 0.95, deff)
            for N in (n - 1, n, n + 1, 3 * n):
                assert bool(P27.est_certifies(np.array([p]), 1.0, N, 100, 0.95, deff)[0]) == (N >= n), (p, deff, N, n)
    L = {f: np.array([v]) for f, v in zip(FACES, (0.01, 0.02, 0.03, 0.04))}
    need = max([10 / 0.01, 10 / 0.02, 10 / 0.03, 10 / 0.04, 30 / 0.1])
    for C in (need - 1, need, need + 1): assert bool(P27.ta_certifies(L, C, 10, 30)[0]) == (C >= need)


def _synthetic_panel(tilt_deg, n_caps=60, groups=20, seed=3):
    rng = np.random.default_rng(seed); meta, rows, grp = {}, [], {}
    for i in range(n_caps):
        c = f'c{i:03d}'; t = math.radians(tilt_deg); meta[c] = dict(heading_deg=float(rng.uniform(0, 360)), pitch_rad=float(rng.choice([-1, 1]) * t * rng.uniform(0.7, 1.0)), roll_rad=float(rng.choice([-1, 1]) * t * rng.uniform(0.7, 1.0)))
        grp[c] = f'g{i % groups}'
        for f in FACES:
            pp, pr = GT.face_tilt(meta[c]['heading_deg'], meta[c]['pitch_rad'], meta[c]['roll_rad'], f, next(iter(GT.TE_READINGS)))
            rows.append(dict(observation_id=f'{c}_{int(f)}', capture=c, face_deg=f, est_pitch=pp + rng.normal(0, 0.3), est_roll=pr + rng.normal(0, 0.3)))
    return pd.DataFrame(rows), meta, grp


def test_te_select_and_bootstrap_known_answers():
    sel = dict(rule='reading-selection-v2', margin_deg=1.0, max_median_deg=1.0)
    for tilt, expect in ((4.0, 1.0), (0.0, 0.0)):
        T, meta, grp = _synthetic_panel(tilt); te = GD.te_tables(T, meta, sel); R, names = P27.te_residuals(T, meta, grp)
        x = P27.te_select(R.face.values, R[[f'res_{i}' for i in range(len(names))]].values, names=names)
        assert names[x[0]] == te['best'] and abs(x[2] - te['margin_deg']) < 1e-3
        b = P27.te_bootstrap(R, len(names), sel, 20, 200, np.random.default_rng(5), winner=0)
        assert abs(b['share_frozen_rule_selects'] - expect) < 0.05, (tilt, b)


def _ctx(o_rate, n_pairs=268, k_rate=0.5, views=100):
    dev = {f: [(int(round(o_rate * 20)), 20)] * (n_pairs // 20) for f in FACES}; trs = {f: GS.cluster_count_rate(dev[f]) for f in FACES}
    ev = {f: [(int(k_rate * 10), 10)] * (views // 10) for f in FACES}; frs = {f: GS.cluster_rate(ev[f]) for f in FACES}; mr = GS.cluster_rate([(10, 10)] * 30)
    return dict(trs=trs, frs=frs, raw_ta={f: P27.raw_count(dev[f]) for f in FACES}, raw_est={f: P27.raw_rate(ev[f]) for f in FACES}, mr=mr, views_at_cap={f: 709 for f in FACES}, pairs_at_cap=1331, pf=10, tot=30, target=100, conf=0.95, nd=4000, rng=np.random.default_rng(7))


def test_certify_forecast_known_answers():
    hi = P27.certify_forecast(_ctx(0.5), 2000, {f: 2000 for f in FACES}); assert hi['p_certify'] > 0.99
    lo = P27.certify_forecast(_ctx(0.0), 0, {}); assert lo['p_certify'] == 0.0 and lo['p_ta'] == 0.0
    a = P27.certify_forecast(_ctx(0.05), 100, {f: 100 for f in FACES}); b = P27.certify_forecast(_ctx(0.05), 3000, {f: 3000 for f in FACES}); assert b['p_ta'] >= a['p_ta']


def _plan_inputs(n_tail=300, cap=50, pairs=3):
    G = pd.DataFrame(dict(group=[f'g{i}' for i in range(cap + n_tail)], order_rank=list(range(cap + n_tail)), tier=['held_g2v_cap'] * cap + ['order_tail'] * n_tail, captures=4, units=6, capture_pairs=pairs,
                          **{f'views_{int(f)}': 2 for f in FACES}))
    K = pd.DataFrame([dict(capture=f'{g}_c{j}', provider_id='x', group=g, tier=t, order_rank=r, split='train', e=0.0, n=0.0, block='0:0', prov_views=1, existing_record=('p4' if j == 0 and r % 7 == 0 else ''), faces='0')
                      for g, t, r in zip(G.group, G.tier, G.order_rank) for j in range(2)])
    base = dict(prep19=dict(g2=dict(caps=dict(per_attempt_bytes=262144, mean_bytes_cap=32768, retry_share=0.1, deadline_s=90.0, interval_s=1.0, max_wait_s=900.0))))
    return G, K, base


def test_dev_plan_rule_known_answer():
    G, K, base = _plan_inputs(); ctx = _ctx(0.05); ctx.update(R=pd.DataFrame(dict(group=['g'] * 5, face=[0.0] * 5, res_0=[0.1] * 5, res_1=[2.0] * 5)), n_res=2, winner=0, sel=dict(margin_deg=1.0, max_median_deg=1.0), dev_groups=32, te_groups=23)
    prm = dict(extension_buffer_groups=20, plan_step_groups=25, certify_target_probability=0.8, bootstrap_resamples=50)
    keys, plan = P27.dev_plan(G, K, dict(ta=dict()), ctx, base, prm, cap=50)
    need = max(ctx['trs'][f]['capture_pairs'] for f in FACES); k = math.ceil(need / 3); sel = set(G.group[-k:])
    assert plan['tranche']['groups'] == k and set(keys.group) == sel and keys.order_rank.min() >= 50 + 20 and (keys.existing_record == '').all()
    assert plan['tranche']['keys'] == 2 * k - sum(1 for g in sel if int(g[1:]) % 7 == 0) and plan['caps']['max_attempts'] == math.ceil(plan['tranche']['keys'] * 1.1)
    G2_, K2, _ = _plan_inputs(n_tail=60, pairs=3); keys2, plan2 = P27.dev_plan(G2_, K2, dict(ta=dict()), ctx, base, prm, cap=50)
    assert plan2['status'].startswith('NO TRANCHE') and len(keys2) == 0


def _recipe():
    W = CO.WORK; return CO.load_json(W / 'acquisition_recipe_a27_prep.json')


@pytest.mark.parametrize('what', ['base19', 'g2dx_recipe', 'history'])
def test_stage_refuses_changed_pins_before_compute(tmp_path, what, monkeypatch):
    r = copy.deepcopy(_recipe()); called = []
    monkeypatch.setattr(P27, 'compute', lambda *a, **k: called.append(1))
    if what == 'base19': r['prep27']['base19']['sha256'] = '0' * 64; m = 'a19 preparation recipe differs'
    elif what == 'g2dx_recipe': r['prep27']['g2dx_recipe']['sha256'] = '0' * 64; m = 'G2-DX execution recipe differs'
    else: r['exposure_history']['expected'] = dict(events=11, head=r['exposure_history']['expected']['head']); m = 'not at its pinned state'
    with pytest.raises((RuntimeError, EX.HistoryRefused), match=m): P27.run(r, CO.digest(r), tmp_path, log=lambda *a: None)
    assert not called and not (tmp_path / P27.STAGE / 'prep_a27.json').exists()
