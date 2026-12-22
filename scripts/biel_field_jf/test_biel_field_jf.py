"""Certification battery of the joint visual / geographic field (CPU). Run:
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m pytest -q scripts/biel_field_jf/test_biel_field_jf.py --junitxml <generation>/certify/cpu_tests_jf.xml
Known answers (estimators, scores, limits, effects, nulls, representation) and engineering refusals; see each test's docstring."""
import json, math, os, sys, tempfile
import copy
from pathlib import Path
import numpy as np, pytest, torch
sys.path.insert(0, os.environ.get('JF_PACKAGE_ROOT', '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane'))
from biel_field_jf import contrast as K, synthetic as SY, stages as ST, jfield as JF, adapter as AD, pairs as PR, fitting as JFT
from biel_field_sc import synthetic as SCS, stages as SCST

torch.set_num_threads(2)


def test_driver_loads_real_cli_plan_and_refuses_failed_or_empty_plan(tmp_path):
    """Production startup regression: exercise the driver's exact plan-loading block against the real argparse CLI."""
    import subprocess
    root = Path('/home/jubooz/landscape_signatures')
    src = (Path(__file__).parent / '_run_jf.sh').read_text()
    block = src[src.index('  local failed='):src.index('  while read -r -u 3')]
    script = 'say(){ echo "$*"; }; load_plan(){\n' + block + '\n}; load_plan\n'
    out = tmp_path / 'output'; (out / 'logs').mkdir(parents=True)
    env = dict(os.environ, PY=sys.executable, CLI=str(root / 'scripts/biel_field_jf/biel_field_jf.py'), REC=str(root / 'config/biel_field_jf_recipe_20261021.json'), OUT=str(out), LOG=str(out / 'logs/test.log'))
    for lane in ('A', 'B'):
        r = subprocess.run(['bash', '-c', script], env=dict(env, LANE=lane), capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        cfg = json.loads(Path(env['REC']).read_text())
        expected = [' '.join([kind, group, stage, *args]) for kind, group, stage, args in RL.plan_lines(cfg, lane)]
        assert (out / f'logs/plan_{lane}.txt').read_text().splitlines() == expected and len(expected) > 30
    r = subprocess.run(['bash', '-c', script], env=dict(env, LANE='A', REC=str(tmp_path / 'missing.json')), capture_output=True, text=True)
    assert r.returncode == 1 and 'execution plan refused' in r.stdout
    empty = tmp_path / 'empty.py'; empty.write_text('')
    r = subprocess.run(['bash', '-c', script], env=dict(env, LANE='A', CLI=str(empty)), capture_output=True, text=True)
    assert r.returncode == 1 and 'execution plan empty' in r.stdout


def test_r4_forecast_rejects_every_missing_or_invalid_evaluation_timing_and_sibling_cost():
    sys.path.insert(0, str(Path(__file__).parent)); import forecast_jf as FC
    cfg = json.load(open('/home/jubooz/landscape_signatures/config/biel_field_jf_recipe_20261021.json'))
    m = _example_measurements(cfg); ident = dict(protocols={g:dict(sizes=z) for g,z in m['protocol_sizes'].items()})
    for k in m['evaluation']['seconds_by_kind']:
        for value in ['absent', None, 0, -1, float('nan'), float('inf')]:
            bad = copy.deepcopy(m)
            if value == 'absent': bad['evaluation']['seconds_by_kind'].pop(k)
            else: bad['evaluation']['seconds_by_kind'][k] = value
            with pytest.raises(FC.Incomplete): FC.forecast(cfg,bad,ident,'example')
    for k in ['C_free','C_weak']:
        for part in ['epoch_seconds','fit_bytes']:
            bad=copy.deepcopy(m); (bad[part] if part=='epoch_seconds' else bad['disk'][part]).pop(k)
            with pytest.raises(FC.Incomplete): FC.forecast(cfg,bad,ident,'example')


def test_r4_default_receipt_binds_generation_and_missing_generation_refuses_before_work(tmp_path):
    r=subprocess.run(['bash',str(DRIVER),'A'],env=dict(os.environ,SHOW_CONFIG='1',GEN='/tmp/exact-generation'),capture_output=True,text=True)
    assert r.returncode==0 and '--certify /tmp/exact-generation --production' in r.stdout
    r,logs=_drive(tmp_path,GEN='')
    assert r.returncode==2 and not (tmp_path/'mock').exists()


def test_r4_receipt_expiry_and_stall_leave_finalisation_incomplete(tmp_path):
    for name, command in [('expiry', 'expire.py'),('stall','stall.py')]:
        d=tmp_path/name;d.mkdir();helper=d/command
        if name=='expiry': helper.write_text("import json,time\nfrom pathlib import Path\np=Path(__file__).parent\nb=json.loads((p/'budget.json').read_text());b['deadline_unix']=time.time()-1;(p/'budget.json').write_text(json.dumps(b));(p/'receipt.json').write_text('{}')\n")
        else: helper.write_text('import time; time.sleep(10)\n')
        r,logs=_drive(d,plan='required setup inputs',RECEIPT_CMD=f'{PYX} {helper}',FINAL_TIMEOUT_S='1')
        assert r.returncode==(3 if name=='expiry' else 1),r.stdout
        assert not (logs/'final.done').exists() and (logs/'final_incomplete.json').exists()


def test_r4_failed_certification_payloads_and_empty_receipt_are_refused(tmp_path):
    sys.path.insert(0,str(Path(__file__).parent));import certification_jf as CJ
    g=Path('/home/jubooz/landscape_signatures/v2_data/biel_joint_field_engineering_20261021/generations/r2')
    cfg=json.load(open(g/'recipe/biel_field_jf_recipe_20261021.json'))
    for name,file,changes in [('resume_check','resume_check.json',dict(max_abs_parameter_difference=1.,bitwise_equal=False)),('release_mutation_check','release_mutation_check.json',dict(passed=False,protected_unchanged=False))]:
        j=json.load(open(g/'certify'/file));j.update(changes);p=tmp_path/file;p.write_text(json.dumps(j));assert not CJ.semantic(name,p,cfg)[0]
    assert CJ.receipt_matches(g,{'certification':{}},{})


def test_r4_real_final_verifier_accepts_writer_code_schema_and_refuses_code_tampering(tmp_path,monkeypatch):
    from biel_field_jf import release as RL, common as CM
    monkeypatch.setattr(RL,'verify_pooled',lambda *a,**k:(True,{}))
    (tmp_path/'pooled').mkdir();(tmp_path/'pooled/pooled.json').write_text('{}')
    scripts={str(p.relative_to(CM.REPO)):CM.sha_file(p) for p in sorted(CM.SCRIPTS.glob('*')) if p.suffix in ('.py','.sh')}
    rec=dict(mode='production',code=dict(package_and_dependencies=CM.code_hashes(),scripts=scripts),recipe=dict(sha256='recipe'),release=dict(pooled=dict(sha256=CM.sha_file(tmp_path/'pooled/pooled.json')),verification=dict(A=dict(ok=True))))
    p=tmp_path/'engineering_receipt.json';p.write_text(json.dumps(rec));assert RL.verify_final({},tmp_path,'recipe',True,False)[0]
    rec['code']['scripts']['bad']='changed';p.write_text(json.dumps(rec));assert not RL.verify_final({},tmp_path,'recipe',True,False)[0]


def test_r4_final_marker_refuses_expiry_during_verification(tmp_path,monkeypatch):
    import importlib.util,time
    spec=importlib.util.spec_from_file_location('jf_cli_test',Path(__file__).parent/'biel_field_jf.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    bp=tmp_path/'budget.json';bp.write_text(json.dumps(dict(start_unix=time.time(),deadline_unix=time.time()+60,hours=24)))
    def verify(*args,**kwargs):
        b=json.loads(bp.read_text());b['deadline_unix']=time.time()-1;bp.write_text(json.dumps(b));return True,{}
    monkeypatch.setattr(cli.RL,'verify_final',verify)
    monkeypatch.setattr(sys,'argv',['biel_field_jf.py','verify-final','--mark','--out',str(tmp_path)])
    assert cli.main()==3 and not (tmp_path/'logs/final.done').exists()


def gauss_area(g, mu, n_camp, per, camp_sd, res_sd, k0, D=6):
    X, k = [], []
    for c in range(n_camp):
        e = g.normal(0, camp_sd, D)
        for _ in range(per): X.append(mu + e + g.normal(0, res_sd, D)); k.append(k0 + c)
    return torch.tensor(np.array(X)), torch.tensor(k)


def true_ed(g, mu_a, mu_b, sd, D=6, n=200000):
    A, A2, B, B2 = (m + g.normal(0, sd, (n, D)) for m in (mu_a, mu_a, mu_b, mu_b))
    return 2 * np.linalg.norm(A - B, axis=1).mean() - np.linalg.norm(A - A2, axis=1).mean() - np.linalg.norm(B - B2, axis=1).mean()


# ------------------------------------------------------------------------------------------------- estimators and scores
def test_recurring_estimator_is_unbiased_keeps_negative_values_and_the_capture_estimator_is_inflated_by_shared_campaign_effects():
    """Campaign effects (sd 0.6) dominate residuals (sd 0.3): the recurring estimator recovers ED of the campaign-marginal laws (zero and a
    positive shift) with negative values kept; the capture-clustered estimator is inflated far above both."""
    g = np.random.default_rng(0); D = 6
    for shift in (0.0, 0.8):
        mu_b = np.zeros(D); mu_b[0] = shift; truth = true_ed(g, np.zeros(D), mu_b, math.sqrt(0.36 + 0.09)); rec, cap = [], []
        for _ in range(400):
            Xa, ka = gauss_area(g, np.zeros(D), 3, 4, 0.6, 0.3, 0); Xb, kb = gauss_area(g, mu_b, 3, 4, 0.6, 0.3, 100); w = torch.full((12,), 1 / 12, dtype=torch.float64)
            rec.append(K.recurring_ed(Xa, w, ka, Xb, w, kb)['ed']); cap.append(K.capture_ed(Xa, w, torch.arange(12), Xb, w, torch.arange(12) + 50))
        rec = np.array(rec); se = rec.std() / np.sqrt(len(rec))
        assert abs(rec.mean() - truth) < 3.5 * se + 0.01
        assert np.mean(cap) > truth + 0.3
        if shift == 0.0: assert (rec < 0).mean() > 0.2   # signed estimates are kept, never clipped


def test_a_side_with_one_campaign_is_unsupported_with_its_reason():
    g = np.random.default_rng(1); Xa, ka = gauss_area(g, np.zeros(6), 1, 5, 0.6, 0.3, 0); Xb, kb = gauss_area(g, np.zeros(6), 3, 3, 0.6, 0.3, 9); w = lambda n: torch.full((n,), 1 / n, dtype=torch.float64)
    r = K.recurring_ed(Xa, w(5), ka, Xb, w(9), kb)
    assert r['supported'] is False and math.isnan(r['ed']) and 'fewer than two campaigns' in r['reason']


def test_model_expectation_equals_the_mean_of_the_observed_estimator_under_the_model():
    """Photographs drawn from two laws over atoms (different campaigns independent): the observed recurring estimator averages to the
    model's expectation over the same pairs and weights."""
    g = np.random.default_rng(2); M, D = 12, 5; C = g.normal(size=(M, D)); Dm = torch.as_tensor(np.linalg.norm(C[:, None] - C[None], axis=-1))
    Pa = g.dirichlet(np.ones(M), 4); Pb = g.dirichlet(np.ones(M) * 0.5, 4); ka = torch.tensor([0, 0, 1, 2]); kb = torch.tensor([5, 6, 6, 7]); w = torch.full((4,), 0.25, dtype=torch.float64)
    model = K.model_recurring_ed(torch.as_tensor(Pa), w, ka, torch.as_tensor(Pb), w, kb, Dm)['ed']; obs = []
    for _ in range(20000):
        Ya = C[[g.choice(M, p=p) for p in Pa]]; Yb = C[[g.choice(M, p=p) for p in Pb]]; obs.append(K.recurring_ed(torch.as_tensor(Ya), w, ka, torch.as_tensor(Yb), w, kb)['ed'])
    obs = np.array(obs); assert abs(obs.mean() - model) < 4 * obs.std() / np.sqrt(len(obs))


def test_pair_score_expectation_is_minimised_by_the_true_expected_pair_distance():
    g = np.random.default_rng(3); d = g.gamma(4.0, 0.3, 200000); mus = np.linspace(d.mean() - 0.3, d.mean() + 0.3, 13); s = [np.mean((d - m) ** 2) for m in mus]
    assert abs(mus[int(np.argmin(s))] - d.mean()) <= (mus[1] - mus[0])


def test_expected_pair_distance_matches_monte_carlo():
    g = np.random.default_rng(4); M = 9; C = g.normal(size=(M, 4)); Dm = torch.as_tensor(np.linalg.norm(C[:, None] - C[None], axis=-1), dtype=torch.float32)
    pi, pj = g.dirichlet(np.ones(M)), g.dirichlet(np.ones(M)); mu = float(JF.expected_pair_distance(torch.as_tensor(pi[None], dtype=torch.float32), torch.as_tensor(pj[None], dtype=torch.float32), Dm)[0])
    a, b = g.choice(M, 200000, p=pi), g.choice(M, 200000, p=pj); assert abs(np.linalg.norm(C[a] - C[b], axis=1).mean() - mu) < 0.01


# ------------------------------------------------------------------------------------------------- resampling (review r1)
def test_physical_units_keep_one_identity_whatever_endpoint_they_occupy():
    r = K.multiway_bootstrap([1.0, 2.0, 4.0], {'node': [[0, 1, 2], [1, 2, 0]]}, n=50, seed=0, min_units=1); assert r['units'] == {'node': 3}
    g = np.random.default_rng(5); a = g.integers(0, 40, 300); b = (a + 1 + g.integers(0, 39, 300)) % 40; v = g.normal(size=300); flip = g.random(300) < 0.5
    r1 = K.multiway_bootstrap(v, {'node': [a, b]}, n=100, seed=1); r2 = K.multiway_bootstrap(v, {'node': [np.where(flip, b, a), np.where(flip, a, b)]}, n=100, seed=1)
    assert (r1['lo'], r1['hi'], r1['units']) == (r2['lo'], r2['hi'], r2['units'])


def test_ratio_eligibility_withholds_nonpositive_unstable_and_poorly_supported_ratios_and_keeps_signed_parts():
    g = np.random.default_rng(6); n = 400; u = np.arange(n); num = g.normal(1.0, 0.1, n); den = g.normal(2.0, 0.1, n)
    ok = K.multiway_bootstrap(num, {'u': [u]}, stat='ratio', denominators=den, n=200, seed=1); assert ok['status'] == 'ok' and abs(ok['estimate'] - num.sum() / den.sum()) < 1e-12
    neg = K.multiway_bootstrap([-1.0, -1.0], {'u': [[0, 1]]}, stat='ratio', denominators=[-2.0, -2.0], n=50, seed=0, min_units=1)
    assert neg['estimate'] is None and neg['status'] == 'withheld' and neg['numerator_mean'] == -1.0 and neg['denominator_mean'] == -2.0
    zero = K.multiway_bootstrap([1.0, 2.0], {'u': [[0, 1]]}, stat='ratio', denominators=[0.0, 0.0], n=50, seed=0, min_units=1); assert zero['estimate'] is None
    dt = g.normal(0.0, 1.0, n); dt = dt - dt.mean() + 0.02; tiny = K.multiway_bootstrap(num, {'u': [u]}, stat='ratio', denominators=dt, n=200, seed=1)
    assert tiny['estimate'] is None and 'unstable' in tiny['reason'] and tiny['denominator_mean'] > 0
    few = K.multiway_bootstrap(num[:6], {'u': [u[:6]]}, stat='ratio', denominators=den[:6], n=100, seed=1); assert few['status'] == 'interval withheld' and few['lo'] is None and few['estimate'] is not None
    rr = K.ratio_from_replicates(1.0, 0.5, np.ones(400), np.r_[np.full(390, 0.5), np.full(10, -0.1)], dict(u=50)); assert rr['lo'] is None


def test_dyadic_shared_node_design_covers_and_the_split_namespace_design_does_not():
    g = np.random.default_rng(7); hit_new = hit_old = 0; R = 120
    for r in range(R):
        u = g.normal(size=60); a = g.integers(0, 60, 600); b = (a + 1 + g.integers(0, 59, 600)) % 60; v = u[a] + u[b] + g.normal(size=600)
        x = K.multiway_bootstrap(v, {'node': [a, b]}, n=200, seed=r); y = K.multiway_bootstrap(v, {'node_a': [a], 'node_b': [b]}, n=200, seed=r)
        hit_new += x['lo'] <= 0 <= x['hi']; hit_old += y['lo'] <= 0 <= y['hi']
    assert hit_new / R >= 0.9 and hit_old < hit_new


# ------------------------------------------------------------------------------------------------- limits (bitwise)
def _boundary(seed=0, n=60):
    T, tr = SY.cell_world('boundary', seed=seed, n_caps=n); fit, stop, sc, unit = SY.split(T, tr); return T, fit, stop, sc, unit


def _cfg(epochs=3):
    cfg = dict(SY.JF_CFG); cfg['field'] = dict(cfg['field'], epochs=epochs); return cfg


def test_lam_c_zero_reproduces_arm_A_exactly():
    """Arm B with lam_c = 0 through this package's loop equals arm A's 'sc' fit through arm A's own loop, bit for bit (same seeds)."""
    T, fit, stop, sc, unit = _boundary(); cfg = _cfg(); d = Path(tempfile.mkdtemp())
    S_a = SCS.setup(T, fit, stop, unit, 'sc', cfg, 32, 0, SCS.FOOT, scored=sc); st_a = SCST.train(S_a, cfg, d / 'a', 'cpu', lambda *x: None)
    S_b = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=0.0, M=32, scored=sc); st_b = ST.train(cfg, S_b, d / 'b', 'cpu', lambda *x: None)
    sa = torch.load(d / 'a' / 'field_model.pt', weights_only=False)['model']; sb = torch.load(d / 'b' / 'field_model.pt', weights_only=False)['model']
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa) and st_a['best_epoch'] == st_b['best_epoch']


def test_a_frozen_joint_adapter_reproduces_C_f_exactly():
    """The joint arm with a zero adapter learning rate and beta = 0 equals the frozen-adapter arm C_f: same field parameters and embeddings."""
    T, fit, stop, sc, unit = _boundary(); cfg = _cfg(2); d = Path(tempfile.mkdtemp()); ad, base, _ = SY.pretrain(T, fit, stop, cfg, d / 'ad', lambda *x: None, epochs=2)
    cf = dict(cfg); cf['adapter'] = dict(cfg['adapter'], joint=dict(cfg['adapter']['joint'], lr=0.0, beta=0.0, weight_decay=0.0))
    S_f = SY.setup(T, fit, stop, unit, 'C_f', cf, lam_c=0.3, M=32, scored=sc, adapter_state=ad); ST.train(cf, S_f, d / 'f', 'cpu', lambda *x: None)
    S_j = SY.setup(T, fit, stop, unit, 'C', cf, lam_c=0.3, M=32, scored=sc, adapter_state=ad); ST.train(cf, S_j, d / 'j', 'cpu', lambda *x: None)
    sf = torch.load(d / 'f' / 'field_model.pt', weights_only=False)['model']; sj = torch.load(d / 'j' / 'field_model.pt', weights_only=False)['model']
    shared = [k for k in sf if not k.startswith(('adapter.', 'decoders.'))]
    assert all(torch.allclose(sf[k], sj[k], atol=1e-6, rtol=0) for k in shared)


def test_pair_pool_is_fit_only_and_stop_pairs_are_stop_only():
    T, fit, stop, sc, unit = _boundary(); cfg = _cfg(); S = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=0.2, M=32)
    assert np.isin(S['P']['i'], fit).all() and np.isin(S['P']['j'], fit).all() and np.isin(S['Ps']['i'], stop).all() and (unit[S['P']['i']] != unit[S['P']['j']]).all()
    bad = dict(S['P']); bad['i'] = bad['i'].copy(); bad['i'][0] = stop[0]
    with pytest.raises(ValueError, match='outside the fit rows'): ST.make_objective(cfg, S, bad, torch.device('cpu'))
    bs = dict(S['Ps']); bs['j'] = bs['j'].copy(); bs['j'][0] = fit[0]
    with pytest.raises(ValueError, match='outside the stop rows'): ST.make_stop(cfg, S, bs, torch.device('cpu'), 0.2)


def test_resumed_training_equals_uninterrupted_including_the_pair_sampler():
    T, fit, stop, sc, unit = _boundary(); cfg = _cfg(2); d = Path(tempfile.mkdtemp())
    S1 = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=0.3, M=32); ST.train(cfg, S1, d / 'u', 'cpu', lambda *x: None)
    S2 = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=0.3, M=32); r = ST.train(cfg, S2, d / 'r', 'cpu', lambda *x: None, stop_after_batches=3); assert r['status'] == 'interrupted'
    S3 = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=0.3, M=32); ST.train(cfg, S3, d / 'r', 'cpu', lambda *x: None)
    a = torch.load(d / 'u' / 'field_model.pt', weights_only=False)['model']; b = torch.load(d / 'r' / 'field_model.pt', weights_only=False)['model']
    assert all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------------------------------- further worlds (contract section 7)
from biel_field_sc import scfield as SFm
import biel_field_jf.release as RL, biel_field_jf.evaluate as EV, biel_field_jf.common as CMj, biel_field_jf.query as QY
LOGQ = lambda *a: None


def _fit_world(kind, seed, lam, epochs=12, n_caps=100, M=48, mutate=None, arm='B'):
    T, tr = SY.cell_world(kind, seed=seed, n_caps=n_caps); fit, stop, sc, unit = SY.split(T, tr)
    if mutate: mutate(T, tr)
    cfg = _cfg(epochs); d = Path(tempfile.mkdtemp()); S = SY.setup(T, fit, stop, unit, arm, cfg, lam_c=lam, M=M, scored=sc); st = ST.train(cfg, S, d / 'f', 'cpu', LOGQ)
    S['model'].load_state_dict(torch.load(d / 'f' / 'field_model.pt', weights_only=False)['model']); S['model'].eval(); return T, tr, fit, stop, sc, unit, S, st


def _law_ed(S, pts, mode='any', provider=0):
    with torch.no_grad():
        P = SFm.predictive(S['model'], torch.tensor(pts, dtype=torch.float64), torch.full((len(pts),), provider, dtype=torch.long), mode); D = torch.as_tensor(S['A']['Dpp_bands'], dtype=torch.float32)
    return [float(2 * P[0] @ D @ P[k] - P[0] @ D @ P[0] - P[k] @ D @ P[k]) for k in range(1, len(pts))], P


# ------------------------------------------------------------------------------------------------- effects and nulls
def _heldout_pair_score(S, model, T, sc, unit, g, n=600):
    from biel_field_sc import scfield as SF
    i = g.choice(sc, n); j = g.choice(sc, n); keep = unit[i] != unit[j]; i, j = i[keep], j[keep]; D = torch.as_tensor(S['A']['Dpp_bands'], dtype=torch.float32)
    with torch.no_grad():
        Pi = SF.predictive(model, torch.as_tensor(T.coords[i]), torch.as_tensor(T.provider[i]).long(), 'provider'); Pj = SF.predictive(model, torch.as_tensor(T.coords[j]), torch.as_tensor(T.provider[j]).long(), 'provider')
    mu = JF.expected_pair_distance(Pi, Pj, D).numpy(); delta = np.linalg.norm(T.bands(i) - T.bands(j), axis=1); return float(np.mean((delta - mu) ** 2))


def test_the_pair_term_gradient_lowers_the_pair_loss_on_fixed_pairs():
    """The pair term is wired: a few optimiser steps on it alone, from the arm-B initial state, lower it on the same fixed batch."""
    T, fit, stop, sc, unit = _boundary(); cfg = _cfg(); S = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=1.0, M=32); m = S['model']; fns = ST.make_objective(cfg, S, S['P'], torch.device('cpu'))
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2); l0 = float(fns['pair'](m, np.random.default_rng(0), 'cpu')[0])
    for _ in range(25): opt.zero_grad(); fns['pair'](m, np.random.default_rng(0), 'cpu')[0].backward(); opt.step()
    assert float(fns['pair'](m, np.random.default_rng(0), 'cpu')[0]) < 0.8 * l0


def test_weight_selection_excludes_a_collapsed_fit_and_takes_the_lowest_admissible_stop_pair_score():
    """The registered rule on the synthetic weight check's numbers (design/synthetic_weight_check/weight_check.json, 'full'): rho = 3
    collapsed to a broad flat law with the LOWEST stop-pair score but a far worse stop ES, so it is inadmissible, as are 0.3 and 1 (stop ES
    above arm A's + 0.002); among admissible weights the lowest stop-pair score wins; ties go to the smaller weight; nothing admissible
    returns the smallest weight, flagged."""
    grid = {0.1: (0.65686, 0.45537), 0.3: (0.67413, 0.42889), 1.0: (0.72001, 0.43954), 3.0: (1.05790, 0.34088)}
    assert ST.choose_rho(grid, 0.67122, 0.002) == (0.1, [0.1], False)
    assert ST.choose_rho({0.1: (0.66, 0.46), 0.3: (0.665, 0.44), 1.0: (0.67, 0.45)}, 0.67122, 0.002) == (0.3, [0.1, 0.3, 1.0], False)
    assert ST.choose_rho({0.1: (0.5, 0.3), 0.3: (0.5, 0.3)}, 0.5, 0.0) == (0.1, [0.1, 0.3], False)
    assert ST.choose_rho({0.1: (0.9, 0.3), 0.3: (0.8, 0.2)}, 0.5, 0.002) == (0.1, [], True)


def test_every_arm_stops_on_arm_A_stop_rule_and_arm_B_is_never_fitted_by_name(tmp_path):
    T, fit, stop, sc, unit = _boundary(); cfg = _cfg(); S = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=3.0, M=32); stop_fn, parts = ST.make_stop(cfg, S, S['Ps'], torch.device('cpu'), 3.0)
    p_ = parts(S['model'], 'cpu'); assert p_['stop'] == p_['es'] and stop_fn(S['model'], 'cpu') == p_['es'] and p_['pair'] > 0
    with pytest.raises(ValueError, match='never fitted under that name'): ST.fit_setup(cfg, 'x', 'campaign_fold:0', 'B', tmp_path, lambda *a: None)


def test_campaign_marginal_pair_term_restores_contrast_that_campaign_codes_absorbed_and_the_own_code_term_does_not():
    """Every campaign photographs one side of a sharp boundary: arm A's codes absorb WHERE each campaign was, so its unseen-campaign law
    loses the boundary (expected pair distance across ~ same side). The registered pair term (campaign-marginal laws) restores the
    cross-boundary contrast of the unseen-campaign law; the same term on own codes does not (design/synthetic_weight_check/law_check.json)."""
    T, tr = SY.cell_world('boundary_clustered', seed=2, n_caps=100); fit, stop, sc, unit = SY.split(T, tr); g = np.random.default_rng(9)
    i = g.choice(sc, 2000); j = g.choice(sc, 2000); keep = unit[i] != unit[j]; i, j = i[keep], j[keep]; side = (T.coords[i, 0] >= 500) == (T.coords[j, 0] >= 500)
    from biel_field_sc import scfield as SF
    def contrast(law, lam):
        cfg = _cfg(30); cfg['field'] = dict(cfg['field'], patience=6); cfg['pairs'] = dict(cfg['pairs'], law=law); d = Path(tempfile.mkdtemp())
        S = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=lam, M=48, scored=sc); st = ST.train(cfg, S, d / 'f', 'cpu', lambda *x: None); m = S['model']; m.load_state_dict(torch.load(d / 'f' / 'field_model.pt', weights_only=False)['model']); m.eval()
        with torch.no_grad(): Pi = SF.predictive(m, torch.as_tensor(T.coords[i]), torch.as_tensor(T.provider[i]).long(), 'provider'); Pj = SF.predictive(m, torch.as_tensor(T.coords[j]), torch.as_tensor(T.provider[j]).long(), 'provider')
        mu = JF.expected_pair_distance(Pi, Pj, torch.as_tensor(S['A']['Dpp_bands'], dtype=torch.float32)).numpy(); return float(mu[~side].mean() - mu[side].mean()), st['best_epoch']
    (c_a, e_a), (c_own, e_own), (c_marg, e_marg) = contrast('campaign_marginal', 0.0), contrast('own', 2.2), contrast('campaign_marginal', 2.5)
    assert min(e_a, e_own, e_marg) >= 2 and c_a < 0.05 and c_marg > c_a + 0.2 and c_own < c_a + 0.05


def test_campaign_draws_exclude_own_and_partner_campaigns_and_follow_the_within_provider_weights():
    class M_: pass
    m = M_(); m.campaign_provider = torch.tensor([0, 0, 0, 1, 1]); m.omega_kp = torch.tensor([0.5, 0.3, 0.2, 0.9, 0.1]); m.omega_k = torch.tensor([0.25, 0.15, 0.1, 0.45, 0.05])
    d = JF.draw_campaigns(m, torch.full((20000,), 0), torch.full((20000,), 1), np.random.default_rng(0)).numpy()
    assert set(np.unique(d)) == {2}                                  # provider 0 without campaigns 0 (own) and 1 (partner): only 2 remains
    d = JF.draw_campaigns(m, torch.full((40000,), 3), torch.full((40000,), 0), np.random.default_rng(1)).numpy(); assert set(np.unique(d)) == {4}
    d = JF.draw_campaigns(m, torch.full((40000,), 1), torch.full((40000,), 3), np.random.default_rng(2)).numpy(); f = np.bincount(d.ravel(), minlength=5) / d.size
    assert f[1] == 0 and f[3] == 0 and f[4] == 0 and abs(f[0] - 0.5 / 0.7) < 0.01
    m.campaign_provider = torch.tensor([0, 1, 1]); m.omega_kp = torch.tensor([1.0, 0.5, 0.5]); m.omega_k = torch.tensor([0.5, 0.25, 0.25])
    d = JF.draw_campaigns(m, torch.full((1000,), 0), torch.full((1000,), 1), np.random.default_rng(3)).numpy(); assert set(np.unique(d)) == {2}   # the only other provider's admissible campaign
    with pytest.raises(ValueError, match='no admissible campaign'): JF.draw_campaigns(M2(), torch.tensor([0]), torch.tensor([1]), np.random.default_rng(4))


class M2:
    campaign_provider = torch.tensor([0, 1]); omega_kp = torch.tensor([1.0, 1.0]); omega_k = torch.tensor([0.5, 0.5])


def test_two_draw_product_is_unbiased_for_the_squared_error_of_the_mixture_distance():
    """E[(delta - mu1)(delta - mu2)] = (delta - mu)^2 with mu = pibar_i' D pibar_j (bilinear), for independent draws."""
    g = np.random.default_rng(10); M, K = 7, 5; C = g.normal(size=(M, 3)); D = np.linalg.norm(C[:, None] - C[None], axis=-1); Li = g.dirichlet(np.ones(M), K); Lj = g.dirichlet(np.ones(M), K); w = g.dirichlet(np.ones(K)); delta = 1.3
    mu = (w @ Li) @ D @ (w @ Lj); k = g.choice(K, (400000, 4), p=w); mu1 = np.einsum('nm,mk,nk->n', Li[k[:, 0]], D, Lj[k[:, 1]]); mu2 = np.einsum('nm,mk,nk->n', Li[k[:, 2]], D, Lj[k[:, 3]])
    est = (delta - mu1) * (delta - mu2); assert abs(est.mean() - (delta - mu) ** 2) < 4 * est.std() / np.sqrt(len(est))


def test_campaign_only_world_gives_no_spurious_contrast():
    """No spatial signal, campaigns differ in appearance: the trained B field's unknown-campaign laws barely differ between places."""
    T, tr, fit, stop, sc, unit, S, st = _fit_world('campaign_only', 1, 1.0); assert st['best_epoch'] >= 2   # a trained field, not the initial state
    ed, _ = _law_ed(S, [[100.0, 100.0], [900.0, 900.0], [100.0, 900.0]]); assert max(ed) < 0.05


def test_opposing_views_stay_two_modes_of_one_law():
    """Every capture has two opposing views: the law at a point keeps substantial mass on both arrangements (no averaging into one)."""
    T, tr, fit, stop, sc, unit, S, st = _fit_world('views', 1, 1.0); assert st['best_epoch'] >= 2
    top_is_2 = (T.U[S['atoms']][:, :4] @ tr['proto'][2]).mean(1) > (T.U[S['atoms']][:, :4] @ tr['proto'][3]).mean(1); _, P = _law_ed(S, [[500.0, 500.0], [200.0, 800.0]]); P = P.numpy()
    assert 0.2 < P[0][top_is_2].sum() < 0.8


# ------------------------------------------------------------------------------------------------- representation
def test_pretrained_adapter_retains_arrangement_that_the_image_mean_cannot_see_and_shuffled_positions_lose_it():
    """West and east photographs share their image mean but swap content between top and bottom: the adapter latent separates them (linear
    probe), the image-mean target cannot, and latents of position-shuffled cells separate them markedly worse."""
    T, tr = SY.cell_world('arrangement', seed=4, n_caps=80); fit, stop, sc, unit = SY.split(T, tr); cfg = _cfg(); d = Path(tempfile.mkdtemp())
    ad, base, _ = SY.pretrain(T, fit, stop, cfg, d / 'ad', lambda *x: None, epochs=8); am = AD.AdapterModel(cfg['adapter']); am.load_state_dict(ad); am.eval(); store = SY.CellStore(T)
    rows = sc; y = (T.coords[rows, 0] >= 500).astype(int)
    with torch.no_grad():
        u, pos, ok, rel = ST.adapter_inputs(cfg, T, store, rows, 'cpu'); e = am.enc(u, pos, ok, rel).numpy(); perm = torch.argsort(torch.rand(pos.shape[:2], generator=torch.Generator().manual_seed(0)), 1)
        e_sh = am.enc(u, torch.gather(pos, 1, perm[..., None].expand(-1, -1, 2)), ok, rel).numpy()
    def probe(Z):
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6); w = np.linalg.lstsq(np.c_[Z, np.ones(len(Z))], 2 * y - 1, rcond=None)[0]; return float(((np.c_[Z, np.ones(len(Z))] @ w > 0) == y).mean())
    acc, acc_img, acc_sh = probe(e), probe(T.img(rows)), probe(e_sh)
    assert acc > 0.9 and acc_img < 0.75 and acc_sh < acc - 0.15


def test_collapse_and_decoder_amplification_are_detected():
    E = torch.nn.functional.normalize(torch.randn(512, 8), dim=1) * math.sqrt(8); assert AD.effective_rank(E) > 5 and AD.relative_spread(E) > 0.9
    C_ = torch.nn.functional.normalize(torch.ones(512, 8) + 1e-3 * torch.randn(512, 8), dim=1) * math.sqrt(8)   # collapse on the fixed-radius sphere
    assert AD.relative_spread(C_) < 0.01 and AD.effective_rank(C_) > 5   # the rank alone would miss it: both are read together (criterion R1)
    from biel_field_jf.evaluate import decoder_amplification
    dec = AD.Decoders(8, 8, 16, 2, 4); amp = decoder_amplification(dec, torch.randn(4, 8), 15, 0)
    with torch.no_grad():
        for p in dec.bands.parameters(): p.mul_(10.0)
    assert decoder_amplification(dec, torch.randn(4, 8), 15, 0) > 20 * amp


def test_reconstruction_baselines_exclude_constant_targets_and_fail_closed_when_nothing_varies():
    t = dict(bands=torch.tensor(1.0), image=torch.tensor(1.0), rel=torch.tensor(1.0), cells=torch.tensor(1.0))
    l, fr = AD.rec_loss(t, dict(bands=2.0, image=4.0, rel=0.0, cells=1.0)); assert 'rel' not in fr and abs(float(l) - (0.5 + 0.25 + 1.0)) < 1e-6
    with pytest.raises(ValueError): AD.rec_loss(t, dict(bands=0.0, image=0.0, rel=0.0, cells=0.0))


def test_band_pca_embeddings_lie_on_the_fixed_radius_sphere_and_record_their_explained_variance():
    g = np.random.default_rng(8); Y = g.normal(size=(500, 16)); E, rec = JF.band_pca_embeddings(Y, Y[:20], 4)
    assert torch.allclose(E.norm(dim=1), torch.full((20,), 2.0), atol=1e-5) and 0 < rec['explained'] <= 1


# ------------------------------------------------------------------------------------------------- stored artefacts
def test_pair_sets_refuse_a_changed_file(tmp_path):
    T, fit, stop, sc, unit = _boundary(); P = PR.build(T, fit, unit, 64, 0); folder = tmp_path / 'runs' / 'campaign_fold_9' / 'pairs'; folder.mkdir(parents=True)
    from biel_field_jf.common import save_npz, sha_file, save_json
    save_npz(folder / 'train.npz', **{k: P[k] for k in ('i', 'j', 'bin', 'sep_m')}); save_json(folder / 'pairs.json', dict(status='complete', sets=dict(train=dict(npz_sha256=sha_file(folder / 'train.npz')))))
    assert len(ST.load_pairs(tmp_path, 'campaign_fold:9', 'train')[0]['i']) == len(P['i'])
    save_npz(folder / 'train.npz', **{k: (P[k][::-1] if k == 'i' else P[k]) for k in ('i', 'j', 'bin', 'sep_m')})
    with pytest.raises(ValueError, match='differs from its recorded sha256'): ST.load_pairs(tmp_path, 'campaign_fold:9', 'train')
    with pytest.raises(ValueError, match='absent'): ST.load_pairs(tmp_path, 'campaign_fold:9', 'stop')


def test_no_signal_world_gives_no_spurious_field_contrast_and_a_null_recurring_estimate():
    T, tr, fit, stop, sc, unit, S, st = _fit_world('no_signal', 1, 1.0); assert st['best_epoch'] >= 2
    ed, _ = _law_ed(S, [[150.0, 500.0], [850.0, 500.0], [500.0, 150.0]]); assert max(ed) < 0.05
    w, e = sc[T.coords[sc, 0] < 500], sc[T.coords[sc, 0] >= 500]; t = lambda x, dt=torch.float64: torch.as_tensor(x, dtype=dt); n = lambda k: torch.full((k,), 1.0 / k, dtype=torch.float64)
    r = K.recurring_ed(t(T.bands(w)), n(len(w)), t(unit[w], torch.long), t(T.bands(e)), n(len(e)), t(unit[e], torch.long)); assert r['supported'] and abs(r['ed']) < 0.02


def test_genuine_temporal_change_keeps_both_states_in_the_law_of_the_changed_place():
    """The west changed between campaigns (content A in even, C in odd campaigns): the unknown-campaign law of a western point keeps mass on
    both states, it is not forced to one configuration, and the unchanged east puts almost none on either."""
    T, tr, fit, stop, sc, unit, S, st = _fit_world('temporal', 1, 1.0); assert st['best_epoch'] >= 2
    proto = tr['proto']; Ua = T.U[S['atoms']][:, :4]; s0, s2, s1 = (Ua @ proto[0]).mean(1), (Ua @ proto[2]).mean(1), (Ua @ proto[1]).mean(1)
    is0 = (s0 > s2) & (s0 > s1); is2 = (s2 > s0) & (s2 > s1); _, P = _law_ed(S, [[250.0, 500.0], [750.0, 500.0]]); P = P.numpy()
    west = P[0][is0].sum() / max(P[0][is0].sum() + P[0][is2].sum(), 1e-12); assert 0.2 < west < 0.8 and P[1][is0 | is2].sum() < 0.2


def test_unequal_density_keeps_the_boundary_in_the_unseen_campaign_law():
    T, tr, fit, stop, sc, unit, S, st = _fit_world('boundary_dense', 1, 1.0); assert st['best_epoch'] >= 2
    g = np.random.default_rng(1); i = g.choice(sc, 1500); j = g.choice(sc, 1500); keep = unit[i] != unit[j]; i, j = i[keep], j[keep]; side = (T.coords[i, 0] >= 500) == (T.coords[j, 0] >= 500)
    with torch.no_grad(): Pi = SFm.predictive(S['model'], torch.as_tensor(T.coords[i]), torch.as_tensor(T.provider[i]).long(), 'provider'); Pj = SFm.predictive(S['model'], torch.as_tensor(T.coords[j]), torch.as_tensor(T.provider[j]).long(), 'provider')
    mu = JF.expected_pair_distance(Pi, Pj, torch.as_tensor(S['A']['Dpp_bands'], dtype=torch.float32)).numpy(); dl = np.linalg.norm(T.bands(i) - T.bands(j), axis=1)
    assert (T.coords[fit, 0] < 500).mean() > 0.7 and mu[~side].mean() - mu[side].mean() > 0.5 * (dl[~side].mean() - dl[side].mean()) > 0


def test_a_singleton_provider_trains_through_the_draw_fallback_and_an_unknown_provider_gets_the_any_law():
    def mutate(T, tr): T.provider[T.campaign == 5] = 2; T.provider[T.campaign == 11] = 3   # provider 2: one fit campaign; provider 3: none
    T, tr, fit, stop, sc, unit, S, st = _fit_world('boundary', 1, 1.0, epochs=3, mutate=mutate)
    assert st['status'] == 'complete' and np.isfinite(st['best_stop'])
    rows = sc[T.campaign[sc] == 11][:50]; X = torch.as_tensor(T.coords[rows]); m = S['model']
    with torch.no_grad(): a = SFm.predictive(m, X, torch.full((len(rows),), 3, dtype=torch.long), 'provider'); b = SFm.predictive(m, X, torch.full((len(rows),), 3, dtype=torch.long), 'any')
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(a.sum(1), torch.ones(len(rows)), atol=1e-5)


def test_recurring_estimator_recovers_a_fine_and_a_coarse_contrast():
    g = np.random.default_rng(11); D = 6
    for shift in (0.25, 1.5):
        mu_b = np.zeros(D); mu_b[1] = shift; truth = true_ed(g, np.zeros(D), mu_b, math.sqrt(0.36 + 0.09)); rec = []
        for _ in range(250):
            Xa, ka = gauss_area(g, np.zeros(D), 3, 4, 0.6, 0.3, 0); Xb, kb = gauss_area(g, mu_b, 3, 4, 0.6, 0.3, 100); w = torch.full((12,), 1 / 12, dtype=torch.float64); rec.append(K.recurring_ed(Xa, w, ka, Xb, w, kb)['ed'])
        rec = np.array(rec); assert abs(rec.mean() - truth) < 3.5 * rec.std() / np.sqrt(len(rec)) + 0.01


# ------------------------------------------------------------------------------------------------- fail-closed criteria and representation verdicts
def test_criteria_fail_closed_on_withheld_unavailable_or_unsupported_intervals():
    assert RL.ok_upper(dict(status='ok', hi=-0.1), 0.0) and not RL.ok_upper(dict(status='ok', hi=0.0), 0.0) and RL.ok_upper(dict(status='ok', hi=0.0), 0.0, strict=False)
    for iv in (dict(status='interval withheld', hi=None, estimate=-1.0), dict(status='withheld', hi=None), dict(status='unavailable', hi=None), dict(status='unsupported'), {}):
        assert not RL.ok_upper(iv, 0.0)


def test_representation_verdict_catches_a_collapse_that_keeps_full_rank_and_fails_closed_without_a_control():
    A = dict(R1_rank_fraction=0.5, R2_margin=0.05, R3_margin=0.05, R4_factor=2.0); base = dict(effective_rank_scored=100.0, relative_spread_scored=0.9, independent_cells_fraction=0.5, campaign_probe=dict(accuracy=0.3), decoder_amplification=1.0)
    ok = RL.representation_verdict({'f': dict(C=dict(base), C_f=dict(base))}, A); assert ok['all_hold']
    col = RL.representation_verdict({'f': dict(C=dict(base, relative_spread_scored=0.01), C_f=dict(base))}, A); assert not col['all_hold'] and col['per_fold']['f']['R1'] is False
    amp = RL.representation_verdict({'f': dict(C=dict(base, decoder_amplification=3.0), C_f=dict(base))}, A); assert not amp['all_hold']
    mem = RL.representation_verdict({'f': dict(C=dict(base, campaign_probe=dict(accuracy=0.5)), C_f=dict(base))}, A); assert not mem['all_hold']
    assert not RL.representation_verdict({'f': dict(C=dict(base))}, A)['all_hold'] and not RL.representation_verdict({}, A)['all_hold']


# ------------------------------------------------------------------------------------------------- tampering and bounded labels
def test_fit_load_refuses_an_altered_model_residuals_or_binding(tmp_path):
    T, fit, stop, sc, unit = _boundary(); cfg = _cfg(2); S = SY.setup(T, fit, stop, unit, 'C_b', cfg, lam_c=0.3, M=32); folder = ST.run_dir(tmp_path, 'campaign_fold:9') / 'fits' / 'C_b'
    ST.train(cfg, S, folder, 'cpu', LOGQ); m, st, _ = ST.load_fit(cfg, 'r', 'campaign_fold:9', 'C_b', tmp_path, LOGQ, S=S); assert st['status'] == 'complete'
    for f, msg in (('field_model.pt', 'field_model.pt differs'), ('residuals.npz', 'residuals.npz differs')):
        orig = (folder / f).read_bytes(); (folder / f).write_bytes(orig + b'0')
        with pytest.raises(ValueError, match=msg): ST.load_fit(cfg, 'r', 'campaign_fold:9', 'C_b', tmp_path, LOGQ, S=S)
        (folder / f).write_bytes(orig)
    S2 = dict(S, binding='another'); 
    with pytest.raises(ValueError, match='binding differs'): ST.load_fit(cfg, 'r', 'campaign_fold:9', 'C_b', tmp_path, LOGQ, S=S2)


def test_selection_refuses_altered_grid_fits_and_a_recipe_grid_that_differs_from_the_package(tmp_path):
    cfg = json.load(open(os.environ.get('JF_RECIPE', '/home/jubooz/landscape_signatures/config/biel_field_jf_recipe_20261021.json'))); rd = ST.run_dir(tmp_path, 'campaign_fold:9')
    for r in ST.RHO_GRID:
        f = rd / 'fits' / f'B_rho{r:g}'; f.mkdir(parents=True); (f / 'field_model.pt').write_bytes(b'model'); CMj.save_json(f / 'curves.json', [dict(epoch=0, stop_parts=dict(es=0.7, pair=0.4))])
        CMj.save_json(f / 'status.json', dict(status='complete', binding=f'b{r}', best_epoch=0, best_stop=0.7, epochs_run=1, stopped_by='cap', field_model_sha256=CMj.sha_file(f / 'field_model.pt'), curves_sha256=CMj.sha_file(f / 'curves.json')))
    c = rd / 'fits' / 'B_rho1' / 'curves.json'; c.write_text(c.read_text().replace('0.4', '0.1'))
    with pytest.raises(ValueError, match='incomplete or altered'): ST.select_stage(cfg, 'r', 'campaign_fold:9', tmp_path, LOGQ)
    bad = json.loads(json.dumps(cfg)); bad['lambda_c']['rho_grid'] = [0.1, 1.0]
    with pytest.raises(ValueError, match='differs from the package'): ST.select_stage(bad, 'r', 'campaign_fold:9', tmp_path, LOGQ)


def test_a_bounded_fit_verifies_for_engineering_but_never_for_production(tmp_path):
    cfg = json.load(open(os.environ.get('JF_RECIPE', '/home/jubooz/landscape_signatures/config/biel_field_jf_recipe_20261021.json'))); f = ST.run_dir(tmp_path, 'campaign_fold:9') / 'fits' / 'C'; f.mkdir(parents=True)
    (f / 'field_model.pt').write_bytes(b'm'); (f / 'residuals.npz').write_bytes(b'r')
    CMj.save_json(f / 'status.json', dict(status='complete', bounded=True, field_model_sha256=CMj.sha_file(f / 'field_model.pt'), residuals_npz_sha256=CMj.sha_file(f / 'residuals.npz')))
    args = ('--protocol', 'campaign_fold:9', '--arm', 'C'); assert RL._check(cfg, tmp_path, 'fit', args, False)[0] and not RL._check(cfg, tmp_path, 'fit', args, True)[0]


def test_evaluation_authentication_refuses_each_changed_payload(tmp_path):
    ev = ST.run_dir(tmp_path, 'campaign_fold:9') / 'evaluation'; (ev / 'parts').mkdir(parents=True)
    for n in ('rows.npz', 'scores.json', 'description_rows.npz'): (ev / n).write_bytes(n.encode())
    (ev / 'parts' / 'law_B_pp.npy').write_bytes(b'law')
    CMj.save_json(ev / 'complete.json', dict(status='complete', bounded=False, rows_npz_sha256=CMj.sha_file(ev / 'rows.npz'), scores_json_sha256=CMj.sha_file(ev / 'scores.json'), description_npz_sha256=CMj.sha_file(ev / 'description_rows.npz'), parts={'law_B_pp': CMj.sha_file(ev / 'parts' / 'law_B_pp.npy')}))
    assert EV.authenticate_evaluation(tmp_path, 'campaign_fold:9')[0]
    for f in (ev / 'rows.npz', ev / 'scores.json', ev / 'description_rows.npz', ev / 'parts' / 'law_B_pp.npy'):
        orig = f.read_bytes(); f.write_bytes(orig + b'0'); ok, info, _ = EV.authenticate_evaluation(tmp_path, 'campaign_fold:9'); f.write_bytes(orig); assert not ok and 'differs' in info
    c = json.load(open(ev / 'complete.json')); CMj.save_json(ev / 'complete.json', dict(c, bounded=True)); assert not EV.authenticate_evaluation(tmp_path, 'campaign_fold:9', production=True)[0] and EV.authenticate_evaluation(tmp_path, 'campaign_fold:9', production=False)[0]
    rd = ST.run_dir(tmp_path, 'campaign_fold:9'); fits = {}
    for arm, folder, bounded in (('C', 'C', False), ('B', 'B_rho0.3', False)):
        f = rd / 'fits' / folder; f.mkdir(parents=True); (f / 'field_model.pt').write_bytes(folder.encode()); CMj.save_json(f / 'status.json', dict(status='complete', binding=f'b-{folder}', bounded=bounded, field_model_sha256=CMj.sha_file(f / 'field_model.pt')))
        fits[arm] = dict(binding=f'b-{folder}', model_sha256=CMj.sha_file(f / 'field_model.pt'), bounded=bounded)
    CMj.save_json(rd / 'selection.json', dict(rho=0.3)); CMj.save_json(ev / 'complete.json', dict(c, bounded=False, fits=fits, selection_sha256=CMj.sha_file(rd / 'selection.json'))); assert EV.authenticate_evaluation(tmp_path, 'campaign_fold:9', production=True)[0]
    m = rd / 'fits' / 'C' / 'field_model.pt'; orig = m.read_bytes(); m.write_bytes(b'other'); ok, info, _ = EV.authenticate_evaluation(tmp_path, 'campaign_fold:9'); m.write_bytes(orig); assert not ok and 'fit C changed' in info
    CMj.save_json(rd / 'selection.json', dict(rho=1.0)); ok, info, _ = EV.authenticate_evaluation(tmp_path, 'campaign_fold:9'); assert not ok and 'selection changed' in info; CMj.save_json(rd / 'selection.json', dict(rho=0.3))
    st = rd / 'fits' / 'B_rho0.3' / 'status.json'; j = json.load(open(st)); CMj.save_json(st, dict(j, bounded=True)); assert not EV.authenticate_evaluation(tmp_path, 'campaign_fold:9', production=True)[0] and EV.authenticate_evaluation(tmp_path, 'campaign_fold:9', production=False)[0]


# ------------------------------------------------------------------------------------------------- export and query labels (disconnected coverage)
def test_joint_export_routes_rank_only_comparable_places_carry_labels_and_refuse_changed_files(tmp_path):
    """Campaigns photograph one side each and no fit capture lies within 120 m of the boundary, so the overlap splits into two components:
    the new joint-field routes (photograph latent, decoded place summary, latent direction) keep arm A's labels; the photograph route ranks
    only reported main-component nodes and counts the rest; a changed export file is refused."""
    from biel_field_sc import overlap as OV, data as DA
    T, tr = SY.cell_world('boundary_clustered', seed=0, n_caps=60, D=1024); fit0, stop, sc, unit = SY.split(T, tr); fit = fit0[np.abs(T.coords[fit0, 0] - 500) > 120]
    cfg = json.loads(json.dumps(SY.JF_CFG, default=str)); cfg['field'].update(epochs=2, patience=50); cfg['adapter'] = dict(cfg['adapter'], D=1024); cfg.update(export=dict(scales_m=[50.0, 200.0, 800.0], prior_sensitivity_fraction=0.25), overlap=dict(flag_radius_m=50.0))
    ad, base, _ = SY.pretrain(T, fit, stop, cfg, tmp_path / 'ad', LOGQ, epochs=2); fits = {}
    for role, arm in QY.ROLE_OF.items():
        S = SY.setup(T, fit, stop, unit, arm, cfg, lam_c=0.5, M=32, adapter_state=ad); st = ST.train(cfg, S, tmp_path / arm, 'cpu', LOGQ); S['model'].load_state_dict(torch.load(tmp_path / arm / 'field_model.pt', weights_only=False)['model']); fits[role] = (S['model'], st, S)
    rep, ov = OV.inventory(T, fit, (50.0,), 3, 512, list(DA.PROVIDER_NAMES), log=LOGQ); assert rep['radii']['50.0']['components_any'] == 2
    S0 = fits['sc'][2]; S0['pr'] = dict(S0['pr'], protocol='descriptive_campaign', disclosure='synthetic'); S0['fp'] = SY.FOOT
    out = QY.write_export(cfg, T, S0, fits, ov, tmp_path / 'export' / 'x', tmp_path / 'C' / 'residuals.npz', LOGQ); q = QY.JFQuery(out)
    from biel_field_sc import overlap as OVm
    for i in (0, 7, 31):
        r = fit[i]; res = q.photo_latent(T.U[r], np.asarray(T.cell_pos[r], np.float32), T.cells_ok[r], T.rel(np.array([r]))[0], k=8, scale=200.0, places=6)
        assert abs(res['latent_norm'] - math.sqrt(cfg['adapter']['d_lat'])) < 1e-4 and set(res['labels']) == {'decoded', 'words', 'latent'}
        assert all(p['comparability']['class_'] in OVm.COMPARABLE and p['flag'] not in OVm.WITHHELD for p in res['places'])
        c = res['ranking']; assert c['ranked'] + c['withheld'] + c['other_component_not_comparable'] == len(q.nodes[200.0]['centres']) and c['other_component_not_comparable'] > 0
    west, east = q.place_decoded(200.0, 500.0, 200.0), q.place_decoded(800.0, 500.0, 200.0)
    assert sorted([west['report']['comparability']['class_'], east['report']['comparability']['class_']]) == ['main', 'other_component'] and 'summaries, never observations' in west['labels']['decoded']
    ld = q.latent_direction(0, 4); assert len(ld['atoms']) == 4 and 'terms' in ld['atoms'][0] and 'inherited' in ld['labels']['words']
    (out / 'latents.npz').write_bytes((out / 'latents.npz').read_bytes() + b'0')
    with pytest.raises(ValueError, match='changed since publication'): QY.JFQuery(out)


# ------------------------------------------------------------------------------------------------- driver failure injection (mock CLI)
import os, subprocess, time
DRIVER = Path(os.environ.get('JF_SCRIPTS_ROOT', '/home/jubooz/landscape_signatures/scripts/biel_field_jf')) / '_run_jf.sh'; MOCK = Path('/home/jubooz/landscape_signatures/scripts/biel_field_jf/mock_cli_jf.py'); PYX = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
PLAN_JF = """required setup inputs
required campaign_fold:0 pairs --protocol campaign_fold:0
required campaign_fold:0 fit --protocol campaign_fold:0 --arm B_rho0.1
required campaign_fold:0 select --protocol campaign_fold:0
required campaign_fold:0 fit --protocol campaign_fold:0 --arm C
required campaign_fold:0 evaluate --protocol campaign_fold:0
required campaign_fold:1 pairs --protocol campaign_fold:1
required campaign_fold:1 fit --protocol campaign_fold:1 --arm C
required campaign_fold:1 evaluate --protocol campaign_fold:1"""


def _drive(td, lane='A', plan=PLAN_JF, **env):
    # Driver unit tests isolate the generation validator; the real validator and default receipt
    # wiring are exercised separately by r4 closure and the real bounded finalisation integration.
    cert = Path(td) / 'unit_cert.py'; cert.write_text('import sys; sys.exit(0)\n')
    pf = Path(td) / 'plan.txt'; pf.write_text(plan); e = dict(os.environ, PY=PYX, CLI=str(MOCK), OUT=str(td), REC=str(td / 'rec.json'), LANES=lane, SC_TEST='1', DEVICE='cpu', RETRY_SLEEP='0', WATCH_SLEEP='0.2', MOCK_PLAN_FILE=str(pf),
                                                                GEN=str(td/'unit_gen'), CERTPY=str(cert), RECEIPT_CMD=f'touch {td}/receipt.json', MOCK_RECEIPT_FILE=f'{td}/receipt.json'); e.update(env)
    (Path(td) / 'rec.json').write_text('{}'); r = subprocess.run(['bash', str(DRIVER), lane], env=e, capture_output=True, text=True, timeout=600); return r, (Path(td) / 'logs')


def test_driver_all_required_stages_then_verified_done_and_the_final_step(tmp_path):
    r, logs = _drive(tmp_path); assert r.returncode == 0, r.stdout[-2000:]; assert (logs / 'lane_A.done').exists() and (logs / 'final.done').exists()
    calls = (tmp_path / 'mock' / 'calls.log').read_text(); assert 'select --protocol campaign_fold:0' in calls and 'pooled' in calls


def test_driver_a_failed_required_stage_skips_its_group_fails_the_lane_and_other_groups_run(tmp_path):
    r, logs = _drive(tmp_path, MOCK_FAIL='select --protocol campaign_fold:0', ATTEMPTS='2'); assert r.returncode == 1 and (logs / 'lane_A.failed').exists()
    calls = (tmp_path / 'mock' / 'calls.log').read_text(); assert 'evaluate --protocol campaign_fold:1' in calls and 'fit --protocol campaign_fold:0 --arm C' not in calls and not (logs / 'final.done').exists()


def test_driver_retry_resumes_after_a_transient_failure(tmp_path):
    r, logs = _drive(tmp_path, MOCK_FLAKY='fit --protocol campaign_fold:0 --arm C'); assert r.returncode == 0
    out = [json.loads(l) for l in (logs / 'outcomes_A.jsonl').read_text().splitlines()]; assert [o['result'] for o in out if o['stage'] == 'fit' and o['args'].endswith('--arm C') and 'campaign_fold:0' in o['args']] == ['failed', 'ok']


def test_driver_deadline_stops_and_resumes_only_after_an_explicit_extension(tmp_path):
    r, logs = _drive(tmp_path, MOCK_DEADLINE='fit --protocol campaign_fold:1 --arm C'); assert r.returncode == 3 and not (logs / 'lane_A.done').exists()
    b = json.load(open(tmp_path / 'budget.json')); b['deadline_unix'] = time.time() - 5; (tmp_path / 'budget.json').write_text(json.dumps(b)); r, logs = _drive(tmp_path); assert r.returncode == 3
    b['deadline_unix'] = time.time() + 3600; (tmp_path / 'budget.json').write_text(json.dumps(b)); r, logs = _drive(tmp_path); assert r.returncode == 0 and (logs / 'lane_A.done').exists()


def test_driver_stale_markers_are_retired_and_verification_is_the_authority(tmp_path):
    (tmp_path / 'logs').mkdir(); (tmp_path / 'logs' / 'lane_A.done').write_text('old')
    r, logs = _drive(tmp_path, MOCK_NOMARK='evaluate --protocol campaign_fold:1'); assert r.returncode == 1 and not (logs / 'lane_A.done').exists() and any((logs / 'stale').iterdir())


def test_driver_stall_watchdog_stops_a_silent_stage_and_the_retry_completes(tmp_path):
    r, logs = _drive(tmp_path, MOCK_STALL='pairs --protocol campaign_fold:0', STALL_S='3'); assert r.returncode == 0 and 'STALL' in (logs / 'lane_A.log').read_text()


def test_driver_never_admits_a_card_stage_while_a_national_unit_addresses_the_card(tmp_path):
    fake = tmp_path / 'bin'; fake.mkdir(); (tmp_path / 'locks').mkdir()
    (fake / 'nvsmi').write_text('#!/bin/bash\nexit 0\n')
    (fake / 'sysctl').write_text('#!/bin/bash\nif [ "$2" = list-units ]; then [ -n "$NAT_UNIT" ] && echo "$NAT_UNIT loaded active running x"; echo "gp-slice-anchor.service loaded active running sleep"; exit 0; fi\n'
                                 'if [ "$2" = show ]; then [ "$5" = "$NAT_UNIT" ] && echo "ExecStart={ path=python ; argv[]=python train.py --card $NAT_CARD ; }"; exit 0; fi\n')
    for f in ('nvsmi', 'sysctl'): (fake / f).chmod(0o755)
    env = dict(DEVICE='cuda', CARD='GPU-test', LOCKD=str(tmp_path / 'locks'), NVSMI=str(fake / 'nvsmi'), SYSTEMCTL=str(fake / 'sysctl'), ATTEMPTS='2', HOST_MIN_GB='0')
    plan = 'required setup inputs\nrequired campaign_fold:0 fit --protocol campaign_fold:0 --arm C'
    (tmp_path / 'a').mkdir(); (tmp_path / 'b').mkdir()
    r, logs = _drive(tmp_path / 'a', plan=plan, NAT_UNIT='gp-national-x-fit-N1.service', NAT_CARD='4090', **env)
    assert r.returncode == 1 and 'national unit gp-national-x-fit-N1.service addresses card 4090' in (logs / 'lane_A.log').read_text()
    assert 'fit --protocol campaign_fold:0 --arm C' not in (tmp_path / 'a' / 'mock' / 'calls.log').read_text()
    r, logs = _drive(tmp_path / 'b', plan=plan, NAT_UNIT='gp-national-x-fit-N4.service', NAT_CARD='5090', **env)   # a unit on the other card does not block lane A
    assert r.returncode == 0 and 'fit --protocol campaign_fold:0 --arm C' in (tmp_path / 'b' / 'mock' / 'calls.log').read_text()


def test_driver_runs_selection_and_evaluation_on_the_cpu_and_the_launch_wrapper_refuses_without_authorisation(tmp_path):
    src = DRIVER.read_text(); assert 'cells|inputs|pairs|select|evaluate|pooled|export|examples|plan|verify) dev=$DEVICE_EVAL' in src
    w = Path('/home/jubooz/landscape_signatures/scripts/biel_field_jf/launch_lane_jf.sh').read_text(); assert 'production_launch_authorized' in w and 'PREFLIGHT_ONLY' in w and 'flock -n 7' in w


# ------------------------------------------------------------------------------------------------- the joint arm: resume and scale
def _joint_setup(seed=4, epochs=3):
    T, tr = SY.cell_world('arrangement', seed=seed, n_caps=60); fit, stop, sc, unit = SY.split(T, tr); cfg = _cfg(epochs); d = Path(tempfile.mkdtemp())
    ad, base, _ = SY.pretrain(T, fit, stop, cfg, d / 'ad', LOGQ, epochs=4); return T, fit, stop, sc, unit, cfg, ad, d


def test_joint_arm_resumed_training_equals_uninterrupted_including_adapter_and_reconstruction_batches():
    T, fit, stop, sc, unit, cfg, ad, d = _joint_setup(); mk = lambda: SY.setup(T, fit, stop, unit, 'C', cfg, lam_c=0.3, M=32, scored=sc, adapter_state=ad)
    ST.train(cfg, mk(), d / 'u', 'cpu', LOGQ); r = ST.train(cfg, mk(), d / 'r', 'cpu', LOGQ, stop_after_batches=4); assert r['status'] == 'interrupted'; ST.train(cfg, mk(), d / 'r', 'cpu', LOGQ)
    a = torch.load(d / 'u' / 'field_model.pt', weights_only=False)['model']; b = torch.load(d / 'r' / 'field_model.pt', weights_only=False)['model']
    assert any(k.startswith('adapter.') for k in a) and all(torch.equal(a[k], b[k]) for k in a)


def test_joint_training_moves_the_adapter_and_keeps_the_latent_scale_structural():
    """The failure of earlier joint adapters (latent scale collapsing against the joint pull) cannot recur by construction: after joint
    training every atom latent has norm sqrt(d) exactly and the atom latents keep their spread; the adapter did train (its weights moved)."""
    T, fit, stop, sc, unit, cfg, ad, d = _joint_setup(epochs=6); S = SY.setup(T, fit, stop, unit, 'C', cfg, lam_c=1.0, M=32, scored=sc, adapter_state=ad); st = ST.train(cfg, S, d / 'c', 'cpu', LOGQ)
    m = S['model']; m.load_state_dict(torch.load(d / 'c' / 'field_model.pt', weights_only=False)['model']); m.eval()
    with torch.no_grad(): E = m.adapter(*ST.adapter_inputs(cfg, T, SY.CellStore(T), S['atoms'], 'cpu'))
    Sf = SY.setup(T, fit, stop, unit, 'C_f', cfg, lam_c=1.0, M=32, scored=sc, adapter_state=ad); Ef = Sf['model'].E
    sd = m.state_dict(); moved = max(float((sd['adapter.' + k[len('enc.'):]] - v).abs().max()) for k, v in ad.items() if k.startswith('enc.'))
    assert st['best_epoch'] >= 1 and moved > 0 and torch.allclose(E.norm(dim=1), torch.full((len(E),), math.sqrt(cfg['adapter']['d_lat'])), atol=1e-4)
    assert AD.relative_spread(E) >= 0.5 * AD.relative_spread(Ef) and AD.effective_rank(E) >= 0.5 * AD.effective_rank(Ef)


# ------------------------------------------------------------------------------------------------- receipt
def test_receipt_requires_every_certification_reference_and_a_clean_battery(tmp_path):
    gen = tmp_path / 'gen'; (gen / 'certify').mkdir(parents=True); out = tmp_path / 'out'; out.mkdir(); w = '/home/jubooz/landscape_signatures/scripts/biel_field_jf/write_receipt_jf.py'
    r = subprocess.run([PYX, w, '--out', str(out), '--certify', str(gen)], capture_output=True, text=True); assert r.returncode == 1 and 'battery missing' in r.stdout and 'forecast missing' in r.stdout
    (gen / 'certify' / 'cpu_tests_jf.xml').write_text('<testsuites><testsuite tests="3" failures="1" errors="0" skipped="0" time="1.0"/></testsuites>')
    r = subprocess.run([PYX, w, '--out', str(out), '--certify', str(gen)], capture_output=True, text=True); assert r.returncode == 1 and 'battery' in r.stdout and "'failures': 1" in r.stdout and not (out / 'engineering_receipt.json').exists()


# ------------------------------------------------------------------------------------------------- forecast (fails closed)
def _example_measurements(cfg):
    sizes = {p: dict(fit=130000, stop=12000, scored=30000) for p in cfg['protocol']['all'] if p.startswith('campaign_fold:')}; sizes['descriptive_campaign'] = dict(fit=166197, stop=12487, scored=0); sizes['campaign_fold:3'] = dict(fit=139763, stop=11816, scored=27105)
    ep = {a: 20.0 for a in ('B_rho0.1', 'B_rho0.3', 'B_rho1', 'B_rho3', 'C_b', 'C_f')}; ep.update(C=40.0, C_free=40.0, C_weak=40.0)
    return dict(protocol_sizes=sizes, inputs_identity_sha256='example', epoch_seconds=ep, epoch_reference_fit_rows=139763, fit_setup_seconds=60.0, residual_diagnostics_seconds_per_fit_row=8e-4,
                pretrain_epoch_seconds=50.0, pretrain_setup_seconds=40.0, card_stage_seconds=dict(lambda_=30.0), cpu_stage_seconds=dict(pairs=50.0, select=60.0, examples=120.0, export=700.0), setup_seconds=dict(inputs=50.0, cells=20.0),
                ratio_4090=[1.3, 1.5], evaluation=dict(full_rows=True, rows=27105, seconds_by_kind=dict(law=900.0, pd=200.0, panel=600.0, check=30.0, pairs=300.0, recurring=400.0, area=300.0, desc=1200.0, representation=200.0), overhead=300.0),
                finalisation=dict(pooled_seconds_per_fold=60.0, verify_pooled_seconds_per_fold=60.0, receipt_seconds=30.0, sha256_gb_per_s=1.0, evaluation_gb_per_fold=15.0),
                memory=dict(host_peak_gb=dict(inputs=8.0, pairs=6.0, **{'lambda': 10.0}, pretrain=14.0, fit=20.0, select=12.0, evaluate=30.0, export=25.0, examples=10.0), card_peak_gb={'lambda': 3.0, 'pretrain': 6.0, 'fit': 9.0}),
                disk=dict(pairs_bytes=16e6, adapter_bytes=80e6, fit_bytes={a: 60e6 for a in ('B_rho0.1', 'B_rho0.3', 'B_rho1', 'B_rho3', 'C_b', 'C_f', 'C', 'C_free', 'C_weak')}, evaluation_full_rows_bytes=14e9, export_bytes=3e9, inputs_bytes=5e7),
                host=dict(total_gb=125.0, external2_free_gb=600.0), other_lane_units=2, fit_device='cuda', reference_card='5090')


def test_forecast_prices_every_planned_stage_memory_and_disk_and_fails_closed_on_missing_invalid_or_unbound_measurements():
    sys.path.insert(0, os.environ.get('JF_SCRIPTS_ROOT', '/home/jubooz/landscape_signatures/scripts/biel_field_jf')); import forecast_jf as FC
    cfg = json.load(open(os.environ.get('JF_RECIPE', '/home/jubooz/landscape_signatures/config/biel_field_jf_recipe_20261021.json'))); M = _example_measurements(cfg); ident = dict(protocols={g: dict(sizes=dict(z)) for g, z in M['protocol_sizes'].items()})
    r = FC.forecast(cfg, M, ident, 'example'); assert r['complete'] and r['two_lane_end_to_end_hours'] > 0 and r['resource_wait']['status'] == 'declared, not forecast'
    assert r['memory']['lanes']['A']['card_peak_gb'] == 9.0 and r['memory']['both_lanes_at_peak_gb'] == 60.0 and r['memory']['host_fits'] and r['disk']['disk_fits'] and r['resources_fit']
    tight = json.loads(json.dumps(M)); tight['memory']['card_peak_gb']['fit'] = 23.5; r2_ = FC.forecast(cfg, tight, ident, 'example'); assert not r2_['memory']['lanes']['A']['card_fits'] and r2_['memory']['lanes']['B']['card_fits'] and not r2_['resources_fit']
    full = json.loads(json.dumps(M)); full['host']['external2_free_gb'] = 150.0; assert not FC.forecast(cfg, full, ident, 'example')['disk']['disk_fits']
    arms = {a for v in r['lanes'].values() for it in v['items'] for a in it['fit_hours_by_arm']}; assert {'B_rho0.1', 'B_rho3', 'C_b', 'C_f', 'C', 'C_free', 'C_weak'} <= arms
    assert all(it['evaluation_hours'] > 0 for v in r['lanes'].values() for it in v['items'] if it['protocol'].startswith('campaign_fold:'))
    def broken(fn):
        m = json.loads(json.dumps(M)); fn(m); return m
    for fn in (lambda m: m['epoch_seconds'].pop('C'), lambda m: m.__setitem__('ratio_4090', None), lambda m: m['evaluation'].__setitem__('full_rows', False), lambda m: m['finalisation'].pop('receipt_seconds'),
               lambda m: m['epoch_seconds'].__setitem__('C_b', float('nan')), lambda m: m['protocol_sizes']['campaign_fold:1'].__setitem__('fit', 1.5), lambda m: m['cpu_stage_seconds'].__setitem__('export', 0.0),
               lambda m: m['memory']['host_peak_gb'].pop('evaluate'), lambda m: m['memory']['card_peak_gb'].__setitem__('fit', None), lambda m: m['disk'].pop('evaluation_full_rows_bytes'), lambda m: m['disk']['fit_bytes'].pop('C_f'), lambda m: m.pop('host'), lambda m: m.__setitem__('fit_device', 'cpu'), lambda m: m.pop('reference_card')):
        with pytest.raises(FC.Incomplete): FC.forecast(cfg, broken(fn), ident, 'example')
    with pytest.raises(FC.Incomplete): FC.forecast(cfg, M, ident, 'another identity')
    bad = json.loads(json.dumps(ident)); bad['protocols']['campaign_fold:2']['sizes']['scored'] = 1
    with pytest.raises(FC.Incomplete): FC.forecast(cfg, M, bad, 'example')
    # a 4090 reference: lane A at the measured seconds, lane B (5090) divided by the ratio; the same work as the 5090 reference when the
    # 4090 values are the 5090 values times the ratio
    k = 1.4; M4 = json.loads(json.dumps(M)); M4['reference_card'] = '4090'; M4['ratio_4090'] = [k, k]
    for key in ('epoch_seconds',): M4[key] = {a_: x * k for a_, x in M[key].items()}
    for key in ('fit_setup_seconds', 'pretrain_epoch_seconds', 'pretrain_setup_seconds', 'residual_diagnostics_seconds_per_fit_row'): M4[key] = M[key] * k
    M4['card_stage_seconds'] = {a_: x * k for a_, x in M['card_stage_seconds'].items()}; M5 = json.loads(json.dumps(M)); M5['ratio_4090'] = [k, k]
    r4_, r5_ = FC.forecast(cfg, M4, ident, 'example'), FC.forecast(cfg, M5, ident, 'example')
    for lane in ('A', 'B'):
        assert r4_['lanes'][lane]['ratio'] == ([1.0, 1.0] if lane == 'A' else [1 / k, 1 / k]) and r5_['lanes'][lane]['ratio'] == ([k, k] if lane == 'A' else [1.0, 1.0])
        assert abs(r4_['lanes'][lane]['card_hours'][0] - r5_['lanes'][lane]['card_hours'][0]) < 0.02 * r5_['lanes'][lane]['card_hours'][0]   # fault / stall allowances use the setup seconds, not card hours


def test_timing_keeps_the_first_successful_record_of_a_step_so_a_re_entered_stage_never_replaces_its_cost(tmp_path):
    sys.path.insert(0, os.environ.get('JF_SCRIPTS_ROOT', '/home/jubooz/landscape_signatures/scripts/biel_field_jf')); import timing_jf as TJ
    (tmp_path / 'logs').mkdir(); recs = [dict(step='pretrain campaign_fold:3', rc=0, wall=152.5, peak_card_gb=3.3), dict(step='fit campaign_fold:3 C', rc=1, wall=10.0),
                                         dict(step='fit campaign_fold:3 C', rc=0, wall=290.0), dict(step='pretrain campaign_fold:3', rc=0, wall=9.0, peak_card_gb=0.0)]
    (tmp_path / 'logs' / 'steps.jsonl').write_text('\n'.join(json.dumps(r) for r in recs) + '\n'); S = TJ.steps(tmp_path)
    assert S['pretrain campaign_fold:3']['wall'] == 152.5 and S['pretrain campaign_fold:3']['peak_card_gb'] == 3.3 and S['fit campaign_fold:3 C']['wall'] == 290.0


def test_the_cpu_execution_forecast_is_priced_only_from_cpu_fits_one_stage_at_a_time_and_needs_no_card_terms():
    sys.path.insert(0, os.environ.get('JF_SCRIPTS_ROOT', '/home/jubooz/landscape_signatures/scripts/biel_field_jf')); import forecast_jf as FC
    cfg = json.load(open(os.environ.get('JF_RECIPE', '/home/jubooz/landscape_signatures/config/biel_field_jf_recipe_20261021.json'))); M = _example_measurements(cfg); ident = dict(protocols={g: dict(sizes=dict(z)) for g, z in M['protocol_sizes'].items()})
    with pytest.raises(FC.Incomplete): FC.forecast(cfg, M, ident, 'example', execution='cpu')   # card-measured fits never price a CPU execution
    C = json.loads(json.dumps(M)); C['fit_device'] = 'cpu'; C['ratio_4090'] = None; C['memory']['card_peak_gb'] = {}
    r = FC.forecast(cfg, C, ident, 'example', execution='cpu'); k = FC.forecast(cfg, M, ident, 'example')
    assert r['complete'] and r['two_lane_end_to_end_hours'] is None and r['ratio_4090'] is None and r['memory']['both_lanes_at_peak_gb'] == 30.0
    assert abs(r['end_to_end_hours'] - (sum(v['total_hours'][0] for v in r['lanes'].values()) + r['finalisation_hours'])) < 1e-9 and r['end_to_end_hours'] > k['two_lane_end_to_end_hours']
    with pytest.raises(FC.Incomplete): FC.forecast(cfg, C, ident, 'example')   # nor do CPU-measured fits price the card plan
    with pytest.raises(ValueError): FC.forecast(cfg, C, ident, 'example', execution='gpu')


# ------------------------------------------------------------------------------------------------- review r2 (R2-1 to R2-4)
def _pool(monkeypatch, tmp_path, t1=True, t3='better', rep='complete', calibrated=True, nodes=True, n=80, with_cfg=False):
    """A pooled verdict over a synthetic fold (the actual pooled_compute arithmetic; only authenticated-file loading is replaced)."""
    cfg = json.load(open(os.environ.get('JF_RECIPE', '/home/jubooz/landscape_signatures/config/biel_field_jf_recipe_20261021.json'))); cfg['evaluation'].update(bootstrap=200, recurring_radii_m=[50]); cfg['plan']['final']['pooled'] = ['campaign_fold:1']
    cal = tmp_path / 'cal.json'; CMj.save_json(cal, dict(worlds=dict(w=dict(designs={'block2k+unit': dict(intervals=200, certified=True)})), invariance={'block2k+unit': dict(radius_order_invariant=True)}))
    cfg['evaluation']['pooled_t3'] = dict(design='block2k+unit', block_m=2000.0, certification=str(cal), certification_sha256=CMj.sha_file(cal) if calibrated else 'not the file')
    a = np.arange(n); b = np.roll(a, 1); obs = np.linspace(0.5, 1.5, n); arms = ('A', 'B', 'C_b', 'C_f', 'C')
    rows = dict(rows=a, block=a, unit=a + 1000, weight=np.ones(n)); pair = dict(i=a, j=b, bin=np.zeros(n, np.int64), block_i=a, block_j=b, unit_i=a + 1000, unit_j=b + 1000)
    node = dict(a=a, b=b, supported=np.ones(n, bool), obs=obs, dom_a=a + 1000, dom_b=b + 1000, ca_e=a * 2500.0, ca_n=np.zeros(n), cb_e=b * 2500.0, cb_n=np.zeros(n))
    for k, arm in enumerate(arms):
        for sp in ('bands', 'image', 'rel'): rows[f'{arm}_pp__es_{sp}'] = np.full(n, 0.7 - 0.01 * k)
        pair[f'S_{arm}_pp'] = np.full(n, 0.5 - 0.02 * k * (1 if t1 else -1))
        node[f'pred_{arm}_pp'] = obs + (0.3 - 0.05 * k if t3 == 'better' else 0.1 + 0.05 * k)
    for sp in ('image', 'rel'): rows[f'r3_multires__es_{sp}'] = np.full(n, 0.8)
    base = dict(effective_rank_scored=100.0, relative_spread_scored=0.9, independent_cells_fraction=0.5, campaign_probe=dict(accuracy=0.3), decoder_amplification=1.0)
    C_ = dict(base) if rep == 'complete' else {k: v for k, v in base.items() if k != 'independent_cells_fraction'}
    parts = dict(pairs_eval_diff=pair, **(dict(recurring_r50=node) if nodes else {}))
    monkeypatch.setattr(RL, '_load_fold', lambda *args: (rows, parts, dict(representation=dict(C=C_, C_f=dict(base))), dict(rows_npz_sha256='fixture', parts={})))
    monkeypatch.setattr(RL, 'sha_file', lambda p: CMj.sha_file(p) if str(p).endswith('cal.json') else 'fixture')
    r = RL.pooled_compute(cfg, 'fixture', tmp_path, production=False); return (r, cfg) if with_cfg else r


def test_the_release_mutation_check_expects_the_reasons_verify_pooled_actually_gives(monkeypatch, tmp_path):
    """Every tampering of a pooled verdict is refused with 'pooled field <k> differs ...'; the mutation-check script must expect exactly
    that wording (generation r1's script expected "['<k>']" and scored five correct refusals as failures)."""
    r, cfg = _pool(monkeypatch, tmp_path, with_cfg=True); (tmp_path / 'pooled').mkdir(); pj = tmp_path / 'pooled' / 'pooled.json'; CMj.save_json(pj, dict(r, written='x'))
    ok, info = RL.verify_pooled(cfg, tmp_path, False, 'fixture'); assert ok, info
    src = (Path(os.environ.get('JF_SCRIPTS_ROOT', '/home/jubooz/landscape_signatures/scripts/biel_field_jf')) / 'release_mutation_check_jf.py').read_text()
    fold = next(iter(r['consumed']))
    for k, fn in (('readings', lambda j: j['readings']['objective'].__setitem__('statement', 'ALTERED')), ('comparisons', lambda j: j['comparisons']['B_vs_A']['T1']['interval'].__setitem__('hi', -9.0)),
                  ('representation', lambda j: j['representation'].__setitem__('all_hold', not j['representation']['all_hold'])), ('consumed', lambda j: j['consumed'][fold].__setitem__('rows_npz_sha256', '0' * 64))):
        j = json.loads(json.dumps(dict(r, written='x'), default=str)); fn(j); pj.write_text(json.dumps(j)); ok, info = RL.verify_pooled(cfg, tmp_path, False, 'fixture')
        assert not ok and info == f'pooled field {k} differs from its recomputation' and f"'pooled field {k} differs'" in src


def test_pair_prediction_without_recurring_fidelity_never_reads_as_recurring_geographic_improvement(monkeypatch, tmp_path):
    """Review r2, R2-1: T1 and T2 pass while T3 fails (worse node-pair errors): the objective reading is pair prediction only and names T3."""
    r = _pool(monkeypatch, tmp_path, t3='worse'); ba = r['comparisons']['B_vs_A']; o = r['readings']['objective']
    assert ba['T1']['passed'] and ba['T2']['passed'] and not ba['T3']['passed']
    assert 'improves recurring geographic contrast' not in o['statement'] and 'pair prediction only' in o['statement'] and 'T3 fails' in o['recurring_contrast']


def test_complete_positive_evidence_reads_as_both_and_each_missing_piece_is_named(monkeypatch, tmp_path):
    r = _pool(monkeypatch, tmp_path); o = r['readings']['objective']; t = r['readings']['trainable']
    assert o['statement'].startswith('the objective improves recurring geographic contrast') and t['statement'].startswith('the trainable representation adds')
    r = _pool(monkeypatch, tmp_path, calibrated=False); assert not r['comparisons']['B_vs_A']['T3']['passed'] and 'uncalibrated' in r['readings']['objective']['recurring_contrast'] and 'pair prediction only' in r['readings']['objective']['statement']
    r = _pool(monkeypatch, tmp_path, nodes=False); assert 'unsupported' in r['readings']['objective']['recurring_contrast']
    r = _pool(monkeypatch, tmp_path, t1=False); assert 'recurring-contrast fidelity only' in r['readings']['objective']['statement']
    r = _pool(monkeypatch, tmp_path, rep='missing_R2'); assert not r['representation']['all_hold'] and r['readings']['trainable']['statement'].startswith('NOT established') and 'representation checks not established' in r['readings']['trainable']['statement']


def test_representation_verdict_fails_closed_for_missing_null_nonfinite_values_of_either_arm_and_absent_folds():
    """Review r2, R2-2."""
    A = dict(R1_rank_fraction=0.5, R2_margin=0.05, R3_margin=0.05, R4_factor=2.0); base = dict(effective_rank_scored=100.0, relative_spread_scored=0.9, independent_cells_fraction=0.5, campaign_probe=dict(accuracy=0.3), decoder_amplification=1.0)
    V = lambda C=None, F=None, folds=None: RL.representation_verdict({'f': dict(C=dict(base, **(C or {})), C_f=dict(base, **(F or {})))}, A, folds)
    assert V()['all_hold']
    for arm in ('C', 'F'):
        for bad in (None, float('nan'), float('inf'), 'x'):
            kw = {arm: dict(independent_cells_fraction=bad)}; r = V(**kw); assert not r['all_hold'] and r['per_fold']['f']['R2'] is None and r['per_fold']['f']['status'] == 'incomplete'
    r = RL.representation_verdict({'f': dict(C={k: v for k, v in base.items() if k != 'independent_cells_fraction'}, C_f=dict(base))}, A); assert not r['all_hold'] and 'C.independent_cells_fraction' in r['per_fold']['f']['missing']['R2']
    r = RL.representation_verdict({'f': dict(C=dict(base), C_f={k: v for k, v in base.items() if k != 'decoder_amplification'})}, A); assert not r['all_hold'] and r['per_fold']['f']['R4'] is None
    assert not V(folds=['f', 'g'])['all_hold'] and not RL.representation_verdict({}, A, [])['all_hold'] and not V(C=dict(campaign_probe=None))['all_hold']


def test_pooled_t3_uses_physical_factors_copies_keep_their_width_order_is_irrelevant_and_thin_support_is_withheld():
    """Review r2, R2-3: three exact copies of one physical panel at three radii keep the single panel's width (per-cell node keys would
    shrink it), the radius order does not matter, and support below the unit threshold withholds the interval."""
    g = np.random.default_rng(3); n = 120; a = np.arange(n); b = (a + 1 + g.integers(0, n - 1, n)) % n; obs = g.gamma(2.0, 0.1, n)
    z = dict(obs=obs, pred_B_pp=obs + g.normal(0, 0.05, n), pred_A_pp=obs + 0.1 + g.normal(0, 0.05, n), dom_a=a % 40, dom_b=b % 40, ca_e=a * 2100.0, ca_n=np.zeros(n), cb_e=b * 2100.0, cb_n=np.zeros(n)); su = np.ones(n, bool)
    D = dict(block_m=2000.0); one = RL.pooled_t3([(z, su)], 'B', 'A', D, 2000, 9); three = RL.pooled_t3([(z, su)] * 3, 'B', 'A', D, 2000, 9)
    assert one['status'] == 'ok' and abs((three['hi'] - three['lo']) / (one['hi'] - one['lo']) - 1.0) < 1e-9 and abs(three['estimate'] - one['estimate']) < 1e-12
    v = (z['pred_B_pp'] - obs) ** 2 - (z['pred_A_pp'] - obs) ** 2; per_cell = K.multiway_bootstrap(np.tile(v, 3), {'node': [np.concatenate([a + k * 10 ** 6 for k in range(3)]), np.concatenate([b + k * 10 ** 6 for k in range(3)])], 'unit': [np.tile(z['dom_a'], 3), np.tile(z['dom_b'], 3)]}, np.full(3 * n, 1.0 / n), 2000, 9)
    assert (per_cell['hi'] - per_cell['lo']) < 0.9 * (one['hi'] - one['lo'])   # the reviewed per-cell identities shrink the interval
    z2 = dict(z, pred_B_pp=z['pred_A_pp'], pred_A_pp=z['pred_B_pp']); mixed = RL.pooled_t3([(z, su), (z2, su)], 'B', 'A', D, 500, 4); mixed_r = RL.pooled_t3([(z2, su), (z, su)], 'B', 'A', D, 500, 4)
    assert (mixed['lo'], mixed['hi']) == (mixed_r['lo'], mixed_r['hi'])
    thin = dict({k: v_[:12] for k, v_ in z.items()}, dom_a=np.zeros(12, np.int64), dom_b=np.ones(12, np.int64)); w = RL.pooled_t3([(thin, np.ones(12, bool))], 'B', 'A', D, 200, 1); assert w['lo'] is None and 'insufficient independent units' in w['reason']
    assert RL.pooled_t3([], 'B', 'A', D, 200, 1)['status'] == 'unavailable'


def test_t3_calibration_is_certified_only_from_the_registered_file_and_design(tmp_path):
    cal = tmp_path / 'c.json'; CMj.save_json(cal, dict(worlds=dict(w=dict(designs={'block2k+unit': dict(intervals=200, certified=True)}), s=dict(designs={'block2k+unit': dict(intervals=0, certified=False)})), invariance={'block2k+unit': dict(radius_order_invariant=True)}))
    cfg = dict(evaluation=dict(pooled_t3=dict(design='block2k+unit', block_m=2000.0, certification=str(cal), certification_sha256=CMj.sha_file(cal)))); assert RL.t3_calibration(cfg)['certified']
    bad = json.loads(json.dumps(cfg)); bad['evaluation']['pooled_t3']['certification_sha256'] = '0' * 64; assert not RL.t3_calibration(bad)['certified']
    bad = json.loads(json.dumps(cfg)); bad['evaluation']['pooled_t3']['design'] = 'block500+unit'; assert not RL.t3_calibration(bad)['certified']
    CMj.save_json(cal, dict(worlds=dict(w=dict(designs={'block2k+unit': dict(intervals=200, certified=False)})), invariance={'block2k+unit': dict(radius_order_invariant=True)})); cfg['evaluation']['pooled_t3']['certification_sha256'] = CMj.sha_file(cal)
    assert not RL.t3_calibration(cfg)['certified'] and not RL.t3_calibration(dict(evaluation={}))['certified']


def test_fixed_embeddings_confine_the_logits_to_their_span_so_C_b_is_a_constraint_not_a_rotation_of_B():
    """Review r2, R2-4: with fixed embeddings E (M x d) every logit vector over atoms minus the bias lies in span(E); a free last layer
    (arm B) is not representable in general: its logit directions leave span(E)."""
    torch.manual_seed(0); M, d = 48, 8; T, fit, stop, sc, unit = _boundary(); cfg = _cfg(); S = SY.setup(T, fit, stop, unit, 'C_b', cfg, lam_c=0.0, M=M); m = S['model']; E = m.E.double()
    with torch.no_grad(): L = (m.logits(torch.as_tensor(T.coords[fit[:200]])) - m.bias).double()
    Q, _ = torch.linalg.qr(E); assert torch.allclose(L.T - Q @ (Q.T @ L.T), torch.zeros_like(L.T), atol=1e-4)
    SB = SY.setup(T, fit, stop, unit, 'B', cfg, lam_c=0.0, M=M); W = SB['model'].mlp[-1].weight.detach().double(); resid = W - Q @ (Q.T @ W)
    assert float(resid.norm() / W.norm()) > 0.5


# ------------------------------------------------------------------------------------------------- card admission of the measured bounded steps
def test_card_admission_refuses_a_national_unit_a_busy_card_a_held_lock_and_low_memory_and_never_waits_it_out(tmp_path, monkeypatch):
    sys.path.insert(0, os.environ.get('JF_SCRIPTS_ROOT', '/home/jubooz/landscape_signatures/scripts/biel_field_jf')); import bounded_steps_jf as BS, fcntl
    monkeypatch.setattr(BS, 'LOCK_DIR', tmp_path); uuid = BS.UUID['4090']; monkeypatch.setattr(BS, 'national_units_on', lambda card: ['gp-national-x.service'] if card == '4090' else [])
    monkeypatch.setattr(BS, 'apps', lambda: []); monkeypatch.setattr(BS, 'mem_available_gb', lambda: 100.0); assert 'national unit' in BS.Card('4090', 0, 1.0).admit()   # a national unit addressing the card: refused before the lock
    assert not (tmp_path / f'.biel_field_gpu_{uuid}.lock').exists(); monkeypatch.setattr(BS, 'national_units_on', lambda card: [])
    monkeypatch.setattr(BS, 'apps', lambda: [[uuid, '123', '900']]); assert 'busy' in BS.Card('4090', 0, 1.0).admit()
    monkeypatch.setattr(BS, 'apps', lambda: []); monkeypatch.setattr(BS, 'mem_available_gb', lambda: 10.0); assert 'host memory' in BS.Card('4090', 0, 40.0).admit()
    other = open(tmp_path / f'.biel_field_gpu_{uuid}.lock', 'a'); fcntl.flock(other, fcntl.LOCK_EX)
    monkeypatch.setattr(BS, 'mem_available_gb', lambda: 100.0); assert 'not obtained' in BS.Card('4090', 0, 40.0).admit()
    fcntl.flock(other, fcntl.LOCK_UN); other.close(); c = BS.Card('4090', 0, 40.0); assert c.admit() is None
    probe = open(tmp_path / f'.biel_field_gpu_{uuid}.lock', 'a')
    with pytest.raises(BlockingIOError): fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    c.release(); fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(probe, fcntl.LOCK_UN); probe.close()
