"""Regression tests of recipe d3 (Codex d2 review, delivery predictive-data-d2-review-20261026): R1 campaign evidence must cover EVERY evaluation
capture and the registered uncertainty rule (20 settings / 5 campaigns) is reported separately from cohort executability; R2 the direct teacher worker
executes only binding-v2 inputs named exactly (extraction pair or parity envelope) and refuses before checkpoint reuse or admission otherwise; R3 a
receipt must attest every registered stage-code key before identities are compared (upstream authentication and exact resume). The reviewer's
reproductions are rebuilt here; admission is stubbed so no card or teacher is touched. CPU only."""
import contextlib, importlib.util, io, json, sys, types
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from encounter_data import common as CO, cohorts as CH
import test_d2_contracts as T2


# ------------------------------------------------------------------------------------------------------------------------ R1 campaign evidence / inference
def _preflight(tmp_path, monkeypatch, mutate):
    orig = T2._campaign_fixture
    monkeypatch.setattr(T2, '_campaign_fixture', lambda verified: mutate(orig(verified)))
    return T2._run_campaign_preflight(tmp_path, monkeypatch, verified=True)


def _five_verified_contexts(M):
    """The reviewer's case: per protocol five verified CONTEXT captures, every target and the other contexts unknown (40 evaluation captures)."""
    C = M['captures']; C['campaign_identity'] = ''; C['campaign_identity_verified'] = False
    for prefix, lo in (('a', 0), ('d', 20)):
        for s in range(lo, lo + 5): m = C.capture.eq(f'{prefix}{s}'); C.loc[m, 'campaign_identity'] = f'verified-trip-{prefix}{s}'; C.loc[m, 'campaign_identity_verified'] = True
    return M


def _ten_eval_settings(M):
    O = M['ordered']
    for name, allow in (('represented', set(range(10))), ('excluded_settings', set(range(20, 30)))):
        ids = set(O[O.setting.isin(allow)].pair_id)
        for k in ('eval', 'principal_eval'): M['protocols'][name][k] = [v for v in M['protocols'][name][k] if v in ids]
    return M


def _same_campaign_within_setting(M):
    C = M['captures']; C['campaign_identity'] = [f'verified-trip-setting-{s}' for s in C.setting]; C['campaign_identity_verified'] = True; return M


def test_five_verified_contexts_never_cover_unknown_evaluation_targets(tmp_path, monkeypatch):
    r = _preflight(tmp_path, monkeypatch, _five_verified_contexts)
    assert not r['qualified_recapture_data_ready'] and not r['inferential_claims_supported'] and not r['blockers']   # d2 returned ready here
    for p in ('represented', 'excluded_settings'):
        s = r['principal'][p]; g = s['campaign_gate']
        assert s['status'] == 'not_evaluable' and not g['met'] and not g['every_eval_capture_verified'] and g['eval']['verified_captures'] == 5 and g['eval']['unknown_or_proxy_captures'] == 35 and g['counted_verified_campaigns'] == 0
        assert s['shortfall']['verified_campaign_evidence_eval_captures'] == dict(required=40, available=5) and g['eval']['unverified_examples']
    assert sum('35 of 40 evaluation captures lack verified campaign evidence' in u for u in r['unmet_constraints']) == 2


def test_fully_verified_twenty_settings_are_ready_and_inferentially_supported(tmp_path, monkeypatch):
    r = _preflight(tmp_path, monkeypatch, lambda M: M)
    assert r['qualified_recapture_data_ready'] and r['inferential_claims_supported'] and not r['unmet_constraints']
    for s in r['principal'].values(): assert s['campaign_gate']['met'] and s['campaign_gate']['every_eval_capture_verified'] and s['inferential_support']['met'] and s['inferential_support']['eval_settings'] == 20


def test_ten_settings_are_executable_but_not_inferentially_supported(tmp_path, monkeypatch):
    """Descriptive minimum (10 evaluation settings) unchanged; the 20-setting uncertainty rule is reported as an explicit inferential shortfall."""
    r = _preflight(tmp_path, monkeypatch, _ten_eval_settings)
    assert r['qualified_recapture_data_ready'] and not r['inferential_claims_supported']
    for p in ('represented', 'excluded_settings'):
        s = r['principal'][p]; assert s['status'] == 'ok' and s['inferential_support']['shortfall'] == dict(eval_settings_for_inference=dict(required=20, available=10))
        assert any(u.startswith(f'{p}: inferential (uncertainty rule) eval_settings_for_inference 10 of 20') for u in r['unmet_constraints'])
    assert 'inferential_claims_supported' in r['statement']


def test_captures_of_one_campaign_within_a_setting_impose_no_cross_campaign_pair_rule(tmp_path, monkeypatch):
    r = _preflight(tmp_path, monkeypatch, _same_campaign_within_setting)
    assert r['qualified_recapture_data_ready'] and r['inferential_claims_supported']
    for s in r['principal'].values(): assert s['campaign_gate']['counted_verified_campaigns'] == 20   # 20 settings, one verified campaign each: counted once, never multiplied by captures


def test_campaign_gate_counts_identities_only_after_every_evaluation_capture_is_verified():
    C = pd.DataFrame(dict(capture=['a', 'b', 'c', 'd'], campaign_key='apple|2025-10-01', campaign_identity=['t1', 't2', 't3', ''], campaign_identity_verified=[True, True, True, False]))
    ev = pd.DataFrame(dict(context=['a', 'b'], target=['c', 'd'])); co = dict(minimums=dict(eval_campaigns=3), uncertainty_rule=dict(min_settings=20, min_campaigns=5))
    g = CH.campaign_gate(ev.iloc[0:0], ev, C, co); assert not g['met'] and g['eval']['verified_campaigns'] == 3 and g['counted_verified_campaigns'] == 0 and g['eval']['unverified_examples'] == ['d']
    g2 = CH.campaign_gate(ev.iloc[0:0], ev.iloc[:1], C, co); assert not g2['met'] and g2['every_eval_capture_verified'] and g2['counted_verified_campaigns'] == 2   # all verified but 2 < 3 identities
    assert not CH.campaign_gate(ev.iloc[0:0], ev.iloc[0:0], C, co)['met']   # an empty evaluation cohort is never supported
    assert not CH.campaign_gate(ev.iloc[0:0], ev.iloc[:1], C.drop(columns=['campaign_identity']), co)['met']   # missing evidence columns fail closed


# ------------------------------------------------------------------------------------------------------------------------ R2 direct teacher worker
def _driver(monkeypatch):
    """The real teacher_driver module with teacher_local replaced by a stub whose admit records the call and refuses (no card, no teacher)."""
    calls = []
    class Refused(Exception): pass
    stub = types.ModuleType('teacher_local'); stub.CardRefused = Refused
    def admit(card): calls.append(card); raise Refused('test stub: no card')
    stub.admit = admit; monkeypatch.setitem(sys.modules, 'teacher_local', stub)
    spec = importlib.util.spec_from_file_location('teacher_driver_d3', CO.REPO / 'scripts/encounter_data/teacher_driver.py'); D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D); return D, calls


def _store(tmp_path, n=4):
    rows = pd.DataFrame(dict(observation_id=[f'o{i}' for i in range(n)], pixel_sha256=[f'p{i}' for i in range(n)], metadata_json=['{}'] * n)); rp = tmp_path / 'rows.parquet'; rows.to_parquet(rp, index=False)
    bp = tmp_path / 'batches.json'; bp.write_text(json.dumps([[f'o{i}' for i in range(0, n, 2)], [f'o{i}' for i in range(1, n, 2)]]))
    v2 = dict(binding_version=2, rows_parquet_sha256=CO.sha_file(rp), batches_sha256=CO.sha_file(bp), batch=2); return rows, rp, bp, v2


def _run(D, monkeypatch, tmp_path, rp, bp, binding, out='out'):
    bf = tmp_path / f'binding_{len(list(tmp_path.glob("binding_*")))}.json'; bf.write_text(json.dumps(binding))
    monkeypatch.setattr(sys, 'argv', ['teacher_driver.py', '--rows', str(rp), '--batches', str(bp), '--binding', str(bf), '--images-root', str(tmp_path), '--out', str(tmp_path / out), '--cards', '1'])
    buf = io.StringIO(); code = None
    with contextlib.redirect_stdout(buf):
        try: D.main()
        except SystemExit as e: code = e.code
    return code, [json.loads(l) for l in buf.getvalue().splitlines() if l.startswith('{')]


def test_direct_worker_refuses_legacy_missing_unknown_and_changed_inputs_before_admission(tmp_path, monkeypatch):
    D, calls = _driver(monkeypatch); rows, rp, bp, v2 = _store(tmp_path)
    legacy = {k: v for k, v in v2.items() if k not in ('binding_version', 'rows_parquet_sha256', 'batches_sha256')}
    changed = rows.copy(); changed.loc[0, 'pixel_sha256'] = 'changed'; changed.loc[0, 'metadata_json'] = '{"pitch": 9}'; cp = tmp_path / 'rows_changed.parquet'; changed.to_parquet(cp, index=False)
    for name, binding, rows_path in (('legacy v1, changed same-id rows', legacy, cp), ('missing version', {k: v for k, v in v2.items() if k != 'binding_version'}, rp), ('version 1', dict(v2, binding_version=1), rp), ('version 3', dict(v2, binding_version=3), rp),
                                     ('v2 without identities', dict(binding_version=2, batch=2), rp), ('v2 changed same-id rows', v2, cp), ('v2 malformed envelope', dict(binding_version=2, batch=2, input_envelope=[dict(rows_sha256='', batches_sha256='')]), rp)):
        code, ev = _run(D, monkeypatch, tmp_path, rows_path, bp, binding)
        assert code == 5 and ev[0]['event'] == 'inputs_differ_from_binding' and not calls, (name, code, ev)   # refused before any plan / checkpoint / admission
    assert D.inputs_bound(cp, bp, v2) == 'rows differ from the bound digests'
    code, ev = _run(D, monkeypatch, tmp_path, rp, bp, v2); assert code == 3 and calls == [1] and ev[0]['event'] == 'plan' and ev[0]['pending'] == 2   # positive control: exact v2 inputs reach the (stubbed) admission


def test_legacy_incomplete_or_corrupt_store_never_reaches_reuse_quarantine_or_admission(tmp_path, monkeypatch):
    D, calls = _driver(monkeypatch); rows, rp, bp, v2 = _store(tmp_path); legacy = {k: v for k, v in v2.items() if k not in ('binding_version', 'rows_parquet_sha256', 'batches_sha256')}
    out = tmp_path / 'legacy_store'; out.mkdir()
    sys.path.insert(0, str(CO.REPO / 'scripts/cloud/biel')); from common import digest
    k0 = digest(json.loads(bp.read_text())[0]); (out / f'{k0}.npz').write_bytes(b'corrupt'); (out / f'{k0}.json').write_text(json.dumps(dict(dependencies=dict(binding=legacy, observations=json.loads(bp.read_text())[0]), sha256='0' * 64)))
    code, ev = _run(D, monkeypatch, tmp_path, rp, bp, legacy, out='legacy_store')
    assert code == 5 and ev[0]['event'] == 'inputs_differ_from_binding' and not calls and (out / f'{k0}.npz').exists() and not (out / 'quarantine').exists()   # the corrupt legacy checkpoint is neither quarantined nor recomputed


def test_parity_fixtures_execute_only_inside_their_exact_input_envelope(tmp_path, monkeypatch):
    from encounter_data import teacher as TC
    D, calls = _driver(monkeypatch); td = tmp_path / 'parity'; td.mkdir(); ids = [f'f{i}' for i in range(32)]
    for name in ('fixture_rows.parquet', 'fixture_rows_fresh.parquet'): pd.DataFrame(dict(observation_id=ids, pixel_sha256=[f'p{i}' for i in range(32)])).to_parquet(td / name, index=False)
    env = TC.parity_inputs(dict(teacher=dict(batch=8)), td); b = dict(binding_version=2, batch=8, input_envelope=env); assert [e['name'] for e in env] == ['archived_contract', 'fresh_masks', 'partial', 'resume']
    for e in env: assert D.inputs_bound(td / e['rows'], td / e['batches'], b) == '', e
    assert 'combination' in D.inputs_bound(td / 'rows_resume.parquet', td / 'batches_partial.json', b) and 'not executable' in D.inputs_bound(td / 'fixture_rows.parquet', td / 'batches_partial.json', {k: v for k, v in b.items() if k != 'binding_version'})
    assert TC.parity_inputs(dict(teacher=dict(batch=8)), td, write=False) == env and json.loads((td / 'batches_partial.json').read_text()) == [ids[:3], ids[3:8]]


# ------------------------------------------------------------------------------------------------------------------------ R3 required stage-code keys
def _upstream(tmp_path, code_edit=None):
    out = tmp_path / 'out'; st = out / 'inventory'; st.mkdir(parents=True); (st / 'small.txt').write_text('known output')
    rec = dict(recipe_sha256='r', receipt=CO.stage_receipt('inventory', 'r', {}, dict(small=st / 'small.txt'), CO.CODE['inventory'], root=st))
    if code_edit: code_edit(rec['receipt']['code'])
    CO.save_json(st / 'inventory.json', rec); return out, st, rec


def test_receipts_omitting_required_stage_code_are_refused_by_upstream_and_exact_resume(tmp_path):
    out, st, rec = _upstream(tmp_path / 'ok'); assert CO.authenticate_upstream(out, 'inventory', {}, 'r', lambda m: None)[1]['code_identical'] and CO.stage_complete(st, 'inventory', 'r', {}, lambda m: None) is not None   # complete positive
    for name, edit, msg in (('empty map', lambda c: c.clear(), 'attests no code'), ('decoder omitted', lambda c: c.pop('scripts/cloud/biel/pixels.py'), 'omits required stage code'), ('malformed digest', lambda c: c.update({'encounter_data/inventory.py': 'x'}), 'malformed')):
        out, st, _ = _upstream(tmp_path / name.replace(' ', '_'), edit)
        with pytest.raises(RuntimeError, match=msg): CO.authenticate_upstream(out, 'inventory', {}, 'r', lambda m: None)
        with pytest.raises(RuntimeError, match=msg): CO.stage_complete(st, 'inventory', 'r', {}, lambda m: None)
    with pytest.raises(RuntimeError, match='no registered stage code'): CO.required_code('unknown_stage', dict(code={'a': '0' * 64}))


def test_a_pinned_compatibility_receipt_still_requires_the_complete_code_attestation(tmp_path, monkeypatch):
    out, st, rec = _upstream(tmp_path / 'c'); real = CO.code_hashes; changed = 'encounter_data/common.py'
    monkeypatch.setattr(CO, 'code_hashes', lambda names=None: {k: ('e' * 64 if k == changed else v) for k, v in real(names).items()})
    comp = dict(stage_record_sha256=CO.sha_file(st / 'inventory.json'), outputs={'small': CO.sha_file(st / 'small.txt')}, code_changes={changed: {'from': rec['receipt']['code'][changed], 'to': 'e' * 64, 'effect': 'receipt checks only'}})
    assert CO.authenticate_upstream(out, 'inventory', dict(compatibility=dict(inventory=comp)), 'r', lambda m: None)[1]['compatibility']['declared']
    r2 = CO.load_json(st / 'inventory.json'); r2['receipt']['code'].pop('scripts/cloud/biel/pixels.py'); CO.save_json(st / 'inventory.json', r2); comp2 = dict(comp, stage_record_sha256=CO.sha_file(st / 'inventory.json'))
    with pytest.raises(RuntimeError, match='omits required stage code'): CO.authenticate_upstream(out, 'inventory', dict(compatibility=dict(inventory=comp2)), 'r', lambda m: None)   # compatibility never excuses a missing attestation


# ------------------------------------------------------------------------------------------------------------------------ real d3 compatibility (skip when absent)
D3 = CO.BULK / 'd3'


@pytest.mark.skipif(not (D3 / 'cohorts' / 'cohorts.json').exists(), reason='d3 not built on this machine')
def test_real_d3_consumes_unchanged_numerical_stages_only_through_pinned_compatibility():
    recipe, rsha = CO.load_recipe(CO.WORK / 'data_recipe_d3.json')
    for name, src in (('inventory', 'd2'), ('camera', 'd2'), ('qualify', 'd2'), ('teacher', 'd1a')):
        rec, auth = CO.authenticate_upstream(D3, name, recipe, rsha, lambda m: None); assert auth['compatibility']['declared'] and (D3 / name).resolve() == (CO.BULK / src / name).resolve() and (D3 / 'compat' / f'{name}.json').exists()
        for k, ch in auth['compatibility']['code_changes'].items(): assert ch['from'] == rec['receipt']['code'][k] and ch['to'] == CO.code_hashes([k])[k] and ch['effect']
    c = CO.load_json(D3 / 'cohorts' / 'cohorts.json'); assert CO.stage_complete(D3 / 'cohorts', 'cohorts', rsha, c['receipt']['inputs'], lambda m: None) is not None
    pf = CO.load_json(D3 / 'cohorts' / 'preflight.json'); assert not pf['qualified_recapture_data_ready'] and not pf['inferential_claims_supported'] and not pf['experiment_authorized']
