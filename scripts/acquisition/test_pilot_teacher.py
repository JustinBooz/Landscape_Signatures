"""Tests of the pilot-teacher input adapter (acquisition.pilot_teacher) and its diagnostic-only consumer (acquisition.pilot_features); a7, with the
review A7-P1 repair in a8 (execution / preflight identity enforcement, parity contract check).

The bind / camera tests use the real, reviewed a6 pilot inputs (read-only) and write only to scratch roots, with a scratch copy of the exposure history.
Every subprocess runs in the pinned consumer runtime on CPU (CUDA hidden). The GPU stages are exercised only up to their gate, or with the GPU work
replaced by deterministic fakes (parity outputs, driver checkpoints in the accepted receipt format): no card is admitted, no driver and no teacher run.
The A7-P1 tests prove that a changed teacher / resource / bind / source / output setting, a stale or foreign preflight, live runtime / code / assets /
gate drift, and a parity record of another contract all refuse BEFORE any driver invocation or admission. Source-relative."""
import hashlib, io, json, shutil, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from acquisition import common as CO, exposure as EX, pilot_teacher as PT, pilot_features as PF
from encounter_data import common as EC, teacher as TE
import make_pilot_execution_recipe as MX

W = CO.WORK; PROD = CO.BULK / 'a8_pilot_teacher'; RECIPES = {s: W / f'acquisition_recipe_a8_pilot_{s}.json' for s in ('bind', 'camera_diagnostic', 'preflight', 'parity', 'extract')}
A7 = CO.BULK / 'a7_pilot_teacher'
_REAL_RUNTIME = TE.runtime_identity; _RT = {}


def _runtime(recipe):
    k = recipe['teacher']['runtime_python']
    if k not in _RT: _RT[k] = _REAL_RUNTIME(recipe)
    return json.loads(json.dumps(_RT[k]))


@pytest.fixture(autouse=True)
def cached_runtime(monkeypatch):
    """The real consumer-runtime identity, queried once per session (the gate recomputes it on every call)."""
    monkeypatch.setattr(TE, 'runtime_identity', _runtime)


@pytest.fixture
def no_driver(monkeypatch):
    """Any driver invocation (the only path to card admission) or the d3 parity itself fails the test."""
    def boom(*a, **k): raise AssertionError('driver / parity invoked')
    monkeypatch.setattr(TE, 'invoke', boom); monkeypatch.setattr(TE, 'parity', boom)


def scratch_history(tmp, h):
    if not (tmp / 'hist').exists():
        shutil.copytree(h['root'], tmp / 'hist', copy_function=shutil.copyfile); shutil.copyfile(h['anchors'][0], tmp / 'anchor.json')
        for p in [tmp / 'hist', *(tmp / 'hist').rglob('*')]: p.chmod(0o755 if p.is_dir() else 0o644)
    return dict(root=str(tmp / 'hist'), anchors=[str(tmp / 'anchor.json')], expected=h['expected'])


def recipe(tmp, stage, name=None, **over):
    r = CO.load_json(RECIPES[stage]); r['exposure_history'] = scratch_history(tmp, r['exposure_history']); r['pilot_teacher'].update(over)
    p = tmp / f'{name or stage}.json'; CO.save_json(p, r); return r, CO.sha(p)


def save(tmp, r, name):
    p = tmp / f'{name}.json'; CO.save_json(p, r); return r, CO.sha(p)


def log(*a): pass


# ------------------------------------------------------------------------------------------------------------------------ tar
def test_tar_is_deterministic_and_members_reproduce_bytes():
    members = [(f'{i:02d}.jpg', bytes([i]) * (100 + 37 * i)) for i in range(5)]
    a, b = PT.build_tar(members), PT.build_tar(members); assert a == b
    for (n, o, s), (name, data) in zip(PT.tar_members(a), members): assert n == name and a[o:o + s] == data
    with tarfile.open(fileobj=io.BytesIO(a)) as t: assert all(m.mtime == 0 and m.mode == 0o444 and m.uid == 0 and m.uname == '' for m in t.getmembers())


# ------------------------------------------------------------------------------------------------------------------------ bind (real pilot inputs, scratch outputs)
@pytest.fixture(scope='module')
def bound_once(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('bind'); r, rsha = recipe(tmp, 'bind'); PT.run_bind(r, rsha, tmp / 'out', log); return tmp, r, rsha


def test_bind_known_answers_and_determinism(bound_once):
    tmp, r, rsha = bound_once; sd = tmp / 'out' / 'pilot_bind'; R = pd.read_parquet(sd / 'rows.parquet'); data = (sd / 'inputs' / PT.TAR_NAME).read_bytes()
    assert len(R) == 20 and list(R.columns[:len(TE.ROW_COLS)]) == TE.ROW_COLS and (R.generation == PT.NAMESPACE).all() and (R.role == PT.ROLE).all() and list(R.uid) == sorted(R.uid)
    assert list(R.observation_id) == [hashlib.sha256(f'{PT.NAMESPACE}|{u}'.encode()).hexdigest() for u in R.uid]
    M = pd.read_parquet(r['pilot_teacher']['source']['crops_manifest']['path']).set_index('uid')
    for x in R.itertuples(): assert hashlib.sha256(data[x.payload_offset:x.payload_offset + x.payload_size]).hexdigest() == x.jpeg_sha256 == M.crop_sha256[x.uid] and x.sidecar_sha256 == M.sidecar_sha256[x.uid]
    assert CO.load_json(sd / 'reader_check.json')['all_ok'] and CO.load_json(sd / 'input_binding.json')['consumer_decoder']['pillow'] == '12.3.0'
    assert [len(b) for b in CO.load_json(sd / 'batches.json')] == [8, 8, 4] and [len(b) for b in CO.load_json(sd / 'batches_partial.json')] == [3, 5]
    for k in ('tar', 'rows', 'members', 'pixel_identity', 'batches', 'batches_partial'): assert CO.sha(sd / PT.BIND_OUT[k]) == CO.sha(PROD / 'pilot_bind' / PT.BIND_OUT[k]), k
    assert not list(sd.rglob('teacher_index.json')) and not list(sd.rglob('manifest.json'))   # no fabricated teacher index


def test_bind_reuse_then_tamper_refuses(bound_once, tmp_path):
    tmp, r, rsha = bound_once; out = tmp_path / 'out'; shutil.copytree(tmp / 'out', out)
    msgs = []; PT.run_bind(r, rsha, out, msgs.append); assert any('authenticated reuse' in m for m in msgs)
    t = out / 'pilot_bind' / 'inputs' / PT.TAR_NAME; b = bytearray(t.read_bytes()); b[600] ^= 1; t.write_bytes(bytes(b))
    with pytest.raises(RuntimeError, match='differs from its receipt'): PT.run_bind(r, rsha, out, log)
    shutil.copyfile(tmp / 'out' / 'pilot_bind' / 'inputs' / PT.TAR_NAME, t); rp = out / 'pilot_bind' / 'rows.parquet'; R = pd.read_parquet(rp); R.loc[0, 'pixel_sha256'] = '0' * 64; R.to_parquet(rp, index=False)
    with pytest.raises(RuntimeError, match='differs from its receipt'): PT.run_bind(r, rsha, out, log)


@pytest.mark.parametrize('what', ['crop_byte', 'sidecar_byte', 'missing_crop', 'qc_pin'])
def test_changed_inputs_refuse(tmp_path, what):
    r, rsha = recipe(tmp_path, 'bind'); cr = tmp_path / 'crops'; shutil.copytree(r['pilot_teacher']['crop_root'], cr, copy_function=shutil.copyfile); r['pilot_teacher']['crop_root'] = str(cr)
    uid = sorted(p.stem for p in cr.glob('*.jpg'))[4]
    if what == 'crop_byte': p = cr / f'{uid}.jpg'; b = bytearray(p.read_bytes()); b[-10] ^= 1; p.write_bytes(bytes(b))
    elif what == 'sidecar_byte': p = cr / f'{uid}.json'; p.write_bytes(p.read_bytes().replace(b'"', b"'", 1))
    elif what == 'missing_crop': (cr / f'{uid}.jpg').unlink()
    else: r['pilot_teacher']['source']['qc_record']['sha256'] = '0' * 64
    with pytest.raises(PT.PilotTeacherRefused): PT.run_bind(r, rsha, tmp_path / 'out', log)
    assert not (tmp_path / 'out' / 'pilot_bind' / 'pilot_bind.json').exists()


def test_interrupted_bind_resumes_to_identical_outputs_and_foreign_tar_refuses(tmp_path, monkeypatch):
    r, rsha = recipe(tmp_path, 'bind'); real = PT._consumer; n = {'reader': 0}
    def flaky(cfg, script, args, timeout):
        if script == PT.READER_CHECK and n['reader'] == 0: n['reader'] += 1; raise PT.PilotTeacherRefused('simulated interruption before the reader check')
        return real(cfg, script, args, timeout)
    monkeypatch.setattr(PT, '_consumer', flaky)
    with pytest.raises(PT.PilotTeacherRefused, match='simulated'): PT.run_bind(r, rsha, tmp_path / 'out', log)
    sd = tmp_path / 'out' / 'pilot_bind'; assert (sd / 'rows.parquet').exists() and not (sd / 'pilot_bind.json').exists()
    PT.run_bind(r, rsha, tmp_path / 'out', log)
    for k in ('tar', 'rows', 'pixel_identity'): assert CO.sha(sd / PT.BIND_OUT[k]) == CO.sha(PROD / 'pilot_bind' / PT.BIND_OUT[k]), k
    (tmp_path / 'x').mkdir(); r2, rsha2 = recipe(tmp_path / 'x', 'bind'); t = tmp_path / 'x' / 'out' / 'pilot_bind' / 'inputs'; t.mkdir(parents=True); (t / PT.TAR_NAME).write_bytes(b'foreign')
    with pytest.raises(PT.PilotTeacherRefused, match='exists with other bytes'): PT.run_bind(r2, rsha2, tmp_path / 'x' / 'out', log)


# ------------------------------------------------------------------------------------------------------------------------ camera diagnostic (scratch history)
def test_camera_diagnostic_registers_a_reanalysis_and_keeps_failures(tmp_path):
    r, rsha = recipe(tmp_path, 'camera_diagnostic'); PT.run_camera(r, rsha, tmp_path / 'out', log); sd = tmp_path / 'out' / 'pilot_camera_diagnostic'
    P = pd.read_parquet(sd / 'pairs.parquet'); prod = pd.read_parquet(PROD / 'pilot_camera_diagnostic' / 'pairs.parquet')
    assert len(P) == 8 and list(P.reason) == list(prod.reason) and list(P.n_ratio) == list(prod.n_ratio) and (P.independence.str.startswith('none')).all()
    H = EX.open_history(r['exposure_history'])
    try: E = [e for e in H.entries() if e['name'].startswith('pilot_a7_camdiag_')]
    finally: H.__exit__()
    assert E and E[-1]['mode'] == 'reanalysis' and E[-1]['reanalysis_of'] == 'pilot_a2_1b0c24cd30222a20' and E[-1]['new_pixel_reads'] is False and E[-1]['role'] == PT.ROLE
    msgs = []; PT.run_camera(r, rsha, tmp_path / 'out', msgs.append); assert any('authenticated reuse' in m for m in msgs)


def test_camera_refuses_an_unpinned_bind_record(tmp_path):
    r, rsha = recipe(tmp_path, 'camera_diagnostic'); r['pilot_teacher']['bind_record']['sha256'] = '0' * 64
    with pytest.raises(PT.PilotTeacherRefused, match='bind record'): PT.run_camera(r, rsha, tmp_path / 'out', log)


# ------------------------------------------------------------------------------------------------------------------------ A7-P1: the execution gate
@pytest.fixture(scope='module')
def preflighted(tmp_path_factory):
    """A scratch preflight (CPU, read-only checks) of the a8 recipe on a scratch exposure history: the record every gated recipe below pins."""
    tmp = tmp_path_factory.mktemp('pre'); mp = pytest.MonkeyPatch(); mp.setattr(TE, 'runtime_identity', _runtime)
    try: r, rsha = recipe(tmp, 'preflight'); PT.run_preflight(r, rsha, tmp / 'out', log)
    finally: mp.undo()
    pre = tmp / 'out' / 'pilot_preflight' / 'pilot_preflight.json'; return tmp, dict(path=str(pre), sha256=CO.sha(pre))


def gated(tmp, pre, stage='parity', name=None, **over):
    return recipe(tmp, stage, name=name or f'{stage}_exec', gpu_released=True, preflight_record=pre, **over)


def test_unchanged_execution_passes_the_gate_and_reaches_parity(preflighted, tmp_path, monkeypatch):
    tmp, pre = preflighted; r, rsha = gated(tmp, pre); calls = []
    monkeypatch.setattr(TE, 'invoke', lambda *a, **k: (_ for _ in ()).throw(AssertionError('driver')))
    def sentinel(*a, **k): calls.append('parity'); raise PT.PilotTeacherRefused('reached d3 parity (sentinel)')
    monkeypatch.setattr(TE, 'parity', sentinel)
    with pytest.raises(PT.PilotTeacherRefused, match='sentinel'): PT.run(r, rsha, tmp_path / 'out', log)
    assert calls == ['parity']   # the gate passed; nothing ran


TEACHER_DRIFT = [('teacher', 'assets_json_sha256', '0' * 64), ('teacher', 'batch', 1), ('teacher', 'mem_reserve_gib', 0.0), ('teacher', 'host_gate_gb', 1), ('teacher', 'cards_preferred', [0]), ('teacher', 'runtime_python', '/usr/bin/python3'),
                 ('teacher', 'chunk_images', 1000), ('teacher', 'disk_reserve_gb', 1), ('teacher', 'moge_batch', 2), ('teacher', 'cpu_workers', 16)]
RECIPE_DRIFT = [('out_root', None, '/tmp/elsewhere'), ('expected_crops', None, 21), ('forecast', None, dict(bytes_per_image=1.0, source='x')), ('crop_root', None, '/tmp/crops')]


@pytest.mark.parametrize('section, key, value', TEACHER_DRIFT + RECIPE_DRIFT, ids=[f'{s}.{k}' if k else s for s, k, v in TEACHER_DRIFT + RECIPE_DRIFT])
@pytest.mark.parametrize('stage', ['parity', 'extract'])
def test_changed_teacher_resource_or_recipe_setting_refuses_before_driver(preflighted, no_driver, tmp_path, stage, section, key, value):
    tmp, pre = preflighted; r, rsha = gated(tmp, pre, stage, name=f'{stage}_{section}_{key}')
    if key: r['pilot_teacher'][section][key] = value
    else: r['pilot_teacher'][section] = value
    if stage == 'extract': r['pilot_teacher']['parity_record'] = dict(path='/nonexistent/pilot_parity.json', sha256='0' * 64)
    r, rsha = save(tmp, r, f'{stage}_{section}_{key}')
    with pytest.raises(PT.PilotTeacherRefused, match='differs from the preflighted recipe'): PT.run(r, rsha, tmp_path / 'out', log)


def test_changed_source_pin_threshold_or_exposure_location_refuses(preflighted, no_driver, tmp_path):
    tmp, pre = preflighted
    for i, mut in enumerate((lambda c: c['source']['qc_record'].update(sha256='0' * 64), lambda c: c['teacher']['parity']['thresholds'].update(median_aligned_cosine_min=0.9), lambda c: c['camera_diagnostic'].update(seed=1))):
        r, rsha = gated(tmp, pre, name=f'mut{i}'); mut(r['pilot_teacher']); r, rsha = save(tmp, r, f'mut{i}')
        with pytest.raises(PT.PilotTeacherRefused, match='differs from the preflighted recipe'): PT.run(r, rsha, tmp_path / 'out', log)
    r, rsha = gated(tmp, pre, name='hist'); r['exposure_history']['root'] = str(tmp / 'other_hist'); r, rsha = save(tmp, r, 'hist')
    with pytest.raises(PT.PilotTeacherRefused, match='exposure_history'): PT.run(r, rsha, tmp_path / 'out', log)


def test_other_bind_record_or_stale_preflight_refuses(preflighted, no_driver, tmp_path):
    tmp, pre = preflighted; a7b = A7 / 'pilot_bind' / 'pilot_bind.json'; a7p = A7 / 'pilot_preflight' / 'pilot_preflight.json'
    r, rsha = gated(tmp, pre, name='a7bind', bind_record=dict(path=str(a7b), sha256=CO.sha(a7b)))
    with pytest.raises(PT.PilotTeacherRefused, match='differs from the preflighted recipe'): PT.run(r, rsha, tmp_path / 'out', log)
    r, rsha = gated(tmp, dict(path=str(a7p), sha256=CO.sha(a7p)), name='a7pre')   # the a7 preflight: authentic, but produced by the unrepaired code
    with pytest.raises(PT.PilotTeacherRefused, match='other code'): PT.run(r, rsha, tmp_path / 'out', log)
    r, rsha = gated(tmp, dict(pre, sha256='0' * 64), name='badpin')
    with pytest.raises(PT.PilotTeacherRefused, match='differs from its pin'): PT.run(r, rsha, tmp_path / 'out', log)


def test_preflight_of_another_configuration_refuses(tmp_path, no_driver):
    """Real preflights of CHANGED configurations cannot authorize the reviewed one: a changed teacher (batch 1) fails its own preflight (not the
    accepted d3 teacher), so nothing pinned to it runs; a preflight that passes for another setting (diagnostic seed) names another recipe core."""
    r1, s1 = recipe(tmp_path, 'preflight', name='pre_b1'); r1['pilot_teacher']['teacher']['batch'] = 1; r1, s1 = save(tmp_path, r1, 'pre_b1')
    PT.run_preflight(r1, s1, tmp_path / 'b1', log); p1 = tmp_path / 'b1' / 'pilot_preflight' / 'pilot_preflight.json'
    r, rsha = gated(tmp_path, dict(path=str(p1), sha256=CO.sha(p1)), name='with_b1_preflight')
    with pytest.raises(PT.PilotTeacherRefused, match='did not pass'): PT.run(r, rsha, tmp_path / 'out', log)
    r2, s2 = recipe(tmp_path, 'preflight', name='pre_seed'); r2['pilot_teacher']['camera_diagnostic']['seed'] = 7; r2, s2 = save(tmp_path, r2, 'pre_seed')
    PT.run_preflight(r2, s2, tmp_path / 'seed', log); p2 = tmp_path / 'seed' / 'pilot_preflight' / 'pilot_preflight.json'; assert CO.load_json(p2)['summary']['ready_except_release']
    r, rsha = gated(tmp_path, dict(path=str(p2), sha256=CO.sha(p2)), name='with_seed_preflight')
    with pytest.raises(PT.PilotTeacherRefused, match=r"camera_diagnostic\.seed"): PT.run(r, rsha, tmp_path / 'out', log)


@pytest.mark.parametrize('what', ['runtime', 'driver_code', 'assets', 'gate_script', 'adapter_code'])
def test_live_execution_identity_drift_refuses_before_admission(preflighted, no_driver, tmp_path, monkeypatch, what):
    tmp, pre = preflighted; r, rsha = gated(tmp, pre, name=f'drift_{what}')
    if what == 'runtime': monkeypatch.setattr(TE, 'runtime_identity', lambda recipe: dict(_runtime(recipe), torch='2.12.0+cu130'))
    elif what == 'driver_code': dc = TE.driver_code_identity; monkeypatch.setattr(TE, 'driver_code_identity', lambda: dict(dc(), **{'scripts/cloud/biel/teacher_engine.py': '0' * 64}))
    elif what == 'assets': monkeypatch.setattr(PT, '_assets_sha', lambda t: '0' * 64)
    elif what == 'gate_script': g = tmp_path / 'gate.sh'; g.write_text('#!/bin/bash\nexec "$@"\n'); monkeypatch.setattr(TE, 'GATE', g)
    else: f = tmp_path / 'pilot_features.py'; f.write_text('# changed\n'); monkeypatch.setitem(PT.CODE, 'acquisition/pilot_features.py', f)
    with pytest.raises(PT.PilotTeacherRefused, match='live execution identity differs|other code'): PT.run(r, rsha, tmp_path / 'out', log)


def test_parity_execution_carrying_a_parity_record_refuses(preflighted, no_driver, tmp_path):
    tmp, pre = preflighted; r, rsha = gated(tmp, pre, name='par_with_rec', parity_record=dict(path='/x/pilot_parity.json', sha256='0' * 64))
    with pytest.raises(PT.PilotTeacherRefused, match='carries no parity record'): PT.run(r, rsha, tmp_path / 'out', log)


@pytest.mark.parametrize('stage', ['parity', 'extract'])
def test_gpu_stages_refuse_unless_released(tmp_path, no_driver, stage):
    r, rsha = recipe(tmp_path, stage)
    with pytest.raises(PT.GPUNotReleased): PT.run(r, rsha, tmp_path / 'out', log)
    assert not (tmp_path / 'out').exists() or not list((tmp_path / 'out').rglob('*'))


# ------------------------------------------------------------------------------------------------------------------------ execution recipes
def test_execution_recipe_maker_makes_only_the_reviewed_differences(tmp_path):
    x = MX.make(RECIPES['parity'], tmp_path / 'par.json'); assert x['differs_in'] == ['pilot_teacher.gpu_released']
    rec = tmp_path / 'pilot_parity.json'; rec.write_text('{}'); x = MX.make(RECIPES['extract'], tmp_path / 'ext.json', rec); assert x['differs_in'] == ['pilot_teacher.gpu_released', 'pilot_teacher.parity_record']
    with pytest.raises(SystemExit, match='needs --parity-record'): MX.make(RECIPES['extract'], tmp_path / 'ext2.json')
    with pytest.raises(SystemExit, match='not an unreleased'): MX.make(tmp_path / 'par.json', tmp_path / 'par2.json')
    with pytest.raises(SystemExit, match='exists'): MX.make(RECIPES['parity'], tmp_path / 'par.json')


# ------------------------------------------------------------------------------------------------------------------------ parity contract (fake GPU work)
def fake_parity(mutate=None):
    """A stand-in for encounter_data.teacher.parity writing outputs in the accepted layout and contract (fixture rows, envelope files, binding-v2 from
    the accepted binding_for, the d3 thresholds, all checks passing), optionally mutated to model a parity of another contract."""
    def par(recipe, rsha, out, log=print):
        td = Path(out) / 'teacher' / 'parity'; td.mkdir(parents=True, exist_ok=True); ids = [hashlib.sha256(f'fixture|{i}'.encode()).hexdigest() for i in range(32)]
        pd.DataFrame(dict(observation_id=ids)).to_parquet(td / 'fixture_rows.parquet', index=False); pd.DataFrame(dict(observation_id=ids)).to_parquet(td / 'fixture_rows_fresh.parquet', index=False); np.savez(td / 'archived.npz', observation_id=np.array(ids))
        b = TE.binding_for(recipe, rsha, EC.IMAGES.parent, dict(binding_version=2, input_envelope=TE.parity_inputs(recipe, td)))
        rec = dict(stage='parity', recipe_sha256=rsha, binding=b, thresholds=recipe['teacher']['parity']['thresholds'], variants={v: dict(variant=v, rows=32, missing=[], pass_=True) for v in ('archived_contract', 'fresh_masks')},
                   batch_consistency=dict(rows=8, identical=8, pass_=True), resume=dict(pass_=True), pass_=True)
        CO.save_json(td / 'binding.json', b)
        if mutate:
            mutate(rec, td)
            if getattr(mutate, 'sync_binding', False): CO.save_json(td / 'binding.json', rec['binding'])
        CO.save_json(td / 'parity.json', rec); return rec
    return par


def parity_record(tmp, pre, monkeypatch, mutate=None, name='parity'):
    monkeypatch.setattr(TE, 'parity', fake_parity(mutate)); r, rsha = gated(tmp, pre, name=f'{name}_exec'); out = tmp / f'out_{name}'
    PT.run(r, rsha, out, log); p = out / 'pilot_parity' / 'pilot_parity.json'; return dict(path=str(p), sha256=CO.sha(p)), out


def _bind(k, v):
    def m(rec, td): rec['binding'][k] = v
    m.sync_binding = True; return m


PARITY_MISMATCH = dict(failed=lambda rec, td: rec.update(pass_=False), variant_missing_rows=lambda rec, td: rec['variants']['fresh_masks'].update(missing=['x']), consistency_failed=lambda rec, td: rec['batch_consistency'].update(pass_=False),
                       resume_failed=lambda rec, td: rec['resume'].update(pass_=False), thresholds=lambda rec, td: rec.update(thresholds=dict(rec['thresholds'], p1_aligned_cosine_min=0.9)),
                       binding_batch=_bind('batch', 1), binding_runtime=_bind('runtime', dict(torch='other')), binding_code=_bind('code', {}), binding_assets=_bind('assets_json_sha256', '0' * 64), binding_images_root=_bind('images_root', '/tmp'),
                       binding_recipe=_bind('recipe_sha256', '0' * 64), binding_json_differs=lambda rec, td: rec['binding'].update(note='not in binding.json'),
                       envelope=lambda rec, td: (td / 'batches_partial.json').write_text(json.dumps([[], []])))


@pytest.mark.parametrize('what', sorted(PARITY_MISMATCH))
def test_parity_of_another_contract_refuses_extraction_before_driver(preflighted, tmp_path, monkeypatch, what):
    tmp, pre = preflighted; pin, out = parity_record(tmp, pre, monkeypatch, PARITY_MISMATCH[what], name=f'mm_{what}')
    monkeypatch.setattr(TE, 'invoke', lambda *a, **k: (_ for _ in ()).throw(AssertionError('driver invoked')))
    r, rsha = gated(tmp, pre, 'extract', name=f'ext_{what}', parity_record=pin)
    with pytest.raises(PT.PilotTeacherRefused, match='does not certify'): PT.run(r, rsha, tmp_path / 'out', log)


def test_bare_tampered_or_foreign_preflight_parity_refuses(preflighted, tmp_path, monkeypatch):
    tmp, pre = preflighted; pin, out = parity_record(tmp, pre, monkeypatch, name='ok'); monkeypatch.setattr(TE, 'invoke', lambda *a, **k: (_ for _ in ()).throw(AssertionError('driver invoked')))
    bare = Path(out) / 'pilot_parity' / 'teacher' / 'parity' / 'parity.json'
    r, rsha = gated(tmp, pre, 'extract', name='ext_bare', parity_record=dict(path=str(bare), sha256=CO.sha(bare)))
    with pytest.raises(PT.PilotTeacherRefused, match='bare parity.json'): PT.run(r, rsha, tmp_path / 'out', log)
    b = Path(out) / 'pilot_parity' / 'teacher' / 'parity' / 'binding.json'; keep = b.read_bytes(); b.write_bytes(keep + b' ')
    r, rsha = gated(tmp, pre, 'extract', name='ext_tamper', parity_record=pin)
    with pytest.raises(PT.PilotTeacherRefused, match='differs from its receipt'): PT.run(r, rsha, tmp_path / 'out', log)
    b.write_bytes(keep)
    r2, s2 = recipe(tmp, 'preflight', name='pre2'); PT.run_preflight(r2, s2, tmp / 'out_pre2', log); pp2 = tmp / 'out_pre2' / 'pilot_preflight' / 'pilot_preflight.json'
    assert CO.sha(pp2) != pre['sha256'] and CO.load_json(pp2)['summary']['recipe_core_sha256'] == CO.load_json(pre['path'])['summary']['recipe_core_sha256']   # same configuration, a different preflight record
    pin2, _ = parity_record(tmp, dict(path=str(pp2), sha256=CO.sha(pp2)), monkeypatch, name='p2')   # an authentic parity under ANOTHER (equally valid) preflight
    r, rsha = gated(tmp, pre, 'extract', name='ext_foreign', parity_record=pin2)   # extraction pinned to the original preflight
    with pytest.raises(PT.PilotTeacherRefused, match=r"ran under another \['preflight_record'"): PT.run(r, rsha, tmp_path / 'out', log)


# ------------------------------------------------------------------------------------------------------------------------ extraction + consumer (fake driver, no card)
def fake_invoke(per_call=None, perturb_partial=False):
    def inv(recipe, rows_path, batches_path, images_root, ck, binding_path, max_images, mode, receipt, log=print, name=''):
        binding = json.loads(Path(binding_path).read_text()); batches = json.loads(Path(batches_path).read_text()); ck = Path(ck); ck.mkdir(parents=True, exist_ok=True); done = 0
        for ids in batches:
            key = TE.digest(ids); rp = ck / f'{key}.json'
            if rp.exists(): continue
            if per_call is not None and done >= per_call: break
            arrays = {}
            for i, oid in enumerate(ids):
                g = np.random.default_rng(int(oid[:8], 16) + (1 if perturb_partial and ck.name == 'partial' else 0)); arrays[f'{i}/al_q'] = g.integers(-127, 127, (1089, 1024), dtype=np.int8); arrays[f'{i}/support33'] = g.random(1089).astype(np.float32); arrays[f'{i}/E'] = np.ones((8, 8), bool)
            npz = ck / f'{key}.npz'; np.savez(npz, **arrays); rp.write_text(json.dumps(dict(dependencies=dict(binding=binding, observations=ids), sha256=CO.sha(npz), rows=[dict(observation_id=o, status='measured') for o in ids]))); done += 1
        return 0, [], ''
    return inv


def extract(tmp, monkeypatch, **kw):
    """The full released chain on CPU with fakes: scratch preflight -> parity stage record (fake d3 parity) -> extract execution recipe made by the
    checked maker -> extraction (fake driver) -> trust root."""
    r0, s0 = recipe(tmp, 'preflight'); PT.run_preflight(r0, s0, tmp / 'out', log); pp = tmp / 'out' / 'pilot_preflight' / 'pilot_preflight.json'; pre = dict(path=str(pp), sha256=CO.sha(pp))
    pin, _ = parity_record(tmp, pre, monkeypatch, name='chain'); monkeypatch.setattr(TE, 'invoke', fake_invoke(**kw))
    recipe(tmp, 'extract', name='extract_base', preflight_record=pre); x = MX.make(tmp / 'extract_base.json', tmp / 'extract_exec.json', pin['path'])
    assert x['differs_in'] == ['pilot_teacher.gpu_released', 'pilot_teacher.parity_record']
    r = CO.load_json(tmp / 'extract_exec.json'); PT.run_extract(r, x['sha256'], tmp / 'out', log); return r, x['sha256'], tmp / 'out' / 'pilot_extract'


def test_extraction_trust_root_and_diagnostic_only_consumer(tmp_path, monkeypatch):
    r, rsha, root = extract(tmp_path, monkeypatch, per_call=1)   # one batch per driver invocation: the loop resumes to completion
    man = CO.load_json(root / 'teacher' / 'manifest.json'); assert man['status'] == 'complete' and man['dataset'] == PF.NAMESPACE and man['role'] == PF.ROLE and man['rows'] == 20 and man['consistency']['pass_']
    exp = PF.expected_identity(root / 'pilot_extract.json', CO.sha(root / 'pilot_extract.json')); B = PF.PilotBundle(root / 'teacher', exp)
    out = B.rows([0, 5], purpose=PF.ROLE); assert set(out) == {0, 5} and out[0]['Q'].shape == (1089, 1024) and out[0]['purpose'] == PF.ROLE
    for purpose in ('fit', 'evaluation', 'qualification', 'selection', 'calibration', 'validation', None):
        with pytest.raises(PF.DiagnosticOnly): B.rows([0], purpose=purpose)
    with pytest.raises(PF.DiagnosticOnly): PF.guard_population(list(B.observation_ids)[:2] + ['other'], 'fit', B.observation_ids)
    with pytest.raises(PF.DiagnosticOnly): PF.guard_population(['other'], 'evaluation', B.observation_ids, captures=['nEzPKPFj3q61J9AsxHGB3Q'], pilot_captures={'nEzPKPFj3q61J9AsxHGB3Q'})
    assert PF.guard_population(list(B.observation_ids), PF.ROLE, B.observation_ids)['pilot_observations'] == 20
    H = EX.open_history(r['exposure_history'])
    tid = CO.digest(dict(namespace=PT.NAMESPACE, stage='teacher_extract', binding=CO.digest(CO.load_json(root / 'teacher' / 'binding.json'))))   # this run's entry (the copied history may hold the production extraction's own)
    try: E = [e for e in H.entries() if e['test_identity'] == tid]
    finally: H.__exit__()
    assert len(E) == 1 and E[0]['name'].startswith('pilot_a7_teacher_') and E[0]['mode'] == 'reanalysis' and not E[0]['new_pixel_reads']
    f = root / 'teacher' / B.index[0]['file']; b = bytearray(f.read_bytes()); b[-100] ^= 1; f.write_bytes(bytes(b)); B2 = PF.PilotBundle(root / 'teacher', exp)
    with pytest.raises(ValueError, match='trusted digest'): B2.rows([0], purpose=PF.ROLE)
    with pytest.raises(ValueError, match='differs from the expected'): PF.PilotBundle(root / 'teacher', dict(exp, manifest_sha256='0' * 64))
    with pytest.raises(ValueError, match='another input binding'): PF.PilotBundle(root / 'teacher', dict(exp, input_binding_sha256='0' * 64))


def test_failed_pilot_consistency_never_yields_a_complete_store(tmp_path, monkeypatch):
    r, rsha, root = extract(tmp_path, monkeypatch, perturb_partial=True)
    man = CO.load_json(root / 'teacher' / 'manifest.json'); assert man['status'] == 'consistency_failed' and not man['consistency']['pass_']
    with pytest.raises(ValueError, match='not complete'): PF.PilotBundle(root / 'teacher', PF.expected_identity(root / 'pilot_extract.json', CO.sha(root / 'pilot_extract.json')))


def test_extraction_store_of_another_binding_refuses(tmp_path, monkeypatch):
    td = tmp_path / 'out' / 'pilot_extract' / 'teacher'; td.mkdir(parents=True); CO.save_json(td / 'binding.json', dict(binding_version=2, rows_parquet_sha256='0' * 64))
    with pytest.raises(PT.PilotTeacherRefused, match='another binding'): extract(tmp_path, monkeypatch)
