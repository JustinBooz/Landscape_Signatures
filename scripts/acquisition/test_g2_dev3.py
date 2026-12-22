"""Certification of the A31-P1 repair (g2_dev3; Codex a31 review). The synthetic world, fake producer (the real shard audit) and scripted matcher
are test_g2_dev2's, unchanged. No corpus pixel, no network.

  * the run binds its retained evidence (feature-store tree and shards, match binding / chunks / cache tree), and an untouched completed run
    reuses identically and read-only;
  * the a31 probe (completed run, then features_000.npz deleted) now REFUSES;
  * every adversarial change to completed evidence refuses without calling the producer or matcher, without mutating any file and without
    touching the exposure history:
      - feature NPZ / sidecar removed, corrupted or unexpected; an unexpected quarantine file;
      - a match chunk removed, a chunk sidecar corrupted, an unexpected chunk;
  * deeper checks (verify_completed directly, with the receipt bypassed): changed feature / decoder binding, changed / missing / extra item
    identities, a forged sidecar with a matching manifest, a changed tilt or match table, changed pairs;
  * evidence states, decided before any write:
      - a completed attempt without its run record, a run record without attempt evidence, a registration without attempt evidence, outputs
        without a registration, a malformed attempt log: all refuse;
      - a crash after the receipt (unfinished last attempt) reuses after full authentication;
  * legitimate interrupted resume stays distinct: a crash in matching with a damaged shard resumes, quarantines and reproduces it, and the completed
    run then re-authenticates; a corrupt match chunk in an interrupted run still refuses;
  * the attempt cap and the checked maker (--executor g2dx3)."""
import copy, json, os, shutil, socket, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
sys.path.insert(0, str(Path(__file__).resolve().parent))
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, g2_dev3 as M3, google_ta as GT
import test_g2_dev2 as T2

QUIET = lambda *a: None


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setattr(CM, 'produce_features', lambda *a, **k: (_ for _ in ()).throw(AssertionError('the real producer was called')))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


@pytest.fixture(scope='module')
def binding(): return CM.feature_binding()


def _flow(tmp, ctx, calls, mcalls, crash_after=None):
    ctx['producer'] = T2._producer(ctx, T2._tilt_truth(ctx['V'], ctx['rec'], GT.TE_PREDECLARED), calls); ctx['pool_factory'] = T2._pool(ctx['P'], ctx['V'], ctx['rec'], GT.PREDECLARED, mcalls, crash_after)
    base = copy.deepcopy(ctx['recipe']); bp = tmp / 'base.json'; CO.save_json(bp, base); over = lambda r: dict(ctx, recipe=r, g=r['g2dx2'])
    M3.run(base, CO.sha(bp), tmp / 'out', log=QUIET, context_override=over); pr = tmp / 'out' / M3.S_PRE.name / f'{M3.S_PRE.name}.json'
    ex = copy.deepcopy(base); ex['g2dx2'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(bp), sha256=CO.sha(bp)), preflight_record=dict(path=str(pr), sha256=CO.sha(pr))); ep = tmp / 'exec.json'; CO.save_json(ep, ex)
    return ex, ep, over


def _go(tmp, ex, ep, over): return M3.run(ex, CO.sha(ep), tmp / 'out', log=QUIET, context_override=over)


def _done(tmp, binding):
    ctx = T2._world(tmp, binding); calls, mcalls = [], []; ex, ep, over = _flow(tmp, ctx, calls, mcalls); rec = _go(tmp, ex, ep, over)
    return dict(ctx=ctx, ex=ex, ep=ep, over=over, calls=calls, mcalls=mcalls, rec=rec, sd=tmp / 'out' / M3.S_RUN.name)


def _tree(d): return M3.tree(d) or {}


def _refuses(tmp, w, msg):
    """The call refuses with msg; producer / matcher not called again; no file under out/ changed; history unchanged."""
    c0, m0, t0, h0 = list(w['calls']), list(w['mcalls']), _tree(tmp / 'out'), T2._hstate(w['ctx'])
    with pytest.raises(RuntimeError, match=msg): _go(tmp, w['ex'], w['ep'], w['over'])
    assert w['calls'] == c0 and w['mcalls'] == m0 and _tree(tmp / 'out') == t0 and T2._hstate(w['ctx']) == h0


# ------------------------------------------------------------------------------------------------ bound evidence, untouched reuse
def test_run_binds_retained_evidence_and_untouched_reuse_is_read_only(tmp_path, binding):
    w = _done(tmp_path, binding); sd = w['sd']; fm = CO.load_json(sd / 'features_manifest.json'); mm = CO.load_json(sd / 'matches_manifest.json')
    assert fm['schema'] == M3.FEATURES_SCHEMA and fm['tree'] == M3.tree(sd / 'features') and sorted(fm['shards']) == ['features_000.npz'] and fm['binding'] == binding and fm['verified'] == 80
    assert mm['schema'] == M3.MATCHES_SCHEMA and mm['tree'] == M3.tree(sd / 'matches_chunks') and len(mm['chunks']) == (len(w['ctx']['P']) + 6) // 7 and mm['pairs'] == len(w['ctx']['P'])
    assert set(CO.load_json(sd / 'g2dx2.json')['receipt']['outputs']) == set(M3.RUN_OUTPUTS) and 'matches_manifest' in M3.RUN_OUTPUTS
    t0, h0 = _tree(tmp_path / 'out'), T2._hstate(w['ctx']); assert _go(tmp_path, w['ex'], w['ep'], w['over']) == w['rec']
    assert w['calls'] == [80] and _tree(tmp_path / 'out') == t0 and T2._hstate(w['ctx']) == h0   # no producer, no matcher, no write, no registration


def test_a31_probe_now_refuses(tmp_path, binding):
    w = _done(tmp_path, binding); (w['sd'] / 'features' / 'features_000.npz').unlink()
    _refuses(tmp_path, w, r'feature store differs from its recorded tree \(missing \[.features_000.npz.\]')


def _flip(f): b = bytearray(f.read_bytes()); b[-1] ^= 0xFF; f.write_bytes(bytes(b))


def _sidecar_items(f):
    s = json.loads(f.read_text()); k = sorted(s['items'])[0]; s['items'][k] = '0' * 64; f.write_text(json.dumps(s))


MUTATIONS = [('feature npz removed', lambda sd: (sd / 'features/features_000.npz').unlink(), 'feature store differs'),
             ('feature sidecar removed', lambda sd: (sd / 'features/features_000.json').unlink(), 'feature store differs'),
             ('feature npz corrupted', lambda sd: _flip(sd / 'features/features_000.npz'), 'feature store differs'),
             ('feature sidecar changed', lambda sd: _sidecar_items(sd / 'features/features_000.json'), 'feature store differs'),
             ('unexpected shard', lambda sd: shutil.copy(sd / 'features/features_000.npz', sd / 'features/features_001.npz'), r'unexpected \[.features_001.npz.\]'),
             ('unexpected quarantine file', lambda sd: (sd / 'features/features_quarantined/x').mkdir(parents=True) or (sd / 'features/features_quarantined/x/features_000.npz').write_bytes(b'x'), 'feature store differs'),
             ('match chunk removed', lambda sd: (sd / 'matches_chunks/chunk_0000.parquet').unlink(), 'match cache differs'),
             ('match chunk sidecar corrupted', lambda sd: _flip(sd / 'matches_chunks/chunk_0001.json'), 'match cache differs'),
             ('unexpected match chunk', lambda sd: shutil.copy(sd / 'matches_chunks/chunk_0000.parquet', sd / 'matches_chunks/chunk_0099.parquet'), r'unexpected \[.chunk_0099.parquet.\]')]


@pytest.mark.parametrize('label,mutate,msg', MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_changed_completed_evidence_refuses_without_mutation(tmp_path, binding, label, mutate, msg):
    w = _done(tmp_path, binding); mutate(w['sd']); _refuses(tmp_path, w, msg)


# ------------------------------------------------------------------------------------------------ deeper checks (receipt bypassed)
def _copy(w, tmp):
    sd = tmp / 'copy' / M3.S_RUN.name; shutil.copytree(w['sd'], sd)
    for name, rel in (('features_manifest.json', 'features'), ('matches_manifest.json', 'matches_chunks')):   # the manifests name their own directories
        m = CO.load_json(sd / name); m['features_dir' if rel == 'features' else 'cache_dir'] = str(sd / rel); CO.save_json(sd / name, m)
    return sd


def test_verify_completed_checks_binding_items_tables_and_pairs(tmp_path, binding):
    w = _done(tmp_path, binding); ctx = w['ctx']; sd = _copy(w, tmp_path); assert M3.verify_completed(ctx, sd)['views'] == 80
    b2 = copy.deepcopy(binding); b2['runtime']['pillow'] = '0.0'
    with pytest.raises(M3.Refused, match='feature / decoder binding differs'): M3.verify_completed(dict(ctx, binding=b2), sd)
    it = copy.deepcopy(ctx['items']); it[0]['expected_pixel_sha256'] = 'f' * 64
    with pytest.raises(M3.Refused, match='recorded input identity'): M3.verify_completed(dict(ctx, items=it), sd)
    with pytest.raises(M3.Refused, match='outside the frozen items'): M3.verify_completed(dict(ctx, items=ctx['items'][1:]), sd)
    extra = dict(copy.deepcopy(ctx['items'][0]), key='extra_view')
    with pytest.raises(M3.Refused, match='have no feature record'): M3.verify_completed(dict(ctx, items=ctx['items'] + [extra]), sd)
    with pytest.raises(M3.Refused, match='match binding recomputed'): M3.verify_completed(dict(ctx, P=ctx['P'].iloc[1:].reset_index(drop=True)), sd)
    T = pd.read_parquet(sd / 'tilt.parquet'); T.loc[0, 'est_pitch'] += 0.5; T.to_parquet(sd / 'tilt.parquet', index=False)
    with pytest.raises(M3.Refused, match='tilt table recomputed'): M3.verify_completed(ctx, sd)


def test_forged_sidecar_with_matching_manifest_refuses(tmp_path, binding):
    w = _done(tmp_path, binding); ctx = w['ctx']; sd = _copy(w, tmp_path); sc = sd / 'features/features_000.json'; _sidecar_items(sc)
    fm = CO.load_json(sd / 'features_manifest.json'); fm['shards']['features_000.npz']['sidecar'] = CO.sha(sc); fm['tree'] = M3.tree(sd / 'features'); CO.save_json(sd / 'features_manifest.json', fm)
    with pytest.raises(M3.Refused, match='recorded input identity'): M3.verify_completed(ctx, sd)


def test_changed_match_table_refuses(tmp_path, binding):
    w = _done(tmp_path, binding); ctx = w['ctx']; sd = _copy(w, tmp_path); Mt = pd.read_parquet(sd / 'matches.parquet'); Mt.loc[0, 'n_inl'] = 1; Mt.to_parquet(sd / 'matches.parquet', index=False)
    with pytest.raises(M3.Refused, match='match table assembled'): M3.verify_completed(ctx, sd)


# ------------------------------------------------------------------------------------------------ evidence states
def test_completed_attempt_without_run_record_refuses(tmp_path, binding):
    w = _done(tmp_path, binding); (w['sd'] / 'g2dx2.json').unlink(); _refuses(tmp_path, w, 'run record is missing')


def test_run_record_without_attempt_evidence_refuses(tmp_path, binding):
    w = _done(tmp_path, binding); (w['sd'] / M3.ATTEMPTS).unlink(); _refuses(tmp_path, w, 'without a completed \\(or unfinished\\) attempt')


def test_registration_without_attempt_evidence_refuses(tmp_path, binding):
    w = _done(tmp_path, binding); shutil.rmtree(w['sd']); _refuses(tmp_path, w, 'holds no attempt evidence'); assert not w['sd'].exists()


def test_outputs_without_registration_refuse(tmp_path, binding):
    ctx = T2._world(tmp_path, binding); calls, mcalls = [], []; ex, ep, over = _flow(tmp_path, ctx, calls, mcalls); sd = tmp_path / 'out' / M3.S_RUN.name; sd.mkdir(parents=True); (sd / 'results.json').write_text('{}')
    h0 = T2._hstate(ctx)
    with pytest.raises(M3.Refused, match='no entry is registered'): _go(tmp_path, ex, ep, over)
    assert calls == [] and T2._hstate(ctx) == h0 and sorted(p.name for p in sd.iterdir()) == ['results.json']


def test_malformed_attempt_log_refuses(tmp_path, binding):
    w = _done(tmp_path, binding); f = w['sd'] / M3.ATTEMPTS; f.write_text(f.read_text() + 'not json\n'); _refuses(tmp_path, w, 'not JSON')
    rows = [json.loads(l) for l in f.read_text().splitlines()[:-1]]; rows[0]['test_identity'] = 'x' * 64; f.write_text(''.join(json.dumps(r) + '\n' for r in rows)); _refuses(tmp_path, w, 'names another test')


def test_crash_after_the_receipt_reuses_after_full_authentication(tmp_path, binding):
    w = _done(tmp_path, binding); f = w['sd'] / M3.ATTEMPTS; lines = f.read_text().splitlines(); assert json.loads(lines[-1])['status'] == 'completed'
    f.write_text('\n'.join(lines[:-1]) + '\n'); t0 = _tree(tmp_path / 'out'); assert _go(tmp_path, w['ex'], w['ep'], w['over']) == w['rec'] and w['calls'] == [80] and _tree(tmp_path / 'out') == t0
    (w['sd'] / 'features/features_000.npz').unlink(); _refuses(tmp_path, w, 'feature store differs')   # still fully authenticated


# ------------------------------------------------------------------------------------------------ interrupted resume (distinct)
def test_interrupted_resume_repairs_its_own_cache_then_completes(tmp_path, binding):
    ctx = T2._world(tmp_path, binding); calls, mcalls = [], []; ex, ep, over = _flow(tmp_path, ctx, calls, mcalls, crash_after=1)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    sd = tmp_path / 'out' / M3.S_RUN.name; _flip(sd / 'features/features_000.npz')   # damaged during an INTERRUPTED run: the bound producer quarantines and reproduces it
    ctx['pool_factory'] = T2._pool(ctx['P'], ctx['V'], ctx['rec'], GT.PREDECLARED, mcalls); rec = _go(tmp_path, ex, ep, over)
    assert calls == [80, 80] and list((sd / 'features/features_quarantined').rglob('features_000.npz')) and [a.get('state') for a in M3.attempt_log(sd, CO.load_json(sd / 'exposure.json')) if a['event'] == 'start'] == ['fresh', 'interrupted']
    fm = CO.load_json(sd / 'features_manifest.json'); assert any(k.startswith('features_quarantined/') for k in fm['tree'])   # the quarantined file is retained evidence
    t0 = _tree(tmp_path / 'out'); assert _go(tmp_path, ex, ep, over) == rec and calls == [80, 80] and _tree(tmp_path / 'out') == t0


def test_interrupted_run_with_corrupt_match_chunk_still_refuses(tmp_path, binding):
    ctx = T2._world(tmp_path, binding); calls, mcalls = [], []; ex, ep, over = _flow(tmp_path, ctx, calls, mcalls, crash_after=1)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    c = tmp_path / 'out' / M3.S_RUN.name / 'matches_chunks' / 'chunk_0000.parquet'; c.write_bytes(c.read_bytes() + b'\0')
    with pytest.raises(RuntimeError, match='differs from its binding digest'): _go(tmp_path, ex, ep, over)


def test_attempt_cap_and_maker(tmp_path, binding):
    ctx = T2._world(tmp_path, binding, caps=dict(max_attempts=1)); calls, mcalls = [], []; ex, ep, over = _flow(tmp_path, ctx, calls, mcalls, crash_after=0)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    with pytest.raises(M3.CapReached, match='1 attempts already made'): _go(tmp_path, ex, ep, over)
    t2 = tmp_path / 'm'; ctx2 = T2._world(t2, binding); ex2, ep2, over2 = _flow(t2, ctx2, [], []); o = t2 / 'made.json'; mk = Path(__file__).with_name('make_g2_dev_parity_execution_recipe.py')
    p = subprocess.run([sys.executable, str(mk), '--executor', 'g2dx3', '--stage', 'run', '--base', str(t2 / 'base.json'), '--record', str(t2 / 'out' / M3.S_PRE.name / f'{M3.S_PRE.name}.json'), '--out', str(o)], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    made = CO.load_json(o); assert M3.recipe_core(made) == M3.recipe_core(CO.load_json(t2 / 'base.json')) and made['g2dx2']['pixels_released'] is True
    M3.run(made, CO.sha(o), t2 / 'out', log=QUIET, context_override=over2); assert CO.load_json(t2 / 'out' / M3.S_RUN.name / 'results.json')['te']['selected'] == GT.TE_PREDECLARED
    q = subprocess.run([sys.executable, str(mk), '--executor', 'g2dx2', '--stage', 'run', '--base', str(t2 / 'base.json'), '--record', str(t2 / 'out' / M3.S_PRE.name / f'{M3.S_PRE.name}.json'), '--out', str(t2 / 'old.json')], capture_output=True, text=True)
    assert q.returncode != 0 and 'not made under this base by the current executor code' in (q.stdout + q.stderr)   # a g2_dev3 record is not a g2_dev2 release basis
