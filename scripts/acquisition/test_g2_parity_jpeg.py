"""Certification of the G2-PJ diagnostic (a26; Codex a25 review; NOT executed on real data beyond its no-pixel preflight). A scratch G2-P world goes
through the REAL v3 plan, fetch (fake tile server behind the real transport and ledger) and compare. The stored crops sit in a scratch payload
archive, read by the production reader, and the pinned producer renders. No corpus pixel, no real tile, no network.

  * known answers:
      - stored crops = the producer-equivalent encoding of the render: the encoded comparison is EXACTLY zero and passes, while the unencoded one
        is not;
      - a +6 red offset before encoding shows as signed R ~ -6 with G / B ~ 0;
      - the per-view encoding floor equals the unencoded difference when stored = encode(render);
      - the encoder is deterministic;
      - the synthetic control is fixed;
  * the original G2-P verdict and metrics are joined unchanged, never replaced;
  * the preflight reads no pixel and decodes no image (tar / PIL refused) and registers nothing;
  * refusals:
      - a changed producer encoding call;
      - a different runtime identity;
      - a tampered preflight output;
      - an unreleased or non-release-field change;
      - a ledger not at the fetch state;
      - a changed tile body;
  * registration before the first crop read; a crash then resume; completed reuse read-only (no crop read; absent registration refuses, never
    added);
  * the history rule: a later fresh registration refuses before any crop read."""
import copy, importlib.util, io, json, shutil, socket, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_parity_v3 as GP3, g2_parity_jpeg as GPJ, screen_budget as SB, transport as TR

_spec = importlib.util.spec_from_file_location('g2p_v3_test_helpers', Path(__file__).with_name('test_g2_parity_v3.py')); H3 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(H3)
W = CO.WORK; PRODUCER = CO.load_json(W / 'acquisition_recipe_a19_prep.json')['prep19']['files_producer']


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    import signal
    def boom(*a): raise TimeoutError('test exceeded its 600 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(600)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _world(tmp, red=0):
    """A complete scratch G2-P world (plan, fetch, compare executed) whose stored crops are encode_q90(render [+ red on R]) in a payload archive."""
    r, rp, rec, T, eqs = H3._env(tmp); render = H3.H21._producer(); arch = tmp / 'images'; arch.mkdir(); buf = bytearray(); views = {}
    pins = r['provider_screen']['streetlevel_pins']   # the canvas G2-PJ will render from: the served tiles (quality-100 JPEG crops of the synthetic equirect), stitched by the pinned streetlevel
    canvas = {pid: GP3.GP1.stitch({(x, 0): H3.H21._jpeg(eq.crop((x * 512, 0, x * 512 + 512, 512)), q=100) for x in range(2)}, 1024, 512, 512, 512, pins) for pid, eq in eqs.items()}
    for c, pid in (('c1', 'PANOAAAAAAAAAAAAAAAAAA'), ('c2', 'PANOBBBBBBBBBBBBBBBBBB')):
        views[c] = []
        for v in GP3.YAW:
            img = np.asarray(render(canvas[pid], GP3.YAW[v], 90.0).convert('RGB')).astype(np.int16); img[..., 0] = np.clip(img[..., 0] + red, 0, 255); data = GPJ.encode(img.astype(np.uint8))
            views[c].append(dict(observation_id=f'{c}_{v}', provider_view=v, payload_archive='archive.bin', payload_offset=len(buf), payload_size=len(data), jpeg_sha256=CO.digest_bytes(data) if hasattr(CO, 'digest_bytes') else __import__('hashlib').sha256(data).hexdigest())); buf += data
    (arch / 'archive.bin').write_bytes(bytes(buf))
    r['g2p'].update(views=views, images_ledger_root=str(arch), producer=dict(path=PRODUCER['path'], working_sha256=PRODUCER['working_sha256'])); r['g2p']['development_entry'] = GP3.development_entry(r, ['capture:c1', 'capture:c2'], ['t1b_front_synthetic'], dict(m6='synthetic'))
    CO.save_json(rp, r); closure = CO.import_closure; CO.import_closure = lambda *a, **k: None   # world SETUP only: the v3 stages build the scratch G2-P records while this module is loaded; every G2-PJ run keeps its own closure check
    try:
        GP3.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None, registry=tmp / 'reg', rec_override=lambda rr: rec)
        H3._run(tmp, H3._stage(r, rp, tmp, 'fetch', True), rec, H3.H21.Router(H3.H21._respond(eqs, {})))
        cx = H3._stage(r, rp, tmp, 'compare', False); H3._run(tmp, cx, rec, render=render, read_crop=GP3.GP1.default_read_crop(r['g2p']))
    finally: CO.import_closure = closure
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load(); hs = H.state(); H.__exit__()
    pin = lambda p: dict(path=str(p), sha256=CO.sha(p)); o = tmp / 'out'
    g = dict(stage='preflight', pixels_released=False, g2p_base=pin(rp), g2p_plan_record=pin(o / 'g2p_plan/g2p_plan.json'), g2p_fetch_record=pin(o / 'g2p_fetch/g2p_fetch.json'), g2p_compare_record=pin(o / 'g2p_compare/g2p_compare.json'),
             expected=dict(views=8, views_digest=CO.digest(sorted(f'{c}_{v}' for c in ('c1', 'c2') for v in GP3.YAW)), tiles=len(T), tiles_digest=CO.digest(T.key.tolist())), lock_timeout_s=5.0,
             resources=dict(bulk_root=str(tmp), min_free_gib=0, forecast_bytes=0, ram_gate=dict(need_gib=8), cost=dict(seconds_per_view=1.9, ram_peak_gib=1.0, basis='synthetic')))
    pr = dict(schema='synthetic-g2pj', exposure_history=dict(h, expected=hs), g2pj=g); vs = [dict(v, capture=c) for c, x in views.items() for v in x]
    e = GPJ.entry_identity(pr, vs); pr['g2pj']['development_entry'] = dict(e, reuses=['t1b_front_synthetic'], units=['capture:c1', 'capture:c2'], closure=dict(m6='synthetic'))
    bp = tmp / 'g2pj_base.json'; CO.save_json(bp, pr); return pr, bp, render


def _pre(tmp, pr, bp, **kw): return GPJ.run(pr, CO.sha(bp), tmp / 'pj', log=lambda *a: None, registry=tmp / 'reg', **kw)


def _exec(pr, bp, tmp):
    e = copy.deepcopy(pr); p = tmp / 'pj/g2pj_preflight/g2pj_preflight.json'; e['g2pj'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(bp), sha256=CO.sha(bp)), preflight_record=dict(path=str(p), sha256=CO.sha(p))); ep = tmp / 'g2pj_exec.json'; CO.save_json(ep, e); return e, ep


def _go(tmp, e, ep, **kw): return GPJ.run(e, CO.sha(ep), tmp / 'pj', log=lambda *a: None, registry=tmp / 'reg', **kw)


def _chain_names(pr):   # read the chain file directly: the run holds the (non-reentrant) history lock while it reads crops
    return [json.loads(l).get('name', '') for l in (Path(pr['exposure_history']['root']) / 'chain.jsonl').read_text().splitlines()]


def _names(pr):
    h = pr['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); return [x['name'] for x in H.entries()]
    finally: H.__exit__()


# ------------------------------------------------------------------------------------------------ pure known answers
def test_encoding_known_answers_and_fixed_control():
    rng = np.random.default_rng(3); img = np.asarray(Image.fromarray(rng.uniform(0, 255, (32, 32, 3)).astype(np.uint8)).resize((518, 518), Image.BICUBIC))
    stored = GPJ.decode(GPJ.encode(img)); row = GPJ.view_rows(img, stored)
    assert row['encoded_mean_abs'] == 0.0 and row['encoded_passed'] and row['encoder_deterministic'] and abs(row['unencoded_mean_abs'] - row['floor_mean_abs']) < 1e-9 and row['unencoded_mean_abs'] > 0
    shifted = img.astype(np.int16); shifted[..., 0] = np.clip(shifted[..., 0] + 6, 0, 255); s2 = GPJ.decode(GPJ.encode(shifted.astype(np.uint8))); cs = GPJ.channel_stats(GPJ.decode(GPJ.encode(img)), s2)
    assert -7.0 < cs['signed_r'] < -5.0 and abs(cs['signed_g']) < 1.0 and abs(cs['signed_b']) < 1.0
    c1, c2 = GPJ.synthetic_control(), GPJ.synthetic_control(); assert c1 == c2 and c1['deterministic'] and c1['floor']['mean_abs'] > 0
    assert GPJ.producer_call_ok(PRODUCER)['occurrences'] == 1 and GPJ.ENCODING['quality'] == 90


# ------------------------------------------------------------------------------------------------ preflight
def test_preflight_reads_no_pixel_and_registers_nothing(tmp_path, monkeypatch):
    pr, bp, render = _world(tmp_path); before = _names(pr)
    def no(*a, **k): raise AssertionError('a pixel / image decode in the preflight')
    import PIL.Image as PI
    monkeypatch.setattr(tarfile, 'open', no); monkeypatch.setattr(PI, 'open', no)
    rec = _pre(tmp_path, pr, bp); pre = CO.load_json(tmp_path / 'pj/g2pj_preflight/preflight.json')
    assert pre['passed'] and pre['views'] == 8 and pre['tiles'] == 4 and pre['entry']['new_units'] == 0 and pre['original']['verdict']['recovered'] is True and _names(pr) == before
    assert CO.load_json(tmp_path / 'pj/g2pj_preflight/encoding.json')['runtime'] == GPJ.runtime_identity() and rec['receipt']['stage'] == 'g2pj_preflight'


def test_preflight_refusals(tmp_path):
    pr, bp, render = _world(tmp_path)
    bad = copy.deepcopy(pr); bad['g2pj']['expected']['views'] = 7
    with pytest.raises(GPJ.Refused, match='reviewed scope'): GPJ.run(bad, 'x', tmp_path / 'x1', log=lambda *a: None, registry=tmp_path / 'reg')
    src = tmp_path / 'reproject_fix.py'; src.write_text(Path(PRODUCER['path']).read_text().replace('quality=90)', 'quality=95)', 1))
    with pytest.raises(GPJ.Refused, match='exactly one producer encoding call'): GPJ.producer_call_ok(dict(path=str(src), working_sha256=CO.sha(src)))
    with pytest.raises(GPJ.Refused, match='differs from its pin'): GPJ.producer_call_ok(dict(path=str(src), working_sha256=PRODUCER['working_sha256']))
    with SB.ledger_for(CO.load_json(pr['g2pj']['g2p_base']['path']), tmp_path / 'reg') as L: L.reserve('google', GP3.TILE_KIND, 'g2p_FOREIGN_1_0_0', dict(foreign=True), lambda: 1.9e9)   # the ledger moves after the fetch
    with pytest.raises(GPJ.Refused, match='not exactly at its executed fetch state'): _pre(tmp_path, pr, bp)


# ------------------------------------------------------------------------------------------------ run
def test_run_known_answers_original_verdict_kept_and_registration_first(tmp_path):
    pr, bp, render = _world(tmp_path, red=6); _pre(tmp_path, pr, bp); e, ep = _exec(pr, bp, tmp_path); reads = []; read0 = GP3.GP1.default_read_crop(CO.load_json(pr['g2pj']['g2p_base']['path'])['g2p'])
    def read_crop(v):
        assert e['g2pj']['development_entry']['name'] in _chain_names(pr), 'a crop was read before registration'; reads.append(v.observation_id); return read0(v)
    _go(tmp_path, e, ep, render=render, read_crop=read_crop); sd = tmp_path / 'pj/g2pj'; M = pd.read_parquet(sd / 'metrics.parquet'); res = CO.load_json(sd / 'results.json'); ctl = CO.load_json(sd / 'control.json')
    assert len(reads) == 8 and len(M) == 8 and res['original']['verdict'] == CO.load_json(tmp_path / 'out/g2p_compare/verdict.json') and res['unencoded']['reproduces_a24'] and (M.a24_mean_abs == M.unencoded_mean_abs).all()
    assert M.encoder_deterministic.all() and ctl['synthetic'] == GPJ.synthetic_control() and (M.encoded_signed_r < -4).all() and (M.encoded_signed_g.abs() < 1).all() and (M.encoded_mean_abs > 0).all()   # +6 red before encoding: the red bias is seen, not hidden
    assert 'never changes it' in res['original']['statement'] and 'no retroactive pass' in res['statement']


def test_exact_encoding_gives_zero_and_completed_reuse_is_read_only(tmp_path):
    pr, bp, render = _world(tmp_path); _pre(tmp_path, pr, bp); e, ep = _exec(pr, bp, tmp_path); snap = tmp_path / 'snap'; h = pr['exposure_history']
    shutil.copytree(h['root'], snap / 'h'); shutil.copy2(h['anchors'][0], snap / 'anchor.json')
    rec = _go(tmp_path, e, ep, render=render); M = pd.read_parquet(tmp_path / 'pj/g2pj/metrics.parquet')
    assert (M.encoded_mean_abs == 0).all() and M.encoded_passed.all() and (M.unencoded_mean_abs > 0).all() and (abs(M.unencoded_mean_abs - M.floor_mean_abs) < 1e-9).all()   # stored = encode(render): the encoded round trip is exact
    def no(*a, **k): raise AssertionError('crop read / render on completed reuse')
    assert _go(tmp_path, e, ep, render=no, read_crop=no) == rec
    shutil.rmtree(h['root']); shutil.copytree(snap / 'h', h['root']); shutil.copy2(snap / 'anchor.json', h['anchors'][0])   # the history before the registration
    with pytest.raises(EX.HistoryRefused, match='no exact registration'): _go(tmp_path, e, ep, render=no, read_crop=no)
    assert e['g2pj']['development_entry']['name'] not in _names(pr)


def test_run_refusals_and_crash_resume(tmp_path):
    pr, bp, render = _world(tmp_path); _pre(tmp_path, pr, bp); e, ep = _exec(pr, bp, tmp_path); before = _names(pr)
    def no(*a, **k): raise AssertionError('crop read')
    rt = dict(GPJ.runtime_identity(), pillow='0.0.0')
    with pytest.raises(GPJ.Refused, match='runtime identity'): _go(tmp_path, e, ep, render=no, read_crop=no, identity=lambda: rt)
    for mutate, w in ((lambda x: x['g2pj'].update(pixels_released=False), 'not released'), (lambda x: x['g2pj']['resources'].update(min_free_gib=1), 'beyond the release fields|differs from the identity')):
        x = copy.deepcopy(e); mutate(x)
        with pytest.raises(GPJ.Refused, match=w): _go(tmp_path, x, ep, render=no, read_crop=no)
    f = tmp_path / 'pj/g2pj_preflight/views.parquet'; good = f.read_bytes(); f.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(GPJ.Refused, match='preflight output views is missing or differs'): _go(tmp_path, e, ep, render=no, read_crop=no)
    f.write_bytes(good); assert _names(pr) == before   # nothing registered by any refusal
    h = pr['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load(); EX.register(H, dict(schema=EX.SCHEMA, name='fresh_later', test_identity='fl', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['c9'], units=['capture:c9'], closure={})); H.__exit__()
    with pytest.raises(EX.HistoryRefused, match='not a development-only entry'): _go(tmp_path, e, ep, render=no, read_crop=no)


def test_crash_mid_run_then_resume(tmp_path):
    pr, bp, render = _world(tmp_path); _pre(tmp_path, pr, bp); e, ep = _exec(pr, bp, tmp_path); read0 = GP3.GP1.default_read_crop(CO.load_json(pr['g2pj']['g2p_base']['path'])['g2p']); n = []
    def crash(v):
        n.append(1)
        if len(n) == 5: raise RuntimeError('simulated crash on the second panorama')
        return read0(v)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, e, ep, render=render, read_crop=crash)
    assert sum(1 for x in _names(pr) if x.startswith('g2pj_dev2_')) == 1 and not (tmp_path / 'pj/g2pj/g2pj.json').exists()
    _go(tmp_path, e, ep, render=render, read_crop=read0); assert sum(1 for x in _names(pr) if x.startswith('g2pj_dev2_')) == 1 and CO.load_json(tmp_path / 'pj/g2pj/results.json')['views'] == 8   # recovered, not duplicated
